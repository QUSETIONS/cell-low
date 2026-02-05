#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
报告生成GUI集成模块
整合ActiveLearner、热力图生成和HTML报告功能到现有GUI系统
"""

import sys
import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import numpy as np
from PIL import Image
import cv2

# PyQt6 imports
from PyQt6.QtWidgets import (
    QMessageBox, QProgressDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QWidget, QProgressBar, QTextEdit,
    QGroupBox, QSizePolicy
)
from PyQt6.QtCore import QThread, pyqtSignal, QTimer, Qt
from PyQt6.QtGui import QPixmap

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import our modules
try:
    from active_learner import ActiveLearner, CellData
    from heatmap_generator import HeatmapGenerator
    from report_generator import ReportGenerator
except ImportError as e:
    logging.error(f"Failed to import report modules: {e}")
    ActiveLearner = None
    HeatmapGenerator = None
    ReportGenerator = None

logger = logging.getLogger(__name__)

class ReportGenerationThread(QThread):
    """报告生成后台线程"""

    # 信号定义
    progress_updated = pyqtSignal(int, int, int)  # 当前进度, 总数, 百分比
    status_updated = pyqtSignal(str)  # 状态消息
    finished_with_result = pyqtSignal(str, dict)  # 报告路径, 统计信息
    error_occurred = pyqtSignal(str)  # 错误消息

    def __init__(self, wsi_slide, active_learner: ActiveLearner):
        super().__init__()
        self.wsi_slide = wsi_slide
        self.active_learner = active_learner
        self.heatmap_generator = HeatmapGenerator()
        self.report_generator = ReportGenerator()
        self._is_running = False

    def run(self):
        """执行报告生成流程"""
        try:
            self._is_running = True
            self.status_updated.emit("正在初始化报告生成系统...")

            # 步骤1: 检查数据
            if not self._check_data_availability():
                return

            # 步骤2: 全片推理
            predictions, statistics = self._run_whole_slide_inference()
            if not self._is_running:
                return

            # 步骤3: 生成热力图
            visualizations = self._generate_heatmaps(predictions, statistics)
            if not self._is_running:
                return

            # 步骤4: 生成HTML报告
            report_path = self._generate_html_report(predictions, statistics, visualizations)
            if not self._is_running:
                return

            # 完成
            self.finished_with_result.emit(report_path, statistics)

        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            self.error_occurred.emit(f"报告生成失败: {str(e)}")

    def _check_data_availability(self) -> bool:
        """检查数据可用性"""
        if self.active_learner is None:
            self.error_occurred.emit("ActiveLearner未初始化")
            return False

        if self.active_learner.model is None:
            self.error_occurred.emit("模型未训练，请先进行交互式训练")
            return False

        unlabeled_count = self.active_learner.count_unlabeled_cells()
        if unlabeled_count == 0:
            self.error_occurred.emit("没有待预测的细胞数据")
            return False

        self.status_updated.emit(f"发现 {unlabeled_count} 个待分析细胞")
        return True

    def _run_whole_slide_inference(self) -> tuple:
        """运行全片推理"""
        self.status_updated.emit("正在进行全片推理...")

        def progress_callback(progress, processed, total):
            if self._is_running:
                self.progress_updated.emit(processed, total, int(progress * 100))
                self.status_updated.emit(f"正在分析细胞: {processed:,}/{total:,}")

        # 执行推理
        result = self.active_learner.predict_whole_slide(progress_callback)

        predictions = result.get('predictions', [])
        statistics = result.get('statistics', {})

        self.status_updated.emit(f"推理完成: {len(predictions)} 个细胞")
        return predictions, statistics

    def _generate_heatmaps(self, predictions: list, statistics: dict) -> dict:
        """生成热力图"""
        self.status_updated.emit("正在生成热力图...")
        self.progress_updated.emit(0, 100, 25)

        try:
            # 获取WSI尺寸
            if self.wsi_slide:
                slide_width, slide_height = self.wsi_slide.level_dimensions[0]
            else:
                # 默认尺寸
                slide_width, slide_height = 10000, 10000

            self.progress_updated.emit(25, 100, 25)
            self.status_updated.emit("生成密度热力图...")

            # 生成密度热力图
            density_heatmap = self.heatmap_generator.generate_heatmap(
                predictions, slide_width, slide_height,
                mode='density', colormap='reds'
            )

            self.progress_updated.emit(50, 100, 50)
            self.status_updated.emit("生成概率热力图...")

            # 生成概率热力图
            probability_heatmap = self.heatmap_generator.generate_heatmap(
                predictions, slide_width, slide_height,
                mode='probability', colormap='jet'
            )

            self.progress_updated.emit(75, 100, 75)
            self.status_updated.emit("生成缩略图叠加...")

            # 获取缩略图
            thumbnail = self._get_thumbnail()

            visualizations = {}

            # 保存热力图
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # 密度热力图
            density_path = f"reports/heatmap_density_{timestamp}.png"
            os.makedirs("reports", exist_ok=True)
            if self.heatmap_generator.save_visualization(density_heatmap, density_path):
                visualizations['density_heatmap'] = density_path

            # 概率热力图
            prob_path = f"reports/heatmap_probability_{timestamp}.png"
            if self.heatmap_generator.save_visualization(probability_heatmap, prob_path):
                visualizations['probability_heatmap'] = prob_path

            # 叠加图
            if thumbnail is not None:
                density_overlay = self.heatmap_generator.overlay_heatmap_on_thumbnail(
                    density_heatmap, thumbnail, alpha=0.6
                )
                overlay_path = f"reports/heatmap_overlay_{timestamp}.png"
                if self.heatmap_generator.save_visualization(density_overlay, overlay_path):
                    visualizations['density_overlay'] = overlay_path

            self.progress_updated.emit(100, 100, 100)
            self.status_updated.emit("热力图生成完成")

            return visualizations

        except Exception as e:
            logger.error(f"Heatmap generation failed: {e}")
            self.error_occurred.emit(f"热力图生成失败: {str(e)}")
            return {}

    def _get_thumbnail(self) -> Optional[np.ndarray]:
        """获取WSI缩略图"""
        try:
            if self.wsi_slide:
                # 获取level 6缩略图
                level = min(6, self.wsi_slide.level_count - 1)
                thumbnail = self.wsi_slide.read_region((0, 0), level, self.wsi_slide.level_dimensions[level])

                if thumbnail.mode != 'RGB':
                    thumbnail = thumbnail.convert('RGB')

                return np.array(thumbnail)
        except Exception as e:
            logger.warning(f"Failed to get thumbnail: {e}")

        return None

    def _generate_html_report(self, predictions: list, statistics: dict, visualizations: dict) -> str:
        """生成HTML报告"""
        self.status_updated.emit("正在生成HTML报告...")

        try:
            # 获取训练历史
            training_history = self.active_learner.get_training_history()

            # WSI信息
            wsi_info = {}
            if self.wsi_slide:
                wsi_info = {
                    'dimensions': self.wsi_slide.level_dimensions[0],
                    'levels': self.wsi_slide.level_count,
                    'vendor': self.wsi_slide.properties.get('openslide.vendor', 'Unknown')
                }

            # 生成报告
            report_path = self.report_generator.generate_final_report(
                predictions=predictions,
                statistics=statistics,
                training_history=training_history,
                visualizations=visualizations,
                wsi_info=wsi_info
            )

            self.status_updated.emit("HTML报告生成完成")
            return report_path

        except Exception as e:
            logger.error(f"HTML report generation failed: {e}")
            self.error_occurred.emit(f"HTML报告生成失败: {str(e)}")
            return ""

    def stop(self):
        """停止报告生成"""
        self._is_running = False

class ReportWidget(QWidget):
    """报告生成控制面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.active_learner = None
        self.wsi_slide = None
        self.report_thread = None
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()

        # 标题
        title_label = QLabel("📋 智能诊断报告生成")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #007bff;")
        layout.addWidget(title_label)

        # 说明
        desc_label = QLabel("基于已训练的AI模型，对全片进行智能分析并生成诊断报告")
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet("color: #666; margin: 5px 0;")
        layout.addWidget(desc_label)

        # 状态组
        status_group = QGroupBox("系统状态")
        status_layout = QVBoxLayout()

        self.model_status_label = QLabel("🤖 模型状态: 未加载")
        status_layout.addWidget(self.model_status_label)

        self.data_status_label = QLabel("📊 数据状态: 未加载")
        status_layout.addWidget(self.data_status_label)

        self.slide_status_label = QLabel("🖼️ WSI状态: 未加载")
        status_layout.addWidget(self.slide_status_label)

        status_group.setLayout(status_layout)
        layout.addWidget(status_group)

        # 生成报告按钮
        self.generate_btn = QPushButton("🏁 生成最终诊断报告")
        self.generate_btn.setStyleSheet("""
            QPushButton {
                font-size: 14px;
                font-weight: bold;
                padding: 15px;
                background-color: #007bff;
                color: white;
                border: none;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: #0056b3;
            }
            QPushButton:disabled {
                background-color: #6c757d;
            }
        """)
        self.generate_btn.clicked.connect(self.generate_report)
        self.generate_btn.setEnabled(False)
        layout.addWidget(self.generate_btn)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # 状态显示
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #666; font-style: italic;")
        layout.addWidget(self.status_label)

        # 添加弹性空间
        layout.addStretch()

        self.setLayout(layout)

    def set_active_learner(self, active_learner: ActiveLearner):
        """设置ActiveLearner"""
        self.active_learner = active_learner
        self._update_status()

    def set_wsi_slide(self, wsi_slide):
        """设置WSI幻灯片"""
        self.wsi_slide = wsi_slide
        self._update_status()

    def _update_status(self):
        """更新状态显示"""
        # 检查模型状态
        if self.active_learner:
            if self.active_learner.model is not None:
                self.model_status_label.setText("🤖 模型状态: ✅ 已训练")
                model_ready = True
            else:
                self.model_status_label.setText("🤖 模型状态: ❌ 未训练")
                model_ready = False

            # 检查数据状态
            unlabeled_count = self.active_learner.count_unlabeled_cells()
            labeled_count = len(self.active_learner.get_labeled_cells())
            self.data_status_label.setText(f"📊 数据状态: 已标记 {labeled_count} 个, 待分析 {unlabeled_count} 个")
            data_ready = unlabeled_count > 0 and labeled_count >= 10
        else:
            self.model_status_label.setText("🤖 模型状态: ❌ 未初始化")
            self.data_status_label.setText("📊 数据状态: ❌ 未加载")
            model_ready = False
            data_ready = False

        # 检查WSI状态
        if self.wsi_slide:
            self.slide_status_label.setText("🖼️ WSI状态: ✅ 已加载")
            slide_ready = True
        else:
            self.slide_status_label.setText("🖼️ WSI状态: ❌ 未加载")
            slide_ready = False

        # 启用/禁用生成按钮
        self.generate_btn.setEnabled(model_ready and data_ready and slide_ready)

    def generate_report(self):
        """生成报告"""
        if not self.active_learner or not self.wsi_slide:
            QMessageBox.warning(self, "警告", "请先完成模型训练和WSI加载")
            return

        # 确认对话框
        unlabeled_count = self.active_learner.count_unlabeled_cells()
        reply = QMessageBox.question(
            self, "确认生成报告",
            f"即将对 {unlabeled_count:,} 个细胞进行AI分析并生成诊断报告。\n\n"
            "这个过程可能需要几分钟时间，确定要继续吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        # 创建并启动报告生成线程
        self.report_thread = ReportGenerationThread(self.wsi_slide, self.active_learner)

        # 连接信号
        self.report_thread.progress_updated.connect(self._on_progress_updated)
        self.report_thread.status_updated.connect(self._on_status_updated)
        self.report_thread.finished_with_result.connect(self._on_report_finished)
        self.report_thread.error_occurred.connect(self._on_error_occurred)

        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        # 禁用按钮
        self.generate_btn.setEnabled(False)
        self.generate_btn.setText("🔄 正在生成报告...")

        # 启动线程
        self.report_thread.start()

    def _on_progress_updated(self, current, total, percentage):
        """进度更新"""
        self.progress_bar.setValue(percentage)

    def _on_status_updated(self, status):
        """状态更新"""
        self.status_label.setText(status)

    def _on_report_finished(self, report_path: str, statistics: dict):
        """报告生成完成"""
        # 隐藏进度条
        self.progress_bar.setVisible(False)
        self.status_label.setText("✅ 报告生成完成")

        # 恢复按钮
        self.generate_btn.setEnabled(True)
        self.generate_btn.setText("🏁 生成最终诊断报告")

        # 显示结果对话框
        self._show_report_summary(report_path, statistics)

        # 打开报告
        try:
            import webbrowser
            webbrowser.open(f'file://{os.path.abspath(report_path)}')
        except Exception as e:
            logger.error(f"Failed to open report in browser: {e}")

    def _on_error_occurred(self, error_message: str):
        """发生错误"""
        # 隐藏进度条
        self.progress_bar.setVisible(False)
        self.status_label.setText("❌ 生成失败")

        # 恢复按钮
        self.generate_btn.setEnabled(True)
        self.generate_btn.setText("🏁 生成最终诊断报告")

        # 显示错误
        QMessageBox.critical(self, "错误", error_message)

    def _show_report_summary(self, report_path: str, statistics: dict):
        """显示报告摘要"""
        summary = f"""
        <h3>🎯 诊断报告生成完成</h3>
        <p><strong>报告路径:</strong> {report_path}</p>

        <h4>📊 分析结果摘要:</h4>
        <ul>
            <li>总分析细胞数: {statistics.get('total_cells', 0):,}</li>
            <li>肿瘤细胞数: {statistics.get('tumor_cells', 0):,}</li>
            <li>正常细胞数: {statistics.get('normal_cells', 0):,}</li>
            <li>肿瘤负荷: {statistics.get('tumor_burden', 0):.1%}</li>
            <li>平均置信度: {statistics.get('avg_confidence', 0):.3f}</li>
            <li>高风险细胞: {statistics.get('high_risk_cells', 0):,}</li>
        </ul>

        <p><em>报告已自动在浏览器中打开</em></p>
        """

        msg = QMessageBox(self)
        msg.setWindowTitle("报告生成成功")
        msg.setTextFormat(Qt.TextFormat.RichText)
        msg.setText(summary)
        msg.exec()

# 集成函数，用于在现有GUI中添加报告功能
def integrate_report_widget(main_window) -> ReportWidget:
    """
    在主窗口中集成报告控件

    Args:
        main_window: 主窗口对象

    Returns:
        ReportWidget实例
    """
    # 创建报告控件
    report_widget = ReportWidget()

    # 如果主窗口有控制面板，添加到其中
    if hasattr(main_window, 'control_panel'):
        # 在控制面板末尾添加报告控件
        main_window.control_panel.layout().addWidget(report_widget)
    elif hasattr(main_window, 'centralWidget') and hasattr(main_window.centralWidget(), 'layout'):
        # 添加到中央部件
        main_window.centralWidget().layout().addWidget(report_widget)

    return report_widget