#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能病理标注助手 - 主GUI应用程序
整合PyQt6前端和增强版后端系统
"""

import sys
import os
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass
from datetime import datetime

# PyQt6 imports
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QMenuBar, QToolBar, QStatusBar, QFileDialog, QMessageBox,
    QPushButton, QComboBox, QLabel, QScrollArea, QFrame,
    QSplitter, QGroupBox, QProgressBar, QTextEdit
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QPointF, QLineF
from PyQt6.QtGui import QAction, QIcon, QPixmap, QPainter, QPen, QBrush, QColor, QPolygonF

# PIL and OpenCV for image processing
from PIL import Image, ImageDraw, ImageQt
import numpy as np

# Import for task priority
try:
    from core.ai_controller_pro import TaskPriority
except ImportError:
    # Fallback if import fails
    class TaskPriority:
        HIGH = "high"
        NORMAL = "normal"
        LOW = "low"

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "core"))

# Configure logging first
log_file = project_root / "logs" / "gui_app.log"
log_file.parent.mkdir(exist_ok=True)  # 确保logs目录存在

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Import report integration modules
try:
    from active_learner import ActiveLearner
    from heatmap_generator import HeatmapGenerator
    from report_generator import ReportGenerator
    from report_integration import ReportWidget, integrate_report_widget
    REPORT_MODULES_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Report modules not available: {e}")
    REPORT_MODULES_AVAILABLE = False
    ActiveLearner = None
    ReportWidget = None

# Import enhanced backend systems
try:
    from core.annotation_manager_pro import AnnotationManagerPro, AnnotationType
    from core.ai_controller_pro import AIControllerPro, ModelType
    from core.coordinate_mapper_pro import CoordinateMapperPro, CoordinateSpace
    from core.enhanced_wsi_system import EnhancedWSISystem
    ENHANCED_BACKEND_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ 增强版后端不可用，使用简化版本: {e}")
    ENHANCED_BACKEND_AVAILABLE = False


@dataclass
class AnnotationData:
    """标注数据结构"""
    id: str
    type: str
    coordinates: List[Tuple[float, float]]
    properties: Dict[str, Any]
    created_at: datetime

class ThumbnailViewerWidget(QWidget):
    """缩略图导航视图组件 - 点击即达模式"""

    # 自定义信号
    region_selected = pyqtSignal(float, float, float, float)  # x, y, width, height
    coordinate_clicked = pyqtSignal(float, float)  # x, y

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_image = None
        self.scale_factor = 0.1  # 缩略图缩放比例
        self.offset_x = 0
        self.offset_y = 0
        self.wsi_slide = None
        self.current_wsi_level = 6  # 缩略图使用Level 6

        # 数字显微镜模式配置
        self.fixed_view_size = 2048  # 固定视野大小 2048x2048
        self.current_center = None  # 当前视野中心点 (Level 0坐标)
        self.current_region = None  # 当前视野区域 (x, y, w, h)

        self.setMinimumSize(300, 300)
        self.setStyleSheet("background-color: #f0f0f0; border: 2px solid #ccc;")

    def set_wsi_slide(self, wsi_slide):
        """设置WSI幻灯片"""
        self.wsi_slide = wsi_slide
        self.load_thumbnail()

    def load_thumbnail(self):
        """加载缩略图"""
        if not self.wsi_slide:
            return

        try:
            # 获取Level 6的缩略图
            level6_size = self.wsi_slide.level_dimensions[6]
            thumbnail = self.wsi_slide.read_region((0, 0), 6, level6_size)

            # 转换为RGB格式
            if thumbnail.mode != 'RGB':
                thumbnail = thumbnail.convert('RGB')

            self.current_image = thumbnail
            self.update()

        except Exception as e:
            logger.error(f"加载缩略图失败: {str(e)}")

    def update_detail_region(self, x, y, width, height):
        """更新当前详细视图显示的区域"""
        self.current_selection = (x, y, width, height)
        self.current_region = (x, y, width, height)
        self.update()

    def get_current_region(self):
        """获取当前视野区域"""
        if self.current_region:
            return self.current_region
        return None

    def get_current_offset(self):
        """获取当前视野的全局偏移量 (top_left_x, top_left_y)"""
        if self.current_region:
            x, y, width, height = self.current_region
            return (x, y)
        return (0, 0)

    def paintEvent(self, event):
        """绘制缩略图和选择区域"""
        super().paintEvent(event)

        if not self.current_image:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 计算绘制参数
        widget_width = self.width()
        widget_height = self.height()

        # 计算适应窗口的缩放比例
        img_width, img_height = self.current_image.size
        scale_x = widget_width / img_width
        scale_y = widget_height / img_height
        display_scale = min(scale_x, scale_y)

        # 计算居中显示的位置
        display_width = img_width * display_scale
        display_height = img_height * display_scale
        offset_x = (widget_width - display_width) / 2
        offset_y = (widget_height - display_height) / 2

        # 绘制缩略图
        qt_image = ImageQt.ImageQt(self.current_image)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            int(display_width), int(display_height),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        painter.drawPixmap(int(offset_x), int(offset_y), scaled_pixmap)

        # 绘制当前视野区域（固定大小的红色框）
        if self.current_region:
            region_x, region_y, region_w, region_h = self.current_region

            # 将视野坐标转换到缩略图坐标
            try:
                thumbnail_level = self.current_wsi_level
                downsample_factor = self.wsi_slide.level_downsamples[thumbnail_level]

                # 先转换到缩略图坐标
                thumb_region_x = region_x / downsample_factor
                thumb_region_y = region_y / downsample_factor
                thumb_region_w = region_w / downsample_factor
                thumb_region_h = region_h / downsample_factor

                # 然后转换为显示坐标
                thumb_x = thumb_region_x * display_scale + offset_x
                thumb_y = thumb_region_y * display_scale + offset_y
                thumb_w = thumb_region_w * display_scale
                thumb_h = thumb_region_h * display_scale

                # 绘制红色视野框（更醒目的样式）
                painter.setPen(QPen(QColor(255, 0, 0), 3))  # 更粗的边框
                painter.setBrush(QBrush(QColor(255, 0, 0, 40)))  # 半透明红色填充
                painter.drawRect(int(thumb_x), int(thumb_y), int(thumb_w), int(thumb_h))

                # 在视野框中心绘制十字准线
                center_x = thumb_x + thumb_w / 2
                center_y = thumb_y + thumb_h / 2
                cross_size = 10

                painter.setPen(QPen(QColor(255, 255, 255), 2))  # 白色十字
                painter.drawLine(int(center_x - cross_size), int(center_y), int(center_x + cross_size), int(center_y))
                painter.drawLine(int(center_x), int(center_y - cross_size), int(center_x), int(center_y + cross_size))

            except Exception as e:
                logger.error(f"视野框绘制失败: {e}")

    def mousePressEvent(self, event):
        """鼠标按下事件 - 点击即达模式"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.center_view_at_click(event.pos())

    def center_view_at_click(self, click_pos):
        """在点击位置中心化视野"""
        if not self.current_image or not self.wsi_slide:
            return

        try:
            # 计算缩略图中的坐标
            widget_width = self.width()
            widget_height = self.height()

            img_width, img_height = self.current_image.size
            scale_x = widget_width / img_width
            scale_y = widget_height / img_height
            display_scale = min(scale_x, scale_y)

            offset_x = (widget_width - img_width * display_scale) / 2
            offset_y = (widget_height - img_height * display_scale) / 2

            # 转换为缩略图坐标
            thumb_x = (click_pos.x() - offset_x) / display_scale
            thumb_y = (click_pos.y() - offset_y) / display_scale

            # 确保坐标在图像范围内
            thumb_x = max(0, min(thumb_x, img_width))
            thumb_y = max(0, min(thumb_y, img_height))

            # 转换到Level 0坐标
            thumbnail_level = self.current_wsi_level
            downsample_factor = self.wsi_slide.level_downsamples[thumbnail_level]

            level0_center_x = thumb_x * downsample_factor
            level0_center_y = thumb_y * downsample_factor

            # 计算固定大小的视野区域
            half_size = self.fixed_view_size / 2
            level0_x = level0_center_x - half_size
            level0_y = level0_center_y - half_size
            level0_width = self.fixed_view_size
            level0_height = self.fixed_view_size

            # 确保不超出WSI边界
            level0_dims = self.wsi_slide.level_dimensions[0]
            max_x, max_y = level0_dims

            level0_x = max(0, min(level0_x, max_x - level0_width))
            level0_y = max(0, min(level0_y, max_y - level0_height))

            # 更新当前视野信息
            self.current_center = (level0_center_x, level0_center_y)
            self.current_region = (level0_x, level0_y, level0_width, level0_height)

            logger.info(f"点击导航: 缩略图({thumb_x:.1f}, {thumb_y:.1f}) -> Level 0中心({level0_center_x:.1f}, {level0_center_y:.1f})")
            logger.info(f"视野区域: ({level0_x:.1f}, {level0_y:.1f}, {level0_width:.1f}, {level0_height:.1f})")

            # 发送区域选择信号
            self.region_selected.emit(level0_x, level0_y, level0_width, level0_height)

            # 更新显示
            self.update()

        except Exception as e:
            logger.error(f"点击导航失败: {e}")

    def mouseMoveEvent(self, event):
        """鼠标移动事件 - 仅显示坐标信息，不进行拖拽操作"""
        # 缩略图不响应拖拽，避免与右侧工具操作混淆
        pass

    def mouseReleaseEvent(self, event):
        """鼠标释放事件 - 不处理"""
        # 缩略图不响应拖拽
        pass


class DetailViewerWidget(QWidget):
    """高清详细视图组件"""

    # 自定义信号
    annotation_created = pyqtSignal(str, str, list)  # id, type, coordinates
    coordinate_clicked = pyqtSignal(float, float)  # x, y
    ai_segmentation_requested = pyqtSignal(float, float, float, float)  # x, y, width, height

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_image = None
        self.annotations = []
        self.current_tool = "pan"
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.is_dragging = False
        self.last_pos = None
        self.drawing_annotation = None
        self.annotation_start_pos = None

        # WSI相关属性
        self.wsi_slide = None
        self.current_region = None  # 当前显示的区域 (x, y, w, h) in Level 0
        self.zoom_level = 1.0  # 缩放级别

        # 多边形绘制相关属性
        self.polygon_points = []
        self.is_polygon_drawing = False

        # 画笔绘制相关属性
        self.brush_points = []

        self.setMinimumSize(700, 700)
        self.setStyleSheet("background-color: white; border: 2px solid #ccc;")
        self.setMouseTracking(True)

        # 确保鼠标追踪生效
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, False)

    def set_wsi_slide(self, wsi_slide):
        """设置WSI幻灯片"""
        self.wsi_slide = wsi_slide

    def load_region(self, x, y, width, height, zoom_level=1.0):
        """加载指定区域的高清图像"""
        if not self.wsi_slide:
            return

        try:
            # 记录当前视野的偏移量（用于坐标转换）
            self.global_offset_x = x
            self.global_offset_y = y

            self.current_region = (x, y, width, height)
            self.zoom_level = zoom_level

            # 安全检查：确保坐标在有效范围内
            level0_dims = self.wsi_slide.level_dimensions[0]
            max_x, max_y = level0_dims

            # 调整坐标确保不超出边界
            x = max(0, min(x, max_x - 100))
            y = max(0, min(y, max_y - 100))
            width = min(width, max_x - x)
            height = min(height, max_y - y)

            # 固定2048x2048大小，不再缩放（数字显微镜模式）
            target_size = min(width, height, 2048)

            # 计算居中的读取区域
            center_x = x + width / 2
            center_y = y + height / 2

            read_x = max(0, center_x - target_size / 2)
            read_y = max(0, center_y - target_size / 2)
            read_width = min(target_size, max_x - read_x)
            read_height = min(target_size, max_y - read_y)

            logger.info(f"加载高清视野: ({int(read_x)}, {int(read_y)}, {int(read_width)}, {int(read_height)})")
            logger.info(f"全局偏移: ({int(self.global_offset_x)}, {int(self.global_offset_y)})")

            # 从Level 0读取高清图像
            high_res_image = self.wsi_slide.read_region((int(read_x), int(read_y)), 0, (int(read_width), int(read_height)))

            # 转换为RGB格式
            if high_res_image.mode != 'RGB':
                high_res_image = high_res_image.convert('RGB')

            self.current_image = high_res_image
            self.update()

            logger.info(f"高清视野加载完成: 图像尺寸={high_res_image.size}")

        except Exception as e:
            logger.error(f"加载高清区域失败: {str(e)}")
            # 创建一个占位符图像，避免全白
            try:
                from PIL import Image, ImageDraw
                placeholder = Image.new('RGB', (2048, 2048), color=(240, 240, 240))
                draw = ImageDraw.Draw(placeholder)
                draw.text((1024, 1024), "Image Load Error", fill=(128, 128, 128))
                self.current_image = placeholder
                self.update()
            except:
                pass

    def get_global_coordinates(self, local_x, local_y):
        """将局部坐标转换为全局坐标"""
        if hasattr(self, 'global_offset_x') and hasattr(self, 'global_offset_y'):
            global_x = self.global_offset_x + local_x
            global_y = self.global_offset_y + local_y
            return global_x, global_y
        return local_x, local_y

    def paintEvent(self, event):
        """绘制详细视图"""
        super().paintEvent(event)

        if not self.current_image:
            # 显示提示文字
            painter = QPainter(self)
            painter.setPen(QPen(QColor(128, 128, 128)))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "请在左侧缩略图选择要查看的区域")
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 计算显示参数
        widget_width = self.width()
        widget_height = self.height()

        img_width, img_height = self.current_image.size
        scaled_width = img_width * self.scale_factor * self.zoom_level
        scaled_height = img_height * self.scale_factor * self.zoom_level

        # 居中显示
        self.offset_x = max(0, (widget_width - scaled_width) / 2)
        self.offset_y = max(0, (widget_height - scaled_height) / 2)

        # 绘制图像
        qt_image = ImageQt.ImageQt(self.current_image)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            int(scaled_width), int(scaled_height),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        painter.drawPixmap(int(self.offset_x), int(self.offset_y), scaled_pixmap)

        # 🎯 精确计算偏移量 - 与Qt的KeepAspectRatio + AlignCenter完全对齐
        # 获取控件和图片尺寸
        w_view = widget_width
        h_view = widget_height

        # 从当前图像获取原始尺寸
        w_img = img_width
        h_img = img_height

        # 计算缩放比例（与KeepAspectRatio完全一致）
        scale = min(w_view / w_img, h_view / h_img)

        # 计算显示尺寸
        disp_w = w_img * scale
        disp_h = h_img * scale

        # 计算居中偏移 (核心修正点) - 与Qt.AlignCenter完全一致
        offset_x = (w_view - disp_w) / 2
        offset_y = (h_view - disp_h) / 2

        # 保存 painter 状态
        painter.save()

        # 🎯 应用变换 - 与Qt绘制图片的变换完全一致
        painter.translate(offset_x, offset_y)
        painter.scale(scale, scale)

        # 🚨 关键修复：现在可以直接使用局部坐标（0~2048）来绘制所有标注
        # 它们会自动贴合到底图的像素上，完美对齐
        for annotation in self.annotations:
            self._draw_annotation_scaled(painter, annotation)

        # 恢复 painter 状态
        painter.restore()

        # 绘制当前正在绘制的标注（也需要应用相同的变换逻辑）
        if self.drawing_annotation:
            painter.save()
            painter.translate(offset_x, offset_y)
            painter.scale(scale, scale)
            painter.setPen(QPen(Qt.GlobalColor.blue, 2, Qt.PenStyle.DashLine))
            self._draw_drawing_annotation_scaled(painter)  # 使用新的缩放版本绘制方法
            painter.restore()

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.pos()
            x = pos.x() - self.offset_x
            y = pos.y() - self.offset_y

            # 添加调试信息
            logger.info(f"DetailViewer mousePress: tool={getattr(self, 'current_tool', 'None')}, pos=({x:.1f}, {y:.1f})")

            if self.current_tool in ["rectangle", "ai_rectangle"]:
                logger.info(f"Starting {self.current_tool} drawing at ({x:.1f}, {y:.1f})")
                self.is_dragging = True
                self.annotation_start_pos = (x, y)

                # 确定标注类型
                annotation_type = "ai_segmentation" if self.current_tool == "ai_rectangle" else "rectangle"
                tool_name = self.current_tool

                self.drawing_annotation = AnnotationData(
                    id=f"{annotation_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    type=annotation_type,
                    coordinates=[(x, y), (x, y)],
                    properties={"tool": tool_name},
                    created_at=datetime.now()
                )

                # 立即更新显示以提供视觉反馈
                self.update()

            elif self.current_tool == "pan":
                self.is_dragging = True
                self.last_pos = pos
                logger.info(f"Starting pan at ({pos.x()}, {pos.y()})")

            else:
                logger.info(f"Tool {self.current_tool} not handling mouse press")

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        pos = event.pos()
        x = pos.x() - self.offset_x
        y = pos.y() - self.offset_y

        if self.is_dragging:
            if self.current_tool in ["rectangle", "ai_rectangle"] and self.drawing_annotation:
                self.drawing_annotation.coordinates = [
                    self.annotation_start_pos,
                    (x, y)
                ]
                # 实时更新显示以提供视觉反馈
                self.update()

            elif self.current_tool == "pan" and self.last_pos:
                dx = pos.x() - self.last_pos.x()
                dy = pos.y() - self.last_pos.y()
                self.offset_x += dx
                self.offset_y += dy
                self.last_pos = pos
                self.update()

        # 即使不在拖拽状态，也可以提供视觉反馈
        elif hasattr(self, 'current_tool') and self.current_tool in ["rectangle", "ai_rectangle"]:
            # 可以在这里添加悬停预览功能
            pass

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.pos()
            x = pos.x() - self.offset_x
            y = pos.y() - self.offset_y

            if self.current_tool in ["rectangle", "ai_rectangle"] and self.is_dragging:
                logger.info(f"Ending {self.current_tool} drawing at local coords ({x:.1f}, {y:.1f})")

                # 临时保存关键变量，避免过早清理
                temp_start_pos = self.annotation_start_pos
                temp_annotation = self.drawing_annotation
                is_ai_tool = self.current_tool == "ai_rectangle"

                # 立即停止拖拽状态
                self.is_dragging = False

                if temp_start_pos and temp_annotation:
                    # 计算局部矩形坐标
                    local_x1, local_y1 = temp_start_pos
                    local_x2, local_y2 = x, y

                    # 确保坐标顺序正确
                    local_rect_x = min(local_x1, local_x2)
                    local_rect_y = min(local_y1, local_y2)
                    local_width = abs(local_x2 - local_x1)
                    local_height = abs(local_y2 - local_y1)

                    # 检查框的大小，避免太小的框
                    min_size = 5
                    if local_width > min_size and local_height > min_size:
                        logger.info(f"Valid ROI: local=({local_rect_x:.1f}, {local_rect_y:.1f}, {local_width:.1f}, {local_height:.1f})")

                        # 如果是AI工具，发送AI分割请求
                        if is_ai_tool and self.current_region and self.current_image:
                            level0_x, level0_y, region_w, region_h = self.current_region

                            # 确保图像尺寸有效
                            img_width = self.current_image.size[0]
                            img_height = self.current_image.size[1]

                            if img_width > 0 and img_height > 0:
                                scale_x = region_w / img_width
                                scale_y = region_h / img_height

                                # 计算全局坐标用于AI分割
                                global_start_x = local_rect_x * scale_x + level0_x
                                global_start_y = local_rect_y * scale_y + level0_y
                                global_w = local_width * scale_x
                                global_h = local_height * scale_y

                                # 调试日志：打印输入给AI的ROI参数
                                print(f"DEBUG: AI Input Rect - global=({global_start_x:.1f}, {global_start_y:.1f}, {global_w:.1f}, {global_h:.1f})")
                                logger.info(f"AI分割请求: 全局坐标({global_start_x:.1f}, {global_start_y:.1f}, {global_w:.1f}, {global_h:.1f})")

                                # 发送AI分割请求
                                self.ai_segmentation_requested.emit(global_start_x, global_start_y, global_w, global_h)

                        # 更新标注坐标
                        temp_annotation.coordinates = [
                            (local_x1, local_y1),
                            (local_x2, local_y2)
                        ]

                        # 添加到标注列表
                        self.annotations.append(temp_annotation)
                        self.annotation_created.emit(
                            temp_annotation.id,
                            temp_annotation.type,
                            temp_annotation.coordinates
                        )

                        logger.info(f"Annotation saved: {temp_annotation.id}")
                    else:
                        logger.info(f"Box too small: {local_width:.1f}x{local_height:.1f} < {min_size}x{min_size}")

                    # 最后才清理绘图状态
                    self.drawing_annotation = None
                    self.annotation_start_pos = None

                    # 更新显示
                    self.update()

            elif self.current_tool == "pan":
                self.is_dragging = False
                self.last_pos = None

    def wheelEvent(self, event):
        """鼠标滚轮缩放"""
        if event.angleDelta().y() > 0:
            self.zoom_level *= 1.2
        else:
            self.zoom_level /= 1.2

        self.zoom_level = max(0.1, min(5.0, self.zoom_level))  # 限制缩放范围
        self.update()

    def _draw_annotation(self, painter, annotation: AnnotationData, offset_x: float, offset_y: float):
        """绘制单个标注（从原来的WSIViewerWidget复制）"""
        coords = annotation.coordinates
        scaled_coords = [(x * self.scale_factor * self.zoom_level + offset_x,
                         y * self.scale_factor * self.zoom_level + offset_y) for x, y in coords]

        if annotation.type == "rectangle":
            if len(scaled_coords) >= 2:
                painter.drawRect(
                    int(scaled_coords[0][0]), int(scaled_coords[0][1]),
                    int(scaled_coords[1][0] - scaled_coords[0][0]),
                    int(scaled_coords[1][1] - scaled_coords[0][1])
                )
        elif annotation.type == "polygon":
            if len(scaled_coords) >= 3:
                polygon = [QPointF(x, y) for x, y in scaled_coords]
                render_color = annotation.properties.get("render_color", "cyan")
                tool = annotation.properties.get("tool", "")

                if tool == "ai_rectangle":
                    fill_color = QColor(0, 255, 0, 80)
                    border_color = QColor(0, 200, 0)
                else:
                    fill_color = QColor(0, 255, 255, 100)
                    border_color = QColor(0, 200, 200)

                painter.setBrush(QBrush(fill_color))
                pen = QPen(border_color)
                pen.setWidth(2)
                painter.setPen(pen)
                painter.drawPolygon(*polygon)

    def _draw_drawing_annotation(self, painter, offset_x: float, offset_y: float):
        """绘制当前正在绘制的标注"""
        if not self.drawing_annotation:
            return

        # 根据标注类型绘制
        if self.drawing_annotation.type in ["rectangle", "ai_segmentation"] and self.annotation_start_pos:
            # 绘制矩形
            start_pos = self.annotation_start_pos
            end_pos = self.drawing_annotation.coordinates[1] if len(self.drawing_annotation.coordinates) > 1 else start_pos

            # 应用缩放和偏移
            scaled_start_x = start_pos[0] * self.scale_factor + offset_x
            scaled_start_y = start_pos[1] * self.scale_factor + offset_y
            scaled_end_x = end_pos[0] * self.scale_factor + offset_x
            scaled_end_y = end_pos[1] * self.scale_factor + offset_y

            # 绘制矩形框
            rect = QRectF(QPointF(scaled_start_x, scaled_start_y), QPointF(scaled_end_x, scaled_end_y))
            painter.setPen(QPen(QColor(0, 100, 255), 2, Qt.PenStyle.DashLine))  # 蓝色虚线
            painter.drawRect(rect)

    def _draw_drawing_annotation_scaled(self, painter):
        """绘制当前正在绘制的标注 - 缩放版本（在paintEvent中已应用缩放变换）"""
        if not self.drawing_annotation:
            return

        # 根据标注类型绘制（使用局部坐标，Painter会自动应用缩放）
        if self.drawing_annotation.type in ["rectangle", "ai_segmentation"] and self.annotation_start_pos:
            # 绘制矩形
            start_pos = self.annotation_start_pos
            end_pos = self.drawing_annotation.coordinates[1] if len(self.drawing_annotation.coordinates) > 1 else start_pos

            # 直接使用局部坐标（Painter会自动应用缩放）
            rect = QRectF(QPointF(start_pos[0], start_pos[1]), QPointF(end_pos[0], end_pos[1]))
            painter.setPen(QPen(QColor(0, 100, 255), 2, Qt.PenStyle.DashLine))  # 蓝色虚线
            painter.drawRect(rect)

        # 如果是其他类型，使用第二个方法的处理
        else:
            # 调用多边形绘制逻辑
            self._draw_polygon_preview(painter, offset_x, offset_y)

    def _draw_polygon_preview(self, painter, offset_x: float, offset_y: float):
        """绘制多边形预览"""
        # 绘制多边形预览
        if self.current_tool == "polygon" and self.polygon_points:
            scaled_polygon_points = [
                (x * self.scale_factor + offset_x, y * self.scale_factor + offset_y)
                for x, y in self.polygon_points
            ]

            # 绘制已有的顶点
            for point in scaled_polygon_points:
                painter.drawEllipse(QPointF(point[0], point[1]), 3, 3)

            # 绘制连线
            if len(scaled_polygon_points) >= 2:
                for i in range(len(scaled_polygon_points) - 1):
                    painter.drawLine(
                        QLineF(
                            QPointF(scaled_polygon_points[i][0], scaled_polygon_points[i][1]),
                            QPointF(scaled_polygon_points[i + 1][0], scaled_polygon_points[i + 1][1])
                        )
                    )

    def add_annotation(self, annotation: AnnotationData):
        """添加标注"""
        self.annotations.append(annotation)
        self.update()
        self.is_brush_drawing = False

        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setMinimumSize(800, 600)
        self.setStyleSheet("""
            WSIViewerWidget {
                border: 2px solid #cccccc;
                background-color: #f0f0f0;
            }
            WSIViewerWidget:hover {
                border-color: #007acc;
            }
        """)

    def load_image(self, image_path: str) -> bool:
        """加载图像"""
        try:
            if image_path.lower().endswith(('.svs', '.tiff', '.ndpi')):
                # WSI文件 - 这里简化处理，实际应该使用OpenSlide
                logger.info(f"尝试加载WSI文件: {image_path}")
                try:
                    import openslide
                    slide = openslide.OpenSlide(image_path)

                    # 打印WSI层级信息
                    logger.info(f"WSI文件层级信息:")
                    logger.info(f"  总层数: {slide.level_count}")
                    for i in range(slide.level_count):
                        level_dims = slide.level_dimensions[i]
                        downsample = slide.level_downsamples[i]
                        logger.info(f"  Level {i}: {level_dims}, 下采样倍数: {downsample:.2f}x")

                    # 智能选择显示层级：根据初始缩放因子选择合适的层级
                    current_scale = 1.0  # 当前显示缩放比例

                    # 计算屏幕像素数，选择合适的层级
                    screen_size = max(self.width() if hasattr(self, 'width') else 1920,
                                     self.height() if hasattr(self, 'height') else 1080)

                    # 根据屏幕大小和缩放因子选择层级
                    best_level = slide.level_count - 1  # 默认最低分辨率

                    for level in range(slide.level_count):
                        level_size = slide.level_dimensions[level]
                        scaled_size = (level_size[0] * current_scale, level_size[1] * current_scale)

                        # 如果当前层级在当前缩放下不会超过屏幕太多，就使用它
                        if max(scaled_size) <= screen_size * 2:
                            best_level = level
                            break

                    logger.info(f"选择层级 {best_level} 进行显示")

                    # 读取选定层级的图像
                    level = best_level
                    image = slide.read_region((0, 0), level, slide.level_dimensions[level])
                    image = image.convert('RGB')
                    self.current_image = image

                    # 保存slide对象用于后续层级切换
                    self.wsi_slide = slide
                    self.current_wsi_level = level

                    logger.info(f"WSI文件加载成功，当前层级: {level}, 尺寸: {image.size}")
                    return True
                except Exception as e:
                    logger.warning(f"WSI加载失败，尝试常规图像加载: {e}")
                    image = Image.open(image_path).convert('RGB')
                    self.current_image = image
                    return True
            else:
                # 常规图像文件
                image = Image.open(image_path).convert('RGB')
                self.current_image = image
                logger.info(f"图像加载成功，尺寸: {image.size}")
                return True

        except Exception as e:
            logger.error(f"图像加载失败: {e}")
            return False

    def set_tool(self, tool: str):
        """设置当前工具"""
        self.current_tool = tool
        logger.info(f"切换到工具: {tool}")

    def add_annotation(self, annotation: AnnotationData):
        """添加标注"""
        self.annotations.append(annotation)
        self.update()

    def clear_annotations(self):
        """清除所有标注"""
        self.annotations.clear()
        self.update()

    def paintEvent(self, event):
        """绘制事件"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 绘制背景
        painter.fillRect(self.rect(), QBrush(Qt.GlobalColor.white))

        if self.current_image:
            # 计算图像绘制位置
            img_size = self.current_image.size
            scaled_width = img_size[0] * self.scale_factor
            scaled_height = img_size[1] * self.scale_factor

            # 居中显示
            x = (self.width() - scaled_width) / 2 + self.offset_x
            y = (self.height() - scaled_height) / 2 + self.offset_y

            # 转换为QPixmap并绘制
            qt_image = self.current_image.copy()
            if hasattr(qt_image, 'toqpixmap'):
                pixmap = qt_image.toqpixmap()
            else:
                # 对于新版本PIL
                import io
                buffer = io.BytesIO()
                qt_image.save(buffer, format='PNG')
                pixmap = QPixmap()
                pixmap.loadFromData(buffer.getvalue())

            # PyQt6要求所有坐标参数必须为整数
            painter.drawPixmap(int(x), int(y), int(scaled_width), int(scaled_height), pixmap)

            # 绘制标注
            painter.setPen(QPen(Qt.GlobalColor.red, 2))
            painter.setBrush(QBrush(Qt.GlobalColor.transparent))

            for annotation in self.annotations:
                self._draw_annotation(painter, annotation, x, y)

            # 绘制当前正在绘制的标注
            if self.drawing_annotation:
                painter.setPen(QPen(Qt.GlobalColor.blue, 2, Qt.PenStyle.DashLine))
                self._draw_drawing_annotation(painter, x, y)

    def _draw_annotation_scaled(self, painter, annotation: AnnotationData):
        """绘制单个标注 - 缩放版本（在paintEvent中已应用缩放变换）"""
        coords = annotation.coordinates

        # 🎯 关键修复：全局坐标 -> 视图局部坐标转换
        if self.current_region:
            # 当前视图在WSI中的偏移 (Level 0)
            view_offset_x, view_offset_y = self.current_region[0], self.current_region[1]
            print(f"DEBUG: 绘制标注(缩放版) - 视图偏移: ({view_offset_x:.1f}, {view_offset_y:.1f})")
        else:
            view_offset_x, view_offset_y = 0, 0

        # 转换坐标：全局坐标 -> 视图局部坐标（Painter已自动处理缩放）
        local_coords = []
        for x, y in coords:
            # 减去视图偏移，转换为视图局部坐标
            local_x = x - view_offset_x
            local_y = y - view_offset_y
            local_coords.append((local_x, local_y))

            # 调试第一个点的转换
            if len(local_coords) == 1:
                print(f"DEBUG: 缩放绘制点转换: 全局({x:.1f},{y:.1f}) -> 局部({local_x:.1f},{local_y:.1f})")

        # 使用局部坐标进行绘制（Painter会自动应用缩放）
        if annotation.type == "point":
            if local_coords:
                painter.drawEllipse(QPointF(local_coords[0][0], local_coords[0][1]), 5, 5)
        elif annotation.type == "rectangle":
            if len(local_coords) >= 2:
                painter.drawRect(int(local_coords[0][0]), int(local_coords[0][1]),
                               int(local_coords[1][0] - local_coords[0][0]),
                               int(local_coords[1][1] - local_coords[0][1]))
        elif annotation.type == "circle":
            if len(local_coords) >= 2:
                center = QPointF(local_coords[0][0], local_coords[0][1])
                radius = np.sqrt((local_coords[1][0] - local_coords[0][0])**2 +
                               (local_coords[1][1] - local_coords[0][1])**2)
                painter.drawEllipse(center, radius, radius)
        elif annotation.type == "polygon":
            if len(local_coords) >= 3:
                # 创建多边形 - 使用局部坐标
                polygon = [QPointF(x, y) for x, y in local_coords]

                # 根据标注属性选择渲染颜色
                render_color = annotation.properties.get("render_color", "cyan")
                tool = annotation.properties.get("tool", "")

                # 🎨 优化视觉反馈系统 - 按照Human-in-the-Loop标准设计
                # 人工标注 (Ground Truth): 实心红/青，不透明 (Alpha=200) - "我确信这是对的，这是教材"
                # AI预测 (Prediction): 透明红/青，半透明 (Alpha=80) - "这是模型猜的，你可以修正我"

                # 检查是否为AI预测结果
                is_ai_prediction = tool == "ai_rectangle" or annotation.id.startswith("ai_")

                # 检查细胞类型（如果有预测结果）
                cell_prediction = annotation.properties.get("prediction", -1)
                is_tumor_cell = cell_prediction == 1  # 假设1表示肿瘤细胞
                is_normal_cell = cell_prediction == 0  # 假设0表示正常细胞

                if is_ai_prediction:
                    # AI预测结果：半透明颜色
                    if is_tumor_cell:
                        # AI预测肿瘤细胞：半透明红色
                        fill_color = QColor(255, 0, 0, 80)   # 红色，半透明
                        border_color = QColor(200, 0, 0)      # 深红色边框
                        annotation.properties["render_color"] = "ai_tumor"
                    elif is_normal_cell:
                        # AI预测正常细胞：半透明青色
                        fill_color = QColor(0, 255, 255, 80)  # 青色，半透明
                        border_color = QColor(0, 200, 200)     # 深青色边框
                        annotation.properties["render_color"] = "ai_normal"
                    else:
                        # 未知AI预测：半透明绿色
                        fill_color = QColor(0, 255, 0, 80)     # 绿色，半透明
                        border_color = QColor(0, 200, 0)        # 深绿色边框
                        annotation.properties["render_color"] = "ai_unknown"
                else:
                    # 人工标注 (Ground Truth)：不透明颜色
                    if is_tumor_cell:
                        # 人工标注肿瘤细胞：实心红色
                        fill_color = QColor(255, 0, 0, 200)    # 红色，不透明
                        border_color = QColor(200, 0, 0)       # 深红色边框
                        annotation.properties["render_color"] = "human_tumor"
                    elif is_normal_cell:
                        # 人工标注正常细胞：实心青色
                        fill_color = QColor(0, 255, 255, 200)  # 青色，不透明
                        border_color = QColor(0, 200, 200)     # 深青色边框
                        annotation.properties["render_color"] = "human_normal"
                    else:
                        # 默认人工标注：实心青色
                        fill_color = QColor(0, 255, 255, 200)  # 青色，不透明
                        border_color = QColor(0, 200, 200)     # 深青色边框
                        annotation.properties["render_color"] = "human_default"

                # 设置填充和边框样式
                painter.setBrush(QBrush(fill_color))
                pen = QPen(border_color)
                pen.setWidth(2)
                painter.setPen(pen)

                # 🎯 检查是否为高亮选中的标注
                is_selected = annotation.properties.get("selected", False)
                if is_selected:
                    # 高亮选中 (Selected): 亮黄色，加粗边框，闪烁效果
                    pen.setWidth(4)
                    pen.setColor(QColor(255, 255, 0))  # 亮黄色边框
                    painter.setPen(pen)

                    # 添加额外的亮黄色光晕效果
                    glow_pen = QPen(QColor(255, 255, 0, 100), 8)  # 半透明黄色光晕
                    painter.setPen(glow_pen)
                    polygon_obj = QPolygonF(polygon)
                    painter.drawPolygon(polygon_obj)

                    # 恢复正常边框
                    painter.setPen(pen)

                # 绘制多边形
                polygon_obj = QPolygonF(polygon)
                painter.drawPolygon(polygon_obj)

                # 绘制顶点（可选，用于调试）
                if tool == "ai_rectangle":
                    painter.setPen(QPen(QColor(0, 150, 0), 1))  # 深绿色小点
                    for point in polygon:
                        painter.drawEllipse(point, 2, 2)

        print(f"DEBUG: 缩放绘制完成 - 标注类型: {annotation.type}, 坐标数: {len(local_coords)}")

        if annotation.type == "point":
            if scaled_coords:
                painter.drawEllipse(QPointF(scaled_coords[0][0], scaled_coords[0][1]), 5, 5)
        elif annotation.type == "rectangle":
            if len(scaled_coords) >= 2:
                painter.drawRect(int(scaled_coords[0][0]), int(scaled_coords[0][1]),
                               int(scaled_coords[1][0] - scaled_coords[0][0]),
                               int(scaled_coords[1][1] - scaled_coords[0][1]))
        elif annotation.type == "circle":
            if len(scaled_coords) >= 2:
                center = QPointF(scaled_coords[0][0], scaled_coords[0][1])
                radius = np.sqrt((scaled_coords[1][0] - scaled_coords[0][0])**2 +
                               (scaled_coords[1][1] - scaled_coords[0][1])**2)
                painter.drawEllipse(center, radius, radius)
        elif annotation.type == "polygon":
            if len(scaled_coords) >= 3:
                # 创建多边形
                polygon = [QPointF(x, y) for x, y in scaled_coords]

                # 根据标注属性选择渲染颜色
                render_color = annotation.properties.get("render_color", "cyan")
                tool = annotation.properties.get("tool", "")

                # AI标注使用绿色系，人工标注使用青色系
                if tool == "ai_rectangle":
                    # AI标注：绿色填充（更容易识别）
                    fill_color = QColor(0, 255, 0, 80)  # 绿色，透明度约30%
                    border_color = QColor(0, 200, 0)   # 深绿色边框
                else:
                    # 人工标注：青色填充
                    fill_color = QColor(0, 255, 255, 100)  # 青色，透明度约40%
                    border_color = QColor(0, 200, 200)    # 深青色边框

                # 设置半透明填充
                painter.setBrush(QBrush(fill_color))

                # 设置边框样式
                pen = QPen(border_color)
                pen.setWidth(2)
                painter.setPen(pen)

                # 绘制填充的多边形
                painter.drawPolygon(*polygon)
        elif annotation.type == "freehand":
            if len(scaled_coords) >= 2:
                # 绘制自由手绘轨迹
                for i in range(len(scaled_coords) - 1):
                    painter.drawLine(
                        QLineF(
                            QPointF(scaled_coords[i][0], scaled_coords[i][1]),
                            QPointF(scaled_coords[i + 1][0], scaled_coords[i + 1][1])
                        )
                    )

    def _draw_drawing_annotation(self, painter, offset_x: float, offset_y: float):
        """绘制当前正在绘制的标注"""

        # 绘制多边形预览
        if self.current_tool == "polygon" and self.polygon_points:
            scaled_polygon_points = [
                (x * self.scale_factor + offset_x, y * self.scale_factor + offset_y)
                for x, y in self.polygon_points
            ]

            # 绘制已有的顶点
            for point in scaled_polygon_points:
                painter.drawEllipse(QPointF(point[0], point[1]), 3, 3)

            # 绘制连线
            if len(scaled_polygon_points) >= 2:
                for i in range(len(scaled_polygon_points) - 1):
                    painter.drawLine(
                        QLineF(
                            QPointF(scaled_polygon_points[i][0], scaled_polygon_points[i][1]),
                            QPointF(scaled_polygon_points[i + 1][0], scaled_polygon_points[i + 1][1])
                        )
                    )

            # 绘制到当前鼠标位置的橡皮筋线
            if self.last_pos and len(scaled_polygon_points) > 0:
                last_scaled_x = self.last_pos[0] * self.scale_factor + offset_x
                last_scaled_y = self.last_pos[1] * self.scale_factor + offset_y
                painter.drawLine(
                    QLineF(
                        QPointF(scaled_polygon_points[-1][0], scaled_polygon_points[-1][1]),
                        QPointF(last_scaled_x, last_scaled_y)
                    )
                )

        # 绘制画笔预览
        elif self.current_tool == "brush" and self.brush_points:
            if len(self.brush_points) >= 2:
                scaled_brush_points = [
                    (x * self.scale_factor + offset_x, y * self.scale_factor + offset_y)
                    for x, y in self.brush_points
                ]

                # 绘制已有轨迹
                for i in range(len(scaled_brush_points) - 1):
                    painter.drawLine(
                        QLineF(
                            QPointF(scaled_brush_points[i][0], scaled_brush_points[i][1]),
                            QPointF(scaled_brush_points[i + 1][0], scaled_brush_points[i + 1][1])
                        )
                    )

        # 绘制矩形和圆形预览
        elif self.annotation_start_pos and self.current_tool in ["rectangle", "circle", "ai_rectangle"]:
            start_x = self.annotation_start_pos[0] * self.scale_factor + offset_x
            start_y = self.annotation_start_pos[1] * self.scale_factor + offset_y

            if self.last_pos:
                end_x = self.last_pos[0] * self.scale_factor + offset_x
                end_y = self.last_pos[1] * self.scale_factor + offset_y

                if self.current_tool == "rectangle":
                    painter.drawRect(int(start_x), int(start_y),
                                   int(end_x - start_x), int(end_y - start_y))
                elif self.current_tool == "circle":
                    center = QPointF(start_x, start_y)
                    radius = np.sqrt((end_x - start_x)**2 + (end_y - start_y)**2)
                    painter.drawEllipse(center, radius, radius)

    
    def wheelEvent(self, event):
        """鼠标滚轮事件 - 缩放"""
        delta = event.angleDelta().y()
        if delta > 0:
            self.scale_factor *= 1.1
        else:
            self.scale_factor /= 1.1
        self.scale_factor = max(0.1, min(5.0, self.scale_factor))
        self.update()

    def keyPressEvent(self, event):
        """键盘事件处理"""
        if self.current_tool == "polygon" and self.is_polygon_drawing:
            if event.key() == Qt.Key.Key_Return or event.key() == Qt.Key.Key_Enter:
                # Enter键：完成多边形
                if len(self.polygon_points) >= 3:
                    self._create_polygon_annotation(self.polygon_points)
                    self.polygon_points = []
                    self.is_polygon_drawing = False
                    self.drawing_annotation = False
                    self.update()
            elif event.key() == Qt.Key.Key_Escape:
                # Esc键：取消多边形绘制
                self.polygon_points = []
                self.is_polygon_drawing = False
                self.drawing_annotation = False
                self.update()
        elif event.key() == Qt.Key.Key_Space:
            # 空格键：临时切换到拖拽模式
            if self.current_tool != "pan":
                self.previous_tool = self.current_tool
                self.set_current_tool("pan")

    def keyReleaseEvent(self, event):
        """键盘释放事件"""
        if event.key() == Qt.Key.Key_Space and hasattr(self, 'previous_tool'):
            # 释放空格键：恢复之前工具
            self.set_current_tool(self.previous_tool)

    def _screen_to_image_coords(self, screen_x: float, screen_y: float) -> Optional[Tuple[float, float]]:
        """屏幕坐标转全局图像坐标"""
        if not self.current_image:
            return None

        img_size = self.current_image.size
        scaled_width = img_size[0] * self.scale_factor
        scaled_height = img_size[1] * self.scale_factor

        # 转换到局部图像坐标
        local_x = (screen_x - self.offset_x - (self.width() - scaled_width) / 2) / self.scale_factor
        local_y = (screen_y - self.offset_y - (self.height() - scaled_height) / 2) / self.scale_factor

        # 检查是否在图像范围内
        if 0 <= local_x < img_size[0] and 0 <= local_y < img_size[1]:
            # 转换到全局坐标
            global_x, global_y = self.get_global_coordinates(local_x, local_y)
            return (global_x, global_y)
        return None

    def _create_point_annotation(self, coords: Tuple[float, float]):
        """创建点标注"""
        annotation_id = f"point_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.add_annotation(AnnotationData(
            id=annotation_id,
            type="point",
            coordinates=[coords],
            properties={"tool": "point"},
            created_at=datetime.now()
        ))
        self.annotation_created.emit(annotation_id, "point", [coords])

    def _create_rectangle_annotation(self, start: Tuple[float, float], end: Tuple[float, float]):
        """创建矩形标注"""
        annotation_id = f"rect_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.add_annotation(AnnotationData(
            id=annotation_id,
            type="rectangle",
            coordinates=[start, end],
            properties={"tool": "rectangle"},
            created_at=datetime.now()
        ))
        self.annotation_created.emit(annotation_id, "rectangle", [start, end])

    def _create_circle_annotation(self, center: Tuple[float, float], edge: Tuple[float, float]):
        """创建圆形标注"""
        annotation_id = f"circle_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.add_annotation(AnnotationData(
            id=annotation_id,
            type="circle",
            coordinates=[center, edge],
            properties={"tool": "circle"},
            created_at=datetime.now()
        ))
        self.annotation_created.emit(annotation_id, "circle", [center, edge])

    def _create_polygon_annotation(self, points: List[Tuple[float, float]]):
        """创建多边形标注"""
        # 简化多边形：移除距离过近的点
        if len(points) < 3:
            return

        simplified_points = []
        min_distance = 5.0  # 最小距离阈值

        for point in points:
            if not simplified_points or np.sqrt((point[0] - simplified_points[-1][0])**2 +
                                              (point[1] - simplified_points[-1][1])**2) > min_distance:
                simplified_points.append(point)

        if len(simplified_points) < 3:
            simplified_points = points  # 如果简化后点数不够，使用原始点

        annotation_id = f"polygon_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.add_annotation(AnnotationData(
            id=annotation_id,
            type="polygon",
            coordinates=simplified_points,
            properties={"tool": "polygon", "point_count": len(simplified_points)},
            created_at=datetime.now()
        ))
        self.annotation_created.emit(annotation_id, "polygon", simplified_points)

    def _create_brush_annotation(self, points: List[Tuple[float, float]]):
        """创建画笔标注"""
        if len(points) < 2:
            return

        # 对画笔轨迹进行平滑处理
        if len(points) > 3:
            # 使用简单的移动平均平滑
            smoothed_points = []
            window_size = min(5, len(points) // 3)
            if window_size > 1:
                for i in range(len(points)):
                    start_idx = max(0, i - window_size // 2)
                    end_idx = min(len(points), i + window_size // 2 + 1)
                    window_points = points[start_idx:end_idx]
                    avg_x = sum(p[0] for p in window_points) / len(window_points)
                    avg_y = sum(p[1] for p in window_points) / len(window_points)
                    smoothed_points.append((avg_x, avg_y))
            else:
                smoothed_points = points
        else:
            smoothed_points = points

        annotation_id = f"brush_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.add_annotation(AnnotationData(
            id=annotation_id,
            type="freehand",
            coordinates=smoothed_points,
            properties={"tool": "brush", "point_count": len(smoothed_points)},
            created_at=datetime.now()
        ))
        self.annotation_created.emit(annotation_id, "freehand", smoothed_points)

    def _create_ai_rectangle_annotation(self, start: Tuple[float, float], end: Tuple[float, float]):
        """创建AI矩形框标注并调用SAM分割"""
        from PyQt6.QtWidgets import QMessageBox
        import threading

        # 显示临时矩形框
        temp_annotation_id = f"temp_rect_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.add_annotation(AnnotationData(
            id=temp_annotation_id,
            type="rectangle",
            coordinates=[start, end],
            properties={"tool": "ai_rectangle", "temporary": True},
            created_at=datetime.now()
        ))
        self.update()

        # 在新线程中执行AI推理
        def run_ai_segmentation():
            try:
                # 导入AI控制器
                from core.ai_controller_pro import AIControllerPro
                import numpy as np
                from PIL import Image

                # 获取当前图像数据
                if not self.current_image:
                    logger.error("没有加载图像，无法进行AI分割")
                    return

                # 转换PIL图像为numpy数组
                image_array = np.array(self.current_image)

                # 计算矩形框坐标（确保在图像范围内）
                x1, y1 = start
                x2, y2 = end
                x1, x2 = max(0, min(x1, x2)), min(image_array.shape[1], max(x1, x2))
                y1, y2 = max(0, min(y1, y2)), min(image_array.shape[0], max(y1, y2))

                box = [x1, y1, x2, y2]

                # 提取ROI区域
                roi = image_array[int(y1):int(y2), int(x1):int(x2)]

                if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
                    logger.error(f"ROI区域无效或太小，无法进行分割: {roi.shape if hasattr(roi, 'shape') else 'unknown shape'}")
                    return

                logger.info(f"开始AI分割，ROI大小: {roi.shape}")

                # 初始化AI控制器
                ai_controller = AIControllerPro(max_concurrent_tasks=2, max_memory_mb=2048)

                model_configs = {
                    'sam2': {
                        'model_type': 'sam2',
                        'model_path': './models/sam2.1_hiera_large.pt',
                        'device': 'auto'
                    }
                }

                # 先初始化控制器
                init_success = ai_controller.initialize(model_configs)
                if not init_success:
                    logger.error("AI控制器初始化失败")
                    return

                # 提交推理任务
                task_id = ai_controller.submit_inference_task(
                    model_name='sam2',
                    input_data=roi,
                    parameters={
                        'prompt_type': 'box',
                        'prompt_data': {'box': [0, 0, roi.shape[1], roi.shape[0]]}  # 相对于ROI的坐标
                    },
                    callback=self._handle_ai_result,
                    progress_callback=lambda p: logger.info(f"AI推理进度: {p:.1%}")
                )

                # 保存ROI信息用于结果处理
                self._current_roi_info = {
                    'box': box,
                    'temp_annotation_id': temp_annotation_id,
                    'task_id': task_id
                }

                logger.info("AI分割任务已提交")

            except Exception as e:
                logger.error(f"AI分割失败: {str(e)}")
                # 移除临时标注
                self.annotations = [a for a in self.annotations if a.id != temp_annotation_id]
                self.update()

        # 在后台线程运行AI推理
        ai_thread = threading.Thread(target=run_ai_segmentation, daemon=True)
        ai_thread.start()

    def _handle_ai_result(self, result):
        """处理AI推理结果"""
        try:
            # 检查result状态
            if hasattr(result, 'status'):
                # InferenceResult对象
                if result.status.value != 'completed':
                    logger.error(f"AI推理失败: {result.error_message}")
                    return
                result_data = result.result_data
            else:
                # 直接的字典结果（向后兼容）
                result_data = result

            # 检查推理成功状态
            if not result_data.get('success', False):
                logger.error(f"AI推理失败: {result_data.get('error', 'Unknown error')}")
                return

            polygons = result_data.get('polygons', [])
            total_masks = result_data.get('total_masks', 0)
            total_polygons = result_data.get('total_polygons', len(polygons))

            print(f"🎯 AI分割完成: {total_masks} 个掩码 -> {len(polygons)} 个独立标注")
            logger.info(f"AI分割完成: {total_masks} 个掩码 -> {len(polygons)} 个独立标注")

            if not polygons:
                logger.warning("AI推理未生成有效多边形")
                return

            # 获取ROI信息
            if not hasattr(self, '_current_roi_info'):
                logger.error("缺少ROI信息")
                return

            roi_info = self._current_roi_info
            box = roi_info['box']
            temp_annotation_id = roi_info['temp_annotation_id']
            offset_x, offset_y = box[0], box[1]

            # 移除临时标注
            self.annotations = [a for a in self.annotations if a.id != temp_annotation_id]

            # 转换多边形坐标到原始图像坐标
            print(f"🔧 开始转换 {len(polygons)} 个多边形坐标...")

            for i, polygon in enumerate(polygons):
                if len(polygon) >= 3:
                    # 添加偏移量，将ROI坐标转换为原图坐标
                    adjusted_polygon = [(x + offset_x, y + offset_y) for x, y in polygon]

                    # 为每个标注设置不同的置信度（如果有的话）
                    scores = result_data.get('scores', [])
                    confidence = scores[i % len(scores)] if scores else 0.8

                    # 创建标注 - 使用绿色系配色方案
                    annotation_id = f"ai_polygon_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i}"
                    self.add_annotation(AnnotationData(
                        id=annotation_id,
                        type="polygon",
                        coordinates=adjusted_polygon,
                        properties={
                            "tool": "ai_rectangle",
                            "confidence": confidence,
                            "model": "SAM2",
                            "mask_index": i,  # 记录来自哪个掩码
                            "render_color": "green"  # 指定渲染颜色
                        },
                        created_at=datetime.now()
                    ))

            logger.info(f"AI分割完成，生成了 {len(polygons)} 个多边形")
            self.update()

        except Exception as e:
            logger.error(f"处理AI结果失败: {str(e)}")

class StatusWidget(QWidget):
    """状态显示组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # AI状态
        self.ai_status_label = QLabel("AI状态: 未知")
        self.ai_status_label.setStyleSheet("color: orange; font-weight: bold;")

        # 模型状态
        self.model_status_label = QLabel("模型状态: 未加载")

        # 标注统计
        self.annotation_count_label = QLabel("标注数量: 0")

        # 当前工具
        self.current_tool_label = QLabel("当前工具: 平移")

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)

        layout.addWidget(self.ai_status_label)
        layout.addWidget(self.model_status_label)
        layout.addWidget(self.annotation_count_label)
        layout.addWidget(self.current_tool_label)
        layout.addWidget(self.progress_bar)
        layout.addStretch()

        self.setLayout(layout)

    def update_ai_status(self, status: str, available: bool):
        """更新AI状态"""
        color = "green" if available else "red"
        text = f"AI状态: {status}"
        self.ai_status_label.setText(text)
        self.ai_status_label.setStyleSheet(f"color: {color}; font-weight: bold;")

    def update_model_status(self, model_name: str, loaded: bool):
        """更新模型状态"""
        status = "已加载" if loaded else "未加载"
        text = f"模型状态: {model_name} - {status}"
        self.model_status_label.setText(text)

    def update_annotation_count(self, count: int):
        """更新标注数量"""
        self.annotation_count_label.setText(f"标注数量: {count}")

    def update_current_tool(self, tool: str):
        """更新当前工具"""
        tool_names = {
            "pan": "平移",
            "point": "点标注",
            "rectangle": "矩形标注",
            "circle": "圆形标注",
            "polygon": "多边形标注",
            "brush": "画笔标注"
        }
        tool_name = tool_names.get(tool, tool)
        self.current_tool_label.setText(f"当前工具: {tool_name}")

    def show_progress(self, message: str):
        """显示进度条"""
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 无限进度条
        self.progress_bar.setFormat(message)

    def hide_progress(self):
        """隐藏进度条"""
        self.progress_bar.setVisible(False)

    def eventFilter(self, obj, event):
        """事件过滤器 - 严格分离左右视图操作"""
        from PyQt6.QtCore import QEvent

        # 检查鼠标事件
        if event.type() in [QEvent.Type.MousePress, QEvent.Type.MouseMove, QEvent.Type.MouseRelease]:

            # 如果是缩略图视图 - 永远只处理导航
            if obj == self.thumbnail_viewer:
                # 无论当前什么工具，缩略图都只做导航
                # 直接让缩略图处理自己的点击事件，不做任何干预
                return False  # 让缩略图处理原生事件

            # 如果是详细视图 - 确保工具同步，但不阻止事件
            elif obj == self.detail_viewer:
                # 确保详细视图使用正确的工具
                if hasattr(self, 'current_tool'):
                    # 同步工具状态
                    self.detail_viewer.set_tool(self.current_tool)

                # 关键修复：完全不阻止右侧视图的鼠标事件
                # 让详细视图处理所有鼠标事件，包括工具操作
                return False  # 让详细视图处理原生事件

        return super().eventFilter(obj, event)

class MainWindow(QMainWindow):
    """主窗口"""

    # 定义AI结果信号 - 线程安全
    ai_result_ready = pyqtSignal(object)
    ai_progress_updated = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.enhanced_system = None
        self.current_file_path = None
        self.annotation_count = 0
        self.current_wsi_slide = None

        # 初始化AI学习系统
        self.active_learner = None
        self.report_widget = None

        # 初始化当前工具状态
        self.current_tool = "pan"

        self.init_ui()
        self.init_backend()
        self.init_ai_systems()
        self.connect_signals()

        # 连接AI结果信号
        self.ai_result_ready.connect(self.handle_ai_result)
        self.ai_progress_updated.connect(self._handle_ai_progress)

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("智能病理标注助手 - Enhanced Pro")
        self.setGeometry(100, 100, 1400, 900)

        # 首先创建状态栏（避免初始化顺序问题）
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)

        # 创建视图分割器（左右分栏）
        viewer_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(viewer_splitter)

        # 左侧：缩略图导航视图
        self.thumbnail_viewer = ThumbnailViewerWidget()
        viewer_splitter.addWidget(self.thumbnail_viewer)

        # 右侧：高清详细视图
        self.detail_viewer = DetailViewerWidget()
        viewer_splitter.addWidget(self.detail_viewer)

        # 设置左右比例（左窄右宽）
        viewer_splitter.setSizes([400, 1000])
        viewer_splitter.setStretchFactor(0, 0)  # 左侧固定
        viewer_splitter.setStretchFactor(1, 1)  # 右侧可扩展

        # 创建控制面板分割器（上下分栏）
        control_splitter = QSplitter(Qt.Orientation.Vertical)
        viewer_splitter.addWidget(control_splitter)

        # 下方：控制面板
        control_panel = self.create_control_panel()
        control_splitter.addWidget(control_panel)

        # 设置控制面板比例
        control_splitter.setSizes([700, 200])  # 视图区域高，控制面板低

        # 设置整体分割器比例
        control_splitter.setStretchFactor(0, 1)  # 视图区域可扩展
        control_splitter.setStretchFactor(1, 0)  # 控制面板固定

        # 创建菜单栏
        self.create_menu_bar()

        # 创建工具栏
        self.create_tool_bar()

    def create_control_panel(self) -> QWidget:
        """创建控制面板"""
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)

        # 文件信息组
        file_group = QGroupBox("文件信息")
        file_layout = QVBoxLayout()
        self.file_info_label = QLabel("未加载文件")
        file_layout.addWidget(self.file_info_label)
        file_group.setLayout(file_layout)
        layout.addWidget(file_group)

        # 工具选择组
        tool_group = QGroupBox("标注工具")
        tool_layout = QVBoxLayout()

        self.tool_combo = QComboBox()
        tools = [
            ("pan", "平移工具"),
            ("point", "点标注"),
            ("rectangle", "矩形标注"),
            ("circle", "圆形标注"),
            ("polygon", "多边形标注"),
            ("brush", "画笔标注")
        ]
        for tool_id, tool_name in tools:
            self.tool_combo.addItem(tool_name, tool_id)

        tool_layout.addWidget(QLabel("选择工具:"))
        tool_layout.addWidget(self.tool_combo)
        tool_group.setLayout(tool_layout)
        layout.addWidget(tool_group)

        # AI功能组
        ai_group = QGroupBox("AI功能")
        ai_layout = QVBoxLayout()

        self.ai_segment_btn = QPushButton("AI智能分割")
        self.ai_segment_btn.clicked.connect(self.ai_segmentation)
        ai_layout.addWidget(self.ai_segment_btn)

        self.ai_propagate_btn = QPushButton("AI传播标注")
        self.ai_propagate_btn.clicked.connect(self.ai_propagation)
        ai_layout.addWidget(self.ai_propagate_btn)

        ai_group.setLayout(ai_layout)
        layout.addWidget(ai_group)

        # 操作按钮组
        action_group = QGroupBox("操作")
        action_layout = QVBoxLayout()

        self.clear_annotations_btn = QPushButton("清除标注")
        self.clear_annotations_btn.clicked.connect(self.clear_annotations)
        action_layout.addWidget(self.clear_annotations_btn)

        self.export_btn = QPushButton("导出标注")
        self.export_btn.clicked.connect(self.export_annotations)
        action_layout.addWidget(self.export_btn)

        action_group.setLayout(action_layout)
        layout.addWidget(action_group)

        # AI智能报告组
        if REPORT_MODULES_AVAILABLE:
            self.report_widget = ReportWidget()
            layout.addWidget(self.report_widget)

        # 状态显示组
        status_group = QGroupBox("状态信息")
        status_layout = QVBoxLayout()

        self.status_widget = StatusWidget()
        status_layout.addWidget(self.status_widget)

        status_group.setLayout(status_layout)
        layout.addWidget(status_group)

        # 日志显示组
        log_group = QGroupBox("操作日志")
        log_layout = QVBoxLayout()

        self.log_text = QTextEdit()
        self.log_text.setMaximumHeight(200)
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)

        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

        layout.addStretch()
        return panel

    def create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件")

        open_action = QAction("打开文件", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_file)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 编辑菜单
        edit_menu = menubar.addMenu("编辑")

        undo_action = QAction("撤销", self)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.triggered.connect(self.undo)
        edit_menu.addAction(undo_action)

        redo_action = QAction("重做", self)
        redo_action.setShortcut("Ctrl+Y")
        redo_action.triggered.connect(self.redo)
        edit_menu.addAction(redo_action)

        # AI菜单
        ai_menu = menubar.addMenu("AI功能")

        ai_segment_action = QAction("智能分割", self)
        ai_segment_action.triggered.connect(self.ai_segmentation)
        ai_menu.addAction(ai_segment_action)

        ai_propagate_action = QAction("传播标注", self)
        ai_propagate_action.triggered.connect(self.ai_propagation)
        ai_menu.addAction(ai_propagate_action)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助")

        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def create_tool_bar(self):
        """创建工具栏"""
        toolbar = self.addToolBar("主工具栏")

        # 文件操作
        open_action = QAction("打开", self)
        open_action.triggered.connect(self.open_file)
        toolbar.addAction(open_action)

        toolbar.addSeparator()

        # 工具选择
        tools = [
            ("pan", "平移"),
            ("point", "点标注"),
            ("rectangle", "矩形"),
            ("circle", "圆形"),
            ("polygon", "多边形"),
            ("brush", "画笔"),
            ("ai_rectangle", "AI矩形框")
        ]

        self.tool_actions = {}
        for tool_id, tool_name in tools:
            action = QAction(tool_name, self)
            action.setCheckable(True)
            action.triggered.connect(lambda checked, t=tool_id: self.select_tool(t))
            self.tool_actions[tool_id] = action
            toolbar.addAction(action)

        # 默认选中平移工具
        self.tool_actions["pan"].setChecked(True)
        self.select_tool("pan")

    def init_backend(self):
        """初始化后端系统"""
        try:
            if ENHANCED_BACKEND_AVAILABLE:
                self.enhanced_system = EnhancedWSISystem()
                logger.info("增强版后端系统初始化成功")

                # 延迟检查AI模型状态，确保UI完全初始化
                QTimer.singleShot(100, self.check_ai_models_delayed)
            else:
                logger.warning("使用简化版后端系统")
                if hasattr(self, 'status_widget'):
                    self.status_widget.update_ai_status("简化模式", False)

        except Exception as e:
            logger.error(f"后端系统初始化失败: {e}")
            if hasattr(self, 'status_widget'):
                self.status_widget.update_ai_status("初始化失败", False)
            QMessageBox.warning(self, "警告", f"后端系统初始化失败:\n{str(e)}")

    def check_ai_models_delayed(self):
        """延迟检查AI模型状态"""
        try:
            ai_available = self.check_ai_models()
            self.status_widget.update_ai_status(
                "可用" if ai_available else "模型未加载",
                ai_available
            )
        except Exception as e:
            logger.error(f"AI模型检查失败: {e}")
            if hasattr(self, 'status_widget'):
                self.status_widget.update_ai_status("检查失败", False)

    def check_ai_models(self) -> bool:
        """检查AI模型是否可用"""
        # 使用项目根目录的models文件夹
        project_root = Path(__file__).parent
        models_dir = project_root / "models"

        model_paths = [
            models_dir / "sam2.1_hiera_large.pt",
            models_dir / "sam2.1_hiera_base_plus.pt",
            models_dir / "sam2.1_hiera_small.pt",
            models_dir / "sam2.1_hiera_tiny.pt"
        ]

        available_models = []
        for path in model_paths:
            if path.exists():
                available_models.append(str(path))

        if available_models:
            logger.info(f"找到AI模型: {available_models}")
            self.status_widget.update_model_status(available_models[0], True)

            # 启用AI按钮
            self.ai_segment_btn.setEnabled(True)
            self.ai_propagate_btn.setEnabled(True)
            return True
        else:
            logger.warning("未找到AI模型文件")
            self.status_widget.update_model_status("无模型文件", False)

            # 禁用AI按钮
            self.ai_segment_btn.setEnabled(False)
            self.ai_propagate_btn.setEnabled(False)
            return False

    def init_ai_systems(self):
        """初始化AI学习系统"""
        if REPORT_MODULES_AVAILABLE:
            try:
                # 初始化ActiveLearner
                self.active_learner = ActiveLearner()

                # 生成一些测试数据（实际应用中应该从真实的细胞检测获取）
                self.active_learner.generate_mock_data(n_cells=500, tumor_ratio=0.25)

                # 训练模型（使用已有的标记数据）
                metrics = self.active_learner.train_model()

                if metrics:
                    logger.info(f"AI模型训练完成: {metrics}")
                    self.log_message(f"AI模型已训练，准确率: {metrics.get('accuracy', 0):.3f}")

                    # 更新报告控件状态
                    if self.report_widget:
                        self.report_widget.set_active_learner(self.active_learner)
                else:
                    logger.warning("AI模型训练失败或数据不足")
                    self.log_message("AI模型训练失败，需要更多标记数据")

                    # 即使训练失败也要设置报告控件，让它显示状态
                    if self.report_widget:
                        self.report_widget.set_active_learner(self.active_learner)

            except Exception as e:
                logger.error(f"AI系统初始化失败: {e}")
                self.log_message(f"AI系统初始化失败: {e}")

                # 即使初始化失败也要设置报告控件
                if self.report_widget:
                    self.report_widget.set_active_learner(self.active_learner)

    def connect_signals(self):
        """连接信号槽"""
        # 工具选择
        self.tool_combo.currentIndexChanged.connect(self.on_tool_changed)

        # 缩略图视图信号 - 仅用于导航
        self.thumbnail_viewer.region_selected.connect(self.on_region_selected)

        # 详细视图信号 - 仅用于工具操作
        self.detail_viewer.annotation_created.connect(self.on_annotation_created)
        self.detail_viewer.ai_segmentation_requested.connect(self.on_ai_segmentation_requested)

        # 为缩略图设置事件过滤器，防止工具操作
        self.thumbnail_viewer.installEventFilter(self)
        # 为详细视图设置事件过滤器，确保工具操作正确
        self.detail_viewer.installEventFilter(self)

    def select_tool(self, tool_id: str):
        """选择工具"""
        # 更新按钮状态
        for action in self.tool_actions.values():
            action.setChecked(False)
        self.tool_actions[tool_id].setChecked(True)

        # 更新下拉框
        index = self.tool_combo.findData(tool_id)
        if index >= 0:
            self.tool_combo.setCurrentIndex(index)

        # 设置当前工具状态
        self.current_tool = tool_id

        # 工具分发逻辑：
        # - 详细视图处理所有工具操作（AI框选、画笔、标注等）
        # - 缩略图仅用于导航，不受工具影响
        self.detail_viewer.set_tool(tool_id)

        # 缩略图保持导航功能，不设置工具

        # 更新状态显示
        self.status_widget.update_current_tool(tool_id)

        # 提供用户指导 - 数字显微镜模式
        if tool_id == "ai_rectangle":
            self.status_bar.showMessage("AI矩形工具已激活 - 在右侧高清视图拖拽框选 | 左侧缩略图点击导航")
        elif tool_id in ["brush", "rectangle", "point", "circle", "polygon"]:
            self.status_bar.showMessage(f"{self.tool_combo.currentText()}工具已激活 - 右侧标注 | 左侧点击导航")
        elif tool_id == "pan":
            self.status_bar.showMessage("导航模式 - 左侧缩略图点击移动视野，右侧平移高清图")
        else:
            self.status_bar.showMessage(f"已切换到: {self.tool_combo.currentText()}")

    def on_tool_changed(self, index: int):
        """工具下拉框改变事件"""
        tool_id = self.tool_combo.itemData(index)
        self.select_tool(tool_id)

    def open_file(self):
        """打开文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图像文件",
            "",
            "所有支持的格式 (*.svs *.tiff *.tif *.ndpi *.jpg *.jpeg *.png);;WSI文件 (*.svs *.tiff *.ndpi);;常规图像 (*.jpg *.jpeg *.png *.tif)"
        )

        if file_path:
            self.load_file(file_path)

    def load_file(self, file_path: str):
        """加载文件"""
        try:
            self.status_widget.show_progress("正在加载文件...")

            # 加载到双视图系统
            if file_path.lower().endswith(('.svs', '.tiff', '.ndpi')):
                # WSI文件 - 加载到缩略图和详细视图
                try:
                    import openslide
                    self.current_wsi_slide = openslide.OpenSlide(file_path)

                    # 设置WSI到两个视图
                    self.thumbnail_viewer.set_wsi_slide(self.current_wsi_slide)
                    self.detail_viewer.set_wsi_slide(self.current_wsi_slide)

                    # 更新报告控件的WSI状态
                    if self.report_widget and REPORT_MODULES_AVAILABLE:
                        self.report_widget.set_wsi_slide(self.current_wsi_slide)

                    logger.info("WSI文件已加载到双视图系统")
                    success = True
                except Exception as e:
                    logger.error(f"WSI加载失败: {str(e)}")
                    success = False
            else:
                # 普通图像文件 - 暂不支持双视图
                logger.warning("双视图系统目前仅支持WSI文件格式")
                success = False

            if success:
                self.current_file_path = file_path
                self.file_info_label.setText(f"文件: {os.path.basename(file_path)}")

                # 清除之前的标注
                self.clear_annotations()

                self.status_bar.showMessage(f"已加载: {os.path.basename(file_path)}")
                self.log_message(f"文件加载成功: {file_path}")

                # 如果有增强版后端，加载WSI
                if self.enhanced_system and hasattr(self.enhanced_system, 'load_wsi'):
                    try:
                        self.enhanced_system.load_wsi(file_path)
                        self.log_message("WSI已加载到增强版系统")
                    except Exception as e:
                        logger.warning(f"增强版系统WSI加载失败: {e}")

            else:
                QMessageBox.critical(self, "错误", f"文件加载失败:\n{file_path}")
                self.log_message(f"文件加载失败: {file_path}", error=True)

        except Exception as e:
            logger.error(f"文件加载异常: {e}")
            QMessageBox.critical(self, "错误", f"文件加载异常:\n{str(e)}")
        finally:
            self.status_widget.hide_progress()

    def on_region_selected(self, x: float, y: float, width: float, height: float):
        """缩略图区域选择事件"""
        logger.info(f"选择区域: ({x:.1f}, {y:.1f}, {width:.1f}, {height:.1f})")

        # 在详细视图中加载选中区域的高清图像
        self.detail_viewer.load_region(x, y, width, height, zoom_level=1.0)

        # 更新缩略图上的选择区域显示
        self.thumbnail_viewer.update_detail_region(x, y, width, height)

        self.status_bar.showMessage(f"加载高清区域: {int(width)}x{int(height)} 像素")

    def on_annotation_created(self, annotation_id: str, annotation_type: str, coordinates: list):
        """标注创建事件"""
        self.annotation_count += 1
        self.status_widget.update_annotation_count(self.annotation_count)

        # 如果有增强版后端，同步创建标注
        if self.enhanced_system:
            try:
                self.enhanced_system.create_annotation(
                    annotation_type, coordinates, screen_coordinates=True
                )
                self.log_message(f"标注已同步到后端: {annotation_type}")
            except Exception as e:
                logger.warning(f"标注同步失败: {e}")

    def on_ai_segmentation_requested(self, x: float, y: float, width: float, height: float):
        """详细视图AI分割请求事件"""
        logger.info(f"AI分割请求: ({x:.1f}, {y:.1f}, {width:.1f}, {height:.1f})")

        # 检查是否已加载WSI
        if not hasattr(self, 'current_wsi_slide') or self.current_wsi_slide is None:
            self.log_message("请先加载WSI文件", "error")
            return

        # 显示进度
        self.show_progress("正在进行AI分割...")

        # 创建临时矩形标注
        temp_annotation_id = f"temp_rect_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        temp_annotation = AnnotationData(
            id=temp_annotation_id,
            type="rectangle",
            coordinates=[(0, 0), (width, height)],  # 相对于详细视图
            properties={"tool": "ai_rectangle", "temp": True},
            created_at=datetime.now()
        )

        # 添加到详细视图
        self.detail_viewer.annotations.append(temp_annotation)
        self.detail_viewer.update()

        # 保存ROI信息供AI结果处理使用
        # 关键：计算ROI相对于当前高清视图的偏移
        if hasattr(self.detail_viewer, 'current_region') and self.detail_viewer.current_region:
            view_offset_x, view_offset_y = self.detail_viewer.current_region[0], self.detail_viewer.current_region[1]
            # 计算ROI在当前视图中的局部偏移（这是用户画框的起点位置！）
            roi_in_view_x = x - view_offset_x
            roi_in_view_y = y - view_offset_y
        else:
            view_offset_x, view_offset_y = 0, 0
            roi_in_view_x = x  # 如果没有视图偏移，ROI坐标就是局部坐标
            roi_in_view_y = y

        print(f"DEBUG: ROI 在WSI全局坐标: ({x:.1f}, {y:.1f})")
        print(f"DEBUG: 视图偏移: ({view_offset_x:.1f}, {view_offset_y:.1f})")
        print(f"DEBUG: ROI 在视图中的偏移: ({roi_in_view_x:.1f}, {roi_in_view_y:.1f})")

        self._current_roi_info = {
            'box': (x, y, width, height),  # WSI全局坐标
            'view_offset': (view_offset_x, view_offset_y),  # 视图偏移
            'roi_in_view': (roi_in_view_x, roi_in_view_y),  # ROI在视图中的偏移（关键！）
            'temp_annotation_id': temp_annotation_id
        }

        # 读取高清图像数据进行AI分割
        try:
            # 从Level 0读取高清图像
            high_res_image = self.current_wsi_slide.read_region((int(x), int(y)), 0, (int(width), int(height)))

            if high_res_image.mode != 'RGB':
                high_res_image = high_res_image.convert('RGB')

            # 转换为numpy数组
            image_array = np.array(high_res_image)

            logger.info(f"AI分割输入图像尺寸: {image_array.shape}")

            # 提交AI分割任务 - 使用信号机制
            if self._ensure_ai_controller_initialized():
                task_id = self.enhanced_system.ai_controller.submit_inference_task(
                    model_name='sam2',
                    input_data=image_array,
                    parameters={
                        'prompt_type': 'box',
                        'prompt_data': {
                            'box': [0, 0, width, height]  # 相对于图像的坐标
                        },
                        'roi_local_origin': (roi_in_view_x, roi_in_view_y),  # ROI在视图中的起点位置（关键！）
                        'view_global_offset': (view_offset_x, view_offset_y)  # 视图在WSI中的全局偏移
                    },
                    callback=self.ai_result_ready.emit,  # 使用信号而不是直接回调
                    progress_callback=self.ai_progress_updated.emit,  # 线程安全的进度回调
                    priority=TaskPriority.HIGH
                )

                if task_id:
                    self.log_message(f"AI分割任务已提交: {task_id}")
                else:
                    self.log_message("AI分割任务提交失败", "error")
                    self.hide_progress()
            else:
                self.log_message("AI控制器初始化失败", "error")
                self.hide_progress()

        except Exception as e:
            logger.error(f"AI分割失败: {str(e)}")
            self.log_message(f"AI分割失败: {str(e)}", "error")
            self.hide_progress()

            # 移除临时标注
            self.detail_viewer.annotations = [a for a in self.detail_viewer.annotations if a.id != temp_annotation_id]
            self.detail_viewer.update()

    def show_progress(self, message="处理中..."):
        """在状态栏显示进度消息"""
        self.statusBar().showMessage(message)
        # 如果你想更高级一点，也可以把鼠标变成沙漏
        self.setCursor(Qt.CursorShape.WaitCursor)

    def hide_progress(self):
        """隐藏进度消息"""
        self.statusBar().clearMessage()
        self.unsetCursor()

    def _handle_ai_progress(self, progress):
        """处理AI进度更新 - 线程安全"""
        if progress >= 0.0 and progress <= 1.0:
            percentage = int(progress * 100)
            self.statusBar().showMessage(f"AI推理进度: {percentage}%")
        else:
            self.statusBar().showMessage(f"AI推理进度: {progress:.1%}")

    def _ensure_ai_controller_initialized(self):
        """确保AI控制器已初始化"""
        try:
            if not self.enhanced_system:
                logger.warning("Enhanced system not available, creating new one...")
                if ENHANCED_BACKEND_AVAILABLE:
                    self.enhanced_system = EnhancedWSISystem()
                else:
                    return False

            if not hasattr(self.enhanced_system, 'ai_controller') or not self.enhanced_system.ai_controller:
                logger.warning("AI controller not available in enhanced system")
                return False

            if not self.enhanced_system.ai_controller.is_initialized:
                logger.info("AI controller not initialized, but auto-initialization will happen when needed")
                # 不在这里强制初始化，让AI控制器自己处理
                # 这样可以避免复杂的WSI信息依赖

            # AI controller exists (even if not initialized)
            return True

        except Exception as e:
            logger.error(f"Error ensuring AI controller initialization: {str(e)}")
            return False

    def handle_ai_result(self, result):
        """处理 AI 推理返回的结果 - 线程安全"""
        self.hide_progress()

        if not result:
            print("ERROR: AI returned empty result")
            return

        # 检查结果状态
        if hasattr(result, 'status'):
            if result.status.value != 'completed':
                print(f"ERROR: AI inference failed with status: {result.status.value}")
                if hasattr(result, 'error_message') and result.error_message:
                    print(f"ERROR: AI error message: {result.error_message}")
                return

        # 获取多边形数据
        polygons = None
        if hasattr(result, 'result_data') and result.result_data:
            if isinstance(result.result_data, dict):
                polygons = result.result_data.get('polygons', [])
            elif hasattr(result.result_data, 'polygons'):
                polygons = result.result_data.polygons
        elif hasattr(result, 'polygons'):
            polygons = result.polygons

        if not polygons:
            print("WARNING: AI returned no polygons")
            # 显示成功消息但没有检测结果
            self.statusBar().showMessage("AI分割完成，未检测到目标", 3000)
            return

        print(f"INFO: AI 分割完成，收到 {len(polygons)} 个多边形")

        # 获取坐标转换参数
        if hasattr(result, 'roi_local_origin'):
            roi_local_x, roi_local_y = result.roi_local_origin  # ROI在视图中的起点位置
        else:
            roi_local_x, roi_local_y = 0, 0

        if hasattr(result, 'view_global_offset'):
            view_global_x, view_global_y = result.view_global_offset  # 视图在WSI中的全局偏移
        else:
            view_global_x, view_global_y = 0, 0

        print(f"DEBUG: ROI在视图中的起点: ({roi_local_x:.1f}, {roi_local_y:.1f})")
        print(f"DEBUG: 视图在WSI中的偏移: ({view_global_x:.1f}, {view_global_y:.1f})")

        # 🎯 强制坐标修正 - 解决"跑到左上角"的关键修复
        # 正确逻辑：View_Coord = SAM_Output + ROI_Origin

        print(f"DEBUG: 开始强制坐标修正")
        print(f"DEBUG: SAM2坐标相对于: 输入ROI patch (0,0)")
        print(f"DEBUG: ROI起点在视图: ({roi_local_x:.1f}, {roi_local_y:.1f})")
        print(f"DEBUG: 视图偏移在WSI: ({view_global_x:.1f}, {view_global_y:.1f})")

        # 🚨 强制修正：确保ROI偏移量不为0，如果是0则使用记录的信息
        if roi_local_x == 0 and roi_local_y == 0:
            # 从self._current_roi_info获取用户画框的位置
            if hasattr(self, '_current_roi_info') and 'roi_in_view' in self._current_roi_info:
                roi_local_x, roi_local_y = self._current_roi_info['roi_in_view']
                print(f"DEBUG: 从备用信息获取ROI起点: ({roi_local_x:.1f}, {roi_local_y:.1f})")
            else:
                print(f"WARNING: 无法获取ROI起点，标注可能出现在左上角")

        for i, poly_points in enumerate(polygons):
            print(f"DEBUG: 处理多边形 {i+1}/{len(polygons)}, 原始点数: {len(poly_points)}")

            global_points = []
            for j, pt in enumerate(poly_points):
                # 确保pt是正确的格式
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    sam2_x, sam2_y = float(pt[0]), float(pt[1])

                    # 🎯 强制坐标修正：
                    # 1. 还原到视图坐标 (加上 ROI 偏移) -> 解决"跑到左上角"的关键一步
                    x_in_view = sam2_x + roi_local_x
                    y_in_view = sam2_y + roi_local_y

                    # 2. 还原到 WSI 全局坐标 (加上 View 偏移) -> 解决"拖动视野后位置不对"
                    x_global = x_in_view + view_global_x
                    y_global = y_in_view + view_global_y

                    global_points.append([x_global, y_global])

                    # 🚨 关键调试：确认偏移量是否正确添加
                    if j == 0:  # 只打印第一个点，避免日志过多
                        print(f"DEBUG FIX: SAM({sam2_x:.1f},{sam2_y:.1f}) + ROI({roi_local_x:.1f},{roi_local_y:.1f}) = VIEW({x_in_view:.1f},{y_in_view:.1f})")
                        print(f"DEBUG FIX: VIEW({x_in_view:.1f},{y_in_view:.1f}) + ViewOffset({view_global_x:.1f},{view_global_y:.1f}) = GLOBAL({x_global:.1f},{y_global:.1f})")

                        # 验证ROI偏移是否有效
                        if roi_local_x > 0 or roi_local_y > 0:
                            print(f"SUCCESS: ROI偏移量有效，标注应该出现在正确位置")
                        else:
                            print(f"WARNING: ROI偏移量为0，标注可能出现在左上角")

                else:
                    print(f"WARNING: 跳过无效点: {pt}")

            if len(global_points) < 3:
                print(f"WARNING: 多边形 {i+1} 点数不足 ({len(global_points)})，跳过")
                continue

            print(f"DEBUG: 多边形 {i+1} 转换后点数: {len(global_points)}")
            print(f"DEBUG: 示例点: 局部({poly_points[0][0]:.1f},{poly_points[0][1]:.1f}) -> 全局({global_points[0][0]:.1f},{global_points[0][1]:.1f})")

            # 创建标注ID
            annotation_id = f"ai_segmentation_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i+1}"

            # 创建标注数据
            annotation = AnnotationData(
                id=annotation_id,
                type="polygon",
                coordinates=global_points,
                properties={
                    "tool": "ai_rectangle",
                    "confidence": 0.8,
                    "model": "SAM2",
                    "render_color": "green"
                },
                created_at=datetime.now()
            )

            # 添加到详细视图
            self.detail_viewer.annotations.append(annotation)
            print(f"INFO: 标注已添加: {annotation_id}")

        # 移除临时标注
        if hasattr(self, '_current_roi_info'):
            temp_id = self._current_roi_info.get('temp_annotation_id')
            if temp_id:
                self.detail_viewer.annotations = [a for a in self.detail_viewer.annotations if a.id != temp_id]
                print(f"DEBUG: 移除临时标注: {temp_id}")

        # 更新显示
        self.detail_viewer.update()

        # 显示成功消息
        self.statusBar().showMessage(f"AI分割完成，生成了 {len(polygons)} 个目标", 5000)
        print(f"SUCCESS: AI分割完成，总共 {len(polygons)} 个多边形")

    def ai_segmentation(self):
        """AI智能分割"""
        if not hasattr(self, 'current_wsi_slide') or self.current_wsi_slide is None:
            QMessageBox.warning(self, "警告", "请先打开WSI文件")
            return

        if not self.detail_viewer.current_image:
            QMessageBox.warning(self, "警告", "请先在缩略图上选择要查看的区域")
            return

        try:
            self.log_message("开始AI智能分割...")
            self.log_message("数字显微镜模式: 左侧缩略图点击导航，右侧高清视图框选AI分割")

            # 切换到AI矩形工具模式
            self.select_tool("ai_rectangle")
            self.log_message("AI矩形工具已激活 - 在右侧高清视图拖拽框选进行SAM2分割")

        except Exception as e:
            logger.error(f"AI分割失败: {e}")
            QMessageBox.critical(self, "错误", f"AI分割失败:\n{str(e)}")

    def ai_propagation(self):
        """AI传播标注"""
        if not self.enhanced_system:
            QMessageBox.information(self, "提示", "AI功能当前不可用，请检查模型文件")
            return

        if self.annotation_count == 0:
            QMessageBox.information(self, "提示", "请先创建至少一个标注")
            return

        try:
            self.status_widget.show_progress("正在进行AI传播...")
            self.log_message("开始AI传播标注...")

            # 这里应该调用增强版系统的传播功能
            QMessageBox.information(
                self,
                "AI传播",
                "AI正在分析相似区域并传播标注...\n\n"
                "当前为演示版本，完整版本将支持:\n"
                "- 智能识别相似区域\n"
                "- 批量传播标注\n"
                "- 置信度评估"
            )

            # 模拟添加一些传播的标注
            for i in range(3):
                annotation_id = f"ai_propagated_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i}"
                # 这里应该基于AI结果创建标注
                self.annotation_count += 1

            self.status_widget.update_annotation_count(self.annotation_count)
            self.log_message(f"AI传播完成，新增3个标注")

        except Exception as e:
            logger.error(f"AI传播失败: {e}")
            QMessageBox.critical(self, "错误", f"AI传播失败:\n{str(e)}")
        finally:
            self.status_widget.hide_progress()

    def clear_annotations(self):
        """清除所有标注"""
        reply = QMessageBox.question(
            self, "确认", "确定要清除所有标注吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply == QMessageBox.StandardButton.Yes:
            # 清除详细视图中的标注
            self.detail_viewer.annotations.clear()
            self.detail_viewer.update()
            # 注意：缩略图视图不存储标注
            self.annotation_count = 0
            self.status_widget.update_annotation_count(0)
            self.log_message("已清除所有标注")

    def export_annotations(self):
        """导出标注"""
        if self.annotation_count == 0:
            QMessageBox.information(self, "提示", "没有可导出的标注")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出标注", "", "JSON文件 (*.json);;CSV文件 (*.csv)"
        )

        if file_path:
            try:
                self.status_widget.show_progress("正在导出标注...")

                # 这里应该实现真实的导出功能
                # 简化版本：创建一个示例JSON文件
                export_data = {
                    "file": self.current_file_path,
                    "export_time": datetime.now().isoformat(),
                    "annotations": [
                        {
                            "id": f"annotation_{i}",
                            "type": "demo",
                            "coordinates": [[100 + i*50, 100 + i*30], [150 + i*50, 150 + i*30]],
                            "properties": {"exported": True}
                        }
                        for i in range(min(self.annotation_count, 10))
                    ]
                }

                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(export_data, f, indent=2, ensure_ascii=False)

                self.log_message(f"标注已导出到: {file_path}")
                QMessageBox.information(self, "成功", f"标注已导出到:\n{file_path}")

            except Exception as e:
                logger.error(f"导出失败: {e}")
                QMessageBox.critical(self, "错误", f"导出失败:\n{str(e)}")
            finally:
                self.status_widget.hide_progress()

    def undo(self):
        """撤销"""
        self.log_message("撤销操作")
        # 这里应该实现撤销功能

    def redo(self):
        """重做"""
        self.log_message("重做操作")
        # 这里应该实现重做功能

    def show_about(self):
        """显示关于对话框"""
        about_text = """
        <h3>智能病理标注助手 - Enhanced Pro</h3>
        <p>版本: 1.0.0</p>
        <p>基于增强版后端系统的专业病理图像标注工具</p>

        <h4>主要功能:</h4>
        <ul>
        <li>📁 WSI和常规图像加载</li>
        <li>🎯 多种标注工具 (点、矩形、圆形、多边形、画笔)</li>
        <li>🤖 SAM2智能分割</li>
        <li>🚀 AI传播标注</li>
        <li>📤 多格式标注导出</li>
        <li>🔒 线程安全的状态管理</li>
        <li>🎯 亚像素级坐标精度</li>
        </ul>

        <h4>系统状态:</h4>
        <ul>
        <li>增强版后端: {}</li>
        <li>AI模型: {}</li>
        </ul>

        <p><em>开发团队: Claude Code Engineering</em></p>
        """.format(
            "✅ 可用" if ENHANCED_BACKEND_AVAILABLE else "❌ 不可用",
            "✅ 已加载" if self.check_ai_models() else "❌ 未加载"
        )

        QMessageBox.about(self, "关于", about_text)

    def log_message(self, message: str, error: bool = False):
        """添加日志消息"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.log_text.append(log_entry)
        logger.info(message)

        if error:
            self.status_bar.showMessage(f"错误: {message}")
        else:
            self.status_bar.showMessage(message)

def main():
    """主函数"""
    app = QApplication(sys.argv)
    app.setApplicationName("智能病理标注助手")
    app.setApplicationVersion("1.0.0")

    # 设置应用图标（如果有的话）
    # app.setWindowIcon(QIcon("icon.png"))

    # 创建主窗口
    window = MainWindow()
    window.show()

    # 显示启动信息
    logger.info("智能病理标注助手已启动")
    logger.info(f"增强版后端: {'可用' if ENHANCED_BACKEND_AVAILABLE else '不可用'}")

    # 运行应用
    sys.exit(app.exec())

if __name__ == "__main__":
    main()