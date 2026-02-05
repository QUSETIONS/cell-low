#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能病理标注助手 - Streamlit GUI
中文界面的人机协同病理图像标注工具
"""

import sys
import os
import io
import json
import base64
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import tempfile
import zipfile

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from core.wsi_loader import WSILoader
from core.registration import ImageRegistration
from core.segmentation import SAM2Segmenter
from core.similarity import create_similarity_finder
from workflow.state_machine import (
    CollaborativeWorkflow, WorkflowConfiguration, WorkflowState
)
from workflow.annotation import (
    AnnotationType, AnnotationClass, AnnotationSource, ReviewStatus
)

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Streamlit配置
st.set_page_config(
    page_title="智能病理标注助手",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
.main-header {
    font-size: 2rem;
    font-weight: bold;
    text-align: center;
    color: #2c3e50;
    margin-bottom: 1rem;
}

.metric-container {
    background-color: #f8f9fa;
    padding: 1rem;
    border-radius: 10px;
    border-left: 5px solid #3498db;
    margin: 0.5rem 0;
}

.annotation-item {
    background-color: #ffffff;
    padding: 0.8rem;
    border-radius: 8px;
    border-left: 4px solid #e74c3c;
    margin: 0.5rem 0;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}

.annotation-item.confidence-high {
    border-left-color: #27ae60;
}

.annotation-item.confidence-medium {
    border-left-color: #f39c12;
}

.annotation-item.confidence-low {
    border-left-color: #e74c3c;
}

.status-bar {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background-color: #34495e;
    color: white;
    padding: 0.5rem 1rem;
    text-align: center;
    font-size: 0.9rem;
    z-index: 1000;
}

.tool-button {
    margin: 0.2rem;
    padding: 0.5rem 1rem;
    border-radius: 5px;
    border: none;
    background-color: #3498db;
    color: white;
    cursor: pointer;
}

.tool-button:hover {
    background-color: #2980b9;
}

.thumbnail-container {
    cursor: pointer;
    border: 2px solid transparent;
    border-radius: 5px;
    margin: 0.5rem 0;
    transition: all 0.3s ease;
}

.thumbnail-container:hover {
    border-color: #3498db;
    background-color: #f8f9fa;
}
</style>
""", unsafe_allow_html=True)

class PathologyAnnotationGUI:
    """智能病理标注助手GUI类"""

    def __init__(self):
        self.initialize_session_state()

    def initialize_session_state(self):
        """初始化Streamlit会话状态"""
        if 'current_image' not in st.session_state:
            st.session_state.current_image = None

        if 'current_wsi' not in st.session_state:
            st.session_state.current_wsi = None

        if 'workflow' not in st.session_state:
            st.session_state.workflow = None

        if 'annotations' not in st.session_state:
            st.session_state.annotations = []

        if 'selected_tool' not in st.session_state:
            st.session_state.selected_tool = 'view'

        if 'click_points' not in st.session_state:
            st.session_state.click_points = []

        if 'box_start' not in st.session_state:
            st.session_state.box_start = None

        if 'box_end' not in st.session_state:
            st.session_state.box_end = None

        if 'segmenter' not in st.session_state:
            try:
                st.session_state.segmenter = SAM2Segmenter(fallback_enabled=True)
            except Exception as e:
                st.session_state.segmenter = None
                st.error(f"分割器初始化失败: {e}")

        if 'similarity_finder' not in st.session_state:
            st.session_state.similarity_finder = None

    def render_header(self):
        """渲染页面标题"""
        st.markdown('<div class="main-header">🏥 智能病理标注助手</div>', unsafe_allow_html=True)
        st.markdown("---")

    def render_sidebar(self):
        """渲染左侧边栏"""
        with st.sidebar:
            st.header("📁 图像管理")

            # 文件上传区域
            uploaded_file = st.file_uploader(
                "上传WSI图像",
                type=['svs', 'tiff', 'tif', 'ndpi', 'mrxs', 'scn', 'jpg', 'jpeg', 'png'],
                help="支持多种WSI格式和常规图像格式"
            )

            if uploaded_file is not None:
                self.handle_file_upload(uploaded_file)

            st.markdown("---")

            # 缩略图导航
            if st.session_state.current_image is not None:
                st.header("🗺️ 导航")
                self.render_thumbnail_navigation()

            st.markdown("---")

            # 工具选择
            st.header("🛠️ 工具")
            tools = {
                'view': '👁️ 查看',
                'point': '📍 点标注',
                'box': '⬜ 框标注',
                'pan': '✋ 拖拽'
            }

            selected_tool_name = st.selectbox(
                "选择工具",
                list(tools.values()),
                index=list(tools.keys()).index(st.session_state.selected_tool)
            )

            # 反向映射获取工具键
            for key, value in tools.items():
                if value == selected_tool_name:
                    st.session_state.selected_tool = key
                    break

    def handle_file_upload(self, uploaded_file):
        """处理文件上传"""
        try:
            # 保存上传的文件到临时位置
            with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_file_path = tmp_file.name

            # 检查是否为WSI文件
            file_ext = Path(uploaded_file.name).suffix.lower()
            if file_ext in ['.svs', '.tiff', '.tif', '.ndpi', '.mrxs', '.scn']:
                # 尝试作为WSI文件加载
                try:
                    wsi_loader = WSILoader(tmp_file_path)
                    st.session_state.current_wsi = wsi_loader

                    # 获取缩略图
                    thumbnail = wsi_loader.get_thumbnail((512, 512))
                    st.session_state.current_image = thumbnail

                    # 获取WSI元数据
                    metadata = wsi_loader.get_metadata()
                    st.success(f"✅ WSI文件加载成功！\n尺寸: {metadata.get('dimensions', 'N/A')}")

                except Exception as e:
                    st.error(f"WSI加载失败，尝试作为常规图像加载: {e}")
                    # 作为常规图像加载
                    image = Image.open(uploaded_file)
                    st.session_state.current_image = np.array(image)
                    st.session_state.current_wsi = None
                    st.success("✅ 图像文件加载成功！")
            else:
                # 常规图像文件
                image = Image.open(uploaded_file)
                st.session_state.current_image = np.array(image)
                st.session_state.current_wsi = None
                st.success("✅ 图像文件加载成功！")

            # 初始化工作流
            self.initialize_workflow()

            # 清理临时文件
            os.unlink(tmp_file_path)

        except Exception as e:
            st.error(f"❌ 文件加载失败: {e}")

    def initialize_workflow(self):
        """初始化工作流"""
        try:
            config = WorkflowConfiguration(
                max_rounds=3,
                similarity_threshold=0.7,
                auto_approve_threshold=0.9,
                batch_size=10,
                enable_ai_auto_annotation=True,
                require_human_review=True,
                reviewer_id="streamlit_user"
            )

            workflow = CollaborativeWorkflow(
                image_id="streamlit_image",
                image_data=st.session_state.current_image,
                config=config
            )

            workflow.start_workflow()
            st.session_state.workflow = workflow
            st.session_state.annotations = []

        except Exception as e:
            st.error(f"工作流初始化失败: {e}")

    def render_thumbnail_navigation(self):
        """渲染缩略图导航"""
        if st.session_state.current_image is not None:
            # 显示缩略图
            h, w = st.session_state.current_image.shape[:2]
            thumbnail_size = (200, int(200 * h / w))

            thumbnail = cv2.resize(st.session_state.current_image, thumbnail_size)

            # 在缩略图上标注已选择的区域
            if st.session_state.click_points or st.session_state.box_start:
                # 创建缩略图副本用于绘制
                thumb_copy = thumbnail.copy()

                # 绘制点击点
                for point in st.session_state.click_points:
                    # 缩放坐标到缩略图尺寸
                    thumb_x = int(point[0] * thumbnail_size[0] / w)
                    thumb_y = int(point[1] * thumbnail_size[1] / h)
                    cv2.circle(thumb_copy, (thumb_x, thumb_y), 3, (255, 0, 0), -1)

                # 绘制框选
                if st.session_state.box_start and st.session_state.box_end:
                    x1 = int(st.session_state.box_start[0] * thumbnail_size[0] / w)
                    y1 = int(st.session_state.box_start[1] * thumbnail_size[1] / h)
                    x2 = int(st.session_state.box_end[0] * thumbnail_size[0] / w)
                    y2 = int(st.session_state.box_end[1] * thumbnail_size[1] / h)
                    cv2.rectangle(thumb_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)

                st.image(thumb_copy, caption="当前视图（带标注）", use_column_width=True)
            else:
                st.image(thumbnail, caption="当前视图", use_column_width=True)

            # 显示图像信息
            st.info(f"图像尺寸: {w} × {h}")

            # 显示坐标信息
            if st.session_state.click_points:
                st.info(f"选择点数: {len(st.session_state.click_points)}")

            if st.session_state.box_start and st.session_state.box_end:
                x1, y1 = st.session_state.box_start
                x2, y2 = st.session_state.box_end
                st.info(f"选择区域: ({x1}, {y1}) → ({x2}, {y2})")

    def render_main_view(self):
        """渲染主视图区域"""
        col1, col2 = st.columns([3, 2])

        with col1:
            self.render_image_viewer()

        with col2:
            self.render_control_panel()

    def render_image_viewer(self):
        """渲染图像查看器"""
        st.header("🖼️ 主视图")

        if st.session_state.current_image is not None:
            # 创建图像显示区域
            image_container = st.empty()

            # 显示当前图像
            image_container.image(st.session_state.current_image, caption="主视图", use_column_width=True)

            # 处理鼠标点击事件
            if st.session_state.selected_tool in ['point', 'box']:
                # 模拟点击事件（实际部署时需要使用Streamlit的交互组件）
                st.info("💡 点击上方图像进行标注（实际部署时支持直接点击）")

                # 提供手动输入坐标的选项
                with st.expander("手动输入坐标"):
                    if st.session_state.selected_tool == 'point':
                        x = st.number_input("X坐标", min_value=0, max_value=st.session_state.current_image.shape[1]-1, value=100)
                        y = st.number_input("Y坐标", min_value=0, max_value=st.session_state.current_image.shape[0]-1, value=100)

                        if st.button("添加点标注"):
                            st.session_state.click_points.append((x, y))
                            self.process_point_annotation(x, y)

                    elif st.session_state.selected_tool == 'box':
                        col1, col2 = st.columns(2)
                        with col1:
                            x1 = st.number_input("左上X", min_value=0, max_value=st.session_state.current_image.shape[1]-1, value=100)
                            y1 = st.number_input("左上Y", min_value=0, max_value=st.session_state.current_image.shape[0]-1, value=100)
                        with col2:
                            x2 = st.number_input("右下X", min_value=0, max_value=st.session_state.current_image.shape[1]-1, value=200)
                            y2 = st.number_input("右下Y", min_value=0, max_value=st.session_state.current_image.shape[0]-1, value=200)

                        if st.button("添加框标注"):
                            st.session_state.box_start = (x1, y1)
                            st.session_state.box_end = (x2, y2)
                            self.process_box_annotation(x1, y1, x2, y2)

        else:
            st.info("📁 请在左侧上传WSI图像文件开始标注")

    def process_point_annotation(self, x: int, y: int):
        """处理点标注"""
        if st.session_state.workflow and st.session_state.segmenter:
            try:
                # 添加手动标注
                ann_id = st.session_state.workflow.add_manual_annotation(
                    annotation_type=AnnotationType.POINT,
                    coordinates=(x, y),
                    annotation_class=AnnotationClass.CELL,
                    confidence=1.0,
                    notes=f"点标注 ({x}, {y})"
                )

                # 执行分割
                result = st.session_state.segmenter.segment_with_point(
                    st.session_state.current_image,
                    [(x, y)]
                )

                if result.mask is not None:
                    # 在图像上显示分割结果
                    vis_image = st.session_state.current_image.copy()
                    mask_colored = np.zeros_like(vis_image)
                    mask_colored[result.mask > 0] = [0, 255, 0]  # 绿色
                    overlay = cv2.addWeighted(vis_image, 0.7, mask_colored, 0.3, 0)

                    # 更新显示
                    st.session_state.current_image = overlay

                    st.success(f"✅ 点标注添加成功！分割置信度: {result.confidence:.2f}")
                else:
                    st.warning("⚠️ 分割未生成掩码，仅添加点标注")

                # 更新标注列表
                self.update_annotations_display()

            except Exception as e:
                st.error(f"❌ 点标注处理失败: {e}")

    def process_box_annotation(self, x1: int, y1: int, x2: int, y2: int):
        """处理框标注"""
        if st.session_state.workflow and st.session_state.segmenter:
            try:
                # 添加手动标注
                ann_id = st.session_state.workflow.add_manual_annotation(
                    annotation_type=AnnotationType.BOX,
                    coordinates=(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)),
                    annotation_class=AnnotationClass.TISSUE,
                    confidence=1.0,
                    notes=f"框标注 ({x1}, {y1}) → ({x2}, {y2})"
                )

                # 执行分割
                result = st.session_state.segmenter.segment_with_box(
                    st.session_state.current_image,
                    [(x1, y1, x2, y2)]
                )

                if result.mask is not None:
                    # 在图像上显示分割结果
                    vis_image = st.session_state.current_image.copy()
                    mask_colored = np.zeros_like(vis_image)
                    mask_colored[result.mask > 0] = [0, 0, 255]  # 蓝色
                    overlay = cv2.addWeighted(vis_image, 0.7, mask_colored, 0.3, 0)

                    # 绘制边界框
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)

                    # 更新显示
                    st.session_state.current_image = overlay

                    st.success(f"✅ 框标注添加成功！分割置信度: {result.confidence:.2f}")
                else:
                    st.warning("⚠️ 分割未生成掩码，仅添加框标注")

                # 更新标注列表
                self.update_annotations_display()

            except Exception as e:
                st.error(f"❌ 框标注处理失败: {e}")

    def render_control_panel(self):
        """渲染控制面板"""
        st.header("🎮 控制面板")

        # AI传播按钮
        if st.button("🚀 AI传播", type="primary", use_container_width=True):
            self.trigger_ai_propagation()

        st.markdown("---")

        # 标注管理
        st.subheader("📝 标注管理")

        # 清除标注按钮
        if st.button("🗑️ 清除所有标注", use_container_width=True):
            st.session_state.click_points = []
            st.session_state.box_start = None
            st.session_state.box_end = None
            st.session_state.annotations = []
            st.success("✅ 所有标注已清除")

        # 重置视图按钮
        if st.button("🔄 重置视图", use_container_width=True):
            if st.session_state.current_wsi:
                thumbnail = st.session_state.current_wsi.get_thumbnail((512, 512))
                st.session_state.current_image = thumbnail
            st.success("✅ 视图已重置")

    def trigger_ai_propagation(self):
        """触发AI传播"""
        if not st.session_state.workflow:
            st.error("❌ 请先上传图像")
            return

        try:
            with st.spinner("🤖 AI正在分析相似区域..."):
                # 触发AI传播
                result = st.session_state.workflow.trigger_ai_propagation()

                if result.get('success', False):
                    st.success(f"✅ AI传播成功！找到 {result.get('similar_regions', 0)} 个相似区域")

                    # 更新标注显示
                    self.update_annotations_display()

                    # 刷新图像显示
                    self.refresh_image_display()
                else:
                    st.warning("⚠️ AI传播未找到相似区域")

        except Exception as e:
            st.error(f"❌ AI传播失败: {e}")

    def update_annotations_display(self):
        """更新标注显示"""
        if st.session_state.workflow:
            try:
                annotations = st.session_state.workflow.db.get_all_annotations()
                st.session_state.annotations = annotations
            except Exception as e:
                st.error(f"获取标注失败: {e}")

    def refresh_image_display(self):
        """刷新图像显示"""
        if st.session_state.current_wsi:
            thumbnail = st.session_state.current_wsi.get_thumbnail((512, 512))
            vis_image = thumbnail.copy()

            # 在缩略图上标注所有已确认的标注
            if st.session_state.annotations:
                for ann in st.session_state.annotations:
                    if hasattr(ann, 'geometry') and ann.geometry:
                        if hasattr(ann.geometry, 'coordinates'):
                            coords = ann.geometry.coordinates

                            if ann.annotation_class == AnnotationClass.CELL:
                                # 点标注
                                if len(coords) >= 2:
                                    cv2.circle(vis_image, (int(coords[0]), int(coords[1])), 5, (255, 0, 0), -1)

                            elif ann.annotation_class == AnnotationClass.TISSUE:
                                # 框标注
                                if len(coords) >= 4:
                                    cv2.rectangle(vis_image,
                                               (int(coords[0]), int(coords[1])),
                                               (int(coords[2]), int(coords[3])),
                                               (0, 255, 0), 2)

            st.session_state.current_image = vis_image

    def render_review_panel(self):
        """渲染审核面板"""
        st.header("👀 审核面板")

        if not st.session_state.workflow:
            st.info("📁 请先上传图像并开始标注")
            return

        try:
            # 获取待审核的标注
            pending_annotations = st.session_state.workflow.get_pending_review_annotations()

            if not pending_annotations:
                st.info("✅ 当前没有待审核的标注")
                return

            st.info(f"📋 发现 {len(pending_annotations)} 个待审核的AI建议")

            # 批量操作按钮
            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button("✅ 全部接受", type="primary", use_container_width=True):
                    ann_ids = [ann.id for ann in pending_annotations]
                    approved_count = st.session_state.workflow.approve_annotations(ann_ids)
                    st.success(f"✅ 已接受 {approved_count} 个标注")
                    self.update_annotations_display()
                    st.rerun()

            with col2:
                if st.button("❌ 全部拒绝", type="secondary", use_container_width=True):
                    ann_ids = [ann.id for ann in pending_annotations]
                    rejected_count = st.session_state.workflow.reject_annotations(ann_ids, "批量拒绝")
                    st.success(f"❌ 已拒绝 {rejected_count} 个标注")
                    self.update_annotations_display()
                    st.rerun()

            with col3:
                if st.button("🔄 刷新列表", use_container_width=True):
                    self.update_annotations_display()
                    st.rerun()

            # 单个标注审核
            st.markdown("---")
            st.subheader("🔍 详细审核")

            for i, ann in enumerate(pending_annotations):
                self.render_annotation_item(ann, i)

        except Exception as e:
            st.error(f"获取待审核标注失败: {e}")

    def render_annotation_item(self, ann, index: int):
        """渲染单个标注项"""
        # 确定置信度等级
        confidence = ann.confidence
        if confidence >= 0.8:
            conf_class = "confidence-high"
            conf_text = "高"
        elif confidence >= 0.6:
            conf_class = "confidence-medium"
            conf_text = "中"
        else:
            conf_class = "confidence-low"
            conf_text = "低"

        # 标注类型文本
        type_text = {
            AnnotationClass.CELL: "🔴 细胞",
            AnnotationClass.TISSUE: "🟢 组织",
            AnnotationClass.REGION: "🔵 区域",
            AnnotationClass.UNKNOWN: "⚪ 未知"
        }.get(ann.annotation_class, "❓ 未知")

        # 渲染标注项
        with st.container():
            st.markdown(f"""
            <div class="annotation-item {conf_class}">
                <h4>{type_text} #{index + 1}</h4>
                <p><strong>置信度:</strong> {confidence:.2f} ({conf_text})</p>
                <p><strong>来源:</strong> AI建议</p>
                {f'<p><strong>备注:</strong> {ann.notes}</p>' if ann.notes else ''}
            </div>
            """, unsafe_allow_html=True)

            # 操作按钮
            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button(f"✅ 接受", key=f"accept_{ann.id}", use_container_width=True):
                    approved_count = st.session_state.workflow.approve_annotations([ann.id])
                    if approved_count > 0:
                        st.success(f"✅ 已接受标注")
                        self.update_annotations_display()
                        st.rerun()

            with col2:
                if st.button(f"❌ 拒绝", key=f"reject_{ann.id}", use_container_width=True):
                    rejected_count = st.session_state.workflow.reject_annotations([ann.id], "手动拒绝")
                    if rejected_count > 0:
                        st.success(f"❌ 已拒绝标注")
                        self.update_annotations_display()
                        st.rerun()

            with col3:
                if st.button(f"✏️ 修改", key=f"modify_{ann.id}", use_container_width=True):
                    # 这里可以添加修改逻辑
                    st.info("修改功能开发中...")

    def render_export_panel(self):
        """渲染导出面板"""
        st.header("📤 导出功能")

        if not st.session_state.workflow:
            st.info("📁 请先上传图像并开始标注")
            return

        try:
            # 获取工作流统计
            stats = st.session_state.workflow.get_workflow_statistics()

            # 显示统计信息
            self.render_workflow_statistics(stats)

            # 导出选项
            st.markdown("---")
            st.subheader("📋 导出选项")

            export_format = st.selectbox(
                "选择导出格式",
                ["COCO格式", "JSON格式", "CSV格式"]
            )

            col1, col2 = st.columns(2)

            with col1:
                if st.button("📥 导出标注", type="primary", use_container_width=True):
                    self.export_annotations(export_format.lower())

            with col2:
                if st.button("📊 导出统计报告", use_container_width=True):
                    self.export_statistics_report()

        except Exception as e:
            st.error(f"导出功能出错: {e}")

    def render_workflow_statistics(self, stats: Dict[str, Any]):
        """渲染工作流统计信息"""
        st.subheader("📊 工作流统计")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "总标注数",
                stats['database_statistics']['total_annotations'],
                help="所有标注的总数"
            )

        with col2:
            manual_count = stats['database_statistics']['by_source'].get('manual', 0)
            st.metric(
                "手动标注",
                manual_count,
                help="用户手动添加的标注数"
            )

        with col3:
            ai_count = stats['database_statistics']['by_source'].get('ai_suggestion', 0)
            st.metric(
                "AI建议",
                ai_count,
                help="AI生成的建议数"
            )

        with col4:
            completed_rounds = stats['total_rounds_completed']
            max_rounds = stats.get('config', {}).get('max_rounds', 3)
            st.metric(
                "完成轮次",
                f"{completed_rounds}/{max_rounds}",
                help="已完成的工作流轮次"
            )

        # 轮次统计详情
        if stats.get('round_summaries'):
            st.markdown("### 📈 轮次详情")

            for round_stat in stats['round_summaries']:
                with st.expander(f"第 {round_stat['round_number']} 轮"):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "手动标注",
                            round_stat['manual_annotations_count']
                        )
                        st.metric(
                            "AI建议",
                            round_stat['ai_suggestions_count']
                        )

                    with col2:
                        acceptance_rate = round_stat.get('acceptance_rate', 0)
                        st.metric(
                            "接受率",
                            f"{acceptance_rate:.1%}"
                        )

                        modification_rate = round_stat.get('modification_rate', 0)
                        st.metric(
                            "修正率",
                            f"{modification_rate:.1%}"
                        )

    def export_annotations(self, format_type: str):
        """导出标注"""
        try:
            if format_type == "coco格式":
                # 导出COCO格式
                export_data = st.session_state.workflow.export_to_coco()

                # 提供下载
                st.download_button(
                    label="📥 下载COCO格式文件",
                    data=json.dumps(export_data, indent=2, ensure_ascii=False),
                    file_name="annotations_coco.json",
                    mime="application/json"
                )

                st.success("✅ COCO格式导出成功！")

            elif format_type == "json格式":
                # 导出JSON格式
                export_path = "annotations_streamlit.json"
                st.session_state.workflow.export_results(export_path)

                # 读取文件内容
                with open(export_path, 'r', encoding='utf-8') as f:
                    export_data = json.load(f)

                # 提供下载
                st.download_button(
                    label="📥 下载JSON格式文件",
                    data=json.dumps(export_data, indent=2, ensure_ascii=False),
                    file_name="annotations_streamlit.json",
                    mime="application/json"
                )

                st.success("✅ JSON格式导出成功！")

            elif format_type == "csv格式":
                # 导出CSV格式（简化版本）
                annotations = st.session_state.workflow.db.get_all_annotations()

                csv_data = "id,type,class,confidence,source,review_status,notes\n"
                for ann in annotations:
                    csv_data += f"{ann.id},{ann.annotation_type.value},{ann.annotation_class.value},{ann.confidence},{ann.source.value},{ann.review_status.value},\"{ann.notes}\"\n"

                st.download_button(
                    label="📥 下载CSV格式文件",
                    data=csv_data,
                    file_name="annotations_streamlit.csv",
                    mime="text/csv"
                )

                st.success("✅ CSV格式导出成功！")

        except Exception as e:
            st.error(f"导出失败: {e}")

    def export_statistics_report(self):
        """导出统计报告"""
        try:
            stats = st.session_state.workflow.get_workflow_statistics()

            # 生成报告文本
            report = f"""智能病理标注助手 - 统计报告
生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}

工作流统计:
- 工作流ID: {stats.get('workflow_id', 'N/A')}
- 当前状态: {stats.get('current_state', 'N/A')}
- 当前轮次: {stats.get('current_round', 'N/A')}
- 完成轮次: {stats.get('total_rounds_completed', 'N/A')}

标注统计:
- 总标注数: {stats['database_statistics']['total_annotations']}
- 手动标注: {stats['database_statistics']['by_source'].get('manual', 0)}
- AI建议: {stats['database_statistics']['by_source'].get('ai_suggestion', 0)}

审核状态:
- 待审核: {stats['database_statistics']['by_status'].get('pending', 0)}
- 已批准: {stats['database_statistics']['by_status'].get('approved', 0)}
- 已拒绝: {stats['database_statistics']['by_status'].get('rejected', 0)}
- 已修改: {stats['database_statistics']['by_status'].get('modified', 0)}

轮次详情:
"""

            for round_stat in stats.get('round_summaries', []):
                report += f"""
第 {round_stat['round_number']} 轮:
- 手动标注: {round_stat['manual_annotations_count']}
- AI建议: {round_stat['ai_suggestions_count']}
- 批准数量: {round_stat['approved_count']}
- 拒绝数量: {round_stat['rejected_count']}
- 修改数量: {round_stat['modified_count']}
- 接受率: {round_stat.get('acceptance_rate', 0):.2%}
- 修正率: {round_stat.get('modification_rate', 0):.2%}
- 处理时间: {round_stat.get('total_time_seconds', 0):.2f}秒
"""

            # 提供下载
            st.download_button(
                label="📥 下载统计报告",
                data=report,
                file_name=f"statistics_report_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

            st.success("✅ 统计报告导出成功！")

        except Exception as e:
            st.error(f"统计报告导出失败: {e}")

    def render_status_bar(self):
        """渲染状态栏"""
        if st.session_state.current_image is not None:
            h, w = st.session_state.current_image.shape[:2]
            status_text = f"图像尺寸: {w}×{h} | "

            if st.session_state.workflow:
                stats = st.session_state.workflow.get_workflow_statistics()
                total_anns = stats['database_statistics']['total_annotations']
                status_text += f"标注数量: {total_anns} | "
                status_text += f"当前状态: {stats.get('current_state', '未知')} | "
                status_text += f"轮次: {stats.get('current_round', 0)}/{stats.get('config', {}).get('max_rounds', 3)}"

            st.markdown(f'<div class="status-bar">{status_text}</div>', unsafe_allow_html=True)

    def run(self):
        """运行GUI应用"""
        # 渲染页面标题
        self.render_header()

        # 渲染侧边栏
        self.render_sidebar()

        # 主要内容区域
        if st.session_state.current_image is not None:
            # 创建标签页
            tab1, tab2, tab3 = st.tabs(["🖼️ 标注", "👀 审核", "📤 导出"])

            with tab1:
                self.render_main_view()

            with tab2:
                self.render_review_panel()

            with tab3:
                self.render_export_panel()
        else:
            # 欢迎页面
            self.render_welcome_page()

        # 渲染状态栏
        self.render_status_bar()

    def render_welcome_page(self):
        """渲染欢迎页面"""
        st.markdown("""
        ## 🏥 欢迎使用智能病理标注助手

        ### 功能特性
        - **🖼️ 图像加载**: 支持多种WSI格式和常规图像格式
        - **🎯 智能标注**: 基于SAM2的点选和框选自动分割
        - **🚀 AI传播**: "标一识百"智能相似区域识别
        - **👀 人机协同**: AI建议 + 人工审核的工作流
        - **📤 数据导出**: 支持COCO、JSON、CSV多种格式

        ### 使用流程
        1. **上传图像**: 在左侧上传WSI或常规图像文件
        2. **选择工具**: 选择点标注或框标注工具
        3. **添加标注**: 在图像上点击或拖拽添加标注
        4. **AI传播**: 点击"AI传播"按钮识别相似区域
        5. **审核建议**: 在审核面板中审核AI建议
        6. **导出结果**: 在导出页面导出标注数据

        ### 支持的文件格式
        - **WSI格式**: .svs, .tiff, .tif, .ndpi, .mrxs, .scn
        - **图像格式**: .jpg, .jpeg, .png

        ---
        **开始使用**: 请在左侧上传图像文件 📁
        """)


def main():
    """主函数"""
    gui = PathologyAnnotationGUI()
    gui.run()


if __name__ == "__main__":
    main()