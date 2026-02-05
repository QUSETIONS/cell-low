#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
热力图生成模块
用于将全片推理结果可视化成热力图
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class HeatmapGenerator:
    """
    热力图生成器
    支持多种可视化方式和透明度叠加
    """

    def __init__(self):
        self.colormaps = {
            'jet': plt.cm.jet,
            'hot': plt.cm.hot,
            'reds': plt.cm.Reds,
            'blues': plt.cm.Blues,
            'viridis': plt.cm.viridis,
            'plasma': plt.cm.plasma
        }

    def generate_heatmap(self,
                        predictions: List[Dict],
                        slide_width: int,
                        slide_height: int,
                        grid_size: int = 50,
                        mode: str = 'density',
                        colormap: str = 'reds',
                        alpha: float = 0.6) -> np.ndarray:
        """
        生成肿瘤细胞密度热力图

        Args:
            predictions: 预测结果列表
            slide_width: WSI宽度
            slide_height: WSI高度
            grid_size: 网格大小（像素）
            mode: 'density'（密度）或 'probability'（概率）
            colormap: 颜色映射
            alpha: 透明度 (0-1)

        Returns:
            热力图numpy数组 (H, W, 3) RGB
        """
        logger.info(f"Generating heatmap: {slide_width}x{slide_height}, grid_size={grid_size}")

        if not predictions:
            logger.warning("No predictions provided for heatmap generation")
            return np.zeros((slide_height, slide_width, 3), dtype=np.uint8)

        # 计算网格尺寸
        grid_width = slide_width // grid_size + 1
        grid_height = slide_height // grid_size + 1

        # 初始化网格
        if mode == 'density':
            grid_data = self._calculate_density_grid(predictions, grid_width, grid_height, grid_size)
        elif mode == 'probability':
            grid_data = self._calculate_probability_grid(predictions, grid_width, grid_height, grid_size)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        # 归一化到0-1范围
        if grid_data.max() > 0:
            grid_data = grid_data / grid_data.max()

        # 应用颜色映射
        colormap_func = self.colormaps.get(colormap, self.colormaps['reds'])
        colored_grid = colormap_func(grid_data)

        # 调整大小到原始图像尺寸
        heatmap = cv2.resize(colored_grid, (slide_width, slide_height), interpolation=cv2.INTER_LINEAR)

        # 转换为uint8 RGB格式
        heatmap = (heatmap[:, :, :3] * 255).astype(np.uint8)

        logger.info(f"Heatmap generated successfully: {heatmap.shape}")
        return heatmap

    def _calculate_density_grid(self, predictions: List[Dict], grid_width: int, grid_height: int, grid_size: int) -> np.ndarray:
        """计算肿瘤细胞密度网格"""
        grid = np.zeros((grid_height, grid_width), dtype=np.float32)

        for pred in predictions:
            if pred['predicted_label'] == 1:  # 只统计肿瘤细胞
                # 计算网格坐标
                grid_x = int(pred['x'] / grid_size)
                grid_y = int(pred['y'] / grid_size)

                # 确保在网格范围内
                if 0 <= grid_x < grid_width and 0 <= grid_y < grid_height:
                    # 使用加权插值（根据置信度）
                    weight = pred.get('confidence', 1.0)
                    grid[grid_y, grid_x] += weight

        # 应用高斯模糊使热力图更平滑
        grid = cv2.GaussianBlur(grid, (5, 5), sigmaX=2, sigmaY=2)

        return grid

    def _calculate_probability_grid(self, predictions: List[Dict], grid_width: int, grid_height: int, grid_size: int) -> np.ndarray:
        """计算平均肿瘤概率网格"""
        grid = np.zeros((grid_height, grid_width), dtype=np.float32)
        count_grid = np.zeros((grid_height, grid_width), dtype=np.float32)

        for pred in predictions:
            # 计算网格坐标
            grid_x = int(pred['x'] / grid_size)
            grid_y = int(pred['y'] / grid_size)

            # 确保在网格范围内
            if 0 <= grid_x < grid_width and 0 <= grid_y < grid_height:
                tumor_prob = pred.get('tumor_probability', 0.0)
                confidence = pred.get('confidence', 1.0)

                # 加权平均
                weight = confidence
                grid[grid_y, grid_x] += tumor_prob * weight
                count_grid[grid_y, grid_x] += weight

        # 计算平均值
        mask = count_grid > 0
        grid[mask] = grid[mask] / count_grid[mask]

        # 应用高斯模糊
        grid = cv2.GaussianBlur(grid, (5, 5), sigmaX=2, sigmaY=2)

        return grid

    def overlay_heatmap_on_thumbnail(self,
                                   heatmap: np.ndarray,
                                   thumbnail: np.ndarray,
                                   alpha: float = 0.6) -> np.ndarray:
        """
        将热力图叠加在缩略图上

        Args:
            heatmap: 热力图 (H, W, 3) RGB
            thumbnail: 缩略图 (H, W, 3) RGB
            alpha: 热力图透明度

        Returns:
            叠加后的图像 (H, W, 3) RGB
        """
        # 确保尺寸一致
        if heatmap.shape[:2] != thumbnail.shape[:2]:
            logger.warning(f"Size mismatch: heatmap {heatmap.shape}, thumbnail {thumbnail.shape}")
            # 调整热力图尺寸
            heatmap = cv2.resize(heatmap, (thumbnail.shape[1], thumbnail.shape[0]))

        # 确保数据类型一致
        if heatmap.dtype != thumbnail.dtype:
            heatmap = heatmap.astype(np.uint8)
            thumbnail = thumbnail.astype(np.uint8)

        # 叠加热力图
        overlay = cv2.addWeighted(thumbnail, 1 - alpha, heatmap, alpha, 0)

        return overlay

    def create_risk_zones(self,
                         predictions: List[Dict],
                         slide_width: int,
                         slide_height: int,
                         high_risk_threshold: float = 0.7,
                         medium_risk_threshold: float = 0.4) -> Dict[str, np.ndarray]:
        """
        创建风险区域掩码

        Args:
            predictions: 预测结果
            slide_width: WSI宽度
            slide_height: WSI高度
            high_risk_threshold: 高风险阈值
            medium_risk_threshold: 中风险阈值

        Returns:
            包含不同风险区域掩码的字典
        """
        zones = {
            'high_risk': np.zeros((slide_height, slide_width), dtype=np.uint8),
            'medium_risk': np.zeros((slide_height, slide_width), dtype=np.uint8),
            'low_risk': np.zeros((slide_height, slide_width), dtype=np.uint8)
        }

        for pred in predictions:
            x, y = int(pred['x']), int(pred['y'])
            tumor_prob = pred.get('tumor_probability', 0.0)

            if 0 <= x < slide_width and 0 <= y < slide_height:
                if tumor_prob >= high_risk_threshold:
                    # 高风险区域 - 红色，较大半径
                    cv2.circle(zones['high_risk'], (x, y), 30, 255, -1)
                elif tumor_prob >= medium_risk_threshold:
                    # 中风险区域 - 黄色，中等半径
                    cv2.circle(zones['medium_risk'], (x, y), 20, 255, -1)
                else:
                    # 低风险区域 - 绿色，小半径
                    cv2.circle(zones['low_risk'], (x, y), 10, 255, -1)

        return zones

    def generate_composite_visualization(self,
                                       predictions: List[Dict],
                                       slide_width: int,
                                       slide_height: int,
                                       thumbnail: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        生成综合可视化结果

        Args:
            predictions: 预测结果
            slide_width: WSI宽度
            slide_height: WSI高度
            thumbnail: 缩略图（可选）

        Returns:
            包含多种可视化结果的字典
        """
        visualizations = {}

        # 1. 密度热力图
        density_heatmap = self.generate_heatmap(
            predictions, slide_width, slide_height,
            mode='density', colormap='reds'
        )
        visualizations['density_heatmap'] = density_heatmap

        # 2. 概率热力图
        probability_heatmap = self.generate_heatmap(
            predictions, slide_width, slide_height,
            mode='probability', colormap='jet'
        )
        visualizations['probability_heatmap'] = probability_heatmap

        # 3. 如果提供了缩略图，生成叠加图
        if thumbnail is not None:
            # 确保缩略图是RGB格式
            if len(thumbnail.shape) == 3 and thumbnail.shape[2] == 4:
                thumbnail = thumbnail[:, :, :3]  # 移除alpha通道

            density_overlay = self.overlay_heatmap_on_thumbnail(
                density_heatmap, thumbnail, alpha=0.6
            )
            visualizations['density_overlay'] = density_overlay

            probability_overlay = self.overlay_heatmap_on_thumbnail(
                probability_heatmap, thumbnail, alpha=0.5
            )
            visualizations['probability_overlay'] = probability_overlay

        # 4. 风险区域
        risk_zones = self.create_risk_zones(predictions, slide_width, slide_height)
        visualizations.update(risk_zones)

        # 5. 细胞分布散点图
        scatter_plot = self._create_scatter_plot(predictions, slide_width, slide_height)
        visualizations['scatter_plot'] = scatter_plot

        return visualizations

    def _create_scatter_plot(self, predictions: List[Dict], slide_width: int, slide_height: int) -> np.ndarray:
        """创建细胞分布散点图"""
        # 创建空白图像
        scatter_img = np.ones((slide_height, slide_width, 3), dtype=np.uint8) * 255

        # 分离肿瘤和正常细胞
        tumor_cells = [(p['x'], p['y']) for p in predictions if p['predicted_label'] == 1]
        normal_cells = [(p['x'], p['y']) for p in predictions if p['predicted_label'] == 0]

        # 绘制正常细胞（蓝色点）
        for x, y in normal_cells:
            if 0 <= x < slide_width and 0 <= y < slide_height:
                cv2.circle(scatter_img, (int(x), int(y)), 2, (0, 0, 255), -1)  # 红色

        # 绘制肿瘤细胞（红色点）
        for x, y in tumor_cells:
            if 0 <= x < slide_width and 0 <= y < slide_height:
                cv2.circle(scatter_img, (int(x), int(y)), 3, (255, 0, 0), -1)  # 蓝色

        return scatter_img

    def save_visualization(self,
                         visualization: np.ndarray,
                         output_path: str,
                         quality: int = 95) -> bool:
        """
        保存可视化结果

        Args:
            visualization: 图像数组
            output_path: 输出路径
            quality: JPEG质量 (1-100)

        Returns:
            是否保存成功
        """
        try:
            # 确保目录存在
            import os
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # 根据扩展名选择保存格式
            if output_path.lower().endswith('.png'):
                success = cv2.imwrite(output_path, visualization)
            elif output_path.lower().endswith(('.jpg', '.jpeg')):
                success = cv2.imwrite(output_path, visualization, [cv2.IMWRITE_JPEG_QUALITY, quality])
            else:
                # 默认保存为PNG
                success = cv2.imwrite(output_path, visualization)

            if success:
                logger.info(f"Visualization saved to: {output_path}")
            else:
                logger.error(f"Failed to save visualization to: {output_path}")

            return success

        except Exception as e:
            logger.error(f"Error saving visualization: {e}")
            return False