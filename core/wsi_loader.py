#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WSI (Whole Slide Image) 加载器
支持 .svs, .tiff 格式的全切片图像加载，实现高效的Patch切块读取
避免一次性加载整图导致内存溢出
"""

import os
import openslide
import numpy as np
from typing import Tuple, Optional, List, Union
import cv2
import warnings
from pathlib import Path


class WSILoader:
    """全切片图像加载器类"""

    def __init__(self, wsi_path: str):
        """
        初始化WSI加载器

        Args:
            wsi_path: WSI文件路径 (.svs, .tiff, .ndpi, .mrxs等)
        """
        self.wsi_path = wsi_path
        self.slide = None
        self._validate_file()
        self._load_slide()

    def _validate_file(self) -> None:
        """验证WSI文件是否存在且格式正确"""
        if not os.path.exists(self.wsi_path):
            raise FileNotFoundError(f"WSI文件不存在: {self.wsi_path}")

        valid_extensions = ['.svs', '.tiff', '.tif', '.ndpi', '.mrxs', '.scn']
        file_ext = Path(self.wsi_path).suffix.lower()

        if file_ext not in valid_extensions:
            warnings.warn(f"文件扩展名 {file_ext} 可能不受支持，支持的格式: {valid_extensions}")

    def _load_slide(self) -> None:
        """加载WSI文件"""
        try:
            self.slide = openslide.OpenSlide(self.wsi_path)
            print(f"成功加载WSI文件: {os.path.basename(self.wsi_path)}")
            print(f"图像尺寸: {self.slide.dimensions}")
            print(f"可用级别: {self.slide.level_count}")
        except Exception as e:
            raise RuntimeError(f"无法打开WSI文件 {self.wsi_path}: {str(e)}")

    def get_dimensions(self, level: int = 0) -> Tuple[int, int]:
        """
        获取指定级别的图像尺寸

        Args:
            level: 金字塔级别 (0=最高分辨率)

        Returns:
            (width, height) 元组
        """
        if not self.slide:
            raise RuntimeError("WSI文件未加载")

        if level >= self.slide.level_count:
            raise ValueError(f"级别 {level} 超出范围 (0-{self.slide.level_count-1})")

        return self.slide.level_dimensions[level]

    def get_downsample_factor(self, level: int) -> int:
        """
        获取指定级别的下采样因子

        Args:
            level: 金字塔级别

        Returns:
            下采样因子
        """
        if not self.slide:
            raise RuntimeError("WSI文件未加载")

        return int(self.slide.level_downsamples[level])

    def read_region(self,
                   location: Tuple[int, int],
                   level: int,
                   size: Tuple[int, int]) -> np.ndarray:
        """
        读取指定区域

        Args:
            location: 左上角坐标 (x, y) 在级别0坐标系中
            level: 金字塔级别
            size: 读取区域的尺寸 (width, height)

        Returns:
            RGB格式的numpy数组 (height, width, 3)
        """
        if not self.slide:
            raise RuntimeError("WSI文件未加载")

        try:
            # OpenSlide返回的是RGBA格式的PIL图像
            pil_img = self.slide.read_region(location, level, size)

            # 转换为RGB numpy数组
            img_array = np.array(pil_img.convert('RGB'))

            return img_array

        except Exception as e:
            raise RuntimeError(f"读取区域失败: {str(e)}")

    def read_patch(self,
                  patch_x: int,
                  patch_y: int,
                  patch_size: Tuple[int, int] = (512, 512),
                  level: int = 0) -> np.ndarray:
        """
        读取指定位置的patch

        Args:
            patch_x: patch左上角x坐标 (级别0坐标系)
            patch_y: patch左上角y坐标 (级别0坐标系)
            patch_size: patch尺寸 (width, height)
            level: 金字塔级别

        Returns:
            RGB格式的numpy数组
        """
        return self.read_region((patch_x, patch_y), level, patch_size)

    def get_patches(self,
                   patch_size: Tuple[int, int] = (512, 512),
                   overlap: float = 0.0,
                   level: int = 0,
                   boundary: Optional[Tuple[int, int, int, int]] = None) -> List[Tuple[int, int]]:
        """
        获取所有patch的坐标列表

        Args:
            patch_size: patch尺寸 (width, height)
            overlap: 重叠率 (0.0-1.0)
            level: 金字塔级别
            boundary: 边界 (x_min, y_min, x_max, y_max)，None表示使用整个图像

        Returns:
            包含所有patch左上角坐标的列表 [(x, y), ...]
        """
        if not (0.0 <= overlap < 1.0):
            raise ValueError("重叠率必须在[0.0, 1.0)范围内")

        slide_w, slide_h = self.get_dimensions(level)

        if boundary:
            x_min, y_min, x_max, y_max = boundary
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(slide_w, x_max), min(slide_h, y_max)
        else:
            x_min, y_min = 0, 0
            x_max, y_max = slide_w, slide_h

        patch_w, patch_h = patch_size
        step_x = int(patch_w * (1 - overlap))
        step_y = int(patch_h * (1 - overlap))

        patches = []

        for y in range(y_min, y_max - patch_h + 1, step_y):
            for x in range(x_min, x_max - patch_w + 1, step_x):
                patches.append((x, y))

        return patches

    def read_patches_batch(self,
                          patch_coords: List[Tuple[int, int]],
                          patch_size: Tuple[int, int] = (512, 512),
                          level: int = 0) -> List[np.ndarray]:
        """
        批量读取多个patches

        Args:
            patch_coords: patch坐标列表 [(x, y), ...]
            patch_size: patch尺寸
            level: 金字塔级别

        Returns:
            patch图像数组列表
        """
        patches = []

        for x, y in patch_coords:
            try:
                patch = self.read_patch(x, y, patch_size, level)
                patches.append(patch)
            except Exception as e:
                warnings.warn(f"读取patch ({x}, {y}) 失败: {str(e)}")
                patches.append(None)

        return patches

    def get_thumbnail(self, max_size: Tuple[int, int] = (1024, 1024)) -> np.ndarray:
        """
        获取缩略图

        Args:
            max_size: 最大尺寸 (width, height)

        Returns:
            RGB格式的numpy数组
        """
        if not self.slide:
            raise RuntimeError("WSI文件未加载")

        try:
            pil_thumb = self.slide.get_thumbnail(max_size)
            return np.array(pil_thumb.convert('RGB'))
        except Exception as e:
            raise RuntimeError(f"获取缩略图失败: {str(e)}")

    def get_metadata(self) -> dict:
        """
        获取WSI元数据信息

        Returns:
            包含元数据的字典
        """
        if not self.slide:
            raise RuntimeError("WSI文件未加载")

        metadata = {}

        # 基本信息
        metadata['file_path'] = self.wsi_path
        metadata['file_name'] = os.path.basename(self.wsi_path)
        metadata['file_size'] = os.path.getsize(self.wsi_path)

        # 图像信息
        metadata['level_count'] = self.slide.level_count
        metadata['dimensions'] = self.slide.dimensions
        metadata['level_dimensions'] = self.slide.level_dimensions
        metadata['level_downsamples'] = self.slide.level_downsamples

        # 供应商信息
        metadata['vendor'] = self.slide.properties.get(openslide.PROPERTY_NAME_VENDOR, 'Unknown')
        metadata['mpp_x'] = self.slide.properties.get(openslide.PROPERTY_NAME_MPP_X, 'Unknown')
        metadata['mpp_y'] = self.slide.properties.get(openslide.PROPERTY_NAME_MPP_Y, 'Unknown')

        # 其他属性
        metadata['all_properties'] = dict(self.slide.properties)

        return metadata

    def is_tissue_region(self, image: np.ndarray, threshold: float = 0.1) -> bool:
        """
        判断图像是否包含组织区域

        Args:
            image: RGB图像数组
            threshold: 组织面积占比阈值

        Returns:
            是否为组织区域
        """
        # 转换为HSV空间
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        # 提取亮度通道
        _, _, v = cv2.split(hsv)

        # 设置阈值检测组织区域（排除白色背景）
        tissue_mask = v < 200

        tissue_ratio = np.sum(tissue_mask) / tissue_mask.size

        return tissue_ratio > threshold

    def get_tissue_patches(self,
                          patch_size: Tuple[int, int] = (512, 512),
                          overlap: float = 0.0,
                          level: int = 0,
                          tissue_threshold: float = 0.1,
                          boundary: Optional[Tuple[int, int, int, int]] = None) -> List[Tuple[int, int, np.ndarray]]:
        """
        获取包含组织的patches

        Args:
            patch_size: patch尺寸
            overlap: 重叠率
            level: 金字塔级别
            tissue_threshold: 组织区域阈值
            boundary: 边界

        Returns:
            包含(坐标, 图像)的列表 [(x, y, patch_img), ...]
        """
        # 获取所有可能的patch坐标
        all_patches = self.get_patches(patch_size, overlap, level, boundary)

        tissue_patches = []

        for i, (x, y) in enumerate(all_patches):
            try:
                # 读取patch
                patch_img = self.read_patch(x, y, patch_size, level)

                # 检查是否包含组织
                if self.is_tissue_region(patch_img, tissue_threshold):
                    tissue_patches.append((x, y, patch_img))

                # 进度显示
                if (i + 1) % 100 == 0:
                    print(f"已处理 {i + 1}/{len(all_patches)} 个patches")

            except Exception as e:
                warnings.warn(f"处理patch ({x}, {y}) 失败: {str(e)}")

        print(f"总共找到 {len(tissue_patches)}/{len(all_patches)} 个组织patches")

        return tissue_patches

    def close(self) -> None:
        """关闭WSI文件"""
        if self.slide:
            self.slide.close()
            self.slide = None

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()

    def __del__(self):
        """析构函数"""
        self.close()


def load_wsi(wsi_path: str) -> WSILoader:
    """
    便捷函数：加载WSI文件

    Args:
        wsi_path: WSI文件路径

    Returns:
        WSILoader实例
    """
    return WSILoader(wsi_path)


# 示例使用代码
if __name__ == "__main__":
    # 示例用法
    wsi_path = "example.svs"  # 替换为实际的WSI文件路径

    if os.path.exists(wsi_path):
        # 使用上下文管理器自动处理资源
        with load_wsi(wsi_path) as wsi:
            # 获取元数据
            metadata = wsi.get_metadata()
            print("WSI元数据:", metadata)

            # 获取缩略图
            thumbnail = wsi.get_thumbnail((1024, 1024))
            print(f"缩略图尺寸: {thumbnail.shape}")

            # 读取单个patch
            patch = wsi.read_patch(1000, 1000, (512, 512))
            print(f"Patch尺寸: {patch.shape}")

            # 获取组织patches
            tissue_patches = wsi.get_tissue_patches(
                patch_size=(512, 512),
                overlap=0.1,
                tissue_threshold=0.1
            )
            print(f"找到 {len(tissue_patches)} 个组织patches")
    else:
        print(f"示例文件 {wsi_path} 不存在")