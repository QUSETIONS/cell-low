#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM2 图像分割模块
封装SAM2 (Segment Anything Model 2)，提供统一的分割接口
支持点标注和框标注两种方式进行图像分割
"""

import torch
import numpy as np
from typing import List, Tuple, Optional, Dict, Union
import cv2
from pathlib import Path
import warnings
import sys
from dataclasses import dataclass

# 添加SAM2到Python路径
try:
    # 尝试不同的SAM2安装路径
    sam2_paths = [
        str(Path(__file__).parent.parent / "sam2"),
        "sam2",
    ]

    sam2_found = False
    for sam2_path in sam2_paths:
        if sam2_path not in sys.path:
            sys.path.insert(0, sam2_path)

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            from sam2.sam2_utils import reset_cfg
            sam2_found = True
            break
        except ImportError:
            continue

    if not sam2_found:
        warnings.warn("SAM2 not found. Using fallback segmentation method.")
        SAM2_AVAILABLE = False
    else:
        SAM2_AVAILABLE = True

except ImportError:
    warnings.warn("SAM2 dependencies not available. Using fallback segmentation method.")
    SAM2_AVAILABLE = False


@dataclass
class SegmentationResult:
    """分割结果数据类"""
    masks: np.ndarray  # 分割掩码 (H, W) 或 (num_masks, H, W)
    scores: np.ndarray  # 置信度分数
    bounding_boxes: np.ndarray  # 边界框 (num_boxes, 4) [x1, y1, x2, y2]
    input_points: Optional[np.ndarray] = None  # 输入点坐标
    input_boxes: Optional[np.ndarray] = None  # 输入框坐标
    logits: Optional[np.ndarray] = None  # 预测logits


class SAM2Segmenter:
    """SAM2分割器类"""

    def __init__(self,
                 model_path: Optional[str] = None,
                 model_type: str = "hiera_large",
                 device: str = "auto",
                 fallback_enabled: bool = True):
        """
        初始化SAM2分割器

        Args:
            model_path: 模型文件路径，如果为None则使用默认路径
            model_type: 模型类型 ("hiera_large", "hiera_base_plus")
            device: 设备 ("cuda", "cpu", "auto")
            fallback_enabled: 是否启用备用分割方法
        """
        self.model_type = model_type
        self.fallback_enabled = fallback_enabled
        self.device = self._determine_device(device)
        self.sam2_available = SAM2_AVAILABLE and self._check_model_files(model_path)

        if self.sam2_available:
            self._load_sam2_model(model_path)
        elif fallback_enabled:
            print("SAM2不可用，使用备用分割方法")
            self._init_fallback_methods()
        else:
            raise RuntimeError("SAM2不可用且备用方法被禁用")

    def _determine_device(self, device: str) -> str:
        """确定计算设备"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _check_model_files(self, model_path: Optional[str]) -> bool:
        """检查模型文件是否存在"""
        if model_path and Path(model_path).exists():
            return True

        # 检查默认模型路径
        models_dir = Path(__file__).parent.parent / "models"
        default_paths = {
            "hiera_large": models_dir / "sam2.1_hiera_large.pt",
            "hiera_base_plus": models_dir / "sam2.1_hiera_base_plus.pt"
        }

        if self.model_type in default_paths:
            return default_paths[self.model_type].exists()

        return False

    def _load_sam2_model(self, model_path: Optional[str]) -> None:
        """加载SAM2模型"""
        try:
            # 确定模型路径
            if model_path is None:
                models_dir = Path(__file__).parent.parent / "models"
                model_file = models_dir / f"sam2.1_{self.model_type}.pt"
            else:
                model_file = Path(model_path)

            if not model_file.exists():
                raise FileNotFoundError(f"模型文件不存在: {model_file}")

            # 配置SAM2
            sam2_cfg = {
                "model_type": self.model_type,
                "device": self.device,
            }

            # 构建模型
            self.predictor = build_sam2(sam2_cfg, str(model_file))
            self.sam2_model = self.predictor.model

            print(f"SAM2模型已加载: {model_file}")
            print(f"模型类型: {self.model_type}")
            print(f"设备: {self.device}")

        except Exception as e:
            print(f"SAM2模型加载失败: {e}")
            if self.fallback_enabled:
                print("回退到备用分割方法")
                self.sam2_available = False
                self._init_fallback_methods()
            else:
                raise

    def _init_fallback_methods(self) -> None:
        """初始化备用分割方法"""
        self.sam2_available = False

        # 使用OpenCV的GrabCut和形态学操作作为备用方法
        print("初始化备用分割方法 (OpenCV)")

    def segment_with_point(self,
                         image: np.ndarray,
                         points: List[Tuple[int, int]],
                         point_labels: Optional[List[int]] = None,
                         multimask_output: bool = True) -> SegmentationResult:
        """
        使用点标注进行分割

        Args:
            image: 输入图像 (H, W, 3) RGB格式
            points: 点坐标列表 [(x, y), ...]
            point_labels: 点标签列表 (1=前景, 0=背景)，默认全部为前景
            multimask_output: 是否输出多个掩码

        Returns:
            SegmentationResult对象
        """
        if point_labels is None:
            point_labels = [1] * len(points)

        if self.sam2_available:
            return self._segment_with_point_sam2(image, points, point_labels, multimask_output)
        else:
            return self._segment_with_point_fallback(image, points, point_labels)

    def _segment_with_point_sam2(self,
                               image: np.ndarray,
                               points: List[Tuple[int, int]],
                               point_labels: List[int],
                               multimask_output: bool) -> SegmentationResult:
        """使用SAM2进行点分割"""
        try:
            # 设置图像
            self.predictor.set_image(image)

            # 转换输入格式
            np_points = np.array(points)
            np_labels = np.array(point_labels)

            # 执行预测
            with torch.no_grad():
                masks, scores, logits = self.predictor.predict(
                    point_coords=np_points,
                    point_labels=np_labels,
                    multimask_output=multimask_output,
                )

            # 提取边界框
            bounding_boxes = self._extract_bounding_boxes(masks)

            return SegmentationResult(
                masks=masks,
                scores=scores,
                bounding_boxes=bounding_boxes,
                input_points=np_points,
                logits=logits
            )

        except Exception as e:
            print(f"SAM2点分割失败: {e}")
            if self.fallback_enabled:
                return self._segment_with_point_fallback(image, points, point_labels)
            else:
                raise

    def _segment_with_point_fallback(self,
                                   image: np.ndarray,
                                   points: List[Tuple[int, int]],
                                   point_labels: List[int]) -> SegmentationResult:
        """备用点分割方法"""
        try:
            # 使用种子填充和形态学操作
            height, width = image.shape[:2]

            # 创建掩码
            mask = np.zeros((height, width), dtype=np.uint8)

            # 处理每个点
            for (x, y), label in zip(points, point_labels):
                if 0 <= x < width and 0 <= y < height:
                    # 以点为中心创建种子区域
                    seed_y, seed_x = int(y), int(x)

                    # 转换为灰度图用于种子填充
                    if len(image.shape) == 3:
                        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                    else:
                        gray = image

                    # 种子填充
                    if label == 1:  # 前景点
                        # 使用颜色相似性进行区域生长
                        seed_color = gray[seed_y, seed_x]
                        tolerance = 30

                        for dy in range(-50, 51):
                            for dx in range(-50, 51):
                                ny, nx = seed_y + dy, seed_x + dx
                                if 0 <= ny < height and 0 <= nx < width:
                                    if abs(int(gray[ny, nx]) - int(seed_color)) <= tolerance:
                                        mask[ny, nx] = 255

            # 形态学操作改善掩码质量
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # 查找轮廓
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 创建多掩码
            masks = []
            bounding_boxes = []
            scores = []

            for contour in contours:
                # 过滤小区域
                area = cv2.contourArea(contour)
                if area > 100:  # 最小面积阈值
                    single_mask = np.zeros_like(mask)
                    cv2.drawContours(single_mask, [contour], -1, 255, -1)

                    masks.append(single_mask > 0)

                    # 计算边界框
                    x, y, w, h = cv2.boundingRect(contour)
                    bounding_boxes.append([x, y, x + w, y + h])

                    # 简单的置信度分数（基于区域大小）
                    score = min(area / 10000, 1.0)  # 归一化到[0,1]
                    scores.append(score)

            if not masks:
                # 如果没有找到有效区域，返回空结果
                return SegmentationResult(
                    masks=np.zeros((1, height, width), dtype=bool),
                    scores=np.array([0.0]),
                    bounding_boxes=np.array([[0, 0, width, height]]),
                    input_points=np.array(points)
                )

            return SegmentationResult(
                masks=np.array(masks),
                scores=np.array(scores),
                bounding_boxes=np.array(bounding_boxes),
                input_points=np.array(points)
            )

        except Exception as e:
            print(f"备用点分割失败: {e}")
            # 返回空结果
            height, width = image.shape[:2]
            return SegmentationResult(
                masks=np.zeros((1, height, width), dtype=bool),
                scores=np.array([0.0]),
                bounding_boxes=np.array([[0, 0, width, height]]),
                input_points=np.array(points)
            )

    def segment_with_box(self,
                        image: np.ndarray,
                        boxes: List[Tuple[int, int, int, int]],
                        multimask_output: bool = False) -> SegmentationResult:
        """
        使用边界框进行分割

        Args:
            image: 输入图像 (H, W, 3) RGB格式
            boxes: 边界框列表 [(x1, y1, x2, y2), ...]
            multimask_output: 是否输出多个掩码

        Returns:
            SegmentationResult对象
        """
        if self.sam2_available:
            return self._segment_with_box_sam2(image, boxes, multimask_output)
        else:
            return self._segment_with_box_fallback(image, boxes)

    def _segment_with_box_sam2(self,
                             image: np.ndarray,
                             boxes: List[Tuple[int, int, int, int]],
                             multimask_output: bool) -> SegmentationResult:
        """使用SAM2进行框分割"""
        try:
            # 设置图像
            self.predictor.set_image(image)

            # 转换输入格式
            np_boxes = np.array(boxes)

            # 执行预测
            with torch.no_grad():
                masks, scores, logits = self.predictor.predict(
                    box=np_boxes,
                    multimask_output=multimask_output,
                )

            # 提取边界框
            bounding_boxes = self._extract_bounding_boxes(masks)

            return SegmentationResult(
                masks=masks,
                scores=scores,
                bounding_boxes=bounding_boxes,
                input_boxes=np_boxes,
                logits=logits
            )

        except Exception as e:
            print(f"SAM2框分割失败: {e}")
            if self.fallback_enabled:
                return self._segment_with_box_fallback(image, boxes)
            else:
                raise

    def _segment_with_box_fallback(self,
                                 image: np.ndarray,
                                 boxes: List[Tuple[int, int, int, int]]) -> SegmentationResult:
        """备用框分割方法"""
        try:
            height, width = image.shape[:2]
            masks = []
            bounding_boxes = []
            scores = []

            for box in boxes:
                x1, y1, x2, y2 = box

                # 确保坐标在图像范围内
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                # 提取框内区域
                roi = image[y1:y2, x1:x2]

                # 转换为灰度图
                if len(roi.shape) == 3:
                    gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
                else:
                    gray_roi = roi

                # 使用Otsu阈值分割
                _, binary_roi = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                # 形态学操作
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                binary_roi = cv2.morphologyEx(binary_roi, cv2.MORPH_CLOSE, kernel)
                binary_roi = cv2.morphologyEx(binary_roi, cv2.MORPH_OPEN, kernel)

                # 创建全图掩码
                mask = np.zeros((height, width), dtype=np.uint8)
                mask[y1:y2, x1:x2] = binary_roi

                masks.append(mask > 0)
                bounding_boxes.append([x1, y1, x2, y2])

                # 计算置信度（基于前景像素比例）
                roi_area = (x2 - x1) * (y2 - y1)
                foreground_pixels = np.sum(binary_roi > 0)
                score = foreground_pixels / roi_area if roi_area > 0 else 0
                scores.append(min(score, 1.0))

            if not masks:
                return SegmentationResult(
                    masks=np.zeros((1, height, width), dtype=bool),
                    scores=np.array([0.0]),
                    bounding_boxes=np.array([[0, 0, width, height]]),
                    input_boxes=np.array(boxes)
                )

            return SegmentationResult(
                masks=np.array(masks),
                scores=np.array(scores),
                bounding_boxes=np.array(bounding_boxes),
                input_boxes=np.array(boxes)
            )

        except Exception as e:
            print(f"备用框分割失败: {e}")
            # 返回空结果
            height, width = image.shape[:2]
            return SegmentationResult(
                masks=np.zeros((1, height, width), dtype=bool),
                scores=np.array([0.0]),
                bounding_boxes=np.array([[0, 0, width, height]]),
                input_boxes=np.array(boxes)
            )

    def _extract_bounding_boxes(self, masks: np.ndarray) -> np.ndarray:
        """从掩码提取边界框"""
        if len(masks.shape) == 2:
            masks = masks[None, :, :]  # 添加批次维度

        bounding_boxes = []

        for i in range(masks.shape[0]):
            mask = masks[i]
            if np.any(mask):
                # 找到掩码的边界
                rows = np.any(mask, axis=1)
                cols = np.any(mask, axis=0)

                y_min, y_max = np.where(rows)[0][[0, -1]]
                x_min, x_max = np.where(cols)[0][[0, -1]]

                bounding_boxes.append([x_min, y_min, x_max, y_max])
            else:
                height, width = mask.shape
                bounding_boxes.append([0, 0, width, height])

        return np.array(bounding_boxes)

    def get_mask_center(self, mask: np.ndarray) -> Tuple[int, int]:
        """获取掩码的中心坐标"""
        rows, cols = np.where(mask)
        if len(rows) == 0:
            return (0, 0)

        center_y = int(np.mean(rows))
        center_x = int(np.mean(cols))

        return (center_x, center_y)

    def filter_masks_by_score(self,
                             result: SegmentationResult,
                             min_score: float = 0.5,
                             max_masks: Optional[int] = None) -> SegmentationResult:
        """根据置信度分数过滤掩码"""
        # 找到满足条件的掩码索引
        valid_indices = np.where(result.scores >= min_score)[0]

        if len(valid_indices) == 0:
            # 如果没有满足条件的，返回最高分的掩码
            best_idx = np.argmax(result.scores)
            valid_indices = [best_idx]

        # 限制掩码数量
        if max_masks and len(valid_indices) > max_masks:
            # 按分数排序，取前N个
            sorted_indices = valid_indices[np.argsort(result.scores[valid_indices])[::-1]]
            valid_indices = sorted_indices[:max_masks]

        # 过滤结果
        filtered_masks = result.masks[valid_indices]
        filtered_scores = result.scores[valid_indices]
        filtered_boxes = result.bounding_boxes[valid_indices]

        return SegmentationResult(
            masks=filtered_masks,
            scores=filtered_scores,
            bounding_boxes=filtered_boxes,
            input_points=result.input_points,
            input_boxes=result.input_boxes,
            logits=result.logits[valid_indices] if result.logits is not None else None
        )

    def visualize_result(self,
                        image: np.ndarray,
                        result: SegmentationResult,
                        alpha: float = 0.5,
                        colors: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
        """可视化分割结果"""
        if colors is None:
            # 生成随机颜色
            colors = [
                (255, 0, 0),    # 红色
                (0, 255, 0),    # 绿色
                (0, 0, 255),    # 蓝色
                (255, 255, 0),  # 黄色
                (255, 0, 255),  # 紫色
                (0, 255, 255),  # 青色
            ]

        vis_image = image.copy()

        # 绘制掩码
        for i, (mask, score) in enumerate(zip(result.masks, result.scores)):
            if np.any(mask):
                color = colors[i % len(colors)]
                # 创建彩色掩码
                colored_mask = np.zeros_like(image)
                colored_mask[mask] = color

                # 叠加掩码
                cv2.addWeighted(vis_image, 1-alpha, colored_mask, alpha, 0, vis_image)

                # 绘制边界框
                x1, y1, x2, y2 = result.bounding_boxes[i]
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

                # 绘制置信度分数
                text = f"{score:.2f}"
                cv2.putText(vis_image, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 绘制输入点
        if result.input_points is not None:
            for point in result.input_points:
                x, y = point.astype(int)
                cv2.circle(vis_image, (x, y), 5, (0, 0, 0), -1)
                cv2.circle(vis_image, (x, y), 3, (255, 255, 255), -1)

        return vis_image

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            "sam2_available": self.sam2_available,
            "model_type": self.model_type if self.sam2_available else "fallback",
            "device": self.device,
            "fallback_enabled": self.fallback_enabled
        }


# 便捷函数
def create_segmenter(model_path: Optional[str] = None,
                    model_type: str = "hiera_large",
                    device: str = "auto") -> SAM2Segmenter:
    """
    创建分割器实例

    Args:
        model_path: 模型文件路径
        model_type: 模型类型
        device: 计算设备

    Returns:
        SAM2Segmenter实例
    """
    return SAM2Segmenter(
        model_path=model_path,
        model_type=model_type,
        device=device,
        fallback_enabled=True
    )


# 示例使用
if __name__ == "__main__":
    print("SAM2分割模块示例")

    # 创建测试图像
    image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

    # 添加一些几何形状
    cv2.rectangle(image, (100, 100), (200, 200), (255, 0, 0), -1)
    cv2.circle(image, (300, 300), 50, (0, 255, 0), -1)

    try:
        # 创建分割器
        segmenter = create_segmenter()

        print(f"分割器信息: {segmenter.get_model_info()}")

        # 测试点分割
        points = [(150, 150), (300, 300)]
        result = segmenter.segment_with_point(image, points)

        print(f"点分割结果: {len(result.masks)} 个掩码")
        print(f"置信度分数: {result.scores}")

        # 测试框分割
        boxes = [(100, 100, 200, 200), (250, 250, 350, 350)]
        box_result = segmenter.segment_with_box(image, boxes)

        print(f"框分割结果: {len(box_result.masks)} 个掩码")

        # 可视化结果
        vis_image = segmenter.visualize_result(image, result)
        print(f"可视化图像尺寸: {vis_image.shape}")

    except Exception as e:
        print(f"分割模块测试失败: {e}")