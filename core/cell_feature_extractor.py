#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
细胞特征提取器 - Human-in-the-Loop病理分析工作流的核心组件

功能：为每个细胞提取64x64图像并生成ResNet18特征向量作为'身份证'
作用：实现"标注一个，教会一片"的Active Learning的基础设施

技术原理：
1. 以每个细胞(x,y)为中心，切出64x64的小图
2. 喂给ResNet18(去掉最后分类层)
3. 得到512维的特征向量作为细胞的"身份证"
4. 即使细胞在空间上离得很远，只要长得像(特征向量距离近)，模型就能认出它们是同一类
"""

import os
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import pickle
from datetime import datetime

# 第三方库
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    from torchvision.models import resnet18, ResNet18_Weights
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# 配置日志
logger = logging.getLogger(__name__)


class CellFeatureExtractor:
    """细胞特征提取器 - 为每个细胞生成唯一的特征向量身份证"""

    def __init__(self,
                 patch_size: int = 64,
                 device: str = 'auto',
                 model_path: Optional[str] = None,
                 cache_dir: Optional[str] = None):
        """
        初始化特征提取器

        Args:
            patch_size: 细胞图像块大小 (默认64x64)
            device: 计算设备 ('cpu', 'cuda', 'auto')
            model_path: 预训练模型路径
            cache_dir: 特征缓存目录
        """
        self.patch_size = patch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.device = self._setup_device(device)
        self.model = None
        self.transform = None

        # 特征缓存：{cell_id: feature_vector}
        self.feature_cache = {}

        # 统计信息
        self.extraction_count = 0
        self.cache_hit_count = 0

        logger.info(f"CellFeatureExtractor初始化: patch_size={patch_size}, device={self.device}")

        # 初始化模型
        self._load_model(model_path)
        self._setup_transforms()

    def _setup_device(self, device: str) -> str:
        """设置计算设备"""
        if not TORCH_AVAILABLE:
            logger.warning("PyTorch不可用，使用CPU模式")
            return 'cpu'

        if device == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
                logger.info(f"自动检测到GPU: {torch.cuda.get_device_name()}")
            else:
                device = 'cpu'
                logger.info("未检测到GPU，使用CPU")

        return device

    def _load_model(self, model_path: Optional[str] = None):
        """加载ResNet18特征提取模型"""
        try:
            if not TORCH_AVAILABLE:
                raise ImportError("PyTorch不可用")

            # 加载预训练的ResNet18
            if model_path and os.path.exists(model_path):
                logger.info(f"加载自定义模型: {model_path}")
                self.model = torch.load(model_path, map_location=self.device)
            else:
                logger.info("加载ImageNet预训练ResNet18")
                weights = ResNet18_Weights.DEFAULT
                self.model = resnet18(weights=weights)

            # 移除最后的分类层，只保留特征提取部分
            self.model = nn.Sequential(*list(self.model.children())[:-1])
            self.model.eval()
            self.model.to(self.device)

            logger.info("ResNet18特征提取模型加载成功")

        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            self.model = None

    def _setup_transforms(self):
        """设置图像预处理变换"""
        if not TORCH_AVAILABLE or not PIL_AVAILABLE:
            logger.warning("PyTorch或PIL不可用，特征提取功能受限")
            self.transform = None
            return

        # ImageNet标准化参数
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        self.transform = transforms.Compose([
            transforms.Resize((self.patch_size, self.patch_size)),
            transforms.ToTensor(),
            normalize
        ])

        logger.info(f"图像预处理变换设置完成: {self.patch_size}x{self.patch_size}")

    def extract_patch(self, image: np.ndarray, center_x: float, center_y: float) -> Optional[np.ndarray]:
        """
        从大图像中提取细胞的小图像块

        Args:
            image: 原始大图像 (H, W, C)
            center_x: 细胞中心X坐标
            center_y: 细胞中心Y坐标

        Returns:
            64x64的细胞图像块，如果无法提取返回None
        """
        try:
            if image is None or len(image.shape) < 2:
                return None

            h, w = image.shape[:2]
            half_size = self.patch_size // 2

            # 计算提取区域的边界
            x1 = max(0, int(center_x - half_size))
            y1 = max(0, int(center_y - half_size))
            x2 = min(w, int(center_x + half_size))
            y2 = min(h, int(center_y + half_size))

            # 提取图像块
            patch = image[y1:y2, x1:x2]

            # 如果提取的图像块小于目标尺寸，进行填充
            if patch.shape[0] < self.patch_size or patch.shape[1] < self.patch_size:
                # 创建黑色背景
                full_patch = np.zeros((self.patch_size, self.patch_size, 3), dtype=image.dtype)

                # 计算粘贴位置
                offset_y = (self.patch_size - patch.shape[0]) // 2
                offset_x = (self.patch_size - patch.shape[1]) // 2

                # 粘贴图像块
                full_patch[offset_y:offset_y + patch.shape[0],
                          offset_x:offset_x + patch.shape[1]] = patch

                patch = full_patch

            return patch

        except Exception as e:
            logger.error(f"图像块提取失败: {str(e)}")
            return None

    def extract_features(self, image: np.ndarray, center_x: float, center_y: float,
                        cell_id: Optional[str] = None) -> Optional[np.ndarray]:
        """
        提取细胞的特征向量

        Args:
            image: 原始图像
            center_x: 细胞中心X坐标
            center_y: 细胞中心Y坐标
            cell_id: 细胞唯一标识

        Returns:
            512维特征向量，失败返回None
        """
        # 检查缓存
        if cell_id and cell_id in self.feature_cache:
            self.cache_hit_count += 1
            return self.feature_cache[cell_id]

        # 检查模型可用性
        if self.model is None:
            logger.warning("特征提取模型未加载")
            return None

        try:
            # 提取图像块
            patch = self.extract_patch(image, center_x, center_y)
            if patch is None:
                return None

            # 转换为PIL图像
            if not PIL_AVAILABLE:
                logger.warning("PIL不可用，无法进行特征提取")
                return None

            # 确保图像是RGB格式
            if len(patch.shape) == 3 and patch.shape[2] == 3:
                patch_rgb = patch
            elif len(patch.shape) == 2:
                patch_rgb = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB) if CV2_AVAILABLE else np.stack([patch]*3, axis=-1)
            else:
                patch_rgb = patch

            pil_image = Image.fromarray(patch_rgb.astype(np.uint8))

            # 应用预处理变换
            if self.transform:
                input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            else:
                # 简单的预处理
                input_tensor = torch.from_numpy(patch_rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
                input_tensor = input_tensor.to(self.device)

            # 提取特征
            with torch.no_grad():
                features = self.model(input_tensor)
                features = features.squeeze().cpu().numpy()

            # 确保特征向量是512维
            if features.ndim == 1:
                feature_vector = features
            else:
                feature_vector = features.flatten()

            # 缓存特征
            if cell_id:
                self.feature_cache[cell_id] = feature_vector

            self.extraction_count += 1

            # 定期记录统计信息
            if self.extraction_count % 100 == 0:
                cache_hit_rate = (self.cache_hit_count / max(1, self.extraction_count)) * 100
                logger.info(f"特征提取统计: 总计={self.extraction_count}, 缓存命中率={cache_hit_rate:.1f}%")

            return feature_vector

        except Exception as e:
            logger.error(f"特征提取失败: {str(e)}")
            return None

    def batch_extract_features(self, cells: List[Dict[str, Any]],
                              image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        批量提取细胞特征

        Args:
            cells: 细胞列表，每个细胞包含'x', 'y', 'id'字段
            image: 原始图像

        Returns:
            特征字典 {cell_id: feature_vector}
        """
        features = {}

        for cell in cells:
            cell_id = cell.get('id')
            center_x = cell.get('x', 0)
            center_y = cell.get('y', 0)

            if cell_id:
                feature_vector = self.extract_features(image, center_x, center_y, cell_id)
                if feature_vector is not None:
                    features[cell_id] = feature_vector

        logger.info(f"批量特征提取完成: {len(features)}/{len(cells)} 个细胞")
        return features

    def save_cache(self, filepath: Optional[str] = None):
        """保存特征缓存到文件"""
        if not self.feature_cache:
            logger.info("特征缓存为空，跳过保存")
            return

        if filepath is None:
            if self.cache_dir:
                filepath = self.cache_dir / f"features_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            else:
                filepath = f"features_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"

        try:
            with open(filepath, 'wb') as f:
                pickle.dump(self.feature_cache, f)

            logger.info(f"特征缓存已保存: {filepath} ({len(self.feature_cache)} 个特征)")

        except Exception as e:
            logger.error(f"特征缓存保存失败: {str(e)}")

    def load_cache(self, filepath: str):
        """从文件加载特征缓存"""
        try:
            with open(filepath, 'rb') as f:
                loaded_cache = pickle.load(f)

            self.feature_cache.update(loaded_cache)
            logger.info(f"特征缓存已加载: {filepath} (+{len(loaded_cache)} 个特征)")

        except Exception as e:
            logger.error(f"特征缓存加载失败: {str(e)}")

    def compute_similarity(self, feature1: np.ndarray, feature2: np.ndarray) -> float:
        """
        计算两个特征向量之间的相似度

        Args:
            feature1, feature2: 特征向量

        Returns:
            相似度分数 (0-1，越高越相似)
        """
        try:
            # 使用余弦相似度
            dot_product = np.dot(feature1, feature2)
            norm1 = np.linalg.norm(feature1)
            norm2 = np.linalg.norm(feature2)

            if norm1 == 0 or norm2 == 0:
                return 0.0

            similarity = dot_product / (norm1 * norm2)
            return float(similarity)

        except Exception as e:
            logger.error(f"相似度计算失败: {str(e)}")
            return 0.0

    def find_similar_cells(self, target_feature: np.ndarray,
                          threshold: float = 0.8) -> List[Tuple[str, float]]:
        """
        查找相似的细胞

        Args:
            target_feature: 目标特征向量
            threshold: 相似度阈值

        Returns:
            相似细胞列表 [(cell_id, similarity), ...]
        """
        similar_cells = []

        for cell_id, cached_feature in self.feature_cache.items():
            similarity = self.compute_similarity(target_feature, cached_feature)
            if similarity >= threshold:
                similar_cells.append((cell_id, similarity))

        # 按相似度降序排序
        similar_cells.sort(key=lambda x: x[1], reverse=True)

        return similar_cells

    def get_statistics(self) -> Dict[str, Any]:
        """获取特征提取器统计信息"""
        cache_hit_rate = (self.cache_hit_count / max(1, self.extraction_count)) * 100

        return {
            'extraction_count': self.extraction_count,
            'cache_hit_count': self.cache_hit_count,
            'cache_hit_rate': cache_hit_rate,
            'cached_features': len(self.feature_cache),
            'device': self.device,
            'model_loaded': self.model is not None,
            'patch_size': self.patch_size
        }


# 便捷函数
def create_feature_extractor(**kwargs) -> CellFeatureExtractor:
    """创建特征提取器的便捷函数"""
    return CellFeatureExtractor(**kwargs)


def extract_cell_features(image: np.ndarray, cells: List[Dict[str, Any]],
                         **kwargs) -> Dict[str, np.ndarray]:
    """
    便捷的批量特征提取函数

    Args:
        image: 原始图像
        cells: 细胞列表
        **kwargs: 传递给CellFeatureExtractor的参数

    Returns:
        特征字典
    """
    extractor = CellFeatureExtractor(**kwargs)
    return extractor.batch_extract_features(cells, image)