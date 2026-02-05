#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像相似性检索模块
使用ResNet50和DINOv2提取图像块特征，实现相似区域检索
支持"标一识百"功能：给定用户标注区域，返回所有相似度>阈值的区域坐标
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models.feature_extraction import create_feature_extractor
import numpy as np
from typing import List, Tuple, Dict, Optional, Union
import cv2
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import faiss
from pathlib import Path
import warnings
from dataclasses import dataclass
import pickle
import time

# 检查DINOv2可用性
try:
    from transformers import AutoImageProcessor, AutoModel
    DINOV2_AVAILABLE = True
except ImportError:
    warnings.warn("transformers库未安装，DINOv2功能不可用")
    DINOV2_AVAILABLE = False


@dataclass
class SimilarityResult:
    """相似性搜索结果"""
    coordinates: List[Tuple[int, int]]  # 相似区域坐标列表
    similarities: List[float]  # 相似度分数列表
    patch_features: Optional[np.ndarray] = None  # patch特征
    query_feature: Optional[np.ndarray] = None  # 查询特征
    processing_time: Optional[float] = None  # 处理时间


@dataclass
class PatchInfo:
    """图像块信息"""
    coordinate: Tuple[int, int]  # 坐标 (x, y)
    patch: np.ndarray  # 图像块数据
    feature: np.ndarray  # 特征向量
    mask: Optional[np.ndarray] = None  # 分割掩码


class FeatureExtractor:
    """特征提取器基类"""

    def __init__(self, device: str = "auto"):
        self.device = self._determine_device(device)

    def _determine_device(self, device: str) -> str:
        """确定计算设备"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def extract(self, patches: List[np.ndarray]) -> np.ndarray:
        """提取图像块特征"""
        raise NotImplementedError


class ResNet50Extractor(FeatureExtractor):
    """基于ResNet50的特征提取器"""

    def __init__(self, device: str = "auto", layer_name: str = "avgpool"):
        super().__init__(device)
        self.layer_name = layer_name
        self._load_model()
        self._setup_transforms()

    def _load_model(self):
        """加载ResNet50模型"""
        try:
            # 加载预训练的ResNet50
            self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

            # 创建特征提取器，提取指定层的特征
            self.feature_extractor = create_feature_extractor(
                self.model,
                return_nodes={self.layer_name: "features"}
            )

            # 移除最后的分类层
            self.model = nn.Sequential(*list(self.model.children())[:-1])

            # 设置为评估模式
            self.model.eval()
            self.feature_extractor.eval()

            # 移动到指定设备
            self.model.to(self.device)
            self.feature_extractor.to(self.device)

            print(f"ResNet50特征提取器已加载，设备: {self.device}")

        except Exception as e:
            raise RuntimeError(f"ResNet50模型加载失败: {e}")

    def _setup_transforms(self):
        """设置图像预处理"""
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract(self, patches: List[np.ndarray]) -> np.ndarray:
        """提取图像块特征"""
        if not patches:
            return np.array([])

        features = []

        # 批量处理以提高效率
        batch_size = 32
        with torch.no_grad():
            for i in range(0, len(patches), batch_size):
                batch_patches = patches[i:i + batch_size]

                # 预处理图像
                batch_tensors = []
                for patch in batch_patches:
                    # 确保图像是3通道的
                    if len(patch.shape) == 2:
                        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
                    elif patch.shape[2] == 4:
                        patch = cv2.cvtColor(patch, cv2.COLOR_RGBA2RGB)

                    tensor = self.transform(patch)
                    batch_tensors.append(tensor)

                # 创建批次张量
                batch_tensor = torch.stack(batch_tensors).to(self.device)

                # 提取特征
                batch_features = self.feature_extractor(batch_tensor)["features"]
                batch_features = batch_features.view(batch_features.size(0), -1)

                # 转换为numpy并标准化
                batch_features = batch_features.cpu().numpy()
                batch_features = normalize(batch_features, norm='l2')

                features.append(batch_features)

        # 合并所有批次的特征
        all_features = np.vstack(features) if features else np.array([])

        return all_features


class DINOv2Extractor(FeatureExtractor):
    """基于DINOv2的特征提取器"""

    def __init__(self, device: str = "auto", model_name: str = "facebook/dinov2-base"):
        if not DINOV2_AVAILABLE:
            raise ImportError("DINOv2需要transformers库，请安装: pip install transformers")

        super().__init__(device)
        self.model_name = model_name
        self._load_model()
        self._setup_transforms()

    def _load_model(self):
        """加载DINOv2模型"""
        try:
            self.processor = AutoImageProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()
            self.model.to(self.device)

            print(f"DINOv2模型已加载: {self.model_name}")
            print(f"设备: {self.device}")

        except Exception as e:
            raise RuntimeError(f"DINOv2模型加载失败: {e}")

    def _setup_transforms(self):
        """设置图像预处理"""
        # DINOv2的预处理在processor中
        pass

    def extract(self, patches: List[np.ndarray]) -> np.ndarray:
        """提取图像块特征"""
        if not patches:
            return np.array([])

        features = []

        # 批量处理
        batch_size = 16  # DINOv2内存占用较大，使用较小的批次
        with torch.no_grad():
            for i in range(0, len(patches), batch_size):
                batch_patches = patches[i:i + batch_size]

                # 预处理图像
                # 确保图像格式正确
                processed_patches = []
                for patch in batch_patches:
                    if len(patch.shape) == 2:
                        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
                    elif patch.shape[2] == 4:
                        patch = cv2.cvtColor(patch, cv2.COLOR_RGBA2RGB)

                    processed_patches.append(patch)

                # 使用processor预处理
                inputs = self.processor(processed_patches, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # 提取特征
                outputs = self.model(**inputs)
                # 使用[CLS] token的特征
                batch_features = outputs.last_hidden_state[:, 0]  # [batch_size, feature_dim]

                # 转换为numpy并标准化
                batch_features = batch_features.cpu().numpy()
                batch_features = normalize(batch_features, norm='l2')

                features.append(batch_features)

        # 合并所有批次的特征
        all_features = np.vstack(features) if features else np.array([])

        return all_features


class SimilaritySearcher:
    """相似性搜索器"""

    def __init__(self,
                 extractor_type: str = "resnet50",
                 device: str = "auto",
                 similarity_threshold: float = 0.7,
                 max_results: int = 100):
        """
        初始化相似性搜索器

        Args:
            extractor_type: 特征提取器类型 ("resnet50", "dinov2")
            device: 计算设备
            similarity_threshold: 相似度阈值
            max_results: 最大返回结果数
        """
        self.extractor_type = extractor_type
        self.device = device
        self.similarity_threshold = similarity_threshold
        self.max_results = max_results

        # 初始化特征提取器
        self._init_extractor()

        # 初始化FAISS索引
        self.index = None
        self.patch_coordinates = []
        self.is_index_built = False

    def _init_extractor(self):
        """初始化特征提取器"""
        if self.extractor_type == "resnet50":
            self.extractor = ResNet50Extractor(self.device)
        elif self.extractor_type == "dinov2":
            if not DINOV2_AVAILABLE:
                warnings.warn("DINOv2不可用，回退到ResNet50")
                self.extractor_type = "resnet50"
                self.extractor = ResNet50Extractor(self.device)
            else:
                self.extractor = DINOv2Extractor(self.device)
        else:
            raise ValueError(f"不支持的提取器类型: {self.extractor_type}")

    def build_index(self, patches: List[PatchInfo]):
        """
        构建搜索索引

        Args:
            patches: 图像块信息列表
        """
        if not patches:
            warnings.warn("没有提供图像块，无法构建索引")
            return

        print(f"构建相似性搜索索引，图像块数量: {len(patches)}")
        start_time = time.time()

        # 提取特征
        patch_images = [patch.patch for patch in patches]
        features = self.extractor.extract(patch_images)

        if len(features) == 0:
            warnings.warn("特征提取失败，无法构建索引")
            return

        # 创建FAISS索引
        feature_dim = features.shape[1]
        self.index = faiss.IndexFlatIP(feature_dim)  # 内积索引（L2标准化的余弦相似度）

        # 添加特征到索引
        self.index.add(features.astype('float32'))

        # 存储坐标信息
        self.patch_coordinates = [patch.coordinate for patch in patches]

        # 标记索引已构建
        self.is_index_built = True

        build_time = time.time() - start_time
        print(f"索引构建完成，耗时: {build_time:.2f}秒")

    def search_similar(self,
                      query_patch: np.ndarray,
                      query_mask: Optional[np.ndarray] = None,
                      k: Optional[int] = None) -> SimilarityResult:
        """
        搜索相似图像块

        Args:
            query_patch: 查询图像块
            query_mask: 查询区域的掩码（可选）
            k: 返回的最相似结果数量

        Returns:
            相似性搜索结果
        """
        if not self.is_index_built:
            raise RuntimeError("索引未构建，请先调用build_index()")

        if k is None:
            k = self.max_results

        start_time = time.time()

        # 提取查询特征
        query_patches = [query_patch]
        query_features = self.extractor.extract(query_patches)

        if len(query_features) == 0:
            return SimilarityResult(coordinates=[], similarities=[])

        query_feature = query_features[0]

        # 搜索相似项
        similarities, indices = self.index.search(
            query_feature.reshape(1, -1).astype('float32'),
            min(k + 1, len(self.patch_coordinates))  # +1因为可能包含自己
        )

        # 处理搜索结果
        results = []
        result_similarities = []

        for similarity, idx in zip(similarities[0], indices[0]):
            if idx == -1:  # FAITS返回-1表示无效索引
                continue

            # 排除查询块本身（如果它在索引中）
            if self._is_same_patch(query_patch, idx):
                continue

            if similarity >= self.similarity_threshold:
                coordinate = self.patch_coordinates[idx]
                results.append(coordinate)
                result_similarities.append(float(similarity))

            if len(results) >= k:
                break

        processing_time = time.time() - start_time

        return SimilarityResult(
            coordinates=results,
            similarities=result_similarities,
            query_feature=query_feature,
            processing_time=processing_time
        )

    def _is_same_patch(self, query_patch: np.ndarray, idx: int) -> bool:
        """检查是否为同一个图像块"""
        # 这是一个简化的实现，实际中可能需要更精确的比较
        return False  # 暂时假设不是同一个块

    def save_index(self, file_path: str):
        """保存索引到文件"""
        if not self.is_index_built:
            warnings.warn("索引未构建，无法保存")
            return

        try:
            # 保存FAISS索引
            index_path = Path(file_path).with_suffix('.index')
            faiss.write_index(self.index, str(index_path))

            # 保存元数据
            metadata = {
                'patch_coordinates': self.patch_coordinates,
                'extractor_type': self.extractor_type,
                'similarity_threshold': self.similarity_threshold,
                'max_results': self.max_results
            }

            metadata_path = Path(file_path).with_suffix('.pkl')
            with open(metadata_path, 'wb') as f:
                pickle.dump(metadata, f)

            print(f"索引已保存到: {index_path}")

        except Exception as e:
            print(f"索引保存失败: {e}")

    def load_index(self, file_path: str):
        """从文件加载索引"""
        try:
            # 加载FAISS索引
            index_path = Path(file_path).with_suffix('.index')
            if not index_path.exists():
                raise FileNotFoundError(f"索引文件不存在: {index_path}")

            self.index = faiss.read_index(str(index_path))

            # 加载元数据
            metadata_path = Path(file_path).with_suffix('.pkl')
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)

            self.patch_coordinates = metadata['patch_coordinates']
            self.extractor_type = metadata['extractor_type']
            self.similarity_threshold = metadata['similarity_threshold']
            self.max_results = metadata['max_results']

            # 重新初始化特征提取器
            self._init_extractor()

            self.is_index_built = True
            print(f"索引已加载: {index_path}")

        except Exception as e:
            print(f"索引加载失败: {e}")

    def get_info(self) -> Dict:
        """获取搜索器信息"""
        return {
            "extractor_type": self.extractor_type,
            "device": self.device,
            "similarity_threshold": self.similarity_threshold,
            "max_results": self.max_results,
            "is_index_built": self.is_index_built,
            "index_size": len(self.patch_coordinates) if self.is_index_built else 0
        }


class RegionSimilarityFinder:
    """区域相似性查找器"""

    def __init__(self,
                 patch_size: Tuple[int, int] = (256, 256),
                 overlap: float = 0.5,
                 extractor_type: str = "resnet50",
                 similarity_threshold: float = 0.7,
                 device: str = "auto"):
        """
        初始化区域相似性查找器

        Args:
            patch_size: 图像块尺寸
            overlap: 重叠率
            extractor_type: 特征提取器类型
            similarity_threshold: 相似度阈值
            device: 计算设备
        """
        self.patch_size = patch_size
        self.overlap = overlap
        self.extractor_type = extractor_type
        self.similarity_threshold = similarity_threshold
        self.device = device

        # 初始化搜索器
        self.searcher = SimilaritySearcher(
            extractor_type=extractor_type,
            device=device,
            similarity_threshold=similarity_threshold
        )

    def extract_patches_from_image(self,
                                  image: np.ndarray,
                                  mask: Optional[np.ndarray] = None) -> List[PatchInfo]:
        """
        从图像中提取图像块

        Args:
            image: 输入图像
            mask: 可选掩码，只提取掩码内的图像块

        Returns:
            图像块信息列表
        """
        height, width = image.shape[:2]
        patch_w, patch_h = self.patch_size

        # 计算步长
        step_x = int(patch_w * (1 - self.overlap))
        step_y = int(patch_h * (1 - self.overlap))

        patches = []

        for y in range(0, height - patch_h + 1, step_y):
            for x in range(0, width - patch_w + 1, step_x):
                # 检查是否在掩码内（如果提供了掩码）
                if mask is not None:
                    patch_mask = mask[y:y+patch_h, x:x+patch_w]
                    if np.sum(patch_mask) < (patch_w * patch_h * 0.1):  # 至少10%在掩码内
                        continue

                # 提取图像块
                patch = image[y:y+patch_h, x:x+patch_w]
                patch_mask = mask[y:y+patch_h, x:x+patch_w] if mask is not None else None

                patch_info = PatchInfo(
                    coordinate=(x, y),
                    patch=patch,
                    feature=None,  # 稍后提取
                    mask=patch_mask
                )
                patches.append(patch_info)

        print(f"从图像中提取了 {len(patches)} 个图像块")
        return patches

    def build_similarity_index(self,
                             image: np.ndarray,
                             mask: Optional[np.ndarray] = None):
        """
        构建图像的相似性索引

        Args:
            image: 输入图像
            mask: 可选掩码
        """
        print("构建图像相似性索引...")

        # 提取图像块
        patches = self.extract_patches_from_image(image, mask)

        if not patches:
            warnings.warn("没有提取到有效的图像块")
            return

        # 构建搜索索引
        self.searcher.build_index(patches)

    def find_similar_regions(self,
                           query_region: np.ndarray,
                           query_mask: Optional[np.ndarray] = None,
                           max_results: int = 50) -> SimilarityResult:
        """
        查找与查询区域相似的图像区域

        Args:
            query_region: 查询区域图像
            query_mask: 查询区域掩码
            max_results: 最大返回结果数

        Returns:
            相似性搜索结果
        """
        if not self.searcher.is_index_built:
            raise RuntimeError("索引未构建，请先调用build_similarity_index()")

        # 调整查询区域尺寸以匹配索引中的图像块
        query_resized = cv2.resize(query_region, self.patch_size)

        # 搜索相似区域
        result = self.searcher.search_similar(
            query_patch=query_resized,
            query_mask=query_mask,
            k=max_results
        )

        return result

    def visualize_similar_regions(self,
                                image: np.ndarray,
                                result: SimilarityResult,
                                output_path: Optional[str] = None) -> np.ndarray:
        """
        可视化相似区域

        Args:
            image: 原始图像
            result: 搜索结果
            output_path: 输出路径（可选）

        Returns:
            可视化图像
        """
        vis_image = image.copy()

        # 绘制相似区域
        for i, (coordinate, similarity) in enumerate(zip(result.coordinates, result.similarities)):
            x, y = coordinate
            w, h = self.patch_size

            # 根据相似度选择颜色
            color_intensity = int(255 * similarity)
            color = (0, color_intensity, 255 - color_intensity)  # 从红到蓝

            # 绘制矩形框
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)

            # 绘制相似度分数
            text = f"{similarity:.2f}"
            cv2.putText(vis_image, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 添加标题
        title = f"Found {len(result.coordinates)} similar regions (threshold: {self.similarity_threshold})"
        cv2.putText(vis_image, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
            print(f"可视化结果已保存: {output_path}")

        return vis_image


# 便捷函数
def create_similarity_finder(patch_size: Tuple[int, int] = (256, 256),
                           extractor_type: str = "resnet50",
                           similarity_threshold: float = 0.7,
                           device: str = "auto") -> RegionSimilarityFinder:
    """
    创建区域相似性查找器

    Args:
        patch_size: 图像块尺寸
        extractor_type: 特征提取器类型
        similarity_threshold: 相似度阈值
        device: 计算设备

    Returns:
        RegionSimilarityFinder实例
    """
    return RegionSimilarityFinder(
        patch_size=patch_size,
        overlap=0.5,
        extractor_type=extractor_type,
        similarity_threshold=similarity_threshold,
        device=device
    )


# 示例使用
if __name__ == "__main__":
    print("图像相似性检索模块示例")

    # 创建测试图像
    image = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)

    # 添加一些重复的模式
    pattern = np.random.randint(100, 200, (50, 50, 3))
    for _ in range(10):
        x, y = np.random.randint(0, 900, 2)
        image[y:y+50, x:x+50] = pattern

    try:
        # 创建相似性查找器
        finder = create_similarity_finder(
            patch_size=(128, 128),
            extractor_type="resnet50",
            similarity_threshold=0.8
        )

        print(f"相似性查找器信息: {finder.searcher.get_info()}")

        # 构建索引
        finder.build_similarity_index(image)

        # 创建查询区域
        query_region = pattern.copy()

        # 查找相似区域
        result = finder.find_similar_regions(query_region, max_results=20)

        print(f"找到 {len(result.coordinates)} 个相似区域")
        print(f"相似度范围: {min(result.similarities):.3f} - {max(result.similarities):.3f}")

        # 可视化结果
        vis_image = finder.visualize_similar_regions(image, result)
        print(f"可视化图像尺寸: {vis_image.shape}")

    except Exception as e:
        print(f"相似性检索模块测试失败: {e}")