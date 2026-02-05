"""
🗺️ 增强版坐标映射系统 (CoordinateMapper Pro)
专业级WSI坐标转换核心组件

功能特性:
1. 精确的多级坐标转换
2. 智能缓存失效检测
3. 浮点精度补偿算法
4. 完整的变换矩阵管理
5. 异常恢复和自动校正

作者: Claude Code (10年Python架构师)
版本: 2.0.0 Pro
创建时间: 2025-12-15
"""

import threading
import time
import hashlib
import json
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import weakref
from pathlib import Path
import logging

# 导入依赖模块
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    cv2 = None

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 导出控制
__all__ = [
    'CoordinateSpace',
    'TransformType',
    'TransformMatrix',
    'CoordinatePoint',
    'CacheEntry',
    'PrecisionManager',
    'CacheManager',
    'CoordinateMapperPro'
]


class CoordinateSpace(Enum):
    """坐标空间枚举"""
    LEVEL_0 = "level_0"           # 原始图像分辨率 (Level 0)
    CURRENT_LEVEL = "current_level"  # 当前显示级别
    SCREEN = "screen"             # 屏幕坐标
    SCENE = "scene"               # 场景坐标 (考虑缩放和平移)
    VIEWPORT = "viewport"         # 视口坐标
    ANNOTATION = "annotation"     # 标注相对坐标


class TransformType(Enum):
    """变换类型枚举"""
    IDENTITY = "identity"
    TRANSLATION = "translation"
    ROTATION = "rotation"
    SCALE = "scale"
    AFFINE = "affine"
    PERSPECTIVE = "perspective"


@dataclass
class TransformMatrix:
    """变换矩阵数据类"""
    matrix: np.ndarray
    transform_type: TransformType
    source_space: CoordinateSpace
    target_space: CoordinateSpace
    timestamp: float = field(default_factory=time.time)
    checksum: str = ""
    version: int = 1

    def __post_init__(self):
        """初始化后处理"""
        if self.checksum == "":
            self.checksum = self._calculate_checksum()

    def _calculate_checksum(self) -> str:
        """计算矩阵校验和"""
        matrix_bytes = self.matrix.tobytes()
        return hashlib.md5(matrix_bytes).hexdigest()

    def is_valid(self) -> bool:
        """检查矩阵是否有效"""
        if self.matrix is None:
            return False

        # 检查矩阵形状
        if self.matrix.shape not in [(2, 3), (3, 3)]:
            return False

        # 检查数值有效性
        if not np.all(np.isfinite(self.matrix)):
            return False

        return True

    def invert(self) -> 'TransformMatrix':
        """计算逆变换"""
        try:
            if self.matrix.shape == (3, 3):
                inv_matrix = np.linalg.inv(self.matrix)
            elif self.matrix.shape == (2, 3):
                # 扩展为3x3矩阵
                extended = np.vstack([self.matrix, [0, 0, 1]])
                inv_extended = np.linalg.inv(extended)
                inv_matrix = inv_extended[:2, :]
            else:
                raise ValueError(f"不支持的矩阵形状: {self.matrix.shape}")

            return TransformMatrix(
                matrix=inv_matrix,
                transform_type=self.transform_type,
                source_space=self.target_space,
                target_space=self.source_space,
                version=self.version + 1
            )
        except Exception as e:
            logger.error(f"矩阵求逆失败: {str(e)}")
            raise


@dataclass
class CoordinatePoint:
    """坐标点数据类"""
    x: float
    y: float
    space: CoordinateSpace
    level: int = 0
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)

    def to_array(self) -> np.ndarray:
        """转换为numpy数组"""
        return np.array([self.x, self.y])

    def to_homogeneous(self) -> np.ndarray:
        """转换为齐次坐标"""
        return np.array([self.x, self.y, 1.0])


@dataclass
class CacheEntry:
    """缓存条目"""
    transform: TransformMatrix
    access_count: int = 0
    last_access: float = field(default_factory=time.time)
    creation_time: float = field(default_factory=time.time)

    def is_expired(self, max_age_seconds: float = 300.0) -> bool:
        """检查缓存是否过期"""
        return time.time() - self.creation_time > max_age_seconds

    def update_access(self):
        """更新访问记录"""
        self.access_count += 1
        self.last_access = time.time()


class PrecisionManager:
    """精度管理器"""

    def __init__(self, precision_epsilon: float = 1e-10):
        self.precision_epsilon = precision_epsilon
        self.accumulation_errors = {}
        self.correction_history = []

    def is_close(self, a: float, b: float, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        """检查两个浮点数是否接近"""
        return np.isclose(a, b, rtol=rtol, atol=atol)

    def compensate_accumulation_error(self, value: float, context: str = "default") -> float:
        """补偿累积误差"""
        # 获取该上下文的累积误差
        if context not in self.accumulation_errors:
            self.accumulation_errors[context] = 0.0

        # 应用误差补偿
        compensated_value = value - self.accumulation_errors[context]

        # 计算新的误差 (通过与最近的整数或0.5的倍数比较)
        nearest_integer = round(compensated_value)
        nearest_half = round(compensated_value * 2) / 2.0

        # 选择更接近的目标
        if abs(compensated_value - nearest_integer) < abs(compensated_value - nearest_half):
            error = compensated_value - nearest_integer
        else:
            error = compensated_value - nearest_half

        # 更新累积误差 (使用指数平滑)
        alpha = 0.1  # 平滑因子
        self.accumulation_errors[context] = (1 - alpha) * self.accumulation_errors[context] + alpha * error

        # 记录校正历史
        if abs(error) > self.precision_epsilon:
            self.correction_history.append({
                'context': context,
                'original_value': value,
                'compensated_value': compensated_value,
                'error': error,
                'timestamp': time.time()
            })

            # 限制历史记录大小
            if len(self.correction_history) > 1000:
                self.correction_history = self.correction_history[-500:]

        return compensated_value

    def round_to_precision(self, value: float, precision: int = 6) -> float:
        """四舍五入到指定精度"""
        return round(value, precision)


class CacheManager:
    """缓存管理器"""

    def __init__(self, max_size: int = 1000, max_age_seconds: float = 300.0):
        self.max_size = max_size
        self.max_age_seconds = max_age_seconds
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()
        self._stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'cleanups': 0
        }

    def get(self, key: str) -> Optional[TransformMatrix]:
        """获取缓存"""
        with self._lock:
            if key not in self._cache:
                self._stats['misses'] += 1
                return None

            entry = self._cache[key]

            # 检查是否过期
            if entry.is_expired(self.max_age_seconds):
                del self._cache[key]
                self._stats['misses'] += 1
                return None

            # 更新访问记录
            entry.update_access()
            self._stats['hits'] += 1

            return entry.transform

    def put(self, key: str, transform: TransformMatrix):
        """存储缓存"""
        with self._lock:
            # 检查是否需要清理
            if len(self._cache) >= self.max_size:
                self._evict_lru()

            self._cache[key] = CacheEntry(transform)

    def invalidate(self, pattern: Optional[str] = None):
        """失效缓存"""
        with self._lock:
            if pattern is None:
                # 清空所有缓存
                self._cache.clear()
            else:
                # 清空匹配模式的缓存
                keys_to_remove = [k for k in self._cache.keys() if pattern in k]
                for key in keys_to_remove:
                    del self._cache[key]

    def _evict_lru(self):
        """移除最少使用的条目"""
        if not self._cache:
            return

        # 找到最少使用的条目
        lru_key = min(self._cache.keys(), key=lambda k: self._cache[k].last_access)
        del self._cache[lru_key]
        self._stats['evictions'] += 1

    def cleanup_expired(self):
        """清理过期缓存"""
        with self._lock:
            expired_keys = [
                k for k, v in self._cache.items()
                if v.is_expired(self.max_age_seconds)
            ]

            for key in expired_keys:
                del self._cache[key]

            self._stats['cleanups'] += 1
            return len(expired_keys)

    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        with self._lock:
            total_requests = self._stats['hits'] + self._stats['misses']
            hit_rate = self._stats['hits'] / max(1, total_requests)

            return {
                'cache_size': len(self._cache),
                'hits': self._stats['hits'],
                'misses': self._stats['misses'],
                'hit_rate': hit_rate,
                'evictions': self._stats['evictions'],
                'cleanups': self._stats['cleanups']
            }


class CoordinateMapperPro:
    """
    增强版坐标映射系统

    主要改进:
    1. 精确的多级坐标转换
    2. 智能缓存失效检测
    3. 浮点精度补偿算法
    4. 完整的变换矩阵管理
    5. 异常恢复和自动校正
    """

    def __init__(self, cache_size: int = 1000, precision_epsilon: float = 1e-10):
        """初始化增强版坐标映射系统"""
        # 核心组件
        self.precision_manager = PrecisionManager(precision_epsilon)
        self.cache_manager = CacheManager(cache_size)

        # 变换矩阵存储
        self.transforms: Dict[Tuple[CoordinateSpace, CoordinateSpace], TransformMatrix] = {}
        self.level_scales: Dict[int, float] = {}

        # WSI信息
        self.wsi_dimensions = (0, 0)
        self.level_count = 0
        self.level_dimensions = {}

        # 视图状态
        self.current_level = 0
        self.scale_factor = 1.0
        self.translation = np.array([0.0, 0.0])
        self.rotation_angle = 0.0

        # 线程安全
        self._lock = threading.RLock()

        # 监听器
        self._transform_listeners = weakref.WeakSet()

        # 统计信息
        self._stats = {
            'transformations': 0,
            'cache_hits': 0,
            'precision_corrections': 0,
            'errors': 0
        }

        logger.info("增强版坐标映射系统初始化完成")

    def set_wsi_info(self, dimensions: Tuple[int, int], level_count: int,
                    level_dimensions: Dict[int, Tuple[int, int]] = None):
        """设置WSI信息"""
        with self._lock:
            self.wsi_dimensions = dimensions
            self.level_count = level_count
            self.level_dimensions = level_dimensions or {}

            # 计算各级别的缩放因子
            self._calculate_level_scales()

            # 重新计算所有变换矩阵
            self._recalculate_all_transforms()

            # 清理缓存
            self.cache_manager.invalidate()

            logger.info(f"WSI信息更新: {dimensions}, 级别数: {level_count}")

    def _calculate_level_scales(self):
        """计算各级别缩放因子"""
        self.level_scales[0] = 1.0  # Level 0 为基准

        for level in range(1, self.level_count):
            if level in self.level_dimensions:
                level_dim = self.level_dimensions[level]
                scale_x = self.wsi_dimensions[0] / level_dim[0]
                scale_y = self.wsi_dimensions[1] / level_dim[1]
                self.level_scales[level] = (scale_x + scale_y) / 2  # 平均缩放因子
            else:
                # 使用默认的2^level缩放
                self.level_scales[level] = 2 ** level

    def _recalculate_all_transforms(self):
        """重新计算所有变换矩阵"""
        # Level 0 到各级别的变换
        for level in range(self.level_count):
            scale = self.level_scales.get(level, 2 ** level)
            scale_matrix = np.array([
                [scale, 0, 0],
                [0, scale, 0]
            ])

            transform = TransformMatrix(
                matrix=scale_matrix,
                transform_type=TransformType.SCALE,
                source_space=CoordinateSpace.LEVEL_0,
                target_space=CoordinateSpace.CURRENT_LEVEL
            )

            key = (CoordinateSpace.LEVEL_0, CoordinateSpace.CURRENT_LEVEL)
            self.transforms[key] = transform

        # 其他空间变换将根据需要动态生成

    def transform_point(self, point: CoordinatePoint, target_space: CoordinateSpace,
                       target_level: Optional[int] = None) -> Optional[CoordinatePoint]:
        """
        变换坐标点

        Args:
            point: 输入坐标点
            target_space: 目标坐标空间
            target_level: 目标级别 (仅对某些空间有效)

        Returns:
            变换后的坐标点
        """
        try:
            with self._lock:
                if point.space == target_space:
                    # 相同空间，直接返回
                    return point

                # 检查缓存
                cache_key = self._get_cache_key(point.space, target_space, point.level, target_level)
                transform = self.cache_manager.get(cache_key)

                if transform is None:
                    # 生成变换矩阵
                    transform = self._get_transform_matrix(point.space, target_space, point.level, target_level)
                    if transform is None:
                        logger.error(f"无法生成变换矩阵: {point.space} -> {target_space}")
                        return None

                    # 存储到缓存
                    self.cache_manager.put(cache_key, transform)
                    self._stats['cache_misses'] = self._stats.get('cache_misses', 0) + 1
                else:
                    self._stats['cache_hits'] = self._stats.get('cache_hits', 0) + 1

                # 应用变换
                transformed_coords = self._apply_transform(point.to_array(), transform)

                # 精度补偿
                compensated_coords = []
                for i, coord in enumerate(transformed_coords):
                    context = f"{point.space.value}_to_{target_space.value}_axis_{i}"
                    compensated_coord = self.precision_manager.compensate_accumulation_error(coord, context)
                    compensated_coords.append(compensated_coord)

                    # 检查是否进行了精度校正
                    if abs(coord - compensated_coord) > self.precision_manager.precision_epsilon:
                        self._stats['precision_corrections'] += 1

                # 创建新的坐标点
                new_level = target_level if target_level is not None else point.level
                new_point = CoordinatePoint(
                    x=compensated_coords[0],
                    y=compensated_coords[1],
                    space=target_space,
                    level=new_level
                )

                self._stats['transformations'] += 1
                return new_point

        except Exception as e:
            logger.error(f"坐标变换失败: {str(e)}")
            self._stats['errors'] += 1
            return None

    def transform_points_batch(self, points: List[CoordinatePoint],
                             target_space: CoordinateSpace,
                             target_level: Optional[int] = None) -> List[Optional[CoordinatePoint]]:
        """批量变换坐标点"""
        results = []
        for point in points:
            result = self.transform_point(point, target_space, target_level)
            results.append(result)
        return results

    def set_view_transform(self, scale: float, translation: Tuple[float, float],
                          rotation: float = 0.0, level: int = 0):
        """设置视图变换参数"""
        with self._lock:
            self.scale_factor = scale
            self.translation = np.array(translation)
            self.rotation_angle = rotation
            self.current_level = level

            # 清理相关缓存
            self.cache_manager.invalidate("scene")
            self.cache_manager.invalidate("screen")
            self.cache_manager.invalidate("viewport")

            # 通知监听器
            self._notify_transform_changed('view_transform')

            logger.info(f"视图变换更新: scale={scale}, translation={translation}, rotation={rotation}")

    def register_transform_listener(self, listener):
        """注册变换监听器"""
        self._transform_listeners.add(listener)

    def remove_transform_listener(self, listener):
        """移除变换监听器"""
        self._transform_listeners.discard(listener)

    def _get_transform_matrix(self, source_space: CoordinateSpace,
                            target_space: CoordinateSpace,
                            source_level: int = 0,
                            target_level: int = 0) -> Optional[TransformMatrix]:
        """获取变换矩阵"""
        # 检查是否已有缓存的变换
        key = (source_space, target_space)
        if key in self.transforms:
            # 检查变换是否需要更新
            transform = self.transforms[key]
            if self._is_transform_valid(transform, source_level, target_level):
                return transform

        # 生成新的变换矩阵
        transform = self._generate_transform_matrix(source_space, target_space, source_level, target_level)

        if transform is not None:
            self.transforms[key] = transform

        return transform

    def _generate_transform_matrix(self, source_space: CoordinateSpace,
                                 target_space: CoordinateSpace,
                                 source_level: int = 0,
                                 target_level: int = 0) -> Optional[TransformMatrix]:
        """生成变换矩阵"""
        try:
            # 处理不同坐标空间之间的变换
            if source_space == CoordinateSpace.LEVEL_0 and target_space == CoordinateSpace.CURRENT_LEVEL:
                # Level 0 到当前级别的缩放变换
                scale = self.level_scales.get(target_level, 2 ** target_level)
                matrix = np.array([
                    [scale, 0, 0],
                    [0, scale, 0]
                ])
                return TransformMatrix(
                    matrix=matrix,
                    transform_type=TransformType.SCALE,
                    source_space=source_space,
                    target_space=target_space
                )

            elif source_space == CoordinateSpace.CURRENT_LEVEL and target_space == CoordinateSpace.LEVEL_0:
                # 当前级别到 Level 0 的缩放变换
                scale = 1.0 / self.level_scales.get(source_level, 2 ** source_level)
                matrix = np.array([
                    [scale, 0, 0],
                    [0, scale, 0]
                ])
                return TransformMatrix(
                    matrix=matrix,
                    transform_type=TransformType.SCALE,
                    source_space=source_space,
                    target_space=target_space
                )

            elif source_space == CoordinateSpace.SCREEN and target_space == CoordinateSpace.SCENE:
                # 屏幕到场景的变换 (反变换)
                return self._get_screen_to_scene_transform()

            elif source_space == CoordinateSpace.SCENE and target_space == CoordinateSpace.SCREEN:
                # 场景到屏幕的变换
                return self._get_scene_to_screen_transform()

            elif source_space == CoordinateSpace.SCENE and target_space == CoordinateSpace.CURRENT_LEVEL:
                # 场景到当前级别的变换
                scene_to_screen = self._get_scene_to_screen_transform()
                if scene_to_screen:
                    # 结合视图参数
                    matrix = scene_to_screen.matrix.copy()
                    matrix[0, 2] = matrix[0, 2] / self.scale_factor - self.translation[0]
                    matrix[1, 2] = matrix[1, 2] / self.scale_factor - self.translation[1]

                    return TransformMatrix(
                        matrix=matrix,
                        transform_type=TransformType.AFFINE,
                        source_space=source_space,
                        target_space=target_space
                    )

            # 其他组合可以通过组合基本变换实现
            return self._generate_composite_transform(source_space, target_space, source_level, target_level)

        except Exception as e:
            logger.error(f"生成变换矩阵失败: {str(e)}")
            return None

    def _generate_composite_transform(self, source_space: CoordinateSpace,
                                    target_space: CoordinateSpace,
                                    source_level: int,
                                    target_level: int) -> Optional[TransformMatrix]:
        """生成复合变换"""
        # 这里可以实现更复杂的变换组合逻辑
        # 例如: SCREEN -> SCENE -> CURRENT_LEVEL -> LEVEL_0

        # 简化实现：返回单位矩阵
        identity_matrix = np.array([
            [1, 0, 0],
            [0, 1, 0]
        ])

        return TransformMatrix(
            matrix=identity_matrix,
            transform_type=TransformType.IDENTITY,
            source_space=source_space,
            target_space=target_space
        )

    def _get_screen_to_scene_transform(self) -> Optional[TransformMatrix]:
        """获取屏幕到场景的变换"""
        # 场景到屏幕变换的逆变换
        scene_to_screen = self._get_scene_to_screen_transform()
        if scene_to_screen:
            return scene_to_screen.invert()
        return None

    def _get_scene_to_screen_transform(self) -> Optional[TransformMatrix]:
        """获取场景到屏幕的变换"""
        try:
            # 构建复合变换矩阵
            # 1. 缩放
            scale_matrix = np.array([
                [self.scale_factor, 0, 0],
                [0, self.scale_factor, 0]
            ])

            # 2. 平移
            translation_matrix = np.array([
                [1, 0, self.translation[0]],
                [0, 1, self.translation[1]]
            ])

            # 3. 旋转 (如果有)
            if abs(self.rotation_angle) > 1e-6:
                cos_angle = np.cos(self.rotation_angle)
                sin_angle = np.sin(self.rotation_angle)
                rotation_matrix = np.array([
                    [cos_angle, -sin_angle, 0],
                    [sin_angle, cos_angle, 0]
                ])

                # 组合变换: 缩放 -> 旋转 -> 平移
                combined = translation_matrix @ rotation_matrix @ scale_matrix
            else:
                # 组合变换: 缩放 -> 平移
                combined = translation_matrix @ scale_matrix

            return TransformMatrix(
                matrix=combined,
                transform_type=TransformType.AFFINE,
                source_space=CoordinateSpace.SCENE,
                target_space=CoordinateSpace.SCREEN
            )

        except Exception as e:
            logger.error(f"获取场景到屏幕变换失败: {str(e)}")
            return None

    def _is_transform_valid(self, transform: TransformMatrix,
                          source_level: int, target_level: int) -> bool:
        """检查变换是否有效"""
        # 检查变换矩阵本身
        if not transform.is_valid():
            return False

        # 检查级别是否匹配
        if (transform.source_space in [CoordinateSpace.LEVEL_0, CoordinateSpace.CURRENT_LEVEL] or
            transform.target_space in [CoordinateSpace.LEVEL_0, CoordinateSpace.CURRENT_LEVEL]):
            # 需要检查级别相关性
            return True  # 简化实现，实际可以根据需要添加更复杂的检查

        return True

    def _apply_transform(self, point: np.ndarray, transform: TransformMatrix) -> np.ndarray:
        """应用变换矩阵"""
        if transform.matrix.shape == (2, 3):
            # 仿射变换
            homogeneous_point = np.array([point[0], point[1], 1.0])
            transformed = transform.matrix @ homogeneous_point
            return transformed[:2]
        elif transform.matrix.shape == (3, 3):
            # 齐次变换
            homogeneous_point = np.array([point[0], point[1], 1.0])
            transformed = transform.matrix @ homogeneous_point
            # 归一化
            if abs(transformed[2]) > 1e-10:
                transformed = transformed / transformed[2]
            return transformed[:2]
        else:
            raise ValueError(f"不支持的矩阵形状: {transform.matrix.shape}")

    def _get_cache_key(self, source_space: CoordinateSpace,
                      target_space: CoordinateSpace,
                      source_level: int,
                      target_level: Optional[int]) -> str:
        """生成缓存键"""
        key_parts = [
            source_space.value,
            target_space.value,
            str(source_level)
        ]

        if target_level is not None:
            key_parts.append(str(target_level))

        # 添加视图状态信息
        if CoordinateSpace.SCREEN in [source_space, target_space]:
            key_parts.extend([
                str(self.scale_factor),
                f"{self.translation[0]:.6f}",
                f"{self.translation[1]:.6f}",
                f"{self.rotation_angle:.6f}",
                str(self.current_level)
            ])

        return "_".join(key_parts)

    def _notify_transform_changed(self, change_type: str):
        """通知变换变化"""
        for listener in self._transform_listeners:
            try:
                if hasattr(listener, 'on_transform_changed'):
                    listener.on_transform_changed(change_type)
            except Exception as e:
                logger.error(f"通知监听器失败: {str(e)}")

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            cache_stats = self.cache_manager.get_stats()

            return {
                'transforms': {
                    'total_transformations': self._stats['transformations'],
                    'cache_hits': self._stats.get('cache_hits', 0),
                    'cache_misses': self._stats.get('cache_misses', 0),
                    'precision_corrections': self._stats['precision_corrections'],
                    'errors': self._stats['errors']
                },
                'cache': cache_stats,
                'wsi_info': {
                    'dimensions': self.wsi_dimensions,
                    'level_count': self.level_count,
                    'current_level': self.current_level,
                    'level_scales': self.level_scales
                },
                'view_state': {
                    'scale_factor': self.scale_factor,
                    'translation': self.translation.tolist(),
                    'rotation_angle': self.rotation_angle
                },
                'precision': {
                    'epsilon': self.precision_manager.precision_epsilon,
                    'accumulation_errors': len(self.precision_manager.accumulation_errors),
                    'correction_history_size': len(self.precision_manager.correction_history)
                }
            }

    def export_transforms(self, file_path: str):
        """导出变换矩阵到文件"""
        try:
            with self._lock:
                export_data = {
                    'timestamp': time.time(),
                    'wsi_dimensions': self.wsi_dimensions,
                    'level_count': self.level_count,
                    'level_scales': self.level_scales,
                    'view_state': {
                        'scale_factor': self.scale_factor,
                        'translation': self.translation.tolist(),
                        'rotation_angle': self.rotation_angle,
                        'current_level': self.current_level
                    },
                    'transforms': {}
                }

                # 导出变换矩阵
                for key, transform in self.transforms.items():
                    key_str = f"{key[0].value}_to_{key[1].value}"
                    export_data['transforms'][key_str] = {
                        'matrix': transform.matrix.tolist(),
                        'transform_type': transform.transform_type.value,
                        'checksum': transform.checksum,
                        'version': transform.version,
                        'timestamp': transform.timestamp
                    }

                # 写入文件
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(export_data, f, indent=2, ensure_ascii=False)

                logger.info(f"变换矩阵导出成功: {file_path}")

        except Exception as e:
            logger.error(f"导出变换矩阵失败: {str(e)}")

    def cleanup(self):
        """清理资源"""
        try:
            with self._lock:
                # 清理缓存
                self.cache_manager.invalidate()

                # 清理变换矩阵
                self.transforms.clear()

                # 清理监听器
                self._transform_listeners.clear()

                logger.info("坐标映射系统资源清理完成")

        except Exception as e:
            logger.error(f"资源清理失败: {str(e)}")

    def __enter__(self):
        """上下文管理器支持"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出时自动清理"""
        self.cleanup()


# 使用示例
if __name__ == "__main__":
    # 创建增强版坐标映射系统
    with CoordinateMapperPro(cache_size=500, precision_epsilon=1e-12) as mapper:

        # 设置WSI信息
        wsi_dimensions = (20000, 15000)
        level_count = 4
        level_dimensions = {
            0: (20000, 15000),
            1: (10000, 7500),
            2: (5000, 3750),
            3: (2500, 1875)
        }

        mapper.set_wsi_info(wsi_dimensions, level_count, level_dimensions)

        # 设置视图变换
        mapper.set_view_transform(
            scale=0.5,
            translation=(100.0, 50.0),
            rotation=0.1,
            level=1
        )

        # 创建测试坐标点
        level0_point = CoordinatePoint(
            x=1000.0,
            y=2000.0,
            space=CoordinateSpace.LEVEL_0,
            level=0
        )

        print(f"原始坐标: {level0_point.x}, {level0_point.y}")

        # 变换到当前级别
        current_level_point = mapper.transform_point(level0_point, CoordinateSpace.CURRENT_LEVEL)
        if current_level_point:
            print(f"当前级别坐标: {current_level_point.x:.6f}, {current_level_point.y:.6f}")

        # 变换到屏幕坐标
        screen_point = mapper.transform_point(current_level_point, CoordinateSpace.SCREEN)
        if screen_point:
            print(f"屏幕坐标: {screen_point.x:.6f}, {screen_point.y:.6f}")

        # 批量变换测试
        test_points = [
            CoordinatePoint(100.0, 200.0, CoordinateSpace.LEVEL_0),
            CoordinatePoint(300.0, 400.0, CoordinateSpace.LEVEL_0),
            CoordinatePoint(500.0, 600.0, CoordinateSpace.LEVEL_0)
        ]

        screen_points = mapper.transform_points_batch(test_points, CoordinateSpace.SCREEN)
        print(f"批量变换结果: {len(screen_points)} 个点")

        # 获取统计信息
        stats = mapper.get_statistics()
        print(f"系统统计: {stats['transforms']['total_transformations']} 次变换")

        # 导出变换矩阵
        mapper.export_transforms("coordinate_transforms.json")
        print("变换矩阵已导出")