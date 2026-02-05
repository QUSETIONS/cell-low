#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IHC-HE 图像配准模块
使用ORB特征点检测 + RANSAC + 仿射变换实现IHC与HE图像的精确配准
适用于病理图像的配准任务
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List, Union
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist


class ImageRegistration:
    """图像配准类"""

    def __init__(self,
                 orb_n_features: int = 5000,
                 orb_scale_factor: float = 1.2,
                 orb_n_levels: int = 8,
                 ransac_threshold: float = 5.0,
                 ransac_max_iters: int = 5000,
                 min_matches: int = 10):
        """
        初始化配准参数

        Args:
            orb_n_features: ORB特征点数量
            orb_scale_factor: 金字塔缩放因子
            orb_n_levels: 金字塔层数
            ransac_threshold: RANSAC阈值(像素)
            ransac_max_iters: RANSAC最大迭代次数
            min_matches: 最小匹配点数量
        """
        self.orb_n_features = orb_n_features
        self.orb_scale_factor = orb_scale_factor
        self.orb_n_levels = orb_n_levels
        self.ransac_threshold = ransac_threshold
        self.ransac_max_iters = ransac_max_iters
        self.min_matches = min_matches

        # 初始化ORB检测器
        self.orb = cv2.ORB_create(
            nfeatures=orb_n_features,
            scaleFactor=orb_scale_factor,
            nlevels=orb_n_levels
        )

        # 初始化匹配器
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # 存储配准结果
        self.transformation_matrix = None
        self.matches_mask = None
        self.good_matches = None
        self.src_keypoints = None
        self.dst_keypoints = None

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        图像预处理

        Args:
            image: 输入图像 (RGB)

        Returns:
            预处理后的灰度图像
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # 直方图均衡化增强对比度
        gray = cv2.equalizeHist(gray)

        # 高斯滤波去噪
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        return gray

    def detect_and_compute(self, image: np.ndarray) -> Tuple[List, np.ndarray]:
        """
        检测特征点并计算描述符

        Args:
            image: 输入图像

        Returns:
            (关键点列表, 描述符数组)
        """
        # 预处理图像
        processed_img = self.preprocess_image(image)

        # 检测关键点和计算描述符
        keypoints, descriptors = self.orb.detectAndCompute(processed_img, None)

        if descriptors is None:
            warnings.warn("未检测到特征点")
            return [], np.array([])

        return keypoints, descriptors

    def match_features(self,
                      desc1: np.ndarray,
                      desc2: np.ndarray,
                      ratio_threshold: float = 0.75) -> List:
        """
        特征匹配

        Args:
            desc1: 第一幅图像的描述符
            desc2: 第二幅图像的描述符
            ratio_threshold: 比率测试阈值

        Returns:
            匹配结果列表
        """
        if len(desc1) == 0 or len(desc2) == 0:
            warnings.warn("描述符为空，无法进行匹配")
            return []

        # 使用Brute-Force匹配器
        matches = self.matcher.match(desc1, desc2)

        # 按距离排序
        matches = sorted(matches, key=lambda x: x.distance)

        # 过滤匹配点（使用距离阈值）
        if len(matches) > 0:
            mean_dist = np.mean([m.distance for m in matches])
            std_dist = np.std([m.distance for m in matches])
            threshold = mean_dist + std_dist

            good_matches = [m for m in matches if m.distance < threshold]
        else:
            good_matches = matches

        return good_matches

    def estimate_transformation(self,
                              src_points: np.ndarray,
                              dst_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        估计仿射变换矩阵

        Args:
            src_points: 源图像关键点
            dst_points: 目标图像关键点

        Returns:
            (变换矩阵, 内点掩码)
        """
        if len(src_points) < 3:
            raise ValueError("至少需要3个点来估计仿射变换")

        # 使用RANSAC估计仿射变换
        transform_matrix, mask = cv2.estimateAffine2D(
            src_points,
            dst_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=self.ransac_max_iters,
            confidence=0.99
        )

        if transform_matrix is None:
            raise RuntimeError("无法估计变换矩阵")

        return transform_matrix, mask

    def register_images(self,
                       moving_image: np.ndarray,
                       fixed_image: np.ndarray) -> Dict:
        """
        执行图像配准

        Args:
            moving_image: 移动图像 (待配准图像, 如IHC)
            fixed_image: 固定图像 (参考图像, 如HE)

        Returns:
            包含配准结果的字典
        """
        # 检测特征点和描述符
        print("检测移动图像特征点...")
        kp1, desc1 = self.detect_and_compute(moving_image)

        print("检测固定图像特征点...")
        kp2, desc2 = self.detect_and_compute(fixed_image)

        print(f"移动图像检测到 {len(kp1)} 个特征点")
        print(f"固定图像检测到 {len(kp2)} 个特征点")

        if len(kp1) == 0 or len(kp2) == 0:
            raise RuntimeError("特征点检测失败")

        # 特征匹配
        print("进行特征匹配...")
        matches = self.match_features(desc1, desc2)

        print(f"找到 {len(matches)} 个匹配点")

        if len(matches) < self.min_matches:
            raise RuntimeError(f"匹配点数量不足 ({len(matches)} < {self.min_matches})")

        # 提取匹配点坐标
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # 估计变换矩阵
        print("估计仿射变换矩阵...")
        transform_matrix, mask = self.estimate_transformation(src_pts, dst_pts)

        # 计算内点数量
        inliers = np.sum(mask)
        print(f"RANSAC内点数量: {inliers}/{len(matches)} ({inliers/len(matches)*100:.1f}%)")

        # 存储结果
        self.transformation_matrix = transform_matrix
        self.matches_mask = mask.ravel().tolist()
        self.good_matches = matches
        self.src_keypoints = kp1
        self.dst_keypoints = kp2

        # 返回配准结果
        result = {
            'transformation_matrix': transform_matrix,
            'matches': matches,
            'inlier_mask': mask,
            'num_matches': len(matches),
            'num_inliers': inliers,
            'inlier_ratio': inliers / len(matches),
            'src_keypoints': kp1,
            'dst_keypoints': kp2
        }

        return result

    def apply_transformation(self,
                           image: np.ndarray,
                           output_shape: Optional[Tuple[int, int]] = None,
                           interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        应用变换到图像

        Args:
            image: 输入图像
            output_shape: 输出图像尺寸 (height, width)
            interpolation: 插值方法

        Returns:
            变换后的图像
        """
        if self.transformation_matrix is None:
            raise RuntimeError("请先执行配准操作")

        if output_shape is None:
            output_shape = image.shape[:2]

        transformed_image = cv2.warpAffine(
            image,
            self.transformation_matrix,
            (output_shape[1], output_shape[0]),
            flags=interpolation,
            borderMode=cv2.BORDER_REPLICATE
        )

        return transformed_image

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """
        变换点坐标

        Args:
            points: 输入点坐标数组 shape=(N, 2)

        Returns:
            变换后的点坐标
        """
        if self.transformation_matrix is None:
            raise RuntimeError("请先执行配准操作")

        # 转换为齐次坐标
        ones = np.ones((points.shape[0], 1))
        homogeneous_points = np.hstack([points, ones])

        # 应用变换
        transformed_points = homogeneous_points @ self.transformation_matrix.T

        return transformed_points[:, :2]

    def inverse_transform_points(self, points: np.ndarray) -> np.ndarray:
        """
        逆变换点坐标

        Args:
            points: 输入点坐标数组

        Returns:
            逆变换后的点坐标
        """
        if self.transformation_matrix is None:
            raise RuntimeError("请先执行配准操作")

        # 计算逆变换矩阵
        inv_matrix = cv2.invertAffineTransform(self.transformation_matrix)

        # 转换为齐次坐标
        ones = np.ones((points.shape[0], 1))
        homogeneous_points = np.hstack([points, ones])

        # 应用逆变换
        transformed_points = homogeneous_points @ inv_matrix.T

        return transformed_points[:, :2]

    def evaluate_registration(self,
                            moving_image: np.ndarray,
                            fixed_image: np.ndarray) -> Dict:
        """
        评估配准质量

        Args:
            moving_image: 变换后的移动图像
            fixed_image: 固定图像

        Returns:
            评估指标字典
        """
        # 转换为灰度图
        if len(moving_image.shape) == 3:
            moving_gray = cv2.cvtColor(moving_image, cv2.COLOR_RGB2GRAY)
            fixed_gray = cv2.cvtColor(fixed_image, cv2.COLOR_RGB2GRAY)
        else:
            moving_gray = moving_image
            fixed_gray = fixed_image

        # 计算相似性指标
        mse = np.mean((moving_gray.astype(float) - fixed_gray.astype(float)) ** 2)
        psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')

        # 互相关系数
        correlation = np.corrcoef(moving_gray.flatten(), fixed_gray.flatten())[0, 1]

        # 结构相似性指数
        from skimage.metrics import structural_similarity as ssim
        ssim_value = ssim(moving_gray, fixed_gray)

        return {
            'mse': mse,
            'psnr': psnr,
            'correlation': correlation,
            'ssim': ssim_value
        }

    def visualize_matches(self,
                         moving_image: np.ndarray,
                         fixed_image: np.ndarray,
                         save_path: Optional[str] = None,
                         max_matches: int = 100) -> np.ndarray:
        """
        可视化特征匹配

        Args:
            moving_image: 移动图像
            fixed_image: 固定图像
            save_path: 保存路径
            max_matches: 最大显示匹配数

        Returns:
            匹配可视化图像
        """
        if self.good_matches is None:
            raise RuntimeError("请先执行配准操作")

        # 限制显示的匹配数
        matches_to_show = self.good_matches[:min(max_matches, len(self.good_matches))]

        # 创建匹配可视化图像
        visualization = cv2.drawMatches(
            moving_image, self.src_keypoints,
            fixed_image, self.dst_keypoints,
            matches_to_show,
            None,
            matchColor=(0, 255, 0),  # 绿色连线
            singlePointColor=(255, 0, 0),  # 红色关键点
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))

        return visualization

    def create_checkerboard(self,
                          image1: np.ndarray,
                          image2: np.ndarray,
                          grid_size: int = 20) -> np.ndarray:
        """
        创建棋盘格叠加图像

        Args:
            image1: 第一幅图像
            image2: 第二幅图像
            grid_size: 格子大小(像素)

        Returns:
            棋盘格叠加图像
        """
        # 确保图像尺寸相同
        if image1.shape != image2.shape:
            raise ValueError("两幅图像尺寸必须相同")

        h, w = image1.shape[:2]
        result = np.zeros_like(image1)

        for i in range(0, h, grid_size):
            for j in range(0, w, grid_size):
                # 确定当前格子的位置
                row_idx = i // grid_size
                col_idx = j // grid_size

                # 棋盘格模式
                if (row_idx + col_idx) % 2 == 0:
                    result[i:i+grid_size, j:j+grid_size] = image1[i:i+grid_size, j:j+grid_size]
                else:
                    result[i:i+grid_size, j:j+grid_size] = image2[i:i+grid_size, j:j+grid_size]

        return result

    def get_registration_summary(self) -> Dict:
        """
        获取配准结果摘要

        Returns:
            配准结果摘要字典
        """
        if self.transformation_matrix is None:
            return {"status": "未执行配准"}

        # 解析变换矩阵
        matrix = self.transformation_matrix
        transform_info = {
            "translation": (matrix[0, 2], matrix[1, 2]),
            "rotation": np.arctan2(matrix[1, 0], matrix[0, 0]) * 180 / np.pi,
            "scale_x": np.sqrt(matrix[0, 0]**2 + matrix[1, 0]**2),
            "scale_y": np.sqrt(matrix[0, 1]**2 + matrix[1, 1]**2),
            "shear": np.arctan2(matrix[0, 1], matrix[0, 0]) * 180 / np.pi
        }

        summary = {
            "status": "配准完成",
            "transformation_matrix": matrix.tolist(),
            "transform_info": transform_info,
            "num_matches": len(self.good_matches) if self.good_matches else 0,
            "num_inliers": np.sum(self.matches_mask) if self.matches_mask else 0,
            "inlier_ratio": np.sum(self.matches_mask) / len(self.good_matches) if self.good_matches and len(self.good_matches) > 0 else 0,
            "orb_config": {
                "n_features": self.orb_n_features,
                "scale_factor": self.orb_scale_factor,
                "n_levels": self.orb_n_levels
            },
            "ransac_config": {
                "threshold": self.ransac_threshold,
                "max_iters": self.ransac_max_iters,
                "min_matches": self.min_matches
            }
        }

        return summary


# 便捷函数
def register_ihc_to_he(ihc_image: np.ndarray,
                      he_image: np.ndarray,
                      **kwargs) -> Tuple[ImageRegistration, np.ndarray, Dict]:
    """
    便捷函数：将IHC图像配准到HE图像

    Args:
        ihc_image: IHC图像 (移动图像)
        he_image: HE图像 (固定图像)
        **kwargs: 配准参数

    Returns:
        (配准器实例, 配准后的IHC图像, 配准结果字典)
    """
    registrar = ImageRegistration(**kwargs)
    result = registrar.register_images(ihc_image, he_image)
    registered_ihc = registrar.apply_transformation(ihc_image, he_image.shape[:2])

    return registrar, registered_ihc, result


if __name__ == "__main__":
    # 示例用法
    print("图像配准模块示例")

    # 创建虚拟测试图像
    height, width = 1000, 1000

    # 创建测试图像
    he_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    ihc_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)

    # 添加一些特征
    cv2.rectangle(he_image, (100, 100), (200, 200), (255, 255, 255), -1)
    cv2.rectangle(ihc_image, (120, 80), (220, 180), (255, 255, 255), -1)

    print("测试图像创建完成")

    try:
        # 执行配准
        registrar, registered_ihc, result = register_ihc_to_he(ihc_image, he_image)

        print(f"配准完成:")
        print(f"- 匹配点数量: {result['num_matches']}")
        print(f"- 内点数量: {result['num_inliers']}")
        print(f"- 内点比例: {result['inlier_ratio']:.2%}")

        # 创建棋盘格
        checkerboard = registrar.create_checkerboard(he_image, registered_ihc)
        print(f"棋盘格图像创建完成: {checkerboard.shape}")

    except Exception as e:
        print(f"配准失败: {e}")