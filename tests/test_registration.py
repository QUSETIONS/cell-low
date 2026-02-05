#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像配准测试模块
测试IHC-HE图像配准功能，提供可视化效果展示
包含棋盘格叠加、特征匹配可视化、配准质量评估等功能
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, List
import os
import sys
from pathlib import Path
import warnings

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from core.registration import ImageRegistration, register_ihc_to_he
from core.wsi_loader import WSILoader


class RegistrationTester:
    """配准测试器类"""

    def __init__(self, output_dir: str = "registration_results"):
        """
        初始化测试器

        Args:
            output_dir: 结果输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # 创建子目录
        (self.output_dir / "images").mkdir(exist_ok=True)
        (self.output_dir / "plots").mkdir(exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)

        print(f"结果将保存到: {self.output_dir}")

    def create_synthetic_test_images(self,
                                    size: Tuple[int, int] = (1024, 1024),
                                    transform_params: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建合成测试图像对

        Args:
            size: 图像尺寸 (width, height)
            transform_params: 变换参数

        Returns:
            (原始图像, 变换后图像)
        """
        width, height = size

        # 创建基础图像 (模拟组织结构)
        original = np.zeros((height, width, 3), dtype=np.uint8)

        # 添加背景
        original[:] = (240, 240, 240)  # 浅灰色背景

        # 添加一些模拟组织结构的特征
        # 椭圆形组织区域
        cv2.ellipse(original, (300, 300), (150, 100), 45, 0, 360, (200, 180, 160), -1)
        cv2.ellipse(original, (700, 400), (120, 80), -30, 0, 360, (180, 160, 140), -1)

        # 细胞核样小圆
        for _ in range(50):
            x, y = np.random.randint(50, width-50), np.random.randint(50, height-50)
            radius = np.random.randint(3, 8)
            color = np.random.randint(100, 200, 3)
            cv2.circle(original, (x, y), radius, color.tolist(), -1)

        # 添加血管样结构
        cv2.line(original, (100, 500), (900, 600), (150, 100, 100), 5)
        cv2.line(original, (200, 200), (800, 300), (100, 150, 100), 3)

        # 添加噪声
        noise = np.random.normal(0, 10, original.shape).astype(np.int16)
        original = np.clip(original.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 创建变换后的图像
        if transform_params is None:
            # 默认变换参数
            transform_params = {
                'rotation': 15,  # 旋转角度
                'translation': (50, 30),  # 平移
                'scale': 1.1,  # 缩放
                'shear': 5  # 剪切
            }

        # 构建仿射变换矩阵
        matrix = np.array([
            [transform_params['scale'], 0, 0],
            [0, transform_params['scale'], 0]
        ], dtype=np.float32)

        # 应用旋转
        center = (width // 2, height // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, transform_params['rotation'], 1.0)
        matrix = np.vstack([rot_matrix, [0, 0, 1]])[:2, :]

        # 应用平移
        matrix[0, 2] += transform_params['translation'][0]
        matrix[1, 2] += transform_params['translation'][1]

        # 变换图像
        transformed = cv2.warpAffine(original, matrix, (width, height))

        # 添加不同的染色效果（模拟IHC和HE的差异）
        # HE染色偏红蓝色调
        he_image = original.copy()
        he_image[:, :, 0] = np.clip(he_image[:, :, 0] * 1.2, 0, 255)  # 增强红色
        he_image[:, :, 2] = np.clip(he_image[:, :, 2] * 1.1, 0, 255)  # 增强蓝色

        # IHC染色偏棕色调
        ihc_image = transformed.copy()
        ihc_image[:, :, 0] = np.clip(ihc_image[:, :, 0] * 1.3, 0, 255)  # 增强红色
        ihc_image[:, :, 1] = np.clip(ihc_image[:, :, 1] * 0.9, 0, 255)  # 减弱绿色

        return he_image, ihc_image

    def test_synthetic_registration(self) -> Dict:
        """
        测试合成图像配准

        Returns:
            测试结果字典
        """
        print("\n=== 合成图像配准测试 ===")

        # 创建测试图像
        print("创建合成测试图像...")
        he_image, ihc_image = self.create_synthetic_test_images()

        # 保存原始图像
        cv2.imwrite(str(self.output_dir / "images" / "synthetic_he.jpg"), cv2.cvtColor(he_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(self.output_dir / "images" / "synthetic_ihc.jpg"), cv2.cvtColor(ihc_image, cv2.COLOR_RGB2BGR))

        # 执行配准
        print("执行图像配准...")
        registrar, registered_ihc, result = register_ihc_to_he(
            ihc_image, he_image,
            orb_n_features=3000,
            ransac_threshold=3.0
        )

        # 评估配准质量
        print("评估配准质量...")
        metrics = registrar.evaluate_registration(registered_ihc, he_image)

        # 创建可视化结果
        self._create_registration_visualizations(
            he_image, ihc_image, registered_ihc, registrar, "synthetic"
        )

        # 保存配准报告
        report = {
            "test_type": "synthetic",
            "image_size": he_image.shape,
            "registration_result": result,
            "evaluation_metrics": metrics,
            "transformation_matrix": registrar.transformation_matrix.tolist()
        }

        self._save_report(report, "synthetic_registration_report.txt")

        print(f"合成图像配准测试完成")
        print(f"- 匹配点: {result['num_matches']}")
        print(f"- 内点: {result['num_inliers']} ({result['inlier_ratio']:.1%})")
        print(f"- PSNR: {metrics['psnr']:.2f} dB")
        print(f"- SSIM: {metrics['ssim']:.4f}")

        return report

    def test_wsi_patches_registration(self,
                                    wsi_path: str,
                                    patch_size: Tuple[int, int] = (512, 512),
                                    num_patches: int = 5) -> Dict:
        """
        测试WSI patch配准

        Args:
            wsi_path: WSI文件路径
            patch_size: patch尺寸
            num_patches: 测试patch数量

        Returns:
            测试结果字典
        """
        print(f"\n=== WSI Patch配准测试 ===")
        print(f"WSI文件: {wsi_path}")

        if not os.path.exists(wsi_path):
            print(f"警告: WSI文件 {wsi_path} 不存在，跳过WSI测试")
            return {}

        try:
            # 加载WSI
            with WSILoader(wsi_path) as wsi:
                print(f"WSI尺寸: {wsi.get_dimensions()}")

                # 获取缩略图
                thumbnail = wsi.get_thumbnail((2048, 2048))

                # 模拟IHC图像（对缩略图应用变换）
                transform_matrix = np.array([
                    [1.05, 0.02, 20],
                    [-0.01, 1.08, 15]
                ], dtype=np.float32)

                ihc_thumbnail = cv2.warpAffine(thumbnail, transform_matrix, (thumbnail.shape[1], thumbnail.shape[0]))

                # 执行配准
                print("执行WSI缩略图配准...")
                registrar, registered_ihc, result = register_ihc_to_he(
                    ihc_thumbnail, thumbnail,
                    orb_n_features=5000,
                    ransac_threshold=5.0
                )

                # 评估配准质量
                metrics = registrar.evaluate_registration(registered_ihc, thumbnail)

                # 创建可视化结果
                self._create_registration_visualizations(
                    thumbnail, ihc_thumbnail, registered_ihc, registrar, "wsi_thumbnail"
                )

                # 保存配准报告
                report = {
                    "test_type": "wsi_thumbnail",
                    "wsi_file": wsi_path,
                    "thumbnail_size": thumbnail.shape,
                    "registration_result": result,
                    "evaluation_metrics": metrics,
                    "wsi_metadata": wsi.get_metadata()
                }

                self._save_report(report, "wsi_registration_report.txt")

                print(f"WSI缩略图配准测试完成")
                print(f"- 匹配点: {result['num_matches']}")
                print(f"- 内点: {result['num_inliers']} ({result['inlier_ratio']:.1%})")
                print(f"- PSNR: {metrics['psnr']:.2f} dB")

                return report

        except Exception as e:
            print(f"WSI测试失败: {e}")
            return {}

    def _create_registration_visualizations(self,
                                          he_image: np.ndarray,
                                          ihc_image: np.ndarray,
                                          registered_ihc: np.ndarray,
                                          registrar: ImageRegistration,
                                          prefix: str) -> None:
        """
        创建配准可视化图像

        Args:
            he_image: HE图像
            ihc_image: 原始IHC图像
            registered_ihc: 配准后的IHC图像
            registrar: 配准器实例
            prefix: 文件前缀
        """
        # 1. 特征匹配可视化
        print("创建特征匹配可视化...")
        match_viz = registrar.visualize_matches(ihc_image, he_image)
        cv2.imwrite(
            str(self.output_dir / "images" / f"{prefix}_feature_matches.jpg"),
            cv2.cvtColor(match_viz, cv2.COLOR_RGB2BGR)
        )

        # 2. 棋盘格叠加（配准前）
        print("创建配准前棋盘格...")
        checkerboard_before = registrar.create_checkerboard(he_image, ihc_image, grid_size=50)
        cv2.imwrite(
            str(self.output_dir / "images" / f"{prefix}_checkerboard_before.jpg"),
            cv2.cvtColor(checkerboard_before, cv2.COLOR_RGB2BGR)
        )

        # 3. 棋盘格叠加（配准后）
        print("创建配准后棋盘格...")
        checkerboard_after = registrar.create_checkerboard(he_image, registered_ihc, grid_size=50)
        cv2.imwrite(
            str(self.output_dir / "images" / f"{prefix}_checkerboard_after.jpg"),
            cv2.cvtColor(checkerboard_after, cv2.COLOR_RGB2BGR)
        )

        # 4. 创建对比图
        self._create_comparison_plot(he_image, ihc_image, registered_ihc, prefix)

    def _create_comparison_plot(self,
                               he_image: np.ndarray,
                               ihc_image: np.ndarray,
                               registered_ihc: np.ndarray,
                               prefix: str) -> None:
        """
        创建对比图

        Args:
            he_image: HE图像
            ihc_image: 原始IHC图像
            registered_ihc: 配准后的IHC图像
            prefix: 文件前缀
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Image Registration Results - {prefix}', fontsize=16)

        # 第一行：原始图像
        axes[0, 0].imshow(he_image)
        axes[0, 0].set_title('HE Image (Reference)')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(ihc_image)
        axes[0, 1].set_title('IHC Image (Before Registration)')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(registered_ihc)
        axes[0, 2].set_title('IHC Image (After Registration)')
        axes[0, 2].axis('off')

        # 第二行：棋盘格对比
        registrar = ImageRegistration()
        checkerboard_before = registrar.create_checkerboard(he_image, ihc_image, grid_size=50)
        checkerboard_after = registrar.create_checkerboard(he_image, registered_ihc, grid_size=50)

        axes[1, 0].imshow(checkerboard_before)
        axes[1, 0].set_title('Checkerboard (Before)')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(checkerboard_after)
        axes[1, 1].set_title('Checkerboard (After)')
        axes[1, 1].axis('off')

        # 差异图像
        diff_before = np.abs(he_image.astype(float) - ihc_image.astype(float)).mean(axis=2)
        diff_after = np.abs(he_image.astype(float) - registered_ihc.astype(float)).mean(axis=2)

        im = axes[1, 2].imshow(diff_after - diff_before, cmap='RdBu')
        axes[1, 2].set_title('Registration Improvement')
        axes[1, 2].axis('off')
        plt.colorbar(im, ax=axes[1, 2])

        plt.tight_layout()
        plt.savefig(str(self.output_dir / "plots" / f"{prefix}_comparison.png"), dpi=300, bbox_inches='tight')
        plt.close()

    def _save_report(self, report: Dict, filename: str) -> None:
        """
        保存测试报告

        Args:
            report: 报告数据
            filename: 文件名
        """
        report_path = self.output_dir / "reports" / filename

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("图像配准测试报告\n")
            f.write("=" * 50 + "\n\n")

            for key, value in report.items():
                f.write(f"{key}:\n")
                if isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        f.write(f"  {sub_key}: {sub_value}\n")
                else:
                    f.write(f"  {value}\n")
                f.write("\n")

        print(f"报告已保存: {report_path}")

    def run_all_tests(self, wsi_path: Optional[str] = None) -> Dict:
        """
        运行所有测试

        Args:
            wsi_path: WSI文件路径（可选）

        Returns:
            所有测试结果
        """
        print("开始运行图像配准测试...")

        all_results = {}

        # 测试1：合成图像配准
        try:
            synthetic_result = self.test_synthetic_registration()
            all_results['synthetic'] = synthetic_result
        except Exception as e:
            print(f"合成图像测试失败: {e}")
            all_results['synthetic'] = {"error": str(e)}

        # 测试2：WSI配准（如果提供了WSI文件）
        if wsi_path:
            try:
                wsi_result = self.test_wsi_patches_registration(wsi_path)
                all_results['wsi'] = wsi_result
            except Exception as e:
                print(f"WSI测试失败: {e}")
                all_results['wsi'] = {"error": str(e)}

        # 创建总结报告
        self._create_summary_report(all_results)

        print(f"\n所有测试完成！结果保存在: {self.output_dir}")
        return all_results

    def _create_summary_report(self, results: Dict) -> None:
        """
        创建总结报告

        Args:
            results: 所有测试结果
        """
        summary_path = self.output_dir / "registration_test_summary.txt"

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("图像配准测试总结报告\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"测试日期: {np.datetime64('now')}\n")
            f.write(f"输出目录: {self.output_dir}\n\n")

            for test_name, result in results.items():
                f.write(f"{test_name.upper()} 测试结果:\n")
                f.write("-" * 30 + "\n")

                if 'error' in result:
                    f.write(f"状态: 失败\n")
                    f.write(f"错误: {result['error']}\n")
                else:
                    f.write(f"状态: 成功\n")

                    if 'registration_result' in result:
                        reg_result = result['registration_result']
                        f.write(f"匹配点数量: {reg_result.get('num_matches', 'N/A')}\n")
                        f.write(f"内点数量: {reg_result.get('num_inliers', 'N/A')}\n")
                        f.write(f"内点比例: {reg_result.get('inlier_ratio', 0):.1%}\n")

                    if 'evaluation_metrics' in result:
                        metrics = result['evaluation_metrics']
                        f.write(f"PSNR: {metrics.get('psnr', 0):.2f} dB\n")
                        f.write(f"SSIM: {metrics.get('ssim', 0):.4f}\n")
                        f.write(f"相关系数: {metrics.get('correlation', 0):.4f}\n")

                f.write("\n")

        print(f"总结报告已保存: {summary_path}")


def main():
    """主函数"""
    print("图像配准测试模块")
    print("=" * 50)

    # 创建测试器
    tester = RegistrationTester()

    # 运行测试（可以指定WSI文件路径进行额外测试）
    results = tester.run_all_tests()

    print("\n测试完成！")
    print("查看结果文件:")
    print(f"- 图像结果: {tester.output_dir / 'images'}")
    print(f"- 可视化图表: {tester.output_dir / 'plots'}")
    print(f"- 测试报告: {tester.output_dir / 'reports'}")


if __name__ == "__main__":
    main()