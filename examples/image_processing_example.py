#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像处理模块使用示例
演示WSI加载和图像配准功能的基本用法
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from core.wsi_loader import WSILoader
from core.registration import ImageRegistration, register_ihc_to_he


def example_wsi_loading():
    """示例：WSI文件加载"""
    print("\n=== WSI加载示例 ===")

    # 创建示例WSI路径（需要实际的WSI文件）
    wsi_path = "example.svs"  # 替换为实际的WSI文件路径

    if not os.path.exists(wsi_path):
        print(f"示例WSI文件 {wsi_path} 不存在，跳过WSI加载示例")
        return

    try:
        # 使用上下文管理器安全加载WSI
        with WSILoader(wsi_path) as wsi:
            # 获取元数据
            metadata = wsi.get_metadata()
            print(f"WSI文件: {metadata['file_name']}")
            print(f"图像尺寸: {metadata['dimensions']}")
            print(f"级别数量: {metadata['level_count']}")
            print(f"供应商: {metadata['vendor']}")

            # 获取缩略图
            thumbnail = wsi.get_thumbnail((1024, 1024))
            print(f"缩略图尺寸: {thumbnail.shape}")

            # 读取指定位置的patch
            patch = wsi.read_patch(1000, 1000, (512, 512), level=0)
            print(f"Patch尺寸: {patch.shape}")

            # 获取组织patches
            tissue_patches = wsi.get_tissue_patches(
                patch_size=(512, 512),
                overlap=0.1,
                tissue_threshold=0.1,
                level=1  # 使用较低级别以加快处理速度
            )
            print(f"找到 {len(tissue_patches)} 个组织patches")

    except Exception as e:
        print(f"WSI加载示例失败: {e}")


def example_image_registration():
    """示例：图像配准"""
    print("\n=== 图像配准示例 ===")

    # 创建测试图像对
    print("创建测试图像对...")
    height, width = 800, 800

    # HE图像（参考图像）
    he_image = np.random.randint(100, 200, (height, width, 3), dtype=np.uint8)

    # 添加一些特征使图像更适合配准
    cv2.rectangle(he_image, (100, 100), (300, 200), (255, 200, 200), -1)
    cv2.rectangle(he_image, (500, 300), (700, 500), (200, 255, 200), -1)
    cv2.circle(he_image, (400, 400), 100, (200, 200, 255), -1)

    # IHC图像（移动图像）- 对HE图像应用变换
    transform_matrix = np.array([
        [1.05, 0.02, 30],
        [-0.01, 1.03, 20]
    ], dtype=np.float32)

    ihc_image = cv2.warpAffine(he_image, transform_matrix, (width, height))

    # 添加不同的染色效果
    ihc_image[:, :, 0] = np.clip(ihc_image[:, :, 0] * 1.2, 0, 255)  # 增强红色

    print(f"HE图像尺寸: {he_image.shape}")
    print(f"IHC图像尺寸: {ihc_image.shape}")

    # 执行配准
    print("执行图像配准...")
    try:
        registrar, registered_ihc, result = register_ihc_to_he(
            ihc_image, he_image,
            orb_n_features=2000,
            ransac_threshold=3.0
        )

        print(f"配准结果:")
        print(f"- 匹配点数量: {result['num_matches']}")
        print(f"- 内点数量: {result['num_inliers']}")
        print(f"- 内点比例: {result['inlier_ratio']:.1%}")

        # 评估配准质量
        metrics = registrar.evaluate_registration(registered_ihc, he_image)
        print(f"- PSNR: {metrics['psnr']:.2f} dB")
        print(f"- SSIM: {metrics['ssim']:.4f}")

        # 创建棋盘格可视化
        checkerboard = registrar.create_checkerboard(he_image, registered_ihc, grid_size=50)
        print(f"棋盘格图像尺寸: {checkerboard.shape}")

        # 创建特征匹配可视化
        match_viz = registrar.visualize_matches(ihc_image, he_image, max_matches=50)
        print(f"特征匹配图像尺寸: {match_viz.shape}")

        # 保存结果（如果需要）
        output_dir = Path("example_results")
        output_dir.mkdir(exist_ok=True)

        cv2.imwrite(str(output_dir / "he_example.jpg"), cv2.cvtColor(he_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / "ihc_example.jpg"), cv2.cvtColor(ihc_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / "registered_ihc_example.jpg"), cv2.cvtColor(registered_ihc, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / "checkerboard_example.jpg"), cv2.cvtColor(checkerboard, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / "matches_example.jpg"), cv2.cvtColor(match_viz, cv2.COLOR_RGB2BGR))

        print(f"结果已保存到: {output_dir}")

    except Exception as e:
        print(f"图像配准示例失败: {e}")


def example_advanced_registration():
    """示例：高级配准功能"""
    print("\n=== 高级配准功能示例 ===")

    # 创建更复杂的测试图像
    size = (1024, 1024)
    he_image = np.zeros((size[1], size[0], 3), dtype=np.uint8)

    # 添加复杂的结构
    # 组织区域
    cv2.ellipse(he_image, (300, 300), (150, 100), 45, 0, 360, (180, 160, 140), -1)
    cv2.ellipse(he_image, (700, 400), (120, 80), -30, 0, 360, (160, 140, 120), -1)

    # 细胞核
    for _ in range(100):
        x, y = np.random.randint(50, size[0]-50), np.random.randint(50, size[1]-50)
        radius = np.random.randint(2, 6)
        color = np.random.randint(80, 180, 3)
        cv2.circle(he_image, (x, y), radius, color.tolist(), -1)

    # 血管
    cv2.line(he_image, (100, 500), (900, 600), (120, 80, 80), 4)
    cv2.line(he_image, (200, 200), (800, 300), (80, 120, 80), 3)

    # 添加噪声
    noise = np.random.normal(0, 5, he_image.shape).astype(np.int16)
    he_image = np.clip(he_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 创建变换后的IHC图像
    complex_transform = np.array([
        [1.08, 0.03, 40],
        [-0.02, 1.12, 25]
    ], dtype=np.float32)

    ihc_image = cv2.warpAffine(he_image, complex_transform, size)

    # 创建配准器并自定义参数
    registrar = ImageRegistration(
        orb_n_features=3000,
        orb_scale_factor=1.1,
        ransac_threshold=2.0,
        ransac_max_iters=8000,
        min_matches=15
    )

    # 执行配准
    print("执行高级配准...")
    result = registrar.register_images(ihc_image, he_image)

    print(f"高级配准结果:")
    print(f"- ORB特征点: {registrar.orb_n_features}")
    print(f"- RANSAC阈值: {registrar.ransac_threshold}")
    print(f"- 匹配点数量: {result['num_matches']}")
    print(f"- 内点数量: {result['num_inliers']}")
    print(f"- 内点比例: {result['inlier_ratio']:.1%}")

    # 获取配准摘要
    summary = registrar.get_registration_summary()
    print(f"变换信息:")
    transform_info = summary['transform_info']
    print(f"- 旋转角度: {transform_info['rotation']:.2f}°")
    print(f"- 缩放比例: X={transform_info['scale_x']:.3f}, Y={transform_info['scale_y']:.3f}")
    print(f"- 平移量: ({transform_info['translation'][0]:.1f}, {transform_info['translation'][1]:.1f})")
    print(f"- 剪切角度: {transform_info['shear']:.2f}°")

    # 应用变换
    registered_ihc = registrar.apply_transformation(ihc_image, he_image.shape[:2])

    # 测试点坐标变换
    test_points = np.array([[100, 100], [500, 500], [800, 300]])
    transformed_points = registrar.transform_points(test_points)
    print(f"点坐标变换示例:")
    for i, (src, dst) in enumerate(zip(test_points, transformed_points)):
        print(f"  点{i+1}: {src} -> {dst}")


def main():
    """主函数"""
    print("图像处理模块使用示例")
    print("=" * 60)

    # 运行示例
    example_wsi_loading()
    example_image_registration()
    example_advanced_registration()

    print("\n" + "=" * 60)
    print("示例运行完成！")
    print("\n使用说明:")
    print("1. 将实际的WSI文件路径替换到 example_wsi_loading() 中的 wsi_path")
    print("2. 根据需要调整配准参数")
    print("3. 查看生成的结果图像和报告")
    print("4. 参考 tests/test_registration.py 了解更多测试用例")


if __name__ == "__main__":
    main()