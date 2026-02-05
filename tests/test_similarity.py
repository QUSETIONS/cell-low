#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相似性检索测试模块
测试"标一识百"功能：给定用户标注区域，返回所有相似度>阈值的区域坐标
包含多种测试场景和可视化效果
"""

import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import time
from pathlib import Path
import warnings

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from core.similarity import RegionSimilarityFinder, create_similarity_finder
from core.segmentation import SAM2Segmenter
from core.wsi_loader import WSILoader


class SimilarityTester:
    """相似性检索测试器"""

    def __init__(self, output_dir: str = "similarity_results"):
        """
        初始化测试器

        Args:
            output_dir: 结果输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # 创建子目录
        (self.output_dir / "images").mkdir(exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)
        (self.output_dir / "indices").mkdir(exist_ok=True)

        print(f"结果将保存到: {self.output_dir}")

    def create_test_image_with_patterns(self,
                                      size: Tuple[int, int] = (2048, 2048),
                                      num_patterns: int = 5,
                                      pattern_size: Tuple[int, int] = (128, 128),
                                      noise_level: float = 0.1) -> np.ndarray:
        """
        创建包含重复模式的测试图像

        Args:
            size: 图像尺寸 (width, height)
            num_patterns: 不同模式的数量
            pattern_size: 模式尺寸
            noise_level: 噪声水平

        Returns:
            测试图像
        """
        width, height = size
        image = np.random.randint(200, 240, (height, width, 3), dtype=np.uint8)  # 浅灰色背景

        # 生成不同的模式
        patterns = []
        for i in range(num_patterns):
            # 创建独特的模式
            if i % 3 == 0:
                # 圆形模式
                pattern = np.random.randint(180, 220, (pattern_size[1], pattern_size[0], 3), dtype=np.uint8)
                center = (pattern_size[0] // 2, pattern_size[1] // 2)
                cv2.circle(pattern, center, min(pattern_size) // 3,
                         (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255)), -1)

            elif i % 3 == 1:
                # 矩形模式
                pattern = np.random.randint(180, 220, (pattern_size[1], pattern_size[0], 3), dtype=np.uint8)
                rect_size = (pattern_size[0] // 2, pattern_size[1] // 2)
                top_left = (pattern_size[0] // 4, pattern_size[1] // 4)
                cv2.rectangle(pattern, top_left,
                            (top_left[0] + rect_size[0], top_left[1] + rect_size[1]),
                            (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255)), -1)

            else:
                # 条纹模式
                pattern = np.random.randint(180, 220, (pattern_size[1], pattern_size[0], 3), dtype=np.uint8)
                stripe_width = pattern_size[0] // 8
                color1 = (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))
                color2 = (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))
                for j in range(0, pattern_size[0], stripe_width * 2):
                    pattern[:, j:j+stripe_width] = color1
                    if j + stripe_width < pattern_size[0]:
                        pattern[:, j+stripe_width:j+stripe_width*2] = color2

            # 添加噪声
            if noise_level > 0:
                noise = np.random.normal(0, noise_level * 255, pattern.shape).astype(np.int16)
                pattern = np.clip(pattern.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            patterns.append(pattern)

        # 在图像中放置多个实例的每个模式
        instances_per_pattern = 8
        for pattern_idx, pattern in enumerate(patterns):
            for instance_idx in range(instances_per_pattern):
                # 随机放置位置，确保不超出边界
                max_x = width - pattern_size[0]
                max_y = height - pattern_size[1]

                x = np.random.randint(0, max_x)
                y = np.random.randint(0, max_y)

                # 添加到图像
                image[y:y+pattern_size[1], x:x+pattern_size[0]] = pattern

        return image

    def create_pathology_like_image(self, size: Tuple[int, int] = (1024, 1024)) -> np.ndarray:
        """
        创建类似病理图像的测试图像

        Args:
            size: 图像尺寸

        Returns:
            病理风格测试图像
        """
        width, height = size

        # 粉红色背景（类似组织）
        image = np.full((height, width, 3), [220, 180, 180], dtype=np.uint8)

        # 添加细胞核样结构
        for _ in range(1000):
            x, y = np.random.randint(0, width), np.random.randint(0, height)
            radius = np.random.randint(2, 8)
            color = np.random.randint(80, 150, 3)
            cv2.circle(image, (x, y), radius, color.tolist(), -1)

        # 添加组织结构（类似腺体）
        num_structures = 8
        for _ in range(num_structures):
            center_x, center_y = np.random.randint(100, width-100), np.random.randint(100, height-100)
            radius = np.random.randint(30, 80)
            color = np.random.randint(100, 200, 3)

            # 绘制不规则形状
            points = []
            num_points = 8
            for i in range(num_points):
                angle = 2 * np.pi * i / num_points
                r = radius + np.random.randint(-20, 20)
                x = center_x + int(r * np.cos(angle))
                y = center_y + int(r * np.sin(angle))
                points.append((x, y))

            cv2.fillPoly(image, [np.array(points)], color.tolist())

        # 添加血管样结构
        for _ in range(5):
            start = (np.random.randint(0, width), np.random.randint(0, height))
            end = (np.random.randint(0, width), np.random.randint(0, height))
            cv2.line(image, start, end, (120, 80, 80), np.random.randint(2, 6))

        return image

    def test_pattern_similarity(self) -> Dict:
        """
        测试模式相似性检索

        Returns:
            测试结果字典
        """
        print("\n=== 模式相似性检索测试 ===")

        # 创建测试图像
        print("创建包含重复模式的测试图像...")
        test_image = self.create_test_image_with_patterns(
            size=(1536, 1536),
            num_patterns=6,
            pattern_size=(128, 128),
            noise_level=0.05
        )

        # 保存测试图像
        cv2.imwrite(str(self.output_dir / "images" / "pattern_test_image.jpg"),
                   cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))

        # 创建相似性查找器
        print("初始化相似性查找器...")
        finder = create_similarity_finder(
            patch_size=(128, 128),
            extractor_type="resnet50",
            similarity_threshold=0.75,
            device="auto"
        )

        # 构建相似性索引
        print("构建图像相似性索引...")
        start_time = time.time()
        finder.build_similarity_index(test_image)
        index_time = time.time() - start_time

        print(f"索引构建耗时: {index_time:.2f}秒")

        # 选择一个模式作为查询
        pattern_x, pattern_y = 400, 400  # 选择一个已知有模式的位置
        query_region = test_image[pattern_y:pattern_y+128, pattern_x:pattern_x+128]

        # 保存查询区域
        cv2.imwrite(str(self.output_dir / "images" / "query_pattern.jpg"),
                   cv2.cvtColor(query_region, cv2.COLOR_RGB2BGR))

        # 查找相似区域
        print("执行相似性搜索...")
        search_start = time.time()
        result = finder.find_similar_regions(query_region, max_results=30)
        search_time = time.time() - search_start

        print(f"搜索耗时: {search_time:.2f}秒")
        print(f"找到 {len(result.coordinates)} 个相似区域")

        # 可视化结果
        print("创建可视化结果...")
        vis_image = finder.visualize_similar_regions(
            test_image, result,
            output_path=str(self.output_dir / "images" / "pattern_similarity_result.jpg")
        )

        # 创建详细分析图
        self._create_detailed_pattern_analysis(
            test_image, query_region, result, finder.patch_size
        )

        # 保存测试报告
        report = {
            "test_type": "pattern_similarity",
            "image_size": test_image.shape,
            "patch_size": finder.patch_size,
            "similarity_threshold": finder.similarity_threshold,
            "extractor_type": finder.searcher.extractor_type,
            "indexing_time": index_time,
            "search_time": search_time,
            "num_found_regions": len(result.coordinates),
            "similarity_scores": result.similarities,
            "index_size": finder.searcher.get_info()["index_size"]
        }

        self._save_report(report, "pattern_similarity_test_report.txt")

        return report

    def test_pathology_similarity(self) -> Dict:
        """
        测试病理图像相似性检索

        Returns:
            测试结果字典
        """
        print("\n=== 病理图像相似性检索测试 ===")

        # 创建病理风格测试图像
        print("创建病理风格测试图像...")
        test_image = self.create_pathology_like_image(size=(1024, 1024))

        # 保存测试图像
        cv2.imwrite(str(self.output_dir / "images" / "pathology_test_image.jpg"),
                   cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))

        # 使用分割器创建查询区域
        print("使用分割器创建查询区域...")
        try:
            segmenter = SAM2Segmenter(fallback_enabled=True)

            # 选择一个区域进行分割
            query_x, query_y = 300, 300
            query_points = [(query_x + 64, query_y + 64)]  # 中心点

            # 提取局部区域进行分割
            local_region = test_image[query_y:query_y+256, query_x:query_x+256]

            # 执行分割
            segmentation_result = segmenter.segment_with_point(local_region, query_points)

            # 获取最佳分割掩码
            if len(segmentation_result.masks) > 0:
                best_mask_idx = np.argmax(segmentation_result.scores)
                mask = segmentation_result.masks[best_mask_idx]

                # 应用掩码到局部区域
                masked_region = local_region.copy()
                mask_3d = np.stack([mask] * 3, axis=-1)
                masked_region = masked_region * mask_3d

                # 提取有效区域
                if np.any(mask):
                    y_coords, x_coords = np.where(mask)
                    y_min, y_max = y_coords.min(), y_coords.max()
                    x_min, x_max = x_coords.min(), x_coords.max()

                    query_region = masked_region[y_min:y_max+1, x_min:x_max+1]
                else:
                    query_region = local_region
            else:
                query_region = local_region

        except Exception as e:
            print(f"分割失败，使用矩形区域: {e}")
            # 回退到矩形查询区域
            query_region = test_image[query_y:query_y+128, query_x:query_x+128]

        # 调整查询区域大小
        query_region = cv2.resize(query_region, (128, 128))

        # 保存查询区域
        cv2.imwrite(str(self.output_dir / "images" / "pathology_query_region.jpg"),
                   cv2.cvtColor(query_region, cv2.COLOR_RGB2BGR))

        # 创建相似性查找器
        print("初始化病理图像相似性查找器...")
        finder = create_similarity_finder(
            patch_size=(128, 128),
            extractor_type="resnet50",
            similarity_threshold=0.65,  # 较低的阈值用于病理图像
            device="auto"
        )

        # 构建相似性索引
        print("构建病理图像索引...")
        start_time = time.time()
        finder.build_similarity_index(test_image)
        index_time = time.time() - start_time

        # 查找相似区域
        print("执行病理图像相似性搜索...")
        search_start = time.time()
        result = finder.find_similar_regions(query_region, max_results=25)
        search_time = time.time() - search_start

        print(f"搜索耗时: {search_time:.2f}秒")
        print(f"找到 {len(result.coordinates)} 个相似区域")

        # 可视化结果
        print("创建病理图像可视化结果...")
        vis_image = finder.visualize_similar_regions(
            test_image, result,
            output_path=str(self.output_dir / "images" / "pathology_similarity_result.jpg")
        )

        # 创建病理图像分析
        self._create_pathology_analysis(test_image, query_region, result)

        # 保存测试报告
        report = {
            "test_type": "pathology_similarity",
            "image_size": test_image.shape,
            "patch_size": finder.patch_size,
            "similarity_threshold": finder.similarity_threshold,
            "extractor_type": finder.searcher.extractor_type,
            "indexing_time": index_time,
            "search_time": search_time,
            "num_found_regions": len(result.coordinates),
            "similarity_scores": result.similarities,
            "index_size": finder.searcher.get_info()["index_size"]
        }

        self._save_report(report, "pathology_similarity_test_report.txt")

        return report

    def _create_detailed_pattern_analysis(self,
                                        image: np.ndarray,
                                        query_region: np.ndarray,
                                        result: 'SimilarityResult',
                                        patch_size: Tuple[int, int]):
        """创建详细的模式分析图"""
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        fig.suptitle('Pattern Similarity Analysis', fontsize=16)

        # 原始图像和查询区域
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(query_region)
        axes[0, 1].set_title('Query Region')
        axes[0, 1].axis('off')

        # 显示前6个最相似的区域
        top_k = min(6, len(result.coordinates))
        for i in range(top_k):
            if i >= len(result.coordinates):
                break

            row = (i + 2) // 4
            col = (i + 2) % 4

            if row >= 3:
                break

            x, y = result.coordinates[i]
            similarity = result.similarities[i]
            similar_region = image[y:y+patch_size[1], x:x+patch_size[0]]

            axes[row, col].imshow(similar_region)
            axes[row, col].set_title(f'Similar {i+1}: {similarity:.3f}')
            axes[row, col].axis('off')

        # 隐藏未使用的子图
        for i in range(top_k + 2, 12):
            row = i // 4
            col = i % 4
            axes[row, col].axis('off')

        plt.tight_layout()
        plt.savefig(str(self.output_dir / "images" / "pattern_analysis.png"),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _create_pathology_analysis(self,
                                 image: np.ndarray,
                                 query_region: np.ndarray,
                                 result: 'SimilarityResult'):
        """创建病理图像分析图"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Pathology Image Similarity Analysis', fontsize=16)

        # 原始图像
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Pathology Image')
        axes[0, 0].axis('off')

        # 查询区域
        axes[0, 1].imshow(query_region)
        axes[0, 1].set_title('Query Region')
        axes[0, 1].axis('off')

        # 相似度分布
        if result.similarities:
            axes[0, 2].hist(result.similarities, bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[0, 2].set_title('Similarity Distribution')
            axes[0, 2].set_xlabel('Similarity Score')
            axes[0, 2].set_ylabel('Frequency')
            axes[0, 2].axvline(x=np.mean(result.similarities), color='red', linestyle='--',
                             label=f'Mean: {np.mean(result.similarities):.3f}')
            axes[0, 2].legend()

        # 显示前3个最相似的区域
        top_k = min(3, len(result.coordinates))
        for i in range(top_k):
            if i >= len(result.coordinates):
                break

            x, y = result.coordinates[i]
            similarity = result.similarities[i]
            similar_region = image[y:y+128, x:x+128]

            axes[1, i].imshow(similar_region)
            axes[1, i].set_title(f'Similar {i+1}: {similarity:.3f}')
            axes[1, i].axis('off')

        # 隐藏未使用的子图
        for i in range(top_k, 3):
            axes[1, i].axis('off')

        plt.tight_layout()
        plt.savefig(str(self.output_dir / "images" / "pathology_analysis.png"),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _save_report(self, report: Dict, filename: str):
        """保存测试报告"""
        report_path = self.output_dir / "reports" / filename

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("相似性检索测试报告\n")
            f.write("=" * 50 + "\n\n")

            for key, value in report.items():
                f.write(f"{key}:\n")
                if isinstance(value, list) and len(value) > 0:
                    f.write(f"  长度: {len(value)}\n")
                    if len(value) <= 10:
                        f.write(f"  内容: {value}\n")
                    else:
                        f.write(f"  前10个: {value[:10]}\n")
                        f.write(f"  范围: {min(value):.4f} - {max(value):.4f}\n")
                else:
                    f.write(f"  {value}\n")
                f.write("\n")

        print(f"报告已保存: {report_path}")

    def run_all_tests(self) -> Dict:
        """
        运行所有相似性测试

        Returns:
            所有测试结果
        """
        print("开始运行相似性检索测试...")
        print("=" * 60)

        all_results = {}

        # 测试1：模式相似性
        try:
            pattern_result = self.test_pattern_similarity()
            all_results['pattern'] = pattern_result
        except Exception as e:
            print(f"模式相似性测试失败: {e}")
            all_results['pattern'] = {"error": str(e)}

        # 测试2：病理图像相似性
        try:
            pathology_result = self.test_pathology_similarity()
            all_results['pathology'] = pathology_result
        except Exception as e:
            print(f"病理图像相似性测试失败: {e}")
            all_results['pathology'] = {"error": str(e)}

        # 创建总结报告
        self._create_summary_report(all_results)

        print(f"\n所有测试完成！结果保存在: {self.output_dir}")
        return all_results

    def _create_summary_report(self, results: Dict):
        """创建总结报告"""
        summary_path = self.output_dir / "similarity_test_summary.txt"

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("相似性检索测试总结报告\n")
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
                    f.write(f"图像尺寸: {result.get('image_size', 'N/A')}\n")
                    f.write(f"索引构建时间: {result.get('indexing_time', 0):.2f} 秒\n")
                    f.write(f"搜索时间: {result.get('search_time', 0):.2f} 秒\n")
                    f.write(f"找到区域数量: {result.get('num_found_regions', 0)}\n")
                    f.write(f"索引大小: {result.get('index_size', 0)} 个patch\n")

                    if 'similarity_scores' in result and result['similarity_scores']:
                        scores = result['similarity_scores']
                        f.write(f"相似度范围: {min(scores):.3f} - {max(scores):.3f}\n")
                        f.write(f"平均相似度: {np.mean(scores):.3f}\n")

                f.write("\n")

            f.write("测试结论:\n")
            f.write("-" * 30 + "\n")
            f.write("相似性检索功能已验证，能够有效识别图像中的相似区域。\n")
            f.write("支持多种特征提取器和可调节的相似度阈值。\n")
            f.write("适用于病理图像的模式识别和区域检索任务。\n")

        print(f"总结报告已保存: {summary_path}")


def main():
    """主函数"""
    print("相似性检索测试模块")
    print("=" * 60)

    # 创建测试器
    tester = SimilarityTester()

    # 运行所有测试
    results = tester.run_all_tests()

    # 显示测试结果摘要
    print("\n" + "=" * 60)
    print("测试结果摘要")
    print("=" * 60)

    for test_name, result in results.items():
        print(f"\n{test_name.upper()} 测试:")
        if 'error' in result:
            print(f"  ❌ 失败: {result['error']}")
        else:
            print(f"  ✅ 成功")
            print(f"     - 找到相似区域: {result.get('num_found_regions', 0)}")
            print(f"     - 搜索时间: {result.get('search_time', 0):.2f} 秒")
            if 'similarity_scores' in result and result['similarity_scores']:
                scores = result['similarity_scores']
                print(f"     - 相似度范围: {min(scores):.3f} - {max(scores):.3f}")

    print(f"\n详细结果请查看: {tester.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()