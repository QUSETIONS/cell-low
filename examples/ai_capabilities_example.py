#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI核心能力使用示例
演示SAM2分割和相似性检索的联合使用，实现"标一识百"功能
"""

import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from core.segmentation import SAM2Segmenter
from core.similarity import RegionSimilarityFinder, create_similarity_finder
from core.wsi_loader import WSILoader


def create_demo_image_with_cells():
    """创建包含细胞结构的演示图像"""
    height, width = 1024, 1024

    # 创建粉色背景（类似组织）
    image = np.full((height, width, 3), [220, 180, 180], dtype=np.uint8)

    # 添加不同类型的细胞结构
    cell_types = [
        # 类型1：圆形细胞（淋巴细胞）
        {"color": [150, 100, 150], "size_range": (8, 15), "count": 200},
        # 类型2：较大圆形细胞（肿瘤细胞）
        {"color": [200, 100, 100], "size_range": (15, 25), "count": 80},
        # 类型3：不规则细胞（间质细胞）
        {"color": [100, 150, 100], "size_range": (12, 20), "count": 150}
    ]

    for cell_type in cell_types:
        for _ in range(cell_type["count"]):
            x, y = np.random.randint(20, width-20), np.random.randint(20, height-20)
            size = np.random.randint(*cell_type["size_range"])

            # 绘制细胞核
            cv2.circle(image, (x, y), size, cell_type["color"], -1)
            # 添加细胞核细节
            cv2.circle(image, (x, y), size//2,
                      [max(0, c-30) for c in cell_type["color"]], -1)

    # 添加组织结构
    for _ in range(8):
        center = (np.random.randint(100, width-100), np.random.randint(100, height-100))
        radius = np.random.randint(50, 120)
        cv2.circle(image, center, radius, [180, 140, 140], 2)

    return image


def demo_segmentation_and_similarity():
    """演示分割和相似性检索的联合使用"""
    print("AI核心能力演示：标一识百")
    print("=" * 60)

    # 创建演示图像
    print("1. 创建演示图像...")
    image = create_demo_image_with_cells()

    # 保存原始图像
    output_dir = Path("ai_demo_results")
    output_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(output_dir / "original_image.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    # 初始化分割器
    print("2. 初始化分割器...")
    segmenter = SAM2Segmenter(fallback_enabled=True)

    # 让用户选择一个区域（这里我们模拟用户点击）
    print("3. 模拟用户标注...")
    query_x, query_y = 512, 512  # 图像中心
    click_point = [(query_x, query_y)]

    # 提取局部区域进行分割
    local_size = 256
    x1, y1 = query_x - local_size//2, query_y - local_size//2
    x2, y2 = x1 + local_size, y1 + local_size

    # 确保不超出边界
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

    local_region = image[y1:y2, x1:x2]

    # 调整点击坐标到局部区域
    local_click = [(query_x - x1, query_y - y1)]

    # 执行分割
    print("4. 执行分割...")
    seg_result = segmenter.segment_with_point(local_region, local_click)

    # 获取最佳分割掩码
    if len(seg_result.masks) > 0:
        best_mask_idx = np.argmax(seg_result.scores)
        mask = seg_result.masks[best_mask_idx]

        # 应用掩码
        masked_region = local_region.copy()
        mask_3d = np.stack([mask] * 3, axis=-1)
        masked_region = masked_region * mask_3d

        # 提取有效区域作为查询
        if np.any(mask):
            y_coords, x_coords = np.where(mask)
            y_min, y_max = y_coords.min(), y_coords.max()
            x_min, x_max = x_coords.min(), x_coords.max()
            query_patch = masked_region[y_min:y_max+1, x_min:x_max+1]
        else:
            query_patch = local_region

        # 保存分割结果
        mask_viz = segmenter.visualize_result(local_region, seg_result)
        cv2.imwrite(str(output_dir / "segmentation_result.jpg"),
                   cv2.cvtColor(mask_viz, cv2.COLOR_RGB2BGR))

        print(f"分割完成，置信度: {seg_result.scores[best_mask_idx]:.3f}")
    else:
        print("分割失败，使用矩形区域")
        query_patch = local_region

    # 调整查询区域大小
    query_patch = cv2.resize(query_patch, (128, 128))
    cv2.imwrite(str(output_dir / "query_patch.jpg"),
               cv2.cvtColor(query_patch, cv2.COLOR_RGB2BGR))

    # 初始化相似性查找器
    print("5. 初始化相似性检索...")
    finder = create_similarity_finder(
        patch_size=(128, 128),
        extractor_type="resnet50",
        similarity_threshold=0.7,
        device="auto"
    )

    # 构建相似性索引
    print("6. 构建图像相似性索引...")
    finder.build_similarity_index(image)

    # 查找相似区域
    print("7. 执行相似性检索（标一识百）...")
    similarity_result = finder.find_similar_regions(query_patch, max_results=50)

    print(f"找到 {len(similarity_result.coordinates)} 个相似区域")
    if similarity_result.similarities:
        print(f"相似度范围: {min(similarity_result.similarities):.3f} - {max(similarity_result.similarities):.3f}")
        print(f"平均相似度: {np.mean(similarity_result.similarities):.3f}")

    # 可视化相似性结果
    print("8. 创建可视化结果...")
    vis_image = finder.visualize_similar_regions(
        image, similarity_result,
        output_path=str(output_dir / "similarity_result.jpg")
    )

    # 创建综合分析图
    create_comprehensive_analysis(
        image, query_patch, seg_result if len(seg_result.masks) > 0 else None,
        similarity_result, output_dir
    )

    # 保存详细报告
    save_demo_report({
        "image_size": image.shape,
        "query_location": (query_x, query_y),
        "segmentation_scores": seg_result.scores.tolist() if len(seg_result.masks) > 0 else [],
        "similarity_results": len(similarity_result.coordinates),
        "similarity_scores": similarity_result.similarities,
        "threshold": finder.similarity_threshold
    }, output_dir)

    print(f"\n演示完成！结果保存在: {output_dir}")
    print("生成的文件:")
    for file_path in output_dir.glob("*"):
        if file_path.is_file():
            print(f"  - {file_path.name}")


def create_comprehensive_analysis(image, query_patch, seg_result, sim_result, output_dir):
    """创建综合分析图"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('AI核心能力演示：标一识百', fontsize=16)

    # 原始图像
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('原始病理图像')
    axes[0, 0].axis('off')

    # 查询区域
    axes[0, 1].imshow(query_patch)
    axes[0, 1].set_title('用户标注区域')
    axes[0, 1].axis('off')

    # 分割结果（如果有）
    if seg_result and len(seg_result.masks) > 0:
        mask_vis = seg_result.masks[np.argmax(seg_result.scores)]
        axes[0, 2].imshow(mask_vis, cmap='gray')
        axes[0, 2].set_title(f'分割结果 (置信度: {seg_result.scores[np.argmax(seg_result.scores)]:.3f})')
    else:
        axes[0, 2].text(0.5, 0.5, '分割不可用', ha='center', va='center',
                       transform=axes[0, 2].transAxes, fontsize=12)
        axes[0, 2].set_title('分割结果')
    axes[0, 2].axis('off')

    # 相似度分布
    if sim_result.similarities:
        axes[0, 3].hist(sim_result.similarities, bins=20, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 3].set_title('相似度分布')
        axes[0, 3].set_xlabel('相似度分数')
        axes[0, 3].set_ylabel('频次')
        axes[0, 3].axvline(x=np.mean(sim_result.similarities), color='red', linestyle='--',
                          label=f'平均值: {np.mean(sim_result.similarities):.3f}')
        axes[0, 3].legend()
    else:
        axes[0, 3].text(0.5, 0.5, '无相似区域', ha='center', va='center',
                       transform=axes[0, 3].transAxes, fontsize=12)
        axes[0, 3].set_title('相似度分布')

    # 显示前4个最相似的区域
    top_k = min(4, len(sim_result.coordinates))
    for i in range(top_k):
        row = 1
        col = i

        x, y = sim_result.coordinates[i]
        similarity = sim_result.similarities[i]
        similar_region = image[y:y+128, x:x+128]

        axes[row, col].imshow(similar_region)
        axes[row, col].set_title(f'相似区域{i+1}: {similarity:.3f}')
        axes[row, col].axis('off')

    # 隐藏未使用的子图
    for i in range(top_k, 4):
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig(str(output_dir / "comprehensive_analysis.png"), dpi=300, bbox_inches='tight')
    plt.close()


def save_demo_report(data, output_dir):
    """保存演示报告"""
    report_path = output_dir / "demo_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("AI核心能力演示报告\n")
        f.write("=" * 50 + "\n\n")

        f.write("功能概述:\n")
        f.write("- SAM2图像分割：精确识别用户标注的组织区域\n")
        f.write("- 相似性检索：在大图像中查找所有相似区域（标一识百）\n")
        f.write("- ResNet50特征提取：高效计算图像特征\n\n")

        f.write("演示结果:\n")
        f.write(f"- 图像尺寸: {data['image_size']}\n")
        f.write(f"- 用户标注位置: {data['query_location']}\n")

        if data['segmentation_scores']:
            f.write(f"- 分割置信度: {max(data['segmentation_scores']):.3f}\n")

        f.write(f"- 相似性阈值: {data['threshold']}\n")
        f.write(f"- 找到相似区域: {data['similarity_results']} 个\n")

        if data['similarity_scores']:
            scores = data['similarity_scores']
            f.write(f"- 相似度范围: {min(scores):.3f} - {max(scores):.3f}\n")
            f.write(f"- 平均相似度: {np.mean(scores):.3f}\n")

        f.write("\n应用场景:\n")
        f.write("1. 病理图像分析：快速识别相似的病变区域\n")
        f.write("2. 质量控制：查找图像中的重复错误\n")
        f.write("3. 研究分析：统计分析特定组织模式的分布\n")
        f.write("4. 辅助诊断：协助病理医生定位相似病灶\n")

    print(f"演示报告已保存: {report_path}")


def demo_advanced_workflow():
    """演示高级工作流：分割 + 相似性检索 + 结果筛选"""
    print("\n" + "=" * 60)
    print("高级工作流演示：多步骤智能分析")
    print("=" * 60)

    # 创建更复杂的测试图像
    image = create_demo_image_with_cells()

    # 初始化AI组件
    segmenter = SAM2Segmenter(fallback_enabled=True)
    finder = create_similarity_finder(
        patch_size=(96, 96),
        similarity_threshold=0.65,  # 较低的阈值以获得更多结果
        device="auto"
    )

    # 模拟多步骤分析流程
    print("步骤1: 构建全局相似性索引...")
    finder.build_similarity_index(image)

    # 模拟用户标注多个区域
    query_regions = []
    for center_point in [(300, 300), (700, 700), (512, 200)]:
        x, y = center_point
        local_region = image[y-64:y+64, x-64:x+64]
        query_regions.append(local_region)

    print(f"步骤2: 分析 {len(query_regions)} 个用户标注区域...")

    all_similar_regions = []
    for i, query_region in enumerate(query_regions):
        # 分割
        seg_result = segmenter.segment_with_point(query_region, [(64, 64)])

        # 相似性检索
        similarity_result = finder.find_similar_regions(query_region, max_results=20)

        all_similar_regions.extend(similarity_result.coordinates)
        print(f"  区域{i+1}: 找到 {len(similarity_result.coordinates)} 个相似区域")

    # 去重和聚类相似区域
    unique_regions = []
    min_distance = 100  # 最小距离阈值

    for region in all_similar_regions:
        is_unique = True
        for existing in unique_regions:
            distance = np.sqrt((region[0]-existing[0])**2 + (region[1]-existing[1])**2)
            if distance < min_distance:
                is_unique = False
                break
        if is_unique:
            unique_regions.append(region)

    print(f"步骤3: 去重后得到 {len(unique_regions)} 个独特的相似区域")

    # 创建可视化
    output_dir = Path("advanced_demo_results")
    output_dir.mkdir(exist_ok=True)

    vis_image = image.copy()
    for i, (x, y) in enumerate(unique_regions):
        cv2.rectangle(vis_image, (x, y), (x+96, y+96), (0, 255, 0), 2)
        cv2.putText(vis_image, f"R{i+1}", (x, y-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(str(output_dir / "advanced_workflow_result.jpg"),
               cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))

    print(f"高级工作流演示完成，结果保存在: {output_dir}")


def main():
    """主函数"""
    try:
        # 基础演示
        demo_segmentation_and_similarity()

        # 高级工作流演示
        demo_advanced_workflow()

        print("\n" + "=" * 60)
        print("所有AI功能演示完成！")
        print("核心能力验证:")
        print("✅ SAM2图像分割 - 精确识别目标区域")
        print("✅ 特征提取 - ResNet50高效计算图像特征")
        print("✅ 相似性检索 - FAISS加速的相似区域查找")
        print("✅ 标一识百 - 快速定位所有相似区域")
        print("✅ 可视化 - 直观展示分析结果")
        print("=" * 60)

    except Exception as e:
        print(f"演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()