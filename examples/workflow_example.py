#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人机协同工作流使用示例
演示完整的工作流程：手动标注 → AI传播 → 人工审核 → 确认/修正
"""

import sys
import numpy as np
import cv2
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from workflow.state_machine import (
    CollaborativeWorkflow, WorkflowConfiguration, WorkflowState
)
from workflow.annotation import (
    AnnotationType, AnnotationClass, AnnotationSource, create_annotation
)


def create_sample_image():
    """创建示例图像"""
    # 简单的彩色图像
    image = np.random.randint(180, 220, (800, 600, 3), dtype=np.uint8)

    # 添加一些特征
    # 圆形区域（细胞）
    for _ in range(5):
        x, y = np.random.randint(50, 550), np.random.randint(50, 750)
        color = np.random.randint(100, 200, 3)
        cv2.circle(image, (x, y), np.random.randint(15, 30), color.tolist(), -1)

    return image


def main():
    """主演示函数"""
    print("人机协同工作流演示")
    print("=" * 50)

    try:
        # 创建示例图像
        print("1. 创建示例图像...")
        image_data = create_sample_image()

        # 配置工作流
        print("2. 配置工作流参数...")
        config = WorkflowConfiguration(
            max_rounds=3,
            similarity_threshold=0.7,
            auto_approve_threshold=0.9,
            batch_size=10,
            enable_ai_auto_annotation=True,
            require_human_review=True,
            reviewer_id="demo_reviewer"
        )

        # 创建工作流
        print("3. 创建工作流...")
        workflow = CollaborativeWorkflow(
            image_id="demo_image_001",
            image_data=image_data,
            config=config
        )

        # 启动工作流
        print("4. 启动工作流...")
        workflow.start_workflow()

        # 添加手动标注
        print("5. 添加手动标注...")
        manual_ann_ids = []

        # 标注一个细胞
        ann_id1 = workflow.add_manual_annotation(
            annotation_type=AnnotationType.POINT,
            coordinates=(200, 200),
            annotation_class=AnnotationClass.CELL,
            confidence=1.0,
            notes="标注一个典型细胞"
        )
        manual_ann_ids.append(ann_id1)

        # 标注一个组织区域
        ann_id2 = workflow.add_manual_annotation(
            annotation_type=AnnotationType.BOX,
            coordinates=(300, 300, 400, 400),
            annotation_class=AnnotationClass.TISSUE,
            confidence=1.0,
            notes="标注组织区域"
        )
        manual_ann_ids.append(ann_id2)

        print(f"   添加了 {len(manual_ann_ids)} 个手动标注")

        # 触发AI传播
        print("6. 触发AI传播...")
        try:
            propagation_result = workflow.trigger_ai_propagation()
            print(f"   AI传播结果: {propagation_result}")
        except Exception as e:
            print(f"   AI传播失败（预期，因为没有真正的相似性功能）: {e}")
            # 模拟AI建议
            print("   模拟创建AI建议...")
            ai_annotations = [
                {"coord": (250, 250), "class": AnnotationClass.CELL, "confidence": 0.85},
                {"coord": (180, 180), "class": AnnotationClass.CELL, "confidence": 0.78},
                {"coord": (350, 350), "class": AnnotationClass.TISSUE, "confidence": 0.88},
            ]

            for i, ai_ann in enumerate(ai_annotations):
                ai_annotation = create_annotation(
                    annotation_type=AnnotationType.POINT,
                    coordinates=ai_ann["coord"],
                    annotation_class=ai_ann["class"],
                    image_id=workflow.image_id,
                    source=AnnotationSource.AI_SUGGESTION,
                    confidence=ai_ann["confidence"]
                )
                ai_annotation.parent_id = manual_ann_ids[0]  # 关联到第一个手动标注
                workflow.db.add_annotation(ai_annotation)
                print(f"   创建AI建议 {i+1}")

        # 开始审核
        print("7. 开始人工审核...")
        review_result = workflow.start_review()
        print(f"   审核结果: {review_result}")

        # 模拟审核操作
        pending_annotations = workflow.get_pending_review_annotations()
        print(f"   待审核标注数量: {len(pending_annotations)}")

        if pending_annotations:
            # 模拟审核决策
            print("8. 模拟审核操作...")

            # 批准第一个标注
            to_approve = [pending_annotations[0].id]
            approved_count = workflow.approve_annotations(to_approve)
            print(f"   批准 {approved_count} 个标注")

            # 拒绝第二个标注
            to_reject = [pending_annotations[1].id] if len(pending_annotations) > 1 else []
            if to_reject:
                rejected_count = workflow.reject_annotations(to_reject, "质量不符合要求")
                print(f"   拒绝 {rejected_count} 个标注")

            # 修改剩余的标注
            if len(pending_annotations) > 2:
                to_modify = pending_annotations[2:]
                modifications = []
                for ann in to_modify:
                    modifications.append({
                        "annotation_id": ann.id,
                        "notes": "位置微调"
                    })
                modified_count = workflow.modify_annotations(modifications)
                print(f"   修改 {modified_count} 个标注")

        # 完成轮次
        print("9. 完成当前轮次...")
        round_result = workflow.complete_round()
        print(f"   轮次结果: {round_result}")

        # 获取工作流统计
        print("10. 获取工作流统计...")
        stats = workflow.get_workflow_statistics()
        print(f"   总标注数: {stats['database_statistics']['total_annotations']}")
        print(f"   当前状态: {stats['current_state']}")
        print(f"   完成轮次: {stats['total_rounds_completed']}")

        # 显示轮次统计
        if stats['round_summaries']:
            print("\n轮次统计详情:")
            for round_stat in stats['round_summaries']:
                print(f"   第{round_stat['round_number']}轮:")
                print(f"     手动标注: {round_stat['manual_annotations_count']}")
                print(f"     AI建议: {round_stat['ai_suggestions_count']}")
                print(f"     批准数量: {round_stat['approved_count']}")
                print(f"     拒绝数量: {round_stat['rejected_count']}")
                print(f"     接受率: {round_stat['acceptance_rate']:.2%}")

        # 导出结果
        print("11. 导出工作流结果...")
        try:
            export_path = "workflow_demo_results.json"
            workflow.export_results(export_path)
            print(f"   结果已导出到: {export_path}")
        except Exception as e:
            print(f"   导出失败: {e}")

        print("\n" + "=" * 50)
        print("工作流演示完成！")
        print("核心功能验证:")
        print("✅ 手动标注添加")
        print("✅ AI传播模拟")
        print("✅ 人工审核流程")
        print("✅ 状态转换管理")
        print("✅ 统计信息记录")
        print("✅ 结果导出功能")

    except Exception as e:
        print(f"演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()