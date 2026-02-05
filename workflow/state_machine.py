#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人机协同工作流状态机
实现完整的标注工作流管理，包括状态转换、统计记录和性能分析
支持人工标注、AI传播、审核确认等完整的协同工作流程
"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
import uuid
import warnings
import numpy as np
from pathlib import Path

from .annotation import (
    Annotation, AnnotationDatabase, AnnotationType, AnnotationClass,
    AnnotationSource, ReviewStatus, create_annotation
)
from core.similarity import RegionSimilarityFinder
from core.segmentation import SAM2Segmenter


class WorkflowState(Enum):
    """工作流状态枚举"""
    INITIALIZED = "initialized"           # 已初始化
    MANUAL_ANNOTATION = "manual_annotation"  # 手动标注
    AI_PROPAGATION = "ai_propagation"   # AI传播
    HUMAN_REVIEW = "human_review"       # 人工审核
    CONFIRMATION = "confirmation"       # 确认/修正
    COMPLETED = "completed"             # 已完成


class WorkflowEvent(Enum):
    """工作流事件枚举"""
    START_WORKFLOW = "start_workflow"
    ADD_MANUAL_ANNOTATION = "add_manual_annotation"
    TRIGGER_AI_PROPAGATION = "trigger_ai_propagation"
    START_REVIEW = "start_review"
    APPROVE_ANNOTATIONS = "approve_annotations"
    REJECT_ANNOTATIONS = "reject_annotations"
    MODIFY_ANNOTATIONS = "modify_annotations"
    COMPLETE_WORKFLOW = "complete_workflow"
    PAUSE_WORKFLOW = "pause_workflow"


@dataclass
class RoundStatistics:
    """轮次统计信息"""
    round_number: int
    start_time: datetime
    end_time: Optional[datetime] = None
    manual_annotations_count: int = 0
    ai_suggestions_count: int = 0
    approved_count: int = 0
    rejected_count: int = 0
    modified_count: int = 0
    acceptance_rate: float = 0.0
    modification_rate: float = 0.0
    total_time_seconds: Optional[float] = None
    notes: str = ""

    def calculate_rates(self):
        """计算接受率和修正率"""
        total_ai_annotations = self.ai_suggestions_count
        if total_ai_annotations > 0:
            self.acceptance_rate = self.approved_count / total_ai_annotations
            self.modification_rate = self.modified_count / total_ai_annotations

    def finish_round(self):
        """结束当前轮次"""
        self.end_time = datetime.now()
        if self.start_time:
            self.total_time_seconds = (self.end_time - self.start_time).total_seconds()
        self.calculate_rates()

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'round_number': self.round_number,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'manual_annotations_count': self.manual_annotations_count,
            'ai_suggestions_count': self.ai_suggestions_count,
            'approved_count': self.approved_count,
            'rejected_count': self.rejected_count,
            'modified_count': self.modified_count,
            'acceptance_rate': self.acceptance_rate,
            'modification_rate': self.modification_rate,
            'total_time_seconds': self.total_time_seconds,
            'notes': self.notes
        }


@dataclass
class WorkflowConfiguration:
    """工作流配置"""
    max_rounds: int = 10
    similarity_threshold: float = 0.7
    min_confidence_threshold: float = 0.5
    auto_approve_threshold: float = 0.9
    batch_size: int = 50
    enable_ai_auto_annotation: bool = True
    require_human_review: bool = True
    save_intermediate_results: bool = True
    reviewer_id: str = "default_reviewer"


class CollaborativeWorkflow:
    """人机协同工作流引擎"""

    def __init__(self,
                 image_id: str,
                 image_data: Optional[np.ndarray] = None,
                 db_path: str = "workflow_annotations.db",
                 config: Optional[WorkflowConfiguration] = None):
        """
        初始化工作流

        Args:
            image_id: 图像ID
            image_data: 图像数据（用于AI分析）
            db_path: 数据库路径
            config: 工作流配置
        """
        self.image_id = image_id
        self.image_data = image_data
        self.workflow_id = str(uuid.uuid4())
        self.config = config or WorkflowConfiguration()
        self.db = AnnotationDatabase(db_path)

        # 状态管理
        self.current_state = WorkflowState.INITIALIZED
        self.current_round = 0
        self.round_statistics: List[RoundStatistics] = []

        # AI组件（懒加载）
        self._similarity_finder = None
        self._segmenter = None

        # 事件回调
        self.event_callbacks: Dict[WorkflowEvent, List[Callable]] = {}

        print(f"工作流已初始化: {self.workflow_id}")

    @property
    def similarity_finder(self) -> Optional[RegionSimilarityFinder]:
        """获取相似性查找器（懒加载）"""
        if self._similarity_finder is None and self.image_data is not None:
            self._similarity_finder = RegionSimilarityFinder(
                similarity_threshold=self.config.similarity_threshold
            )
            print("相似性查找器已初始化")
        return self._similarity_finder

    @property
    def segmenter(self) -> Optional[SAM2Segmenter]:
        """获取分割器（懒加载）"""
        if self._segmenter is None:
            self._segmenter = SAM2Segmenter(fallback_enabled=True)
            print("分割器已初始化")
        return self._segmenter

    def add_event_callback(self, event: WorkflowEvent, callback: Callable):
        """添加事件回调函数"""
        if event not in self.event_callbacks:
            self.event_callbacks[event] = []
        self.event_callbacks[event].append(callback)

    def _trigger_event(self, event: WorkflowEvent, data: Any = None):
        """触发事件回调"""
        if event in self.event_callbacks:
            for callback in self.event_callbacks[event]:
                try:
                    callback(self, event, data)
                except Exception as e:
                    print(f"事件回调执行失败: {e}")

    def start_workflow(self):
        """启动工作流"""
        print(f"启动工作流: {self.workflow_id}")
        self.current_state = WorkflowState.MANUAL_ANNOTATION
        self.current_round = 1
        self._start_new_round()
        self._trigger_event(WorkflowEvent.START_WORKFLOW)

    def _start_new_round(self):
        """开始新的工作流轮次"""
        round_stats = RoundStatistics(
            round_number=self.current_round,
            start_time=datetime.now()
        )
        self.round_statistics.append(round_stats)
        print(f"开始第 {self.current_round} 轮标注")

    def add_manual_annotation(self,
                            annotation_type: AnnotationType,
                            coordinates: Any,
                            annotation_class: AnnotationClass,
                            confidence: float = 1.0,
                            notes: str = "") -> str:
        """
        添加手动标注

        Args:
            annotation_type: 标注类型
            coordinates: 坐标信息
            annotation_class: 标注类别
            confidence: 置信度
            notes: 备注

        Returns:
            标注ID
        """
        annotation = create_annotation(
            annotation_type=annotation_type,
            coordinates=coordinates,
            annotation_class=annotation_class,
            image_id=self.image_id,
            source=AnnotationSource.MANUAL,
            confidence=confidence
        )
        annotation.notes = notes

        success = self.db.add_annotation(annotation)
        if success:
            self._update_round_statistics(manual_count=1)
            self._trigger_event(WorkflowEvent.ADD_MANUAL_ANNOTATION, annotation)
            print(f"手动标注已添加: {annotation.id}")
            return annotation.id
        else:
            raise RuntimeError("添加手动标注失败")

    def trigger_ai_propagation(self) -> Dict[str, Any]:
        """
        触发AI传播

        Returns:
            传播结果统计
        """
        if self.current_state != WorkflowState.MANUAL_ANNOTATION:
            raise RuntimeError("当前状态不支持AI传播")

        if not self.similarity_finder:
            raise RuntimeError("相似性查找器未初始化")

        print("开始AI传播...")
        self.current_state = WorkflowState.AI_PROPAGATION
        self._trigger_event(WorkflowEvent.TRIGGER_AI_PROPAGATION)

        # 获取手动标注
        manual_annotations = self.db.get_annotations_by_image(self.image_id)
        manual_annotations = [ann for ann in manual_annotations if ann.source == AnnotationSource.MANUAL]

        if not manual_annotations:
            print("没有找到手动标注，跳过AI传播")
            self.current_state = WorkflowState.MANUAL_ANNOTATION
            return {"message": "没有手动标注"}

        # 构建相似性索引（如果需要）
        if self.image_data is not None:
            try:
                self.similarity_finder.build_similarity_index(self.image_data)
            except Exception as e:
                print(f"构建相似性索引失败: {e}")
                self.current_state = WorkflowState.MANUAL_ANNOTATION
                return {"error": str(e)}

        # 为每个手动标注查找相似区域
        ai_suggestions_created = 0
        for manual_ann in manual_annotations:
            try:
                similar_regions = self._find_similar_regions_for_annotation(manual_ann)

                for region_coord, similarity in similar_regions:
                    # 创建AI建议标注
                    ai_annotation = create_annotation(
                        annotation_type=manual_ann.geometry.annotation_type,
                        coordinates=region_coord,
                        annotation_class=manual_ann.annotation_class,
                        image_id=self.image_id,
                        source=AnnotationSource.AI_SUGGESTION,
                        confidence=similarity
                    )
                    ai_annotation.parent_id = manual_ann.id
                    ai_annotation.metadata = {
                        "similarity_score": similarity,
                        "workflow_round": self.current_round,
                        "source_annotation": manual_ann.id
                    }

                    success = self.db.add_annotation(ai_annotation)
                    if success:
                        ai_suggestions_created += 1

            except Exception as e:
                print(f"处理标注 {manual_ann.id} 时出错: {e}")

        self._update_round_statistics(ai_count=ai_suggestions_created)
        result = {
            "manual_annotations": len(manual_annotations),
            "ai_suggestions_created": ai_suggestions_created,
            "current_round": self.current_round
        }

        print(f"AI传播完成: 创建了 {ai_suggestions_created} 个AI建议")
        return result

    def _find_similar_regions_for_annotation(self, annotation: Annotation) -> List[Tuple[Any, float]]:
        """为给定标注查找相似区域"""
        if not self.similarity_finder or not annotation.geometry:
            return []

        try:
            # 提取查询区域
            query_region = self._extract_query_region(annotation)

            if query_region is not None:
                # 查找相似区域
                from core.similarity import SimilarityResult
                result: SimilarityResult = self.similarity_finder.find_similar_regions(
                    query_region, max_results=self.config.batch_size
                )

                return list(zip(result.coordinates, result.similarities))
            else:
                return []

        except Exception as e:
            print(f"查找相似区域失败: {e}")
            return []

    def _extract_query_region(self, annotation: Annotation) -> Optional[np.ndarray]:
        """从标注中提取查询区域"""
        if not self.image_data is not None or not annotation.geometry:
            return None

        try:
            if annotation.geometry.annotation_type == AnnotationType.BOX:
                x1, y1, x2, y2 = annotation.geometry.coordinates
                return self.image_data[y1:y2, x1:x2]

            elif annotation.geometry.annotation_type == AnnotationType.POINT:
                x, y = annotation.geometry.coordinates
                patch_size = 128
                x1, y1 = max(0, x - patch_size//2), max(0, y - patch_size//2)
                x2, y2 = min(self.image_data.shape[1], x + patch_size//2), \
                          min(self.image_data.shape[0], y + patch_size//2)
                return self.image_data[y1:y2, x1:x2]

            else:
                # 对于其他类型，使用边界框
                if annotation.geometry.bbox:
                    x1, y1, x2, y2 = annotation.geometry.bbox
                    return self.image_data[y1:y2, x1:x2]

        except Exception as e:
            print(f"提取查询区域失败: {e}")

        return None

    def start_review(self) -> Dict[str, Any]:
        """
        开始审核阶段

        Returns:
            待审核标注信息
        """
        print("开始人工审核阶段...")
        self.current_state = WorkflowState.HUMAN_REVIEW
        self._trigger_event(WorkflowEvent.START_REVIEW)

        # 获取待审核的AI建议
        pending_annotations = self.db.get_ai_suggestions(self.image_id)

        # 过滤高置信度的标注（可选自动通过）
        auto_approved = []
        manual_review = []

        for ann in pending_annotations:
            if ann.confidence >= self.config.auto_approve_threshold:
                ann.approve(self.config.reviewer_id)
                ann.source = AnnotationSource.AI_AUTO
                self.db.update_annotation(ann)
                auto_approved.append(ann.id)
            else:
                manual_review.append(ann)

        result = {
            "total_pending": len(pending_annotations),
            "auto_approved": len(auto_approved),
            "manual_review": len(manual_review),
            "review_annotations": [ann.to_dict() for ann in manual_review]
        }

        print(f"审核阶段: 自动通过 {len(auto_approved)} 个，需要人工审核 {len(manual_review)} 个")
        return result

    def approve_annotations(self, annotation_ids: List[str]) -> int:
        """
        批量通过标注

        Args:
            annotation_ids: 标注ID列表

        Returns:
            成功通过的标注数量
        """
        approved_count = 0
        for ann_id in annotation_ids:
            annotation = self.db.get_annotation(ann_id)
            if annotation:
                annotation.approve(self.config.reviewer_id)
                success = self.db.update_annotation(annotation)
                if success:
                    approved_count += 1

        self._update_round_statistics(approved_count=approved_count)
        self._trigger_event(WorkflowEvent.APPROVE_ANNOTATIONS, annotation_ids)
        print(f"已通过 {approved_count} 个标注")
        return approved_count

    def reject_annotations(self, annotation_ids: List[str], notes: str = "") -> int:
        """
        批量拒绝标注

        Args:
            annotation_ids: 标注ID列表
            notes: 拒绝原因

        Returns:
            成功拒绝的标注数量
        """
        rejected_count = 0
        for ann_id in annotation_ids:
            annotation = self.db.get_annotation(ann_id)
            if annotation:
                annotation.reject(self.config.reviewer_id, notes)
                success = self.db.update_annotation(annotation)
                if success:
                    rejected_count += 1

        self._update_round_statistics(rejected_count=rejected_count)
        self._trigger_event(WorkflowEvent.REJECT_ANNOTATIONS, annotation_ids)
        print(f"已拒绝 {rejected_count} 个标注")
        return rejected_count

    def modify_annotations(self, modifications: List[Dict[str, Any]]) -> int:
        """
        批量修改标注

        Args:
            modifications: 修改列表，每个元素包含 {
                "annotation_id": str,
                "new_geometry": Optional[AnnotationGeometry],
                "new_class": Optional[AnnotationClass],
                "notes": str
            }

        Returns:
            成功修改的标注数量
        """
        modified_count = 0
        for mod in modifications:
            annotation = self.db.get_annotation(mod["annotation_id"])
            if annotation:
                # 创建修正后的标注
                corrected_annotation = Annotation(
                    image_id=self.image_id,
                    geometry=mod.get("new_geometry", annotation.geometry),
                    annotation_class=mod.get("new_class", annotation.annotation_class),
                    source=AnnotationSource.CORRECTED,
                    confidence=1.0,  # 人工修正后置信度为1.0
                    review_status=ReviewStatus.APPROVED,
                    reviewer_id=self.config.reviewer_id,
                    parent_id=annotation.id,
                    notes=mod.get("notes", "")
                )

                success = self.db.add_annotation(corrected_annotation)
                if success:
                    # 更新原标注状态
                    annotation.review_status = ReviewStatus.MODIFIED
                    annotation.child_ids.append(corrected_annotation.id)
                    self.db.update_annotation(annotation)

                    modified_count += 1

        self._update_round_statistics(modified_count=modified_count)
        self._trigger_event(WorkflowEvent.MODIFY_ANNOTATIONS, modifications)
        print(f"已修改 {modified_count} 个标注")
        return modified_count

    def complete_round(self) -> Dict[str, Any]:
        """完成当前轮次"""
        if self.current_round == 0:
            raise RuntimeError("没有活动的工作流轮次")

        # 结束当前轮次统计
        current_stats = self.round_statistics[self.current_round - 1]
        current_stats.finish_round()

        # 检查是否需要继续下一轮
        total_stats = self.get_workflow_statistics()

        should_continue = (
            self.current_round < self.config.max_rounds and
            (total_stats["pending_ai_annotations"] > 0 or
             current_stats.acceptance_rate < 0.9)
        )

        result = {
            "round_completed": self.current_round,
            "statistics": current_stats.to_dict(),
            "should_continue": should_continue
        }

        if should_continue:
            self.current_round += 1
            self.current_state = WorkflowState.MANUAL_ANNOTATION
            self._start_new_round()
            print(f"开始第 {self.current_round} 轮")
        else:
            self.complete_workflow()

        return result

    def complete_workflow(self) -> Dict[str, Any]:
        """完成工作流"""
        print("工作流完成")
        self.current_state = WorkflowState.COMPLETED
        self._trigger_event(WorkflowEvent.COMPLETE_WORKFLOW)

        # 生成最终统计
        final_stats = self.get_workflow_statistics()

        # 导出结果
        if self.config.save_intermediate_results:
            export_path = f"workflow_results_{self.workflow_id}.json"
            self.export_results(export_path)

        return {
            "workflow_id": self.workflow_id,
            "image_id": self.image_id,
            "final_statistics": final_stats,
            "total_rounds": len(self.round_statistics)
        }

    def _update_round_statistics(self,
                                manual_count: int = 0,
                                ai_count: int = 0,
                                approved_count: int = 0,
                                rejected_count: int = 0,
                                modified_count: int = 0):
        """更新当前轮次统计"""
        if self.round_statistics:
            current_stats = self.round_statistics[-1]
            current_stats.manual_annotations_count += manual_count
            current_stats.ai_suggestions_count += ai_count
            current_stats.approved_count += approved_count
            current_stats.rejected_count += rejected_count
            current_stats.modified_count += modified_count

    def get_workflow_statistics(self) -> Dict[str, Any]:
        """获取工作流统计信息"""
        # 数据库统计
        db_stats = self.db.get_statistics(self.image_id)

        # 计算待审核数量
        pending_ai = len(self.db.get_ai_suggestions(self.image_id))

        # 轮次统计汇总
        total_rounds = len(self.round_statistics)
        total_manual = sum(r.manual_annotations_count for r in self.round_statistics)
        total_ai = sum(r.ai_suggestions_count for r in self.round_statistics)

        return {
            "workflow_id": self.workflow_id,
            "current_state": self.current_state.value,
            "current_round": self.current_round,
            "total_rounds_completed": total_rounds,
            "database_statistics": db_stats,
            "pending_ai_annotations": pending_ai,
            "total_manual_annotations": total_manual,
            "total_ai_suggestions": total_ai,
            "round_summaries": [r.to_dict() for r in self.round_statistics]
        }

    def export_results(self, output_path: str, format: str = "json"):
        """
        导出工作流结果

        Args:
            output_path: 输出路径
            format: 导出格式
        """
        try:
            # 导出标注数据
            annotations_json = self.db.export_annotations(self.image_id, format)

            # 添加工作流元数据
            workflow_data = {
                "workflow_id": self.workflow_id,
                "image_id": self.image_id,
                "statistics": self.get_workflow_statistics(),
                "config": {
                    "max_rounds": self.config.max_rounds,
                    "similarity_threshold": self.config.similarity_threshold,
                    "auto_approve_threshold": self.config.auto_approve_threshold
                },
                "annotations": json.loads(annotations_json)
            }

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(workflow_data, f, indent=2, ensure_ascii=False)

            print(f"工作流结果已导出: {output_path}")

        except Exception as e:
            print(f"导出结果失败: {e}")

    def get_pending_review_annotations(self) -> List[Annotation]:
        """获取待审核的标注"""
        return self.db.get_ai_suggestions(self.image_id)

    def get_workflow_progress(self) -> Dict[str, Any]:
        """获取工作流进度"""
        if self.current_round == 0:
            return {"progress": 0.0, "status": "未开始"}

        total_stats = self.get_workflow_statistics()

        # 简化的进度计算
        progress = min(1.0, self.current_round / self.config.max_rounds)

        return {
            "progress": progress,
            "current_round": self.current_round,
            "max_rounds": self.config.max_rounds,
            "current_state": self.current_state.value,
            "pending_reviews": total_stats["pending_ai_annotations"]
        }


# 便捷函数
def create_workflow(image_id: str,
                   image_data: Optional[np.ndarray] = None,
                   config: Optional[WorkflowConfiguration] = None) -> CollaborativeWorkflow:
    """
    创建工作流的便捷函数

    Args:
        image_id: 图像ID
        image_data: 图像数据
        config: 工作流配置

    Returns:
        工作流实例
    """
    return CollaborativeWorkflow(
        image_id=image_id,
        image_data=image_data,
        config=config
    )


# 示例使用
if __name__ == "__main__":
    print("人机协同工作流示例")

    # 创建测试图像
    image_data = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)

    # 创建工作流
    config = WorkflowConfiguration(
        max_rounds=3,
        similarity_threshold=0.7,
        auto_approve_threshold=0.9,
        require_human_review=True
    )

    workflow = create_workflow("test_image_001", image_data, config)

    # 添加事件监听
    def on_annotation_added(workflow, event, data):
        print(f"事件: {event.value}, 添加了标注")

    workflow.add_event_callback(WorkflowEvent.ADD_MANUAL_ANNOTATION, on_annotation_added)

    try:
        # 启动工作流
        workflow.start_workflow()

        # 添加手动标注
        ann_id = workflow.add_manual_annotation(
            annotation_type=AnnotationType.POINT,
            coordinates=(512, 512),
            annotation_class=AnnotationClass.CELL,
            confidence=1.0
        )

        # 触发AI传播
        propagation_result = workflow.trigger_ai_propagation()
        print(f"AI传播结果: {propagation_result}")

        # 开始审核
        review_result = workflow.start_review()
        print(f"审核结果: {review_result}")

        # 模拟审核操作（实际中需要用户交互）
        pending = workflow.get_pending_review_annotations()
        if pending:
            # 批准前几个标注
            to_approve = [ann.id for ann in pending[:3]]
            workflow.approve_annotations(to_approve)

        # 完成轮次
        round_result = workflow.complete_round()
        print(f"轮次完成结果: {round_result}")

        # 获取统计信息
        stats = workflow.get_workflow_statistics()
        print(f"工作流统计: {stats}")

    except Exception as e:
        print(f"工作流示例失败: {e}")

    print("人机协同工作流示例完成")