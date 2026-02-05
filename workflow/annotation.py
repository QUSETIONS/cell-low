#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标注数据结构和数据管理模块
定义完整的标注数据结构，支持手动和AI生成的标注
包含数据验证、持久化和查询功能
"""

import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, asdict, field
from enum import Enum
import numpy as np
from pathlib import Path
import pickle
import sqlite3
import warnings


class AnnotationType(Enum):
    """标注类型枚举"""
    POINT = "point"
    BOX = "box"
    POLYGON = "polygon"
    MASK = "mask"


class AnnotationSource(Enum):
    """标注来源枚举"""
    MANUAL = "manual"      # 手动标注
    AI_SUGGESTION = "ai_suggestion"  # AI建议
    AI_AUTO = "ai_auto"    # AI自动标注
    CORRECTED = "corrected"  # 修正后的标注


class ReviewStatus(Enum):
    """审核状态枚举"""
    PENDING = "pending"      # 待审核
    APPROVED = "approved"    # 已通过
    REJECTED = "rejected"    # 已拒绝
    MODIFIED = "modified"    # 已修改


class AnnotationClass(Enum):
    """标注类别枚举（可根据实际需求扩展）"""
    CELL = "cell"
    TISSUE = "tissue"
    LESION = "lesion"
    BLOOD_VESSEL = "blood_vessel"
    NUCLEUS = "nucleus"
    CYTOPLASM = "cytoplasm"
    MEMBRANE = "membrane"
    BACKGROUND = "background"
    UNKNOWN = "unknown"


@dataclass
class AnnotationGeometry:
    """标注几何信息"""
    annotation_type: AnnotationType
    coordinates: Union[List[Tuple[int, int]], np.ndarray, Tuple[int, int, int, int]]
    confidence: float = 1.0
    area: Optional[int] = None
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)

    def __post_init__(self):
        """后处理：自动计算面积和边界框"""
        if self.area is None or self.bbox is None:
            self._calculate_geometry_properties()

    def _calculate_geometry_properties(self):
        """计算几何属性"""
        if self.annotation_type == AnnotationType.POINT:
            x, y = self.coordinates
            self.area = 1
            self.bbox = (x, y, x, y)

        elif self.annotation_type == AnnotationType.BOX:
            x1, y1, x2, y2 = self.coordinates
            self.area = (x2 - x1) * (y2 - y1)
            self.bbox = (x1, y1, x2, y2)

        elif self.annotation_type == AnnotationType.POLYGON:
            if isinstance(self.coordinates, list):
                points = np.array(self.coordinates)
            else:
                points = self.coordinates

            # 计算边界框
            x_coords, y_coords = points[:, 0], points[:, 1]
            self.bbox = (int(x_coords.min()), int(y_coords.min()),
                        int(x_coords.max()), int(y_coords.max()))

            # 计算多边形面积（使用Shoelace公式）
            self.area = abs(np.sum((points[:-1, 0] * points[1:, 1] -
                                   points[1:, 0] * points[:-1, 1]))) / 2

        elif self.annotation_type == AnnotationType.MASK:
            if isinstance(self.coordinates, np.ndarray):
                mask = self.coordinates
                self.area = int(np.sum(mask > 0))
                # 计算mask的边界框
                y_coords, x_coords = np.where(mask > 0)
                if len(x_coords) > 0:
                    self.bbox = (int(x_coords.min()), int(y_coords.min()),
                               int(x_coords.max()), int(y_coords.max()))
                else:
                    self.bbox = (0, 0, 0, 0)

    def to_dict(self) -> Dict:
        """转换为字典格式"""
        result = asdict(self)
        result['annotation_type'] = self.annotation_type.value
        if isinstance(self.coordinates, np.ndarray):
            result['coordinates'] = self.coordinates.tolist()
        return result

    @classmethod
    def from_dict(cls, data: Dict) -> 'AnnotationGeometry':
        """从字典创建实例"""
        data = data.copy()
        data['annotation_type'] = AnnotationType(data['annotation_type'])
        return cls(**data)


@dataclass
class Annotation:
    """完整的标注数据结构"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    image_id: str = ""
    geometry: Optional[AnnotationGeometry] = None
    annotation_class: AnnotationClass = AnnotationClass.UNKNOWN
    source: AnnotationSource = AnnotationSource.MANUAL
    confidence: float = 1.0
    review_status: ReviewStatus = ReviewStatus.PENDING
    reviewer_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    parent_id: Optional[str] = None  # 父标注ID（用于修正关系）
    child_ids: List[str] = field(default_factory=list)  # 子标注ID列表
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外元数据
    notes: str = ""  # 标注备注
    tags: List[str] = field(default_factory=list)  # 标注标签

    def __post_init__(self):
        """后处理"""
        if isinstance(self.annotation_class, str):
            self.annotation_class = AnnotationClass(self.annotation_class)
        if isinstance(self.source, str):
            self.source = AnnotationSource(self.source)
        if isinstance(self.review_status, str):
            self.review_status = ReviewStatus(self.review_status)

    def update_timestamp(self):
        """更新时间戳"""
        self.updated_at = datetime.now()

    def approve(self, reviewer_id: str):
        """通过审核"""
        self.review_status = ReviewStatus.APPROVED
        self.reviewer_id = reviewer_id
        self.update_timestamp()

    def reject(self, reviewer_id: str, notes: str = ""):
        """拒绝标注"""
        self.review_status = ReviewStatus.REJECTED
        self.reviewer_id = reviewer_id
        if notes:
            self.notes = notes
        self.update_timestamp()

    def modify(self, reviewer_id: str, new_geometry: Optional[AnnotationGeometry] = None,
               new_class: Optional[AnnotationClass] = None, notes: str = ""):
        """修改标注"""
        self.review_status = ReviewStatus.MODIFIED
        self.reviewer_id = reviewer_id

        if new_geometry:
            self.geometry = new_geometry
        if new_class:
            self.annotation_class = new_class
        if notes:
            self.notes = notes

        self.update_timestamp()

    def to_dict(self) -> Dict:
        """转换为字典格式"""
        result = asdict(self)
        result['annotation_class'] = self.annotation_class.value
        result['source'] = self.source.value
        result['review_status'] = self.review_status.value
        result['created_at'] = self.created_at.isoformat()
        result['updated_at'] = self.updated_at.isoformat()

        if self.geometry:
            result['geometry'] = self.geometry.to_dict()

        # 处理numpy数组
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                result[key] = value.tolist()

        return result

    @classmethod
    def from_dict(cls, data: Dict) -> 'Annotation':
        """从字典创建实例"""
        data = data.copy()

        # 处理时间字段
        if 'created_at' in data:
            data['created_at'] = datetime.fromisoformat(data['created_at'])
        if 'updated_at' in data:
            data['updated_at'] = datetime.fromisoformat(data['updated_at'])

        # 处理几何信息
        if 'geometry' in data and data['geometry']:
            data['geometry'] = AnnotationGeometry.from_dict(data['geometry'])

        return cls(**data)


class AnnotationDatabase:
    """标注数据库管理类"""

    def __init__(self, db_path: str = "annotations.db"):
        """
        初始化数据库

        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self._init_database()

    def _init_database(self):
        """初始化数据库表结构"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 创建标注表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS annotations (
                id TEXT PRIMARY KEY,
                image_id TEXT NOT NULL,
                geometry TEXT,
                annotation_class TEXT NOT NULL,
                source TEXT NOT NULL,
                confidence REAL NOT NULL,
                review_status TEXT NOT NULL,
                reviewer_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                parent_id TEXT,
                child_ids TEXT,
                metadata TEXT,
                notes TEXT,
                tags TEXT
            )
        ''')

        # 创建索引
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_image_id ON annotations(image_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_review_status ON annotations(review_status)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_source ON annotations(source)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_annotation_class ON annotations(annotation_class)')

        conn.commit()
        conn.close()

    def add_annotation(self, annotation: Annotation) -> bool:
        """
        添加标注到数据库

        Args:
            annotation: 标注对象

        Returns:
            是否添加成功
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            data = annotation.to_dict()
            cursor.execute('''
                INSERT INTO annotations (
                    id, image_id, geometry, annotation_class, source, confidence,
                    review_status, reviewer_id, created_at, updated_at,
                    parent_id, child_ids, metadata, notes, tags
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data['id'], data['image_id'], json.dumps(data['geometry']) if data['geometry'] else None,
                data['annotation_class'], data['source'], data['confidence'],
                data['review_status'], data['reviewer_id'], data['created_at'], data['updated_at'],
                data['parent_id'], json.dumps(data['child_ids']),
                json.dumps(data['metadata']), data['notes'], json.dumps(data['tags'])
            ))

            conn.commit()
            conn.close()
            return True

        except Exception as e:
            print(f"添加标注失败: {e}")
            return False

    def get_annotation(self, annotation_id: str) -> Optional[Annotation]:
        """
        根据ID获取标注

        Args:
            annotation_id: 标注ID

        Returns:
            标注对象或None
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute('SELECT * FROM annotations WHERE id = ?', (annotation_id,))
            row = cursor.fetchone()

            conn.close()

            if row:
                return self._row_to_annotation(row)
            return None

        except Exception as e:
            print(f"获取标注失败: {e}")
            return None

    def get_annotations_by_image(self, image_id: str) -> List[Annotation]:
        """
        获取指定图像的所有标注

        Args:
            image_id: 图像ID

        Returns:
            标注列表
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute('SELECT * FROM annotations WHERE image_id = ? ORDER BY created_at', (image_id,))
            rows = cursor.fetchall()

            conn.close()

            return [self._row_to_annotation(row) for row in rows]

        except Exception as e:
            print(f"获取图像标注失败: {e}")
            return []

    def get_annotations_by_status(self, status: ReviewStatus) -> List[Annotation]:
        """
        根据审核状态获取标注

        Args:
            status: 审核状态

        Returns:
            标注列表
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute('SELECT * FROM annotations WHERE review_status = ? ORDER BY created_at',
                         (status.value,))
            rows = cursor.fetchall()

            conn.close()

            return [self._row_to_annotation(row) for row in rows]

        except Exception as e:
            print(f"获取状态标注失败: {e}")
            return []

    def get_ai_suggestions(self, image_id: str = None) -> List[Annotation]:
        """
        获取AI建议的标注

        Args:
            image_id: 可选的图像ID

        Returns:
            AI建议标注列表
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            if image_id:
                cursor.execute('''
                    SELECT * FROM annotations
                    WHERE source IN (?, ?) AND image_id = ? AND review_status = ?
                    ORDER BY created_at
                ''', (AnnotationSource.AI_SUGGESTION.value,
                     AnnotationSource.AI_AUTO.value, image_id, ReviewStatus.PENDING.value))
            else:
                cursor.execute('''
                    SELECT * FROM annotations
                    WHERE source IN (?, ?) AND review_status = ?
                    ORDER BY created_at
                ''', (AnnotationSource.AI_SUGGESTION.value,
                     AnnotationSource.AI_AUTO.value, ReviewStatus.PENDING.value))

            rows = cursor.fetchall()
            conn.close()

            return [self._row_to_annotation(row) for row in rows]

        except Exception as e:
            print(f"获取AI建议失败: {e}")
            return []

    def update_annotation(self, annotation: Annotation) -> bool:
        """
        更新标注

        Args:
            annotation: 更新后的标注对象

        Returns:
            是否更新成功
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            data = annotation.to_dict()
            cursor.execute('''
                UPDATE annotations SET
                    geometry = ?, annotation_class = ?, source = ?, confidence = ?,
                    review_status = ?, reviewer_id = ?, updated_at = ?,
                    parent_id = ?, child_ids = ?, metadata = ?, notes = ?, tags = ?
                WHERE id = ?
            ''', (
                json.dumps(data['geometry']) if data['geometry'] else None,
                data['annotation_class'], data['source'], data['confidence'],
                data['review_status'], data['reviewer_id'], data['updated_at'],
                data['parent_id'], json.dumps(data['child_ids']),
                json.dumps(data['metadata']), data['notes'], json.dumps(data['tags']),
                data['id']
            ))

            conn.commit()
            conn.close()
            return True

        except Exception as e:
            print(f"更新标注失败: {e}")
            return False

    def delete_annotation(self, annotation_id: str) -> bool:
        """
        删除标注

        Args:
            annotation_id: 标注ID

        Returns:
            是否删除成功
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute('DELETE FROM annotations WHERE id = ?', (annotation_id,))

            conn.commit()
            conn.close()
            return True

        except Exception as e:
            print(f"删除标注失败: {e}")
            return False

    def get_statistics(self, image_id: str = None) -> Dict[str, Any]:
        """
        获取标注统计信息

        Args:
            image_id: 可选的图像ID

        Returns:
            统计信息字典
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            if image_id:
                cursor.execute('SELECT source, review_status, COUNT(*) FROM annotations WHERE image_id = ? GROUP BY source, review_status', (image_id,))
            else:
                cursor.execute('SELECT source, review_status, COUNT(*) FROM annotations GROUP BY source, review_status')

            rows = cursor.fetchall()
            conn.close()

            stats = {
                'total_annotations': 0,
                'by_source': {},
                'by_status': {},
                'by_source_status': {}
            }

            for source, status, count in rows:
                stats['total_annotations'] += count

                if source not in stats['by_source']:
                    stats['by_source'][source] = 0
                stats['by_source'][source] += count

                if status not in stats['by_status']:
                    stats['by_status'][status] = 0
                stats['by_status'][status] += count

                key = f"{source}_{status}"
                stats['by_source_status'][key] = count

            return stats

        except Exception as e:
            print(f"获取统计信息失败: {e}")
            return {}

    def _row_to_annotation(self, row: sqlite3.Row) -> Annotation:
        """将数据库行转换为标注对象"""
        columns = [desc[0] for desc in row.cursor.description]
        data = dict(zip(columns, row))

        # 解析JSON字段
        if data['geometry']:
            data['geometry'] = json.loads(data['geometry'])
        if data['child_ids']:
            data['child_ids'] = json.loads(data['child_ids'])
        if data['metadata']:
            data['metadata'] = json.loads(data['metadata'])
        if data['tags']:
            data['tags'] = json.loads(data['tags'])

        return Annotation.from_dict(data)

    def export_annotations(self, image_id: str = None, format: str = "json") -> str:
        """
        导出标注数据

        Args:
            image_id: 可选的图像ID
            format: 导出格式 ("json", "coco")

        Returns:
            导出数据字符串
        """
        if image_id:
            annotations = self.get_annotations_by_image(image_id)
        else:
            annotations = []
            # 获取所有标注（这里简化处理）
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM annotations')
            rows = cursor.fetchall()
            conn.close()
            annotations = [self._row_to_annotation(row) for row in rows]

        if format == "json":
            return json.dumps([ann.to_dict() for ann in annotations], indent=2)
        elif format == "coco":
            return self._to_coco_format(annotations)
        else:
            raise ValueError(f"不支持的导出格式: {format}")

    def _to_coco_format(self, annotations: List[Annotation]) -> str:
        """转换为COCO格式"""
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": []
        }

        # 创建类别映射
        classes = set(ann.annotation_class for ann in annotations)
        category_map = {}
        for i, cls in enumerate(classes, 1):
            category_map[cls.value] = i
            coco_data["categories"].append({
                "id": i,
                "name": cls.value,
                "supercategory": "object"
            })

        # 处理每个标注
        for ann in annotations:
            if ann.geometry:
                coco_ann = {
                    "id": ann.id,
                    "image_id": ann.image_id,
                    "category_id": category_map[ann.annotation_class.value],
                    "bbox": list(ann.geometry.bbox) if ann.geometry.bbox else [],
                    "area": ann.geometry.area if ann.geometry.area else 0,
                    "iscrowd": 0
                }
                coco_data["annotations"].append(coco_ann)

        return json.dumps(coco_data, indent=2)


# 便捷函数
def create_annotation(annotation_type: AnnotationType,
                    coordinates: Union[List[Tuple[int, int]], np.ndarray],
                    annotation_class: AnnotationClass = AnnotationClass.UNKNOWN,
                    image_id: str = "",
                    source: AnnotationSource = AnnotationSource.MANUAL,
                    confidence: float = 1.0) -> Annotation:
    """
    创建标注的便捷函数

    Args:
        annotation_type: 标注类型
        coordinates: 坐标信息
        annotation_class: 标注类别
        image_id: 图像ID
        source: 标注来源
        confidence: 置信度

    Returns:
        标注对象
    """
    geometry = AnnotationGeometry(
        annotation_type=annotation_type,
        coordinates=coordinates,
        confidence=confidence
    )

    return Annotation(
        image_id=image_id,
        geometry=geometry,
        annotation_class=annotation_class,
        source=source,
        confidence=confidence
    )


# 示例使用
if __name__ == "__main__":
    print("标注数据结构示例")

    # 创建数据库
    db = AnnotationDatabase("example_annotations.db")

    # 创建手动标注
    manual_ann = create_annotation(
        annotation_type=AnnotationType.POINT,
        coordinates=(100, 200),
        annotation_class=AnnotationClass.CELL,
        image_id="image_001",
        source=AnnotationSource.MANUAL,
        confidence=1.0
    )

    # 创建AI建议标注
    ai_ann = create_annotation(
        annotation_type=AnnotationType.BOX,
        coordinates=(50, 50, 150, 180),
        annotation_class=AnnotationClass.LESION,
        image_id="image_001",
        source=AnnotationSource.AI_SUGGESTION,
        confidence=0.85
    )

    print(f"创建标注: {manual_ann.id}")
    print(f"标注类型: {manual_ann.geometry.annotation_type}")
    print(f"坐标: {manual_ann.geometry.coordinates}")
    print(f"面积: {manual_ann.geometry.area}")

    # 添加到数据库
    db.add_annotation(manual_ann)
    db.add_annotation(ai_ann)

    # 获取统计信息
    stats = db.get_statistics()
    print(f"统计信息: {stats}")

    # 获取AI建议
    ai_suggestions = db.get_ai_suggestions("image_001")
    print(f"AI建议数量: {len(ai_suggestions)}")

    # 审核AI建议
    if ai_suggestions:
        ai_suggestions[0].approve("reviewer_001")
        db.update_annotation(ai_suggestions[0])
        print(f"AI标注已审核: {ai_suggestions[0].review_status}")

    print("标注数据结构示例完成")