#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Human-in-the-Loop 病理分析系统
整合交互式学习、全片推理和报告生成功能
"""

import os
import sys
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
import pickle
import json
import logging
from dataclasses import dataclass
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import webbrowser
import tempfile

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class CellData:
    """细胞数据结构"""
    id: int
    x: float
    y: float
    features: np.ndarray
    label: Optional[int] = None  # 0: Normal, 1: Tumor, -1: Unlabeled
    confidence: Optional[float] = None
    source: str = "detection"  # detection, manual

    def to_dict(self) -> Dict:
        return {
            'id': self.id,
            'x': self.x,
            'y': self.y,
            'features': self.features.tolist(),
            'label': self.label,
            'confidence': self.confidence,
            'source': self.source
        }

    @classmethod
    def from_dict(cls, data: Dict):
        return cls(
            id=data['id'],
            x=data['x'],
            y=data['y'],
            features=np.array(data['features']),
            label=data.get('label'),
            confidence=data.get('confidence'),
            source=data.get('source', 'detection')
        )

class ActiveLearner:
    """
    主动学习引擎
    管理细胞检测、特征提取、模型训练和全片推理
    """

    def __init__(self, db_path: str = "wsi_data.db", model_path: str = "models/rf_model.pkl"):
        self.db_path = db_path
        self.model_path = model_path
        self.model = None
        self.training_history = []
        self.cell_feature_dim = 1024  # 假设特征维度

        # 初始化数据库
        self._init_database()

        # 加载或初始化模型
        self._load_or_create_model()

        logger.info(f"ActiveLearner initialized with DB: {db_path}")

    def _init_database(self):
        """初始化SQLite数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # 创建细胞数据表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS cells (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                x REAL NOT NULL,
                y REAL NOT NULL,
                features BLOB NOT NULL,
                label INTEGER DEFAULT -1,
                confidence REAL DEFAULT 0.0,
                source TEXT DEFAULT 'detection',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # 创建训练历史表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS training_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                n_samples INTEGER,
                accuracy REAL,
                precision REAL,
                recall REAL,
                f1_score REAL,
                model_config TEXT
            )
        ''')

        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")

    def _load_or_create_model(self):
        """加载或创建Random Forest模型"""
        try:
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    model_data = pickle.load(f)
                    self.model = model_data['model']
                    self.training_history = model_data.get('history', [])
                logger.info(f"Model loaded from {self.model_path}")
            else:
                # 创建新的Random Forest模型
                self.model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1
                )
                self.training_history = []
                logger.info("New Random Forest model created")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            self.training_history = []

    def save_model(self):
        """保存模型和训练历史"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

        model_data = {
            'model': self.model,
            'history': self.training_history,
            'created_at': datetime.now().isoformat()
        }

        with open(self.model_path, 'wb') as f:
            pickle.dump(model_data, f)

        logger.info(f"Model saved to {self.model_path}")

    def add_cells(self, cells: List[CellData]):
        """批量添加细胞数据到数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for cell in cells:
            # 将numpy数组序列化为bytes
            features_blob = sqlite3.Binary(pickle.dumps(cell.features))

            cursor.execute('''
                INSERT OR REPLACE INTO cells (id, x, y, features, label, confidence, source)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (cell.id, cell.x, cell.y, features_blob, cell.label, cell.confidence, cell.source))

        conn.commit()
        conn.close()
        logger.info(f"Added {len(cells)} cells to database")

    def get_labeled_cells(self) -> List[CellData]:
        """获取所有已标记的细胞数据"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT id, x, y, features, label, confidence, source
            FROM cells WHERE label != -1
            ORDER BY id
        ''')

        cells = []
        for row in cursor.fetchall():
            features = pickle.loads(row[3])
            cells.append(CellData(
                id=row[0], x=row[1], y=row[2], features=features,
                label=row[4], confidence=row[5], source=row[6]
            ))

        conn.close()
        return cells

    def get_unlabeled_cells(self, batch_size: int = 1000, offset: int = 0) -> List[CellData]:
        """获取未标记的细胞数据（分批读取）"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT id, x, y, features, label, confidence, source
            FROM cells WHERE label = -1
            ORDER BY id
            LIMIT ? OFFSET ?
        ''', (batch_size, offset))

        cells = []
        for row in cursor.fetchall():
            features = pickle.loads(row[3])
            cells.append(CellData(
                id=row[0], x=row[1], y=row[2], features=features,
                label=row[4], confidence=row[5], source=row[6]
            ))

        conn.close()
        return cells

    def count_unlabeled_cells(self) -> int:
        """统计未标记细胞数量"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('SELECT COUNT(*) FROM cells WHERE label = -1')
        count = cursor.fetchone()[0]

        conn.close()
        return count

    def train_model(self) -> Dict[str, float]:
        """使用已标记数据训练模型"""
        labeled_cells = self.get_labeled_cells()

        if len(labeled_cells) < 10:
            logger.warning("Not enough labeled data for training (need at least 10 samples)")
            return {}

        # 准备训练数据
        X = np.array([cell.features for cell in labeled_cells])
        y = np.array([cell.label for cell in labeled_cells])

        # 训练模型
        logger.info(f"Training model with {len(X)} samples...")
        self.model.fit(X, y)

        # 计算训练指标
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)

        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='binary', zero_division=0),
            'recall': recall_score(y, y_pred, average='binary', zero_division=0),
            'f1_score': f1_score(y, y_pred, average='binary', zero_division=0),
            'n_samples': len(X)
        }

        # 记录训练历史
        history_entry = {
            'timestamp': datetime.now().isoformat(),
            **metrics,
            'model_config': {
                'n_estimators': self.model.n_estimators,
                'max_depth': self.model.max_depth
            }
        }
        self.training_history.append(history_entry)

        # 保存到数据库
        self._save_training_history(metrics)

        # 保存模型
        self.save_model()

        logger.info(f"Model trained successfully. Metrics: {metrics}")
        return metrics

    def _save_training_history(self, metrics: Dict[str, float]):
        """保存训练历史到数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO training_history (n_samples, accuracy, precision, recall, f1_score, model_config)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            metrics['n_samples'],
            metrics['accuracy'],
            metrics['precision'],
            metrics['recall'],
            metrics['f1_score'],
            json.dumps({
                'n_estimators': self.model.n_estimators,
                'max_depth': self.model.max_depth
            })
        ))

        conn.commit()
        conn.close()

    def predict_whole_slide(self, progress_callback=None) -> Dict[str, Any]:
        """
        对全片进行批量推理
        返回预测结果和统计信息
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        total_unlabeled = self.count_unlabeled_cells()
        if total_unlabeled == 0:
            logger.info("No unlabeled cells to predict")
            return {'predictions': [], 'statistics': {}}

        logger.info(f"Starting whole slide inference for {total_unlabeled} cells...")

        all_predictions = []
        batch_size = 1000
        processed = 0

        # 分批处理避免内存溢出
        for offset in range(0, total_unlabeled, batch_size):
            batch = self.get_unlabeled_cells(batch_size, offset)
            if not batch:
                break

            # 准备批次数据
            X_batch = np.array([cell.features for cell in batch])

            # 批量预测
            y_pred = self.model.predict(X_batch)
            y_proba = self.model.predict_proba(X_batch)

            # 处理预测结果
            batch_predictions = []
            for i, cell in enumerate(batch):
                prediction = {
                    'id': cell.id,
                    'x': cell.x,
                    'y': cell.y,
                    'predicted_label': int(y_pred[i]),
                    'confidence': float(np.max(y_proba[i])),
                    'tumor_probability': float(y_proba[i][1]) if len(y_proba[i]) > 1 else 0.0
                }
                batch_predictions.append(prediction)

            all_predictions.extend(batch_predictions)

            # 更新数据库中的预测结果
            self._update_predictions(batch_predictions)

            processed += len(batch)

            # 调用进度回调
            if progress_callback:
                progress = processed / total_unlabeled
                progress_callback(progress, processed, total_unlabeled)

            logger.info(f"Processed {processed}/{total_unlabeled} cells ({processed/total_unlabeled*100:.1f}%)")

        # 计算统计信息
        statistics = self._calculate_prediction_statistics(all_predictions)

        logger.info(f"Whole slide inference completed. {len(all_predictions)} cells processed")

        return {
            'predictions': all_predictions,
            'statistics': statistics,
            'total_processed': len(all_predictions)
        }

    def _update_predictions(self, predictions: List[Dict]):
        """批量更新数据库中的预测结果"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for pred in predictions:
            cursor.execute('''
                UPDATE cells
                SET label = ?, confidence = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', (pred['predicted_label'], pred['confidence'], pred['id']))

        conn.commit()
        conn.close()

    def _calculate_prediction_statistics(self, predictions: List[Dict]) -> Dict[str, Any]:
        """计算预测统计信息"""
        if not predictions:
            return {}

        # 转换为numpy数组便于计算
        labels = np.array([p['predicted_label'] for p in predictions])
        confidences = np.array([p['confidence'] for p in predictions])
        tumor_probs = np.array([p['tumor_probability'] for p in predictions])

        statistics = {
            'total_cells': len(predictions),
            'tumor_cells': int(np.sum(labels == 1)),
            'normal_cells': int(np.sum(labels == 0)),
            'tumor_burden': float(np.mean(labels)),  # 肿瘤细胞比例
            'avg_confidence': float(np.mean(confidences)),
            'high_confidence_ratio': float(np.mean(confidences > 0.8)),
            'avg_tumor_probability': float(np.mean(tumor_probs)),
            'high_risk_cells': int(np.sum(tumor_probs > 0.7)),  # 高风险细胞数量
            'spatial_distribution': self._analyze_spatial_distribution(predictions)
        }

        return statistics

    def _analyze_spatial_distribution(self, predictions: List[Dict]) -> Dict[str, Any]:
        """分析细胞的空间分布"""
        if not predictions:
            return {}

        # 获取坐标
        x_coords = np.array([p['x'] for p in predictions])
        y_coords = np.array([p['y'] for p in predictions])
        labels = np.array([p['predicted_label'] for p in predictions])

        tumor_mask = labels == 1

        distribution = {
            'x_range': [float(np.min(x_coords)), float(np.max(x_coords))],
            'y_range': [float(np.min(y_coords)), float(np.max(y_coords))],
            'tumor_center': [
                float(np.mean(x_coords[tumor_mask])) if np.any(tumor_mask) else 0,
                float(np.mean(y_coords[tumor_mask])) if np.any(tumor_mask) else 0
            ],
            'tumor_density': float(np.sum(tumor_mask) / len(predictions)) if len(predictions) > 0 else 0
        }

        return distribution

    def get_training_history(self) -> List[Dict]:
        """获取训练历史"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT timestamp, n_samples, accuracy, precision, recall, f1_score, model_config
            FROM training_history
            ORDER BY timestamp
        ''')

        history = []
        for row in cursor.fetchall():
            history.append({
                'timestamp': row[0],
                'n_samples': row[1],
                'accuracy': row[2],
                'precision': row[3],
                'recall': row[4],
                'f1_score': row[5],
                'model_config': json.loads(row[6]) if row[6] else {}
            })

        conn.close()
        return history

    def generate_mock_data(self, n_cells: int = 1000, tumor_ratio: float = 0.3):
        """生成模拟数据用于测试"""
        logger.info(f"Generating {n_cells} mock cells with {tumor_ratio:.1%} tumor ratio...")

        cells = []
        for i in range(n_cells):
            # 模拟坐标（假设WSI尺寸为10000x10000）
            x = np.random.uniform(0, 10000)
            y = np.random.uniform(0, 10000)

            # 模拟特征（1024维）
            features = np.random.randn(1024)

            # 模拟标签
            is_tumor = np.random.random() < tumor_ratio
            label = 1 if is_tumor else 0

            # 创建细胞数据
            cell = CellData(
                id=i + 1,
                x=x,
                y=y,
                features=features,
                label=label if i < int(n_cells * 0.1) else -1,  # 前10%作为已标记数据
                confidence=0.8 if label != -1 else 0.0,
                source="mock"
            )
            cells.append(cell)

        self.add_cells(cells)
        logger.info(f"Generated {len(cells)} mock cells")

        return cells