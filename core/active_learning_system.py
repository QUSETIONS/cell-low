#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增量学习系统 - Human-in-the-Loop病理分析工作流的大脑

功能：实现"标注一个，教会一片"的Active Learning核心逻辑
技术：SGDClassifier + ResNet18特征向量

工作流程：
1. Query: 数据库查出所有 label != -1 (人工标注) 的细胞特征
2. Fit: model.fit(X_labeled, y_labeled)
3. Predict: 数据库查出所有 label == -1 (未标注) 的细胞特征
4. Update: 将预测结果写回数据库字段 prediction 和 tumor_prob

为什么选择SGDClassifier：
- 毫秒级训练速度，适合实时交互
- 支持增量学习，可以逐步优化模型
- 内存占用小，适合处理大量细胞
- 提供概率输出，便于置信度评估
"""

import os
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import pickle
from datetime import datetime
import json

# 第三方库
try:
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .cell_feature_extractor import CellFeatureExtractor

# 配置日志
logger = logging.getLogger(__name__)


class CellLearningSystem:
    """细胞学习系统 - 实现"标注一个，教会一片"的Active Learning"""

    def __init__(self,
                 feature_extractor: Optional[CellFeatureExtractor] = None,
                 model_params: Optional[Dict[str, Any]] = None,
                 cache_dir: Optional[str] = None):
        """
        初始化学习系统

        Args:
            feature_extractor: 特征提取器实例
            model_params: SGDClassifier参数
            cache_dir: 模型和数据缓存目录
        """
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.feature_extractor = feature_extractor or CellFeatureExtractor()

        # SGDClassifier默认参数 (针对细胞分类优化)
        default_params = {
            'loss': 'log_loss',           # 逻辑回归，提供概率输出
            'penalty': 'l2',             # L2正则化，防止过拟合
            'alpha': 1e-4,               # 正则化强度
            'max_iter': 1000,            # 最大迭代次数
            'random_state': 42,          # 随机种子
            'learning_rate': 'adaptive', # 自适应学习率
            'eta0': 0.01,               # 初始学习率
            'tol': 1e-3,                # 收敛阈值
        }

        if model_params:
            default_params.update(model_params)

        self.model_params = default_params

        # 初始化模型和标准化器
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.model = None
        self.is_trained = False

        # 学习统计
        self.training_count = 0
        self.prediction_count = 0
        self.last_training_time = None

        # 类别映射 (可动态更新)
        self.label_mapping = {
            -1: "未标注",
            0: "正常细胞",
            1: "肿瘤细胞",
            2: "可疑细胞",
            3: "其他"
        }

        logger.info(f"CellLearningSystem初始化完成")
        logger.info(f"模型参数: {self.model_params}")

        # 尝试加载已有模型
        self._load_model()

    def _load_model(self):
        """加载已训练的模型"""
        if not self.cache_dir:
            return

        model_path = self.cache_dir / "cell_classifier.pkl"
        scaler_path = self.cache_dir / "feature_scaler.pkl"

        try:
            if model_path.exists() and SKLEARN_AVAILABLE:
                with open(model_path, 'rb') as f:
                    model_data = pickle.load(f)

                self.model = model_data.get('model')
                self.is_trained = model_data.get('is_trained', False)
                self.training_count = model_data.get('training_count', 0)
                self.label_mapping = model_data.get('label_mapping', self.label_mapping)

                if scaler_path.exists():
                    with open(scaler_path, 'rb') as f:
                        self.scaler = pickle.load(f)

                logger.info(f"模型加载成功: 训练次数={self.training_count}")

        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            self.model = None
            self.is_trained = False

    def _save_model(self):
        """保存模型到文件"""
        if not self.cache_dir or not self.model:
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        model_path = self.cache_dir / "cell_classifier.pkl"
        scaler_path = self.cache_dir / "feature_scaler.pkl"

        try:
            # 保存模型
            model_data = {
                'model': self.model,
                'is_trained': self.is_trained,
                'training_count': self.training_count,
                'last_training_time': self.last_training_time,
                'label_mapping': self.label_mapping,
                'model_params': self.model_params
            }

            with open(model_path, 'wb') as f:
                pickle.dump(model_data, f)

            # 保存标准化器
            if self.scaler:
                with open(scaler_path, 'wb') as f:
                    pickle.dump(self.scaler, f)

            logger.info(f"模型已保存: {model_path}")

        except Exception as e:
            logger.error(f"模型保存失败: {str(e)}")

    def prepare_training_data(self, labeled_cells: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备训练数据

        Args:
            labeled_cells: 已标注细胞列表，每个细胞包含'features'和'label'字段

        Returns:
            (X, y) 训练特征和标签
        """
        if not labeled_cells:
            return np.array([]), np.array([])

        features = []
        labels = []

        for cell in labeled_cells:
            cell_features = cell.get('features')
            cell_label = cell.get('label')

            if cell_features is not None and cell_label is not None:
                features.append(np.array(cell_features))
                labels.append(int(cell_label))

        if not features:
            return np.array([]), np.array([])

        X = np.array(features)
        y = np.array(labels)

        logger.info(f"训练数据准备完成: {X.shape[0]} 个样本, {X.shape[1]} 个特征维度")
        logger.info(f"标签分布: {np.bincount(y + 1)}")  # +1 处理负标签

        return X, y

    def train_incremental(self, labeled_cells: List[Dict[str, Any]],
                         force_retrain: bool = False) -> Dict[str, Any]:
        """
        增量训练模型

        Args:
            labeled_cells: 已标注细胞列表
            force_retrain: 是否强制重新训练

        Returns:
            训练结果字典
        """
        if not SKLEARN_AVAILABLE:
            logger.error("Scikit-learn不可用，无法训练模型")
            return {'success': False, 'error': 'Scikit-learn not available'}

        # 准备训练数据
        X, y = self.prepare_training_data(labeled_cells)

        if len(X) == 0:
            logger.warning("没有有效的训练数据")
            return {'success': False, 'error': 'No valid training data'}

        try:
            # 特征标准化
            if self.scaler is None:
                self.scaler = StandardScaler()

            X_scaled = self.scaler.fit_transform(X)

            # 创建或更新模型
            if self.model is None or force_retrain:
                logger.info("创建新的SGDClassifier模型")
                self.model = SGDClassifier(**self.model_params)
                self.is_trained = False

            # 训练模型
            if self.is_trained and not force_retrain:
                # 增量学习：使用部分数据进行warm_start
                logger.info("执行增量学习...")
                self.model.partial_fit(X_scaled, y, classes=np.unique(y))
            else:
                # 初始训练
                logger.info("执行初始训练...")
                self.model.fit(X_scaled, y)
                self.is_trained = True

            # 更新统计
            self.training_count += 1
            self.last_training_time = datetime.now()

            # 评估模型性能
            train_score = self.model.score(X_scaled, y)

            # 保存模型
            self._save_model()

            result = {
                'success': True,
                'training_samples': len(X),
                'feature_dimensions': X.shape[1],
                'train_accuracy': float(train_score),
                'training_count': self.training_count,
                'label_distribution': dict(zip(np.unique(y), np.bincount(y))),
                'model_params': self.model_params
            }

            logger.info(f"模型训练完成: 准确率={train_score:.3f}, 样本数={len(X)}")

            return result

        except Exception as e:
            logger.error(f"模型训练失败: {str(e)}")
            return {'success': False, 'error': str(e)}

    def predict_batch(self, unlabeled_cells: List[Dict[str, Any]],
                     return_probabilities: bool = True) -> Dict[str, Any]:
        """
        批量预测未标注细胞

        Args:
            unlabeled_cells: 未标注细胞列表
            return_probabilities: 是否返回概率预测

        Returns:
            预测结果字典
        """
        if not self.is_trained or self.model is None:
            logger.warning("模型尚未训练")
            return {'success': False, 'error': 'Model not trained'}

        if not unlabeled_cells:
            return {'success': True, 'predictions': [], 'probabilities': []}

        try:
            # 准备预测数据
            features = []
            cell_ids = []

            for cell in unlabeled_cells:
                cell_id = cell.get('id')
                cell_features = cell.get('features')

                if cell_id is not None and cell_features is not None:
                    features.append(np.array(cell_features))
                    cell_ids.append(cell_id)

            if not features:
                logger.warning("没有有效的预测数据")
                return {'success': True, 'predictions': [], 'probabilities': []}

            X = np.array(features)

            # 特征标准化
            if self.scaler:
                X_scaled = self.scaler.transform(X)
            else:
                X_scaled = X

            # 批量预测
            predictions = self.model.predict(X_scaled)

            result = {
                'success': True,
                'cell_ids': cell_ids,
                'predictions': predictions.tolist(),
                'prediction_count': len(predictions)
            }

            # 如果需要概率预测
            if return_probabilities and hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X_scaled)
                result['probabilities'] = probabilities.tolist()

                # 添加最大概率（置信度）
                max_probs = np.max(probabilities, axis=1)
                result['confidences'] = max_probs.tolist()

            self.prediction_count += len(predictions)

            logger.info(f"批量预测完成: {len(predictions)} 个细胞")

            return result

        except Exception as e:
            logger.error(f"批量预测失败: {str(e)}")
            return {'success': False, 'error': str(e)}

    def predict_single(self, features: np.ndarray, return_probability: bool = True) -> Dict[str, Any]:
        """
        单个细胞预测

        Args:
            features: 细胞特征向量
            return_probability: 是否返回概率

        Returns:
            预测结果
        """
        if not self.is_trained or self.model is None:
            return {'success': False, 'error': 'Model not trained'}

        try:
            # 特征标准化
            if self.scaler:
                features_scaled = self.scaler.transform(features.reshape(1, -1))
            else:
                features_scaled = features.reshape(1, -1)

            # 预测
            prediction = self.model.predict(features_scaled)[0]

            result = {
                'success': True,
                'prediction': int(prediction),
                'label_name': self.label_mapping.get(prediction, f"类别{prediction}")
            }

            # 如果需要概率
            if return_probability and hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_scaled)[0]
                result['probabilities'] = probabilities.tolist()
                result['confidence'] = float(np.max(probabilities))

            return result

        except Exception as e:
            logger.error(f"单个细胞预测失败: {str(e)}")
            return {'success': False, 'error': str(e)}

    def update_cell_database(self, unlabeled_cells: List[Dict[str, Any]],
                           predictions_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        更新细胞数据库，将预测结果写回

        Args:
            unlabeled_cells: 未标注细胞列表
            predictions_result: 预测结果

        Returns:
            更新后的细胞列表
        """
        if not predictions_result.get('success'):
            logger.warning("预测失败，无法更新数据库")
            return unlabeled_cells

        try:
            cell_ids = predictions_result.get('cell_ids', [])
            predictions = predictions_result.get('predictions', [])
            probabilities = predictions_result.get('probabilities', [])
            confidences = predictions_result.get('confidences', [])

            updated_cells = []

            for i, cell in enumerate(unlabeled_cells):
                cell_id = cell.get('id')

                if cell_id in cell_ids:
                    idx = cell_ids.index(cell_id)

                    # 更新细胞信息
                    updated_cell = cell.copy()
                    updated_cell['prediction'] = predictions[idx]
                    updated_cell['prediction_label'] = self.label_mapping.get(
                        predictions[idx], f"类别{predictions[idx]}"
                    )

                    if idx < len(probabilities):
                        updated_cell['prediction_probabilities'] = probabilities[idx]

                    if idx < len(confidences):
                        updated_cell['prediction_confidence'] = confidences[idx]

                    updated_cell['prediction_time'] = datetime.now().isoformat()

                    updated_cells.append(updated_cell)
                else:
                    updated_cells.append(cell)

            logger.info(f"数据库更新完成: {len(cell_ids)} 个细胞获得预测结果")

            return updated_cells

        except Exception as e:
            logger.error(f"数据库更新失败: {str(e)}")
            return unlabeled_cells

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        info = {
            'is_trained': self.is_trained,
            'training_count': self.training_count,
            'prediction_count': self.prediction_count,
            'last_training_time': self.last_training_time.isoformat() if self.last_training_time else None,
            'model_type': 'SGDClassifier' if self.model else None,
            'feature_dimensions': 512,  # ResNet18特征维度
            'label_mapping': self.label_mapping,
            'model_params': self.model_params,
            'scaler_fitted': self.scaler is not None,
            'feature_extractor_stats': self.feature_extractor.get_statistics() if self.feature_extractor else None
        }

        # 如果模型已训练，添加更多信息
        if self.is_trained and self.model:
            if hasattr(self.model, 'coef_'):
                info['model_complexity'] = {
                    'coefficients_shape': self.model.coef_.shape,
                    'intercept_shape': self.model.intercept_.shape
                }

            if hasattr(self.model, 'classes_'):
                info['supported_classes'] = self.model.classes_.tolist()

        return info

    def reset_model(self):
        """重置模型"""
        self.model = None
        self.is_trained = False
        self.training_count = 0
        self.prediction_count = 0
        self.last_training_time = None

        if self.scaler:
            self.scaler = StandardScaler()

        logger.info("模型已重置")

    def export_model(self, filepath: str):
        """导出完整模型"""
        try:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'is_trained': self.is_trained,
                'training_count': self.training_count,
                'label_mapping': self.label_mapping,
                'model_params': self.model_params,
                'last_training_time': self.last_training_time,
                'feature_extractor': self.feature_extractor
            }

            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)

            logger.info(f"模型已导出: {filepath}")

        except Exception as e:
            logger.error(f"模型导出失败: {str(e)}")


# 便捷函数
def create_learning_system(**kwargs) -> CellLearningSystem:
    """创建学习系统的便捷函数"""
    return CellLearningSystem(**kwargs)


def train_and_predict(labeled_cells: List[Dict[str, Any]],
                     unlabeled_cells: List[Dict[str, Any]],
                     **kwargs) -> Dict[str, Any]:
    """
    便捷的完整流程函数：训练模型并预测未标注细胞

    Args:
        labeled_cells: 已标注细胞
        unlabeled_cells: 未标注细胞
        **kwargs: 传递给CellLearningSystem的参数

    Returns:
        完整结果字典
    """
    learning_system = CellLearningSystem(**kwargs)

    # 训练模型
    train_result = learning_system.train_incremental(labeled_cells)

    if not train_result.get('success'):
        return {
            'success': False,
            'error': 'Training failed',
            'train_result': train_result
        }

    # 预测未标注细胞
    predict_result = learning_system.predict_batch(unlabeled_cells)

    if not predict_result.get('success'):
        return {
            'success': False,
            'error': 'Prediction failed',
            'train_result': train_result,
            'predict_result': predict_result
        }

    # 更新数据库
    updated_cells = learning_system.update_cell_database(unlabeled_cells, predict_result)

    return {
        'success': True,
        'train_result': train_result,
        'predict_result': predict_result,
        'updated_cells': updated_cells,
        'model_info': learning_system.get_model_info()
    }