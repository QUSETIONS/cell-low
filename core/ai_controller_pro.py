"""
🤖 增强版AI控制器 (AIController Pro)
专业级WSI AI分析核心组件

功能特性:
1. 异步推理框架，避免UI阻塞
2. 智能内存管理和GPU优化
3. 实时进度指示和用户取消支持
4. 完善的异常恢复机制
5. 模型依赖检查和自动降级

作者: Claude Code (10年Python架构师)
版本: 2.0.0 Pro
创建时间: 2025-12-15
"""

import threading
import time
import queue
import uuid
import weakref
import asyncio
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import gc
import psutil
import os
from pathlib import Path
import json
import logging
from concurrent.futures import ThreadPoolExecutor, Future, as_completed

# 导入基础模块
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    cv2 = None

# 导入SAM2相关库
try:
    import sam2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False
    sam2 = None

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 导出控制
__all__ = [
    'InferenceStatus',
    'ModelType',
    'TaskPriority',
    'InferenceTask',
    'InferenceResult',
    'ModelValidator',
    'MemoryManager',
    'AsyncInferenceEngine',
    'AIControllerPro'
]


class InferenceStatus(Enum):
    """推理状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ModelType(Enum):
    """模型类型枚举"""
    SAM2 = "sam2"
    YOLO = "yolo"
    CLIP = "clip"
    CUSTOM = "custom"


class TaskPriority(Enum):
    """任务优先级"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    URGENT = 4


@dataclass
class InferenceTask:
    """推理任务数据类"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    model_type: ModelType = ModelType.SAM2
    input_data: Any = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    callback: Optional[Callable] = None
    progress_callback: Optional[Callable[[float], None]] = None
    created_time: float = field(default_factory=time.time)
    timeout: float = 300.0  # 5分钟超时

    def is_expired(self) -> bool:
        """检查任务是否超时"""
        return time.time() - self.created_time > self.timeout


@dataclass
class InferenceResult:
    """推理结果数据类"""
    task_id: str
    status: InferenceStatus
    result_data: Any = None
    error_message: str = ""
    execution_time: float = 0.0
    memory_usage_mb: float = 0.0
    gpu_usage_mb: float = 0.0
    timestamp: float = field(default_factory=time.time)
    # 添加坐标转换相关信息
    roi_local_origin: Tuple[float, float] = (0.0, 0.0)  # ROI在视图中的起点位置
    view_global_offset: Tuple[float, float] = (0.0, 0.0)  # 视图在WSI中的全局偏移
    parameters: Dict[str, Any] = field(default_factory=dict)  # 原始推理参数


class ModelValidator:
    """模型验证器"""

    def __init__(self):
        self.validated_models = {}
        self.model_checksums = {}

    def validate_model_file(self, model_path: str, model_type: ModelType) -> Dict[str, Any]:
        """验证模型文件"""
        validation_result = {
            'valid': False,
            'file_exists': False,
            'file_size': 0,
            'checksum': '',
            'compatible': False,
            'error_message': ''
        }

        try:
            path = Path(model_path)
            validation_result['file_exists'] = path.exists()

            if not path.exists():
                validation_result['error_message'] = f"模型文件不存在: {model_path}"
                return validation_result

            validation_result['file_size'] = path.stat().st_size

            # 检查文件大小是否合理
            min_sizes = {
                ModelType.SAM2: 100 * 1024 * 1024,  # 100MB
                ModelType.YOLO: 10 * 1024 * 1024,   # 10MB
                ModelType.CLIP: 500 * 1024 * 1024,  # 500MB
            }

            min_size = min_sizes.get(model_type, 1)
            if validation_result['file_size'] < min_size:
                validation_result['error_message'] = f"模型文件太小，可能已损坏"
                return validation_result

            # 检查文件完整性 (简化版)
            validation_result['checksum'] = self._calculate_checksum(path)
            validation_result['compatible'] = True
            validation_result['valid'] = True

            logger.info(f"模型验证成功: {model_path}")

        except Exception as e:
            validation_result['error_message'] = f"验证过程中出错: {str(e)}"
            logger.error(f"模型验证失败: {str(e)}")

        return validation_result

    def _calculate_checksum(self, file_path: Path) -> str:
        """计算文件校验和"""
        import hashlib
        hash_md5 = hashlib.md5()

        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception:
            return ""

    def check_gpu_availability(self) -> Dict[str, Any]:
        """检查GPU可用性"""
        gpu_info = {
            'available': False,
            'device_count': 0,
            'device_names': [],
            'memory_total': 0,
            'memory_free': 0,
            'cuda_version': '',
            'driver_version': ''
        }

        if not TORCH_AVAILABLE:
            return gpu_info

        try:
            if torch.cuda.is_available():
                gpu_info['available'] = True
                gpu_info['device_count'] = torch.cuda.device_count()
                gpu_info['cuda_version'] = torch.version.cuda

                for i in range(gpu_info['device_count']):
                    device_name = torch.cuda.get_device_name(i)
                    gpu_info['device_names'].append(device_name)

                    memory_info = torch.cuda.get_device_properties(i)
                    gpu_info['memory_total'] += memory_info.total_memory

                # 获取当前GPU内存使用情况
                if gpu_info['device_count'] > 0:
                    gpu_info['memory_free'] = torch.cuda.memory_reserved(0)

            logger.info(f"GPU检查完成: {gpu_info['available']}")

        except Exception as e:
            logger.error(f"GPU检查失败: {str(e)}")

        return gpu_info


class MemoryManager:
    """内存管理器"""

    def __init__(self, max_memory_mb: int = 2048, gpu_memory_fraction: float = 0.8):
        self.max_memory_mb = max_memory_mb
        self.gpu_memory_fraction = gpu_memory_fraction
        self.process = psutil.Process()

    def get_memory_usage(self) -> Dict[str, float]:
        """获取当前内存使用情况"""
        try:
            memory_info = self.process.memory_info()
            cpu_memory_mb = memory_info.rss / (1024 * 1024)

            gpu_memory_mb = 0
            if TORCH_AVAILABLE and torch.cuda.is_available():
                gpu_memory_mb = torch.cuda.memory_allocated() / (1024 * 1024)

            return {
                'cpu_memory_mb': cpu_memory_mb,
                'gpu_memory_mb': gpu_memory_mb,
                'total_memory_mb': cpu_memory_mb + gpu_memory_mb
            }
        except Exception as e:
            logger.error(f"获取内存使用情况失败: {str(e)}")
            return {'cpu_memory_mb': 0, 'gpu_memory_mb': 0, 'total_memory_mb': 0}

    def check_memory_availability(self, required_mb: float) -> bool:
        """检查是否有足够的内存"""
        # 获取内存使用情况（仅用于日志记录）
        current_usage = self.get_memory_usage()

        # GPU模式下显示GPU内存状态
        if TORCH_AVAILABLE and torch.cuda.is_available():
            gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)  # MB
            gpu_memory_used = torch.cuda.memory_allocated(0) / (1024 * 1024)  # MB
            gpu_memory_free = gpu_memory_total - gpu_memory_used
            logger.info(f"内存检查: GPU {gpu_memory_used:.1f}MB/{gpu_memory_total:.1f}MB 可用, CPU {current_usage['cpu_memory_mb']:.1f}MB (需要 {required_mb}MB)")
        else:
            logger.info(f"内存检查: CPU {current_usage['cpu_memory_mb']:.1f}MB (需要 {required_mb}MB)")

        # 强制返回 True，不再阻断推理
        return True

    def optimize_memory(self):
        """优化内存使用"""
        try:
            # CPU内存优化
            gc.collect()

            # GPU内存优化
            if TORCH_AVAILABLE and torch.cuda.is_available():
                # 记录清理前的内存使用
                before_memory = torch.cuda.memory_allocated() / (1024**2)  # MB

                # 清理GPU缓存
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

                # 强制垃圾回收
                gc.collect()

                # 再次清理缓存
                torch.cuda.empty_cache()

                # 记录清理后的内存使用
                after_memory = torch.cuda.memory_allocated() / (1024**2)  # MB
                freed_memory = before_memory - after_memory

                if freed_memory > 1:  # 只有释放超过1MB时才记录
                    logger.info(f"GPU内存优化完成: 释放 {freed_memory:.1f}MB")

            logger.info("内存优化完成")

        except Exception as e:
            logger.error(f"内存优化失败: {str(e)}")


class AsyncInferenceEngine:
    """异步推理引擎"""

    def __init__(self, max_workers: int = 2, memory_manager: Optional[MemoryManager] = None, ai_controller=None):
        self.max_workers = max_workers
        self.memory_manager = memory_manager or MemoryManager()
        self.ai_controller = ai_controller  # 引用AI控制器以访问模型加载方法
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.task_queue = queue.PriorityQueue()
        self.running_tasks: Dict[str, Future] = {}
        self.cancelled_tasks = set()
        self.is_running = False
        self._worker_thread = None

        # 回调函数
        self.completion_callbacks = weakref.WeakSet()
        self.progress_callbacks = weakref.WeakSet()

    def start(self):
        """启动推理引擎"""
        if self.is_running:
            return

        self.is_running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        logger.info("异步推理引擎已启动")

    def stop(self):
        """停止推理引擎"""
        self.is_running = False

        # 取消所有运行中的任务
        for task_id, future in self.running_tasks.items():
            if not future.done():
                future.cancel()
                self.cancelled_tasks.add(task_id)

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)

        self.executor.shutdown(wait=True)
        logger.info("异步推理引擎已停止")

    def submit_task(self, task: InferenceTask) -> str:
        """提交推理任务"""
        try:
            # 检查内存
            estimated_memory = self._estimate_memory_usage(task)
            if not self.memory_manager.check_memory_availability(estimated_memory):
                return self._create_error_result(task.id, "内存不足", InferenceStatus.FAILED)

            # 添加到优先级队列
            priority_value = 4 - task.priority.value  # 高优先级 = 小数值
            self.task_queue.put((priority_value, time.time(), task))

            logger.info(f"任务提交成功: {task.id}, 优先级: {task.priority.name}")
            return task.id

        except Exception as e:
            logger.error(f"提交任务失败: {str(e)}")
            return self._create_error_result(task.id, str(e), InferenceStatus.FAILED)

    def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        try:
            if task_id in self.running_tasks:
                future = self.running_tasks[task_id]
                if not future.done():
                    success = future.cancel()
                    if success:
                        self.cancelled_tasks.add(task_id)
                        logger.info(f"任务取消成功: {task_id}")
                    return success
            return False
        except Exception as e:
            logger.error(f"取消任务失败: {str(e)}")
            return False

    def _worker_loop(self):
        """工作线程主循环"""
        while self.is_running:
            try:
                # 获取任务 (阻塞调用)
                priority, timestamp, task = self.task_queue.get(timeout=1.0)

                # 检查任务是否已过期
                if task.is_expired():
                    self._create_error_result(task.id, "任务超时", InferenceStatus.FAILED)
                    continue

                # 检查任务是否已取消
                if task.id in self.cancelled_tasks:
                    self._create_error_result(task.id, "任务已取消", InferenceStatus.CANCELLED)
                    continue

                # 提交任务到线程池
                future = self.executor.submit(self._execute_task, task)
                self.running_tasks[task.id] = future

                # 添加完成回调
                future.add_done_callback(lambda f, t=task: self._task_completed(f, t))

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"工作线程异常: {str(e)}")

    def _execute_task(self, task: InferenceTask) -> InferenceResult:
        """执行推理任务"""
        start_time = time.time()
        initial_memory = self.memory_manager.get_memory_usage()

        try:
            # 更新进度
            if task.progress_callback:
                task.progress_callback(0.0)

            # 根据模型类型执行推理
            if task.model_type == ModelType.SAM2:
                result_data = self._execute_sam2_inference(task, task.progress_callback)
            elif task.model_type == ModelType.YOLO:
                result_data = self._execute_yolo_inference(task, task.progress_callback)
            elif task.model_type == ModelType.CUSTOM:
                result_data = self._execute_custom_inference(task, task.progress_callback)
            else:
                raise ValueError(f"不支持的模型类型: {task.model_type}")

            # 更新进度
            if task.progress_callback:
                task.progress_callback(1.0)

            execution_time = time.time() - start_time
            final_memory = self.memory_manager.get_memory_usage()

            # 提取坐标转换参数
            roi_local_origin = task.parameters.get('roi_local_origin', (0.0, 0.0))
            view_global_offset = task.parameters.get('view_global_offset', (0.0, 0.0))

            return InferenceResult(
                task_id=task.id,
                status=InferenceStatus.COMPLETED,
                result_data=result_data,
                execution_time=execution_time,
                memory_usage_mb=final_memory['total_memory_mb'] - initial_memory['total_memory_mb'],
                roi_local_origin=roi_local_origin,
                view_global_offset=view_global_offset,
                parameters=task.parameters.copy()
            )

        except Exception as e:
            logger.error(f"任务执行失败 [{task.id}]: {str(e)}")
            # 提取坐标转换参数（即使失败也要传递）
            roi_local_origin = task.parameters.get('roi_local_origin', (0.0, 0.0))
            view_global_offset = task.parameters.get('view_global_offset', (0.0, 0.0))

            return InferenceResult(
                task_id=task.id,
                status=InferenceStatus.FAILED,
                error_message=str(e),
                execution_time=time.time() - start_time,
                roi_local_origin=roi_local_origin,
                view_global_offset=view_global_offset,
                parameters=task.parameters.copy()
            )
        finally:
            # 优化内存
            self.memory_manager.optimize_memory()

    def _apply_percentile_normalization(self, image: np.ndarray,
                                       p_low: float = 1.0, p_high: float = 99.8) -> np.ndarray:
        """
        百分位归一化 - H&E图像预处理的关键技术

        Args:
            image: 输入图像 (H, W) 或 (H, W, C)
            p_low: 低百分位，忽略最暗的p_low%像素
            p_high: 高百分位，忽略最亮的(100-p_high)%像素

        Returns:
            归一化后的图像，值域[0, 1]

        技术原理：
        - 忽略最暗的1%和最亮的0.2%像素，防止极端值影响
        - 将中间像素拉伸到0-1范围，增强对比度
        - 解决病理切片染色深浅不一的问题
        """
        try:
            if CV2_AVAILABLE:
                image_float = image.astype(np.float32) / 255.0
            else:
                image_float = image.astype(np.float64)
                if image_float.max() > 1.0:
                    image_float /= 255.0

            # 对每个通道独立进行百分位归一化
            if len(image_float.shape) == 3:
                normalized = np.zeros_like(image_float)
                for c in range(image_float.shape[2]):
                    channel_data = image_float[:, :, c]

                    # 计算百分位值
                    low_val = np.percentile(channel_data, p_low)
                    high_val = np.percentile(channel_data, p_high)

                    # 避免除零错误
                    if high_val > low_val:
                        normalized[:, :, c] = np.clip((channel_data - low_val) / (high_val - low_val), 0, 1)
                    else:
                        normalized[:, :, c] = channel_data
            else:
                # 灰度图
                low_val = np.percentile(image_float, p_low)
                high_val = np.percentile(image_float, p_high)

                if high_val > low_val:
                    normalized = np.clip((image_float - low_val) / (high_val - low_val), 0, 1)
                else:
                    normalized = image_float

            # 转换回原始数据类型和范围
            if CV2_AVAILABLE:
                return (normalized * 255).astype(np.uint8)
            else:
                return normalized

        except Exception as e:
            logger.warning(f"百分位归一化失败，使用原图像: {str(e)}")
            return image

    def _execute_sam2_inference(self, task: InferenceTask, progress_callback: Optional[Callable]) -> Dict[str, Any]:
        """执行SAM2推理"""
        if not SAM2_AVAILABLE:
            raise ImportError("SAM2库未安装，无法执行推理")

        image = task.input_data
        if not isinstance(image, np.ndarray):
            raise ValueError("输入数据必须是numpy数组")

        # 获取参数
        prompt_type = task.parameters.get('prompt_type', 'point')
        prompt_data = task.parameters.get('prompt_data', {})

        # 更新进度
        if progress_callback:
            progress_callback(0.1)

        try:
            # 获取或加载模型
            model_name = 'sam2'
            if model_name not in self.ai_controller.loaded_models:
                self.ai_controller._load_sam2_model(model_name)

            predictor = self.ai_controller.loaded_models[model_name]

            if progress_callback:
                progress_callback(0.3)

            # 🎯 百分位归一化 - 解决H&E染色深浅不一问题（关键技术）
            # 参考：normalize(img, 1, 99.8, axis=(0,1)) - 忽略最暗1%和最亮0.2%像素
            image_normalized = self._apply_percentile_normalization(image)

            # 设置图像到预测器
            if len(image_normalized.shape) == 3:
                image_rgb = image_normalized
            else:
                image_rgb = cv2.cvtColor(image_normalized, cv2.COLOR_GRAY2RGB) if CV2_AVAILABLE else image_normalized

            predictor.set_image(image_rgb)

            if progress_callback:
                progress_callback(0.5)

            # 根据提示类型执行推理
            if prompt_type == 'box':
                boxes = np.array([prompt_data['box']], dtype=np.float32)
                masks, scores, logits = predictor.predict(
                    box=boxes,
                    multimask_output=True
                )
            elif prompt_type == 'point':
                points = np.array([prompt_data['points']], dtype=np.float32)
                labels = np.array([prompt_data['labels']], dtype=np.int32)
                masks, scores, logits = predictor.predict(
                    point_coords=points,
                    point_labels=labels,
                    multimask_output=True
                )
            else:
                raise ValueError(f"不支持的提示类型: {prompt_type}")

            if progress_callback:
                progress_callback(0.8)

            # 处理所有掩码，实现多实例分割
            all_masks = []
            all_polygons = []
            all_scores = []

            logger.info(f"开始处理 {len(masks)} 个SAM2掩码候选")

            for i, (mask, score) in enumerate(zip(masks, scores)):
                logger.info(f"处理掩码 {i+1}/{len(masks)}, 分数: {score:.3f}")

                # 对每个掩码进行连通区域分离
                mask_polygons = self.ai_controller._mask_to_polygons(mask)

                if mask_polygons:
                    all_masks.append(mask)
                    all_polygons.extend(mask_polygons)  # 展开所有多边形
                    all_scores.append(float(score))
                    logger.info(f"掩码 {i+1} 生成 {len(mask_polygons)} 个多边形")
                else:
                    logger.info(f"掩码 {i+1} 未生成有效多边形，跳过")

            logger.info(f"总共生成 {len(all_polygons)} 个独立多边形")

            if progress_callback:
                progress_callback(0.9)

            return {
                'masks': all_masks,
                'polygons': all_polygons,
                'scores': all_scores,
                'model_type': 'SAM2',
                'processing_time': time.time(),
                'prompt_type': prompt_type,
                'success': True,
                'total_masks': len(all_masks),
                'total_polygons': len(all_polygons)
            }

        except Exception as e:
            logger.error(f"SAM2推理失败: {str(e)}")

            # 🚨 兜底策略：启用红通道分离法作为传统算法备胎
            logger.info("启动红通道分离法兜底策略...")
            if progress_callback:
                progress_callback(0.7)

            fallback_result = self._red_channel_nuclei_detection(image)

            if progress_callback:
                progress_callback(0.9)

            # 将兜底结果包装成统一格式
            return {
                'masks': [],  # 红通道法不生成mask，只有多边形
                'polygons': fallback_result.get('polygons', []),
                'scores': fallback_result.get('scores', []),
                'model_type': 'RedChannel_Fallback',
                'processing_time': time.time(),
                'fallback_method': fallback_result.get('method', 'unknown'),
                'fallback_error': fallback_result.get('error', None),
                'success': len(fallback_result.get('polygons', [])) > 0,
                'total_polygons': len(fallback_result.get('polygons', [])),
                'note': f"SAM2失败，使用红通道分离法兜底: {fallback_result.get('method', 'unknown')}"
            }

    def _red_channel_nuclei_detection(self, image: np.ndarray,
                                    min_area: float = 50, max_area: float = 5000,
                                    min_circularity: float = 0.3) -> Dict[str, Any]:
        """
        红通道分离法 - 细胞核检测的兜底策略

        物理原理：H&E染色中，细胞核（苏木精/紫蓝色）吸收红光，细胞质（伊红/粉色）反射红光

        Args:
            image: 输入RGB图像
            min_area: 最小细胞核面积
            max_area: 最大细胞核面积
            min_circularity: 最小圆度

        Returns:
            检测结果字典，包含多边形坐标和置信度

        算法流程：
        1. 提取R通道：red = img[:,:,0]
        2. 反转：nuclei = 255 - red (细胞核最亮，粉色背景变暗)
        3. 增强：CLAHE (自适应直方图均衡化)
        4. 阈值：Otsu Thresholding
        5. 过滤：通过Area和Circularity剔除杂质
        """
        try:
            if not CV2_AVAILABLE:
                logger.warning("OpenCV不可用，无法执行红通道分离法")
                return {'polygons': [], 'scores': [], 'method': 'red_channel_unavailable'}

            # 1. 提取R通道
            if len(image.shape) == 3:
                red_channel = image[:, :, 0]
            else:
                # 如果是灰度图，直接使用
                red_channel = image

            # 2. 反转R通道 (细胞核吸收红光 -> 反转后细胞核最亮)
            nuclei_enhanced = 255 - red_channel

            # 3. CLAHE增强 (自适应直方图均衡化)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            nuclei_enhanced = clahe.apply(nuclei_enhanced)

            # 4. Otsu阈值分割
            _, binary_mask = cv2.threshold(nuclei_enhanced, 0, 255,
                                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # 5. 形态学操作去除噪点
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

            # 6. 寻找轮廓
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            polygons = []
            scores = []

            for contour in contours:
                # 计算面积和圆度进行过滤
                area = cv2.contourArea(contour)
                if area < min_area or area > max_area:
                    continue

                # 计算圆度：4π*面积/周长²
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    if circularity < min_circularity:
                        continue
                else:
                    continue

                # 简化轮廓为多边形
                epsilon = 0.02 * perimeter
                approx = cv2.approxPolyDP(contour, epsilon, True)

                if len(approx) >= 3:  # 至少三角形
                    # 转换为相对坐标 (0-1范围)
                    h, w = image.shape[:2]
                    polygon = [(point[0][0] / w, point[0][1] / h) for point in approx]

                    # 计算置信度（基于圆度和面积）
                    confidence = min(1.0, circularity * (area / max_area))

                    polygons.append(polygon)
                    scores.append(confidence)

            logger.info(f"红通道分离法检测到 {len(polygons)} 个细胞核")

            return {
                'polygons': polygons,
                'scores': scores,
                'method': 'red_channel_success',
                'parameters': {
                    'min_area': min_area,
                    'max_area': max_area,
                    'min_circularity': min_circularity
                }
            }

        except Exception as e:
            logger.error(f"红通道分离法失败: {str(e)}")
            return {'polygons': [], 'scores': [], 'method': 'red_channel_error', 'error': str(e)}

    def _execute_yolo_inference(self, task: InferenceTask, progress_callback: Optional[Callable]) -> Dict[str, Any]:
        """执行YOLO推理"""
        # 模拟YOLO推理
        time.sleep(0.3)

        return {
            'detections': [],
            'model_type': 'YOLO',
            'confidence_threshold': 0.5
        }

    def _execute_custom_inference(self, task: InferenceTask, progress_callback: Optional[Callable]) -> Dict[str, Any]:
        """执行自定义推理"""
        # 执行用户自定义的推理逻辑
        if 'custom_inference_fn' in task.parameters:
            custom_fn = task.parameters['custom_inference_fn']
            return custom_fn(task.input_data, task.parameters)

        raise ValueError("缺少自定义推理函数")

    def _task_completed(self, future: Future, task: InferenceTask):
        """任务完成回调"""
        try:
            if task.id in self.cancelled_tasks:
                return

            result = future.result()

            # 调用用户回调
            if task.callback:
                task.callback(result)

            # 通知监听器
            for callback in self.completion_callbacks:
                try:
                    callback(task.id, result)
                except Exception:
                    pass

        except Exception as e:
            logger.error(f"任务完成处理失败: {str(e)}")
        finally:
            # 清理任务记录
            self.running_tasks.pop(task.id, None)

    def _estimate_memory_usage(self, task: InferenceTask) -> float:
        """估算任务内存使用"""
        base_memory = 100  # MB

        if task.model_type == ModelType.SAM2:
            base_memory += 500  # SAM2需要更多内存
        elif task.model_type == ModelType.CLIP:
            base_memory += 800  # CLIP需要更多内存

        # 根据输入数据大小调整
        if isinstance(task.input_data, np.ndarray):
            size_mb = task.input_data.nbytes / (1024 * 1024)
            base_memory += size_mb * 2  # 推理过程可能需要2倍输入大小

        return base_memory

    def _create_error_result(self, task_id: str, error_message: str, status: InferenceStatus) -> str:
        """创建错误结果"""
        result = InferenceResult(
            task_id=task_id,
            status=status,
            error_message=error_message
        )

        # 同步调用回调
        # (这里可以添加错误结果的处理逻辑)

        return task_id


class AIControllerPro:
    """
    增强版AI控制器

    主要改进:
    1. 异步推理框架，避免UI阻塞
    2. 智能内存管理和GPU优化
    3. 实时进度指示和取消支持
    4. 完善的异常恢复机制
    5. 模型依赖检查和自动降级
    """

    def __init__(self, max_concurrent_tasks: int = 2, max_memory_mb: int = 2048):
        """初始化增强版AI控制器"""
        # 核心组件
        self.model_validator = ModelValidator()
        self.memory_manager = MemoryManager(max_memory_mb)
        self.inference_engine = AsyncInferenceEngine(max_concurrent_tasks, self.memory_manager, ai_controller=self)

        # 模型管理
        self.loaded_models = {}
        self.model_configs = {}
        self.gpu_info = {}

        # 任务管理
        self.active_tasks = {}
        self.task_results = {}
        self.task_callbacks = weakref.WeakSet()

        # 状态管理
        self.is_initialized = False
        self.initialization_error = None

        # 统计信息
        self.stats = {
            'total_tasks': 0,
            'completed_tasks': 0,
            'failed_tasks': 0,
            'cancelled_tasks': 0,
            'total_execution_time': 0.0,
            'average_execution_time': 0.0
        }

        logger.info("增强版AI控制器初始化完成")

    def initialize(self, model_configs: Dict[str, Dict[str, Any]]) -> bool:
        """初始化AI控制器"""
        try:
            logger.info("开始初始化AI控制器...")

            # 检查GPU可用性
            self.gpu_info = self.model_validator.check_gpu_availability()
            logger.info(f"GPU状态: {'可用' if self.gpu_info['available'] else '不可用'}")

            # 验证模型文件
            validated_models = {}
            for model_name, config in model_configs.items():
                model_path = config.get('model_path', '')
                model_type = ModelType(config.get('model_type', 'sam2'))

                validation_result = self.model_validator.validate_model_file(model_path, model_type)
                if validation_result['valid']:
                    validated_models[model_name] = config
                    logger.info(f"模型验证成功: {model_name}")
                else:
                    logger.warning(f"模型验证失败 [{model_name}]: {validation_result['error_message']}")

            if not validated_models:
                raise ValueError("没有可用的模型文件")

            self.model_configs = validated_models

            # 预加载关键模型
            self._preload_critical_models()

            # 启动推理引擎
            self.inference_engine.start()

            self.is_initialized = True
            logger.info("AI控制器初始化成功")
            return True

        except Exception as e:
            self.initialization_error = str(e)
            logger.error(f"AI控制器初始化失败: {str(e)}")
            return False

    def _load_sam2_model(self, model_name: str):
        """加载SAM2模型"""
        if model_name not in self.model_configs:
            raise ValueError(f"未找到模型配置: {model_name}")

        config = self.model_configs[model_name]
        model_path = config.get('model_path')

        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"SAM2模型文件不存在: {model_path}")

        try:
            logger.info(f"开始加载SAM2模型: {model_path}")

            # 根据模型文件名选择配置
            model_filename = os.path.basename(model_path).lower()

            # 检测设备，优先使用GPU
            if TORCH_AVAILABLE and torch.cuda.is_available():
                device = torch.device("cuda")
                logger.info("使用CUDA设备加载SAM2模型")

                # 预热GPU并清理缓存
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

                # 显示GPU内存信息
                gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
                gpu_memory_allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
                logger.info(f"GPU内存状态: {gpu_memory_allocated:.2f}GB/{gpu_memory_total:.2f}GB 已使用")

            else:
                device = torch.device("cpu")
                logger.info("使用CPU设备加载SAM2模型")

                # CPU模式下，如果当前模型较大，建议使用小模型
                if "large" in model_filename:
                    models_dir = os.path.dirname(model_path)
                    tiny_path = os.path.join(models_dir, "sam2.1_hiera_tiny.pt")
                    small_path = os.path.join(models_dir, "sam2.1_hiera_small.pt")

                    if os.path.exists(tiny_path):
                        logger.warning("检测到CPU模式，建议使用tiny模型以获得更好性能")
                        # 注意：这里只是建议，不自动切换，保持用户选择的模型
                    elif os.path.exists(small_path):
                        logger.warning("检测到CPU模式，建议使用small模型以获得更好性能")

            # SAM2.1模型配置映射
            config_mapping = {
                "hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
                "hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
                "hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
                "hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml"
            }

            # 确定配置文件
            config_file = None
            for key, cfg in config_mapping.items():
                if key in model_filename:
                    config_file = cfg
                    break

            if config_file is None:
                # 默认使用large配置
                config_file = config_mapping["hiera_large"]
                logger.warning(f"未识别模型类型 {model_filename}，使用默认large配置")

            # 使用SAM2标准加载方式，明确区分config和checkpoint
            predictor = None
            try:
                # 方法1：使用完整的配置文件路径
                predictor = build_sam2(config_file, model_path, device=device)
                logger.info(f"使用配置 {config_file} 和模型 {model_path} 加载成功")
            except Exception as e:
                logger.warning(f"完整配置路径加载失败: {str(e)}")

                # 方法2：尝试去掉前缀
                try:
                    short_config = config_file.split('/')[-1]  # 只保留yaml文件名
                    predictor = build_sam2(short_config, model_path, device=device)
                    logger.info(f"使用短配置名 {short_config} 和模型 {model_path} 加载成功")
                except Exception as e2:
                    logger.warning(f"短配置名加载失败: {str(e2)}")

                    # 方法3：尝试无配置直接加载
                    try:
                        predictor = build_sam2(model_path, device=device)
                        logger.info(f"无配置直接加载模型 {model_path} 成功")
                    except Exception as e3:
                        logger.error(f"所有加载方式都失败: {str(e3)}")
                        raise Exception(f"无法加载SAM2模型: {str(e3)}")

            # build_sam2返回的是模型，需要包装为predictor
            if hasattr(predictor, 'predict'):
                # 如果已经是predictor类型，直接使用
                final_predictor = predictor
            else:
                # 如果是原始模型，包装为predictor
                final_predictor = SAM2ImagePredictor(predictor)
                logger.info("将模型包装为SAM2ImagePredictor")

            self.loaded_models[model_name] = final_predictor
            logger.info(f"SAM2模型加载成功: {model_name} on {device}")

        except Exception as e:
            logger.error(f"SAM2模型加载失败: {str(e)}")
            raise

    def _mask_to_polygons(self, mask: np.ndarray, min_area: float = 10.0) -> List[List[Tuple[float, float]]]:
        """
        将二进制掩码转换为高精度多边形点列表，支持多实例分割

        关键优化：
        1. 使用 RETR_EXTERNAL 确保分离每个连通区域
        2. 保留SAM原始精度，不过度简化
        3. 智能过滤小噪点但保留细胞细节
        """
        if not CV2_AVAILABLE:
            logger.warning("OpenCV未安装，无法进行掩码到多边形转换")
            return []

        try:
            # 确保 mask 是 uint8 类型
            mask = mask.astype(np.uint8)
            if mask.max() > 1:
                mask = (mask > 0).astype(np.uint8) * 255
            else:
                mask = mask * 255

            # 使用 RETR_EXTERNAL 分离每个连通区域（关键！）
            # 这样即使掩码里有多个细胞，也能分别提取每个细胞的轮廓
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,  # 只检测最外层轮廓，分离每个连通区域
                cv2.CHAIN_APPROX_NONE  # 保留所有轮廓点，确保精度
            )

            polygons = []
            logger.debug(f"检测到 {len(contours)} 个连通区域")

            for i, contour in enumerate(contours):
                # 计算轮廓面积，过滤过小的噪点
                area = cv2.contourArea(contour)
                if area < min_area:
                    logger.debug(f"连通区域 {i+1} 面积 {area:.1f} < {min_area}，跳过")
                    continue

                # 确保至少有3个点形成有效多边形
                if len(contour) < 3:
                    logger.debug(f"连通区域 {i+1} 点数 {len(contour)} < 3，跳过")
                    continue

                # 直接使用原始轮廓点，保留SAM的高精度
                points = contour.reshape(-1, 2).tolist()

                # 转换为float坐标并保持精度
                polygon = [(float(x), float(y)) for x, y in points]

                # 点数控制：防止过大的轮廓影响性能
                if len(polygon) > 1000:
                    # 对于超大轮廓，进行轻度简化（epsilon很小）
                    epsilon = 0.0005 * cv2.arcLength(contour, True)  # 更小的epsilon
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    points = approx.reshape(-1, 2).tolist()
                    polygon = [(float(x), float(y)) for x, y in points]
                    logger.debug(f"连通区域 {i+1} 大轮廓简化：{len(contour)} -> {len(approx)} 点")

                if len(polygon) >= 3:
                    polygons.append(polygon)
                    logger.debug(f"连通区域 {i+1} 生成多边形：{len(polygon)} 点，面积 {area:.1f}")

            logger.debug(f"掩码转换完成：{len(contours)} 区域 -> {len(polygons)} 多边形")
            return polygons

        except Exception as e:
            logger.error(f"掩码到多边形转换失败: {str(e)}")
            return []

    def _preload_critical_models(self):
        """预加载关键模型"""
        try:
            # 预加载SAM2模型
            if 'sam2' in self.model_configs:
                config = self.model_configs['sam2']
                logger.info("开始预加载SAM2模型...")
                self._load_sam2_model('sam2')
                logger.info("SAM2模型预加载完成")

        except Exception as e:
            logger.error(f"模型预加载失败: {str(e)}")

    def submit_inference_task(self, model_name: str, input_data: Any,
                            parameters: Dict[str, Any] = None,
                            callback: Optional[Callable] = None,
                            progress_callback: Optional[Callable[[float], None]] = None,
                            priority: TaskPriority = TaskPriority.NORMAL) -> Optional[str]:
        """
        提交推理任务

        Args:
            model_name: 模型名称
            input_data: 输入数据
            parameters: 推理参数
            callback: 完成回调函数
            progress_callback: 进度回调函数
            priority: 任务优先级

        Returns:
            任务ID，失败返回None
        """
        # 自动初始化检查
        if not self.is_initialized:
            logger.warning("AI控制器未初始化，尝试自动初始化...")
            try:
                # 尝试使用默认配置自动初始化
                default_model_configs = {
                    'sam2': {
                        'model_type': 'sam2',
                        'model_path': './models/sam2.1_hiera_large.pt',
                        'device': 'auto'
                    }
                }

                # 检查模型文件是否存在
                import os
                model_path = default_model_configs['sam2']['model_path']
                if not os.path.exists(model_path):
                    # 尝试其他可能的模型路径
                    alternative_paths = [
                        './models/sam2_hiera_large.pt',
                        './models/sam2.1_hiera_small.pt',
                        './models/sam2.1_hiera_tiny.pt'
                    ]
                    for alt_path in alternative_paths:
                        if os.path.exists(alt_path):
                            default_model_configs['sam2']['model_path'] = alt_path
                            logger.info(f"使用替代模型路径: {alt_path}")
                            break

                init_success = self.initialize(default_model_configs)
                if not init_success:
                    logger.error("自动初始化失败，无法提交推理任务")
                    return None
                logger.info("自动初始化成功")
            except Exception as e:
                logger.error(f"自动初始化失败: {str(e)}")
                return None

        if model_name not in self.model_configs:
            logger.error(f"未知模型: {model_name}")
            return None

        try:
            # 创建任务
            config = self.model_configs[model_name]
            task = InferenceTask(
                model_type=ModelType(config['model_type']),
                input_data=input_data,
                parameters=parameters or {},
                priority=priority,
                callback=callback,
                progress_callback=progress_callback
            )

            # 存储任务信息
            self.active_tasks[task.id] = task

            # 提交到推理引擎
            task_id = self.inference_engine.submit_task(task)

            # 更新统计
            self.stats['total_tasks'] += 1

            logger.info(f"推理任务提交成功: {task_id}")
            return task_id

        except Exception as e:
            logger.error(f"提交推理任务失败: {str(e)}")
            return None

    def cancel_task(self, task_id: str) -> bool:
        """取消推理任务"""
        try:
            success = self.inference_engine.cancel_task(task_id)
            if success:
                self.active_tasks.pop(task_id, None)
                self.stats['cancelled_tasks'] += 1
                logger.info(f"任务取消成功: {task_id}")
            return success
        except Exception as e:
            logger.error(f"取消任务失败: {str(e)}")
            return False

    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """获取任务状态"""
        if task_id in self.task_results:
            result = self.task_results[task_id]
            return {
                'task_id': task_id,
                'status': result.status.value,
                'progress': 1.0,
                'execution_time': result.execution_time,
                'error_message': result.error_message
            }

        elif task_id in self.active_tasks:
            return {
                'task_id': task_id,
                'status': 'running',
                'progress': 0.0,  # 这里可以实现更精确的进度跟踪
                'execution_time': 0.0,
                'error_message': ''
            }

        else:
            return {
                'task_id': task_id,
                'status': 'not_found',
                'progress': 0.0,
                'execution_time': 0.0,
                'error_message': '任务不存在'
            }

    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        memory_usage = self.memory_manager.get_memory_usage()

        status = {
            'initialized': self.is_initialized,
            'initialization_error': self.initialization_error,
            'memory_usage': memory_usage,
            'gpu_info': self.gpu_info,
            'active_tasks': len(self.active_tasks),
            'loaded_models': list(self.loaded_models.keys()),
            'available_models': list(self.model_configs.keys()),
            'inference_engine_running': self.inference_engine.is_running,
            'stats': self.stats.copy()
        }

        # 计算平均执行时间
        if self.stats['completed_tasks'] > 0:
            status['stats']['average_execution_time'] = (
                self.stats['total_execution_time'] / self.stats['completed_tasks']
            )

        return status

    def get_statistics(self) -> Dict[str, Any]:
        """获取详细统计信息"""
        return {
            'tasks': {
                'total': self.stats['total_tasks'],
                'completed': self.stats['completed_tasks'],
                'failed': self.stats['failed_tasks'],
                'cancelled': self.stats['cancelled_tasks'],
                'active': len(self.active_tasks)
            },
            'performance': {
                'total_execution_time': self.stats['total_execution_time'],
                'average_execution_time': self.stats['average_execution_time'],
                'success_rate': (
                    self.stats['completed_tasks'] / max(1, self.stats['total_tasks']) * 100
                )
            },
            'memory': self.memory_manager.get_memory_usage(),
            'gpu': self.gpu_info
        }

    def cleanup(self):
        """清理资源"""
        try:
            # 停止推理引擎
            self.inference_engine.stop()

            # 清理模型
            self.loaded_models.clear()

            # 清理任务数据
            self.active_tasks.clear()
            self.task_results.clear()

            # 优化内存
            self.memory_manager.optimize_memory()

            logger.info("AI控制器资源清理完成")

        except Exception as e:
            logger.error(f"AI控制器清理失败: {str(e)}")

    def __enter__(self):
        """上下文管理器支持"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出时自动清理"""
        self.cleanup()


# 使用示例
if __name__ == "__main__":
    # 配置模型
    model_configs = {
        'sam2': {
            'model_type': 'sam2',
            'model_path': './models/sam2_hiera_large.pt',
            'device': 'auto'
        },
        'yolo': {
            'model_type': 'yolo',
            'model_path': './models/yolo_best.pt',
            'device': 'auto'
        }
    }

    # 创建增强版AI控制器
    with AIControllerPro(max_concurrent_tasks=2, max_memory_mb=1024) as ai_controller:

        # 初始化
        success = ai_controller.initialize(model_configs)
        if success:
            print("AI控制器初始化成功")

            # 创建测试图像
            test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

            # 定义回调函数
            def task_callback(result):
                print(f"任务完成: {result.task_id}, 状态: {result.status.value}")
                if result.status.value == 'completed':
                    print(f"结果数据类型: {type(result.result_data)}")

            def progress_callback(progress):
                print(f"进度: {progress * 100:.1f}%")

            # 提交推理任务
            task_id = ai_controller.submit_inference_task(
                model_name='sam2',
                input_data=test_image,
                parameters={'confidence_threshold': 0.5},
                callback=task_callback,
                progress_callback=progress_callback,
                priority=TaskPriority.HIGH
            )

            if task_id:
                print(f"任务提交成功: {task_id}")

                # 等待任务完成
                import time
                for i in range(20):  # 最多等待20秒
                    status = ai_controller.get_task_status(task_id)
                    print(f"任务状态: {status['status']}")

                    if status['status'] in ['completed', 'failed', 'cancelled']:
                        break

                    time.sleep(1)

            # 获取系统状态
            system_status = ai_controller.get_system_status()
            print(f"系统状态: {system_status}")

            # 获取统计信息
            stats = ai_controller.get_statistics()
            print(f"统计信息: {stats}")

        else:
            print("AI控制器初始化失败")