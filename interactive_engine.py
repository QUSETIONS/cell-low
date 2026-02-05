import os
import sys
import torch
import numpy as np
import time
from pathlib import Path
import cv2

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
except ImportError:
    print("Critical: SAM2 not installed or not found in path.")
    sys.exit(1)

class PathologyPredictor:
    """
    交互式病理分析引擎
    封装了SAM2，提供全自动分割和人机协同交互（点/框提示）功能
    """
    def __init__(self, model_size="large", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing PathologyPredictor on {self.device}...")
        
        # Load Model
        models_dir = Path(project_root) / "models"
        
        if model_size == "large":
            ckpt_name = "sam2.1_hiera_large.pt"
            config_name = "configs/sam2.1/sam2.1_hiera_l.yaml"
        else:
            ckpt_name = "sam2.1_hiera_base_plus.pt"
            config_name = "configs/sam2.1/sam2.1_hiera_b+.yaml"
            
        checkpoint = models_dir / ckpt_name
        
        if not checkpoint.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")
            
        # Enable FP16/BF16 for efficiency
        if self.device == "cuda":
            torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        
        self.model = build_sam2(config_name, str(checkpoint), device=self.device)
        self.predictor = SAM2ImagePredictor(self.model)
        self.auto_generator = None # Lazy init
        print("SAM2 Model Loaded.")

    def set_image(self, image):
        """
        预处理图像（特征编码）
        Image: (H, W, 3) RGB uint8
        """
        t0 = time.time()
        self.predictor.set_image(image)
        return time.time() - t0

    def predict_click(self, point_coords, point_labels=None, multimask=True):
        """
        响应点击
        point_coords: List of (x, y) or Nx2 array
        point_labels: List of 1 (foreground) or 0 (background). Default all 1.
        """
        if point_labels is None:
            point_labels = [1] * len(point_coords)
            
        masks, scores, logits = self.predictor.predict(
            point_coords=np.array(point_coords),
            point_labels=np.array(point_labels),
            multimask_output=multimask
        )
        # Sort by score
        sorted_idx = np.argsort(scores)[::-1]
        return masks[sorted_idx], scores[sorted_idx]

    def predict_box(self, box, multimask=False):
        """
        响应框选
        box: [x1, y1, x2, y2]
        """
        masks, scores, logits = self.predictor.predict(
            box=np.array(box),
            multimask_output=multimask
        )
        sorted_idx = np.argsort(scores)[::-1]
        return masks[sorted_idx], scores[sorted_idx]

    def run_automatic_segmentation(self, image, points_per_side=64, fallback=True):
        """
        Legacy method kept for reference. 
        Replaced by run_custom_grid_segmentation for Pathology tasks.
        """
        return self.run_custom_grid_segmentation(image)

    def run_custom_grid_segmentation(self, image, stride=32, batch_size=64, iou_thresh=0.7, nms_thresh=0.5):
        """
        Custom Grid Prompting Strategy for Dense Cell Segmentation
        1. Generate Grid Points
        2. Batch Inference
        3. Filter by Score
        4. NMS (Non-Maximum Suppression)
        """
        h, w = image.shape[:2]
        
        # 0. Encode Image
        self.predictor.set_image(image)
        
        # 1. Generate Grid Points
        # Stride 32 means 16x16 = 256 points for 512x512
        xs = np.arange(stride//2, w, stride)
        ys = np.arange(stride//2, h, stride)
        grid_x, grid_y = np.meshgrid(xs, ys)
        points = np.stack([grid_x.flatten(), grid_y.flatten()], axis=1) # (N, 2)
        
        print(f"Grid Strategy: Generated {len(points)} prompt points (stride={stride}).")
        
        # 2. Batch Inference
        all_masks = []
        all_scores = []
        
        # Process in batches to save VRAM
        for i in range(0, len(points), batch_size):
            batch_points = points[i:i+batch_size]
            batch_labels = np.ones(len(batch_points), dtype=int)
            
            # Predict
            # point_coords expects (B, 1, 2) if we want independent masks for each point
            # predict() signature: point_coords (B, num_points, 2)
            # We treat each point as a separate object prompt
            batch_points_transformed = batch_points[:, None, :] 
            batch_labels_transformed = batch_labels[:, None]
            
            masks, scores, _ = self.predictor.predict(
                point_coords=batch_points_transformed,
                point_labels=batch_labels_transformed,
                multimask_output=True # Enable multi-mask to find cell level
            )
            # masks: (B, 3, H, W)
            # We need to select the "best" mask for cell segmentation. 
            # Usually level 0 or 1 is the object, level 2 might be ambiguity/large.
            # Strategy: Pick the highest scoring mask that is NOT too large (background)
            
            selected_masks = []
            selected_scores = []
            
            for b in range(masks.shape[0]):
                b_masks = masks[b]
                b_scores = scores[b]
                
                # Filter out huge masks (likely background)
                # E.g., > 20% of image area (512*512*0.2 approx 50k pixels)
                areas = b_masks.sum(axis=(1, 2))
                valid_idx = np.where(areas < (h * w * 0.15))[0] # Strict size limit for cells
                
                if len(valid_idx) > 0:
                    # From valid ones, pick highest score
                    best_idx = valid_idx[np.argmax(b_scores[valid_idx])]
                    selected_masks.append(b_masks[best_idx])
                    selected_scores.append(b_scores[best_idx])
                else:
                    # If all are too large, it's likely background. Skip or pick smallest?
                    # For grid prompting, skipping is better to avoid huge background masks.
                    # But to keep array shape consistent, we add a dummy empty mask with 0 score
                    empty_mask = np.zeros((h, w), dtype=bool)
                    selected_masks.append(empty_mask)
                    selected_scores.append(-1.0) # Low score to be filtered later

            all_masks.append(np.array(selected_masks))
            all_scores.append(np.array(selected_scores))
                    
        # Concatenate
        masks = np.concatenate(all_masks, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        
        # Debug Stats
        print(f"  > Raw Predictions: {len(masks)}")
        if len(masks) > 0:
            areas = masks.sum(axis=(1, 2))
            print(f"  > Area Stats: Min={areas.min()}, Max={areas.max()}, Mean={areas.mean():.1f}")
            print(f"  > Score Stats: Min={scores.min():.2f}, Max={scores.max():.2f}, Mean={scores.mean():.2f}")
                    
        # 3. Filter by Score
        # Relax threshold slightly as we might be picking non-dominant masks
        keep_idx = scores > (iou_thresh - 0.1) 
        masks = masks[keep_idx]
        scores = scores[keep_idx]
        print(f"  > After Score Filter ({iou_thresh-0.1:.2f}): {len(masks)} masks")        
        if len(masks) == 0:
            return []

        # 4. Mask NMS
        keep_indices = self._mask_nms(masks, scores, nms_thresh)
        final_masks = masks[keep_indices]
        final_scores = scores[keep_indices]
        print(f"  > After NMS ({nms_thresh}): {len(final_masks)} masks")
        
        # Format output to match expected list of dicts
        results = []
        for i in range(len(final_masks)):
            results.append({
                'segmentation': final_masks[i],
                'area': np.sum(final_masks[i]),
                'score': final_scores[i]
            })
            
        return results

    def _mask_nms(self, masks, scores, iou_thresh=0.5):
        """
        Perform Non-Maximum Suppression on boolean masks
        """
        # Sort by score descending
        idxs = np.argsort(scores)[::-1]
        keep = []
        
        while len(idxs) > 0:
            current = idxs[0]
            keep.append(current)
            
            if len(idxs) == 1:
                break
                
            # Compare current mask with rest
            other_idxs = idxs[1:]
            
            # Vectorized IoU calculation
            # Flatten masks: (N, H*W)
            curr_mask_flat = masks[current].flatten()
            other_masks_flat = masks[other_idxs].reshape(len(other_idxs), -1)
            
            intersection = np.logical_and(other_masks_flat, curr_mask_flat).sum(axis=1)
            union = np.logical_or(other_masks_flat, curr_mask_flat).sum(axis=1)
            
            ious = intersection / (union + 1e-6)
            
            # Remove indices with high overlap
            idxs = other_idxs[ious < iou_thresh]
            
        return keep
