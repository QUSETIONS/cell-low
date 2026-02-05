import os
import sys
import time
import torch
import numpy as np
import cv2
import openslide
from pathlib import Path
import matplotlib.pyplot as plt

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

def show_anns(anns):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)
    
    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:,:,3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
    ax.imshow(img)

def main():
    print("=== SAM2 High-Precision WSI Inference Test ===")
    
    # 1. Environment & GPU Check
    print(f"[{time.strftime('%H:%M:%S')}] Checking Environment...")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    else:
        print("   WARNING: GPU not available. Inference will be SLOW.")

    # 2. Load SAM2
    print(f"[{time.strftime('%H:%M:%S')}] Loading SAM2 Model...")
    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        
        # Paths
        models_dir = Path(project_root) / "models"
        checkpoint = models_dir / "sam2.1_hiera_large.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml" # Standard config name for large
        
        # Verify checkpoint
        if not checkpoint.exists():
            print(f"   Error: Checkpoint not found at {checkpoint}")
            # Fallback to base_plus if large missing
            checkpoint = models_dir / "sam2.1_hiera_base_plus.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_b+.yaml"
            if not checkpoint.exists():
                 print("   CRITICAL: No checkpoints found.")
                 return

        print(f"   Using checkpoint: {checkpoint.name}")
        
        # Initialize Model
        sam2_model = build_sam2(model_cfg, str(checkpoint), device="cuda", apply_postprocessing=False)
        
        # Initialize Automatic Generator
        # Tuning parameters for H&E / Cell segmentation
        # Optimized to prevent OOM on RTX 4060 Laptop (8GB VRAM)
        mask_generator = SAM2AutomaticMaskGenerator(
            model=sam2_model,
            points_per_side=32, # Reduced from 64 to 32 (1024 points)
            pred_iou_thresh=0.7, 
            stability_score_thresh=0.85,
            crop_n_layers=0, # Disabled crops to save memory/time
            min_mask_region_area=10,
        )
        print("   SAM2 Generator Initialized (Optimized).")
        
    except Exception as e:
        print(f"   ERROR Loading SAM2: {e}")
        import traceback
        traceback.print_exc()
        return

    # 3. Load WSI
    wsi_path = r"D:\BaiduNetdiskDownload\202550016.21.svs"
    if not os.path.exists(wsi_path):
        # Search backup
        parent = os.path.dirname(wsi_path)
        found = [f for f in os.listdir(parent) if f.endswith('.svs')]
        if found: wsi_path = os.path.join(parent, found[0])
        else: return
        
    try:
        # Fix for Windows OpenSlide
        if hasattr(os, 'add_dll_directory'):
            openslide_bin = r"C:\openslide-win64\bin"
            if os.path.exists(openslide_bin): os.add_dll_directory(openslide_bin)
            
        slide = openslide.OpenSlide(wsi_path)
        print(f"[{time.strftime('%H:%M:%S')}] Slide loaded: {slide.dimensions}")
    except Exception as e:
        print(f"   Error loading slide: {e}")
        return

    # 4. Processing Loop
    patch_size = 512
    w, h = slide.dimensions
    center_x, center_y = w // 2, h // 2
    offsets = [0, 2000, -2000]
    
    results_vis = []
    
    print(f"[{time.strftime('%H:%M:%S')}] Starting Inference on 3 Patches...")
    
    for i, offset in enumerate(offsets):
        # Clear Memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        x = max(0, min(w - patch_size, center_x + offset))
        y = max(0, min(h - patch_size, center_y + offset))
        
        print(f"   Patch {i+1}: Extracting at ({x}, {y})...")
        
        # Read
        region = slide.read_region((x, y), 0, (patch_size, patch_size))
        img_rgb = np.array(region.convert('RGB'))
        
        # Inference
        try:
            t0 = time.time()
            with torch.no_grad():
                # Automatic generation
                masks = mask_generator.generate(img_rgb)
            dt = time.time() - t0
            
            print(f"     > Done in {dt:.2f}s. Detected {len(masks)} instances.")
            
            # Visualization
            # Draw contours
            vis_img = img_rgb.copy()
            
            # Sort masks by area
            if len(masks) > 0:
                masks = sorted(masks, key=(lambda x: x['area']), reverse=True)
                
                for ann in masks:
                    m = ann['segmentation']
                    # Random color
                    color = np.random.randint(0, 255, (3,)).tolist()
                    
                    # Find contours
                    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis_img, contours, -1, color, 1)
            
            # Add text
            cv2.putText(vis_img, f"SAM2: {len(masks)} cells ({dt:.2f}s)", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            cv2.putText(vis_img, f"SAM2: {len(masks)} cells ({dt:.2f}s)", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

            results_vis.append(vis_img)
            
        except Exception as e:
            print(f"     > Failed: {e}")
            import traceback
            traceback.print_exc()

    # 5. Save Results
    if results_vis:
        final_img = np.hstack(results_vis)
        output_path = os.path.join(project_root, "cellsam_wsi_results_sam2.png")
        cv2.imwrite(output_path, cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR))
        print(f"[{time.strftime('%H:%M:%S')}] Saved SAM2 results to {output_path}")
        
        # 6. Generate Comparison
        try:
            opencv_path = os.path.join(project_root, "cellsam_wsi_results_opencv.png")
            if os.path.exists(opencv_path):
                opencv_img = cv2.imread(opencv_path)
                if opencv_img is not None:
                    # Resize to match if needed (though they should be same width)
                    if opencv_img.shape[1] != final_img.shape[1]:
                        opencv_img = cv2.resize(opencv_img, (final_img.shape[1], final_img.shape[0]))
                    
                    # Vertical Stack
                    comp_img = np.vstack([opencv_img, cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)])
                    comp_path = os.path.join(project_root, "comparison_opencv_vs_sam2.png")
                    cv2.imwrite(comp_path, comp_img)
                    print(f"[{time.strftime('%H:%M:%S')}] Saved comparison to {comp_path}")
        except Exception as e:
            print(f"   Warning: Could not create comparison: {e}")

if __name__ == "__main__":
    main()
