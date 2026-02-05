import os
import sys
import time
import cv2
import numpy as np
import openslide
from interactive_engine import PathologyPredictor

def main():
    print("=== Grid Prompting & NMS Strategy Test ===")
    
    # 1. Init
    try:
        engine = PathologyPredictor(model_size="large")
    except Exception as e:
        print(f"Init failed: {e}")
        return

    # 2. Load Patch
    wsi_path = r"D:\BaiduNetdiskDownload\202550016.21.svs"
    if not os.path.exists(wsi_path):
        # Fallback search
        parent = os.path.dirname(wsi_path)
        if os.path.exists(parent):
            files = [f for f in os.listdir(parent) if f.endswith('.svs')]
            if files: wsi_path = os.path.join(parent, files[0])
            
    try:
        if hasattr(os, 'add_dll_directory'):
            openslide_bin = r"C:\openslide-win64\bin"
            if os.path.exists(openslide_bin): os.add_dll_directory(openslide_bin)
        
        slide = openslide.OpenSlide(wsi_path)
        # Use center patch
        cx, cy = slide.dimensions[0]//2, slide.dimensions[1]//2
        patch = np.array(slide.read_region((cx, cy), 0, (512, 512)).convert("RGB"))
        print("Patch loaded.")
    except Exception as e:
        print(f"Patch load failed: {e}")
        return

    # 3. Run Grid Segmentation
    print("\n--- Running Custom Grid Segmentation ---")
    t0 = time.time()
    
    # Parameters: Stride 32 (16x16=256 prompts), Batch 64
    # Lower threshold significantly because zero-shot pathology scores are often low (<0.5)
    results = engine.run_custom_grid_segmentation(patch, stride=32, batch_size=64, iou_thresh=0.1, nms_thresh=0.3)
    
    dt = time.time() - t0
    print(f"\nFinal Result: Found {len(results)} cells in {dt:.2f}s")
    
    # 4. Visualization
    vis_img = patch.copy()
    
    # Draw Grid Points (Blue Crosses)
    stride = 32
    h, w = patch.shape[:2]
    xs = np.arange(stride//2, w, stride)
    ys = np.arange(stride//2, h, stride)
    for y in ys:
        for x in xs:
            # Draw small cross
            cv2.line(vis_img, (x-2, y), (x+2, y), (255, 0, 0), 1)
            cv2.line(vis_img, (x, y-2), (x, y+2), (255, 0, 0), 1)
            
    # Draw Masks (Green Contours)
    # Sort by area so small ones are on top? Or large ones first?
    # Actually just draw boundaries
    if results:
        for ann in results:
            m = ann['segmentation'].astype(np.uint8)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Random bright color
            color = np.random.randint(50, 255, 3).tolist()
            cv2.drawContours(vis_img, contours, -1, color, 1)
            
            # Draw score
            # M = cv2.moments(contours[0])
            # if M["m00"] != 0:
            #     cX = int(M["m10"] / M["m00"])
            #     cY = int(M["m01"] / M["m00"])
            #     # cv2.putText(vis_img, f"{ann['score']:.2f}", (cX-10, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)

    # Add Info Text
    cv2.putText(vis_img, f"Grid Strategy: {len(results)} cells ({dt:.2f}s)", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(vis_img, f"Grid Strategy: {len(results)} cells ({dt:.2f}s)", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)

    # Save
    out_path = "grid_strategy_result.png"
    cv2.imwrite(out_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
    print(f"Saved visualization to {out_path}")

if __name__ == "__main__":
    main()
