import os
import sys
import time
import cv2
import numpy as np
import openslide
from interactive_engine import PathologyPredictor

def main():
    print("=== Interaction Logic & Optimization Test ===")
    
    # 1. Setup
    # Path handling
    wsi_path = r"D:\BaiduNetdiskDownload\202550016.21.svs"
    if not os.path.exists(wsi_path):
        # Fallback search
        parent = os.path.dirname(wsi_path)
        if os.path.exists(parent):
            files = [f for f in os.listdir(parent) if f.endswith('.svs')]
            if files: wsi_path = os.path.join(parent, files[0])
    
    # Init Engine
    try:
        engine = PathologyPredictor(model_size="large")
    except Exception as e:
        print(f"Failed to init engine: {e}")
        return

    # Load Patch
    try:
        # Windows DLL fix for OpenSlide
        if hasattr(os, 'add_dll_directory'):
            openslide_bin = r"C:\openslide-win64\bin"
            if os.path.exists(openslide_bin): os.add_dll_directory(openslide_bin)
            
        slide = openslide.OpenSlide(wsi_path)
        # Use a known dense region
        cx, cy = slide.dimensions[0]//2, slide.dimensions[1]//2
        patch = np.array(slide.read_region((cx, cy), 0, (512, 512)).convert("RGB"))
        print(f"Patch loaded from ({cx}, {cy}).")
    except Exception as e:
        print(f"Failed to load patch: {e}")
        return

    # STEP A: Optimized Automatic Segmentation
    print("\n--- Step A: Optimized Auto Segmentation ---")
    t0 = time.time()
    try:
        # Attempt high density
        auto_masks = engine.run_automatic_segmentation(patch, points_per_side=64)
        print(f"Auto-Seg: Found {len(auto_masks)} instances in {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"Auto-Seg Failed: {e}")
        auto_masks = []

    # Visualization A
    vis_auto = patch.copy()
    if auto_masks:
        # Sort by area
        auto_masks = sorted(auto_masks, key=lambda x: x['area'], reverse=True)
        for ann in auto_masks:
            m = ann['segmentation'].astype(np.uint8)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = np.random.randint(0, 255, 3).tolist()
            cv2.drawContours(vis_auto, contours, -1, color, 1)
    
    cv2.putText(vis_auto, f"Auto: {len(auto_masks)} cells", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # STEP B: Interactive Click Simulation
    print("\n--- Step B: Interaction Simulation ---")
    
    # 1. Encode Image
    t_enc = engine.set_image(patch)
    print(f"Image Encoding Time: {t_enc:.4f}s")
    
    # 2. Simulate Click at Center
    click_coords = [(256, 256)]
    t_click = time.time()
    masks, scores = engine.predict_click(click_coords)
    dt_click = time.time() - t_click
    print(f"Click Inference Time: {dt_click:.4f}s")
    
    # Visualization B
    vis_click = patch.copy()
    # Draw best mask
    if len(masks) > 0:
        best_mask = masks[0].astype(np.uint8) # Highest score
        contours, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_click, contours, -1, (0, 255, 0), 2) # Green for active selection
        
        # Draw click point
        cv2.circle(vis_click, click_coords[0], 5, (0, 0, 255), -1) # Red dot
        
        score_txt = f"Score: {scores[0]:.2f}"
        cv2.putText(vis_click, score_txt, (click_coords[0][0]+10, click_coords[0][1]), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(vis_click, f"Interactive Click ({dt_click*1000:.1f}ms)", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Combine and Save
    combined = np.hstack([vis_auto, vis_click])
    output_path = "interaction_test_result.png"
    cv2.imwrite(output_path, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    print(f"\nSaved visualization to {output_path}")

if __name__ == "__main__":
    main()
