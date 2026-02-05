import os
import sys
import time
import numpy as np
import cv2
import openslide
from pathlib import Path

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

try:
    from core.segmentation import create_segmenter
except ImportError as e:
    print(f"Error importing core modules: {e}")
    sys.exit(1)

def main():
    print("=== Real WSI Inference Test (Safe Mode) ===")
    
    # 1. Setup Paths
    wsi_path = r"D:\BaiduNetdiskDownload\202550016.21.svs"
    if not os.path.exists(wsi_path):
        print(f"Error: WSI file not found at {wsi_path}")
        # Try to find any .svs in that dir if specific one fails
        parent_dir = os.path.dirname(wsi_path)
        if os.path.exists(parent_dir):
            svs_files = [f for f in os.listdir(parent_dir) if f.endswith('.svs')]
            if svs_files:
                wsi_path = os.path.join(parent_dir, svs_files[0])
                print(f"Found alternative WSI: {wsi_path}")
            else:
                return
        else:
            return

    # 2. Load WSI
    try:
        slide = openslide.OpenSlide(wsi_path)
        w, h = slide.dimensions
        print(f"Slide loaded: {w}x{h}")
    except Exception as e:
        print(f"Error loading slide: {e}")
        # Only for windows dll issues
        if hasattr(os, 'add_dll_directory'):
            try:
                # Common openslide bin path
                openslide_bin = r"C:\openslide-win64\bin" 
                if os.path.exists(openslide_bin):
                    os.add_dll_directory(openslide_bin)
                    slide = openslide.OpenSlide(wsi_path)
                    print("Slide loaded after adding DLL path.")
                else:
                    print("Could not fix DLL path automatically.")
                    raise e
            except:
                raise e

    # 3. Initialize Segmenter
    # Note: Will likely use Fallback (OpenCV) since SAM2 was not found in debug step
    print("Initializing Segmenter...")
    segmenter = create_segmenter(model_type="hiera_large", device="cpu")
    print(f"Segmenter Status: {segmenter.get_model_info()['model_type']}")

    # 4. Extract and Process Patches
    # We will take 3 patches from the center diagonal to ensure tissue coverage
    patch_size = 512
    num_patches = 3
    results_vis = []

    center_x, center_y = w // 2, h // 2
    offsets = [0, 2000, -2000] # Simple offsets to get different areas

    for i, offset in enumerate(offsets):
        x = max(0, min(w - patch_size, center_x + offset))
        y = max(0, min(h - patch_size, center_y + offset))
        
        print(f"Processing Patch {i+1}/{num_patches} at ({x}, {y})...")
        
        try:
            # Read Region
            region = slide.read_region((x, y), 0, (patch_size, patch_size))
            img = np.array(region.convert('RGB'))
            
            # Create Grid Prompts (simulate automatic segmentation)
            points = []
            for py in range(32, patch_size, 64):
                for px in range(32, patch_size, 64):
                    points.append((px, py))
            
            # Segment
            t0 = time.time()
            result = segmenter.segment_with_point(img, points)
            dt = time.time() - t0
            
            print(f"  > Segmented in {dt:.2f}s. Masks: {len(result.masks)}")
            
            # Visualize
            vis = segmenter.visualize_result(img, result)
            
            # Add label
            cv2.putText(vis, f"Patch {i+1} ({x},{y})", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            results_vis.append(vis)
            
        except Exception as e:
            print(f"  > Failed to process patch: {e}")

    # 5. Stitch and Save
    if results_vis:
        print("Stitching results...")
        # Concatenate horizontally
        final_img = np.hstack(results_vis)
        
        output_path = os.path.join(project_root, "cellsam_wsi_results.png")
        # Save as RGB (opencv uses BGR usually, but if we read as RGB and didn't convert, 
        # visualizing might need BGR for saving if cv2.imwrite expects BGR)
        # Note: PIL->RGB. cv2.imwrite expects BGR.
        final_img_bgr = cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)
        
        cv2.imwrite(output_path, final_img_bgr)
        print(f"Success! Saved visualization to: {output_path}")
    else:
        print("No results generated.")

if __name__ == "__main__":
    main()
