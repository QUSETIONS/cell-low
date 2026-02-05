import os
import sys
import time
import torch
import numpy as np
import cv2
from pathlib import Path

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

try:
    from core.segmentation import SAM2Segmenter, create_segmenter
except ImportError as e:
    print(f"Error importing core modules: {e}")
    sys.exit(1)

def print_status(step, msg):
    print(f"[{time.strftime('%H:%M:%S')}] [Step {step}] {msg}")

def check_gpu():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory Allocated: {allocated:.2f} GB")
        print(f"   Memory Reserved:  {reserved:.2f} GB")
    else:
        print("   GPU not available, using CPU.")

def main():
    print("=== CellSAM (SAM2) Debug Tool ===")
    
    # 1. Diagnosis
    print_status(1, "Diagnosing Environment...")
    check_gpu()
    
    # Check for DeepCell vs SAM2
    try:
        import deepcell
        print("   DeepCell library: Found")
    except ImportError:
        print("   DeepCell library: NOT Found (Using SAM2 as fallback/primary)")

    # Check Weights
    print_status(2, "Checking Weights...")
    models_dir = Path(project_root) / "models"
    model_path = models_dir / "sam2.1_hiera_large.pt"
    if model_path.exists():
        print(f"   Model found: {model_path.name} ({model_path.stat().st_size / 1024**2:.1f} MB)")
    else:
        print(f"   WARNING: Model not found at {model_path}")
        # Try base plus
        model_path = models_dir / "sam2.1_hiera_base_plus.pt"
        if model_path.exists():
             print(f"   Fallback Model found: {model_path.name}")
        else:
             print("   CRITICAL: No SAM2 models found in models/ directory.")

    # 2. Load Model
    print_status(3, "Loading Model (Timeout Watch)...")
    start_time = time.time()
    try:
        # Force a clear cache before loading
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        segmenter = create_segmenter(model_path=str(model_path) if model_path.exists() else None, 
                                   model_type="hiera_large" if "large" in str(model_path) else "hiera_base_plus",
                                   device="cuda" if torch.cuda.is_available() else "cpu")
        print(f"   Model loaded in {time.time() - start_time:.2f} seconds")
    except Exception as e:
        print(f"   ERROR Loading Model: {e}")
        return

    # 3. Simulate Patch Processing
    print_status(4, "Simulating WSI Patch Processing (512x512)...")
    
    # Create dummy patch since we can't access external SVS
    # Simulating a H&E stained tissue patch (pinkish)
    patch = np.ones((512, 512, 3), dtype=np.uint8) * 255
    # Add some "cells" (dark purple circles)
    for _ in range(20):
        center = np.random.randint(20, 492, 2)
        cv2.circle(patch, tuple(center), 15, (128, 0, 128), -1)
    
    # Add grid logic to simulate point prompts (CellSAM usually needs prompts or runs automatic mask generator)
    # Since SAM2Segmenter in core/segmentation.py has segment_with_point/box, let's try point grid
    print("   Generating grid prompts...")
    points = []
    for i in range(0, 512, 64):
        for j in range(0, 512, 64):
            points.append((j + 32, i + 32))
            
    print(f"   Inference on 1 patch with {len(points)} points...")
    t0 = time.time()
    try:
        # Use no_grad and autocast for safety
        with torch.no_grad():
            # Note: The core.segmentation wrapper might handle no_grad, but explicit is safer
            result = segmenter.segment_with_point(patch, points)
            
        print(f"   Inference finished in {time.time() - t0:.2f} seconds")
        print(f"   Generated {len(result.masks)} masks.")
        
    except Exception as e:
        print(f"   ERROR during inference: {e}")
        return

    # 4. Save Debug Result
    print_status(5, "Saving Debug Visualization...")
    try:
        vis = segmenter.visualize_result(patch, result)
        output_path = os.path.join(project_root, "cellsam_debug_result.png")
        cv2.imwrite(output_path, vis)
        print(f"   Result saved to: {output_path}")
    except Exception as e:
        print(f"   ERROR saving result: {e}")

    print("=== Debug Complete ===")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n! Process interrupted by user.")
