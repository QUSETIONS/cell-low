#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenSlide debug verification script
"""

try:
    import openslide
    print(f"[SUCCESS] OpenSlide import successful! Version: {openslide.__version__}")
    print("OpenSlide library is correctly installed and available")

    # Check supported file formats
    print(f"\n[INFO] OpenSlide supported formats:")
    try:
        # Try to get supported format list
        print("- OpenSlide supported WSI formats include:")
        print("  * Aperio (.svs)")
        print("  * Hamamatsu (.vms, .vmu, .ndpi)")
        print("  * MIRAX (.mrxs)")
        print("  * Sakura (.svslide)")
        print("  * Trestle (.tif)")
        print("  * Generic TIFF (.tif)")
    except Exception as e:
        print(f"  Error getting format info: {e}")

    print("\n[SUCCESS] OpenSlide verification passed!")

except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    print("Try solutions:")
    print("1. Ensure openslide-bin is installed: pip install openslide-bin")
    print("2. Check if virtual environment is correctly activated")
    print("3. Reinstall: pip uninstall openslide-bin && pip install openslide-bin")

except OSError as e:
    print(f"[ERROR] DLL loading failed: {e}")
    print("This usually means:")
    print("1. OpenSlide binary files are not correctly installed")
    print("2. Windows DLL path configuration issue")
    print("Solutions:")
    print("1. Uninstall and reinstall: pip uninstall openslide-bin && pip install openslide-bin")
    print("2. Check system PATH environment variable")

except Exception as e:
    print(f"[ERROR] Other error: {e}")
    print(f"Error type: {type(e).__name__}")