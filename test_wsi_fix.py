#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试WSIInfo参数修复
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_wsi_info_creation():
    """测试WSIInfo对象创建"""
    print("Testing WSIInfo creation...")

    try:
        from core.enhanced_wsi_system import WSIInfo
        import openslide

        # 创建一个模拟的WSI对象
        class MockWSISlide:
            def __init__(self):
                self.dimensions = (10000, 8000)
                self.level_count = 3
                self.level_dimensions = {
                    0: (10000, 8000),
                    1: (5000, 4000),
                    2: (2500, 2000)
                }

        # 模拟当前状态
        mock_slide = MockWSISlide()
        current_file_path = "test_slide.svs"

        # 测试新的WSIInfo创建方式
        wsi_info = WSIInfo(
            file_path=current_file_path,
            dimensions=mock_slide.dimensions,
            level_count=mock_slide.level_count,
            level_dimensions=mock_slide.level_dimensions,
            magnification=40.0,
            pixel_size_um=0.25
        )

        print(f"SUCCESS: WSIInfo created successfully")
        print(f"File: {wsi_info.file_path}")
        print(f"Dimensions: {wsi_info.dimensions}")
        print(f"Levels: {wsi_info.level_count}")
        print(f"Level dimensions: {wsi_info.level_dimensions}")

        return True

    except Exception as e:
        print(f"FAIL: WSIInfo creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_enhanced_system_init():
    """测试增强系统初始化"""
    print("\nTesting EnhancedWSISystem initialization...")

    try:
        from core.enhanced_wsi_system import EnhancedWSISystem, WSIInfo
        import logging

        # 设置日志级别
        logging.basicConfig(level=logging.INFO)

        # 创建增强系统
        enhanced_system = EnhancedWSISystem()

        # 检查AI控制器
        if hasattr(enhanced_system, 'ai_controller'):
            ai_controller = enhanced_system.ai_controller
            print(f"AI controller exists - is_initialized: {ai_controller.is_initialized}")

            # 创建WSI信息
            wsi_info = WSIInfo(
                file_path="test_slide.svs",
                dimensions=(10000, 8000),
                level_count=3,
                level_dimensions={
                    0: (10000, 8000),
                    1: (5000, 4000),
                    2: (2500, 2000)
                },
                magnification=40.0,
                pixel_size_um=0.25
            )

            # 尝试初始化系统
            print("Attempting to initialize enhanced system...")
            success = enhanced_system.initialize_system(wsi_info)

            if success:
                print("SUCCESS: Enhanced system initialization successful")
                print(f"AI controller state - is_initialized: {ai_controller.is_initialized}")
                print(f"System ready: {enhanced_system.is_ready}")
                return True
            else:
                print("FAIL: Enhanced system initialization failed")
                return False
        else:
            print("FAIL: No AI controller found in enhanced system")
            return False

    except Exception as e:
        print(f"FAIL: Enhanced system test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("WSIInfo Parameter Fix Test")
    print("=" * 60)

    # 运行所有测试
    tests = [
        ("WSIInfo Creation", test_wsi_info_creation),
        ("Enhanced System Init", test_enhanced_system_init),
    ]

    results = []
    for test_name, test_func in tests:
        print(f"\n{'-' * 20} {test_name} {'-' * 20}")
        result = test_func()
        results.append((test_name, result))

    # 显示结果摘要
    print("\n" + "=" * 60)
    print("Test Summary:")
    print("=" * 60)

    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "[OK]" if result else "[FAIL]"
        print(f"{symbol} {test_name}: {status}")
        if result:
            passed += 1

    print(f"\nTotal: {passed}/{len(results)} tests passed")

    if passed == len(results):
        print("\n[SUCCESS] WSIInfo parameter fix completed!")
        print("[OK] WSIInfo creation: Correct parameter usage")
        print("[OK] Enhanced system: Can initialize with proper WSI info")
        print("\nThe main_gui.py should now work correctly!")
    else:
        print("\n[WARNING] Some issues remain. Please review above.")

    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)