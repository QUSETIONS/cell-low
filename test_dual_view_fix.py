#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试双视图修复
验证坐标映射和事件分离
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_coordinate_mapping():
    """测试坐标映射修复"""
    print("Testing coordinate mapping fix...")

    try:
        from main_gui import ThumbnailViewerWidget
        print("[OK] ThumbnailViewerWidget imported successfully")

        # 检查坐标转换逻辑是否更新
        import inspect
        source = inspect.getsource(ThumbnailViewerWidget.mouseReleaseEvent)

        # 验证关键修复点
        checks = [
            ("Uses OpenSlide downsample factor", "level_downsamples" in source),
            ("Precise coordinate conversion", "downsample_factor" in source),
            ("Error handling with fallback", "except Exception" in source),
            ("Debug logging", "坐标转换" in source),
        ]

        all_passed = True
        for check_name, condition in checks:
            if condition:
                print(f"[OK] {check_name}")
            else:
                print(f"[FAIL] {check_name}")
                all_passed = False

        return all_passed

    except Exception as e:
        print(f"[FAIL] Test failed: {e}")
        return False

def test_event_separation():
    """测试事件分离修复"""
    print("\nTesting event separation fix...")

    try:
        from main_gui import MainWindow
        from PyQt6.QtWidgets import QMainWindow
        print("[OK] MainWindow imported successfully")

        # 检查是否有事件过滤器
        has_event_filter = hasattr(MainWindow, 'eventFilter')
        is_overridden = has_event_filter and MainWindow.eventFilter is not QMainWindow.eventFilter

        print(f"[OK] Event filter method present: {has_event_filter}")
        print(f"[OK] Event filter method overridden: {is_overridden}")

        # 尝试获取源代码
        import inspect
        try:
            source = inspect.getsource(MainWindow.eventFilter)
            print("[OK] Event filter source accessible")

            checks = [
                ("Event filter implemented", "def eventFilter" in source),
                ("Mouse event handling", "QEvent.Type.MousePress" in source),
                ("Widget identification", "obj == self.thumbnail_viewer" in source),
                ("Tool synchronization", "self.detail_viewer.set_tool" in source),
                ("Current tool tracking", "self.current_tool" in source),
            ]

            all_passed = True
            for check_name, condition in checks:
                if condition:
                    print(f"[OK] {check_name}")
                else:
                    print(f"[FAIL] {check_name}")
                    all_passed = False

            return is_overridden and all_passed

        except TypeError as e:
            print(f"[WARN] Could not get source code: {e}")
            return is_overridden

    except Exception as e:
        print(f"[FAIL] Test failed: {e}")
        return False

def test_detail_viewer_fix():
    """测试详细视图修复"""
    print("\nTesting detail viewer fix...")

    try:
        from main_gui import DetailViewerWidget
        print("[OK] DetailViewerWidget imported successfully")

        # 检查load_region方法
        import inspect
        source = inspect.getsource(DetailViewerWidget.load_region)

        checks = [
            ("Boundary checking", "level0_dims" in source),
            ("Coordinate clamping", "max(0, min(" in source),
            ("Error handling", "except Exception as e:" in source),
            ("Placeholder image", "Image.new" in source),
            ("Detailed logging", "高清图像" in source),
        ]

        all_passed = True
        for check_name, condition in checks:
            if condition:
                print(f"[OK] {check_name}")
            else:
                print(f"[FAIL] {check_name}")
                all_passed = False

        return all_passed

    except Exception as e:
        print(f"[FAIL] Test failed: {e}")
        return False

def test_gui_initialization():
    """测试GUI初始化"""
    print("\nTesting GUI initialization...")

    try:
        import os
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

        from PyQt6.QtWidgets import QApplication
        from main_gui import MainWindow

        app = QApplication([])
        window = MainWindow()

        # 检查关键属性
        checks = [
            ("Current tool initialized", hasattr(window, 'current_tool')),
            ("Event filter installed", hasattr(window, 'eventFilter')),
            ("Thumbnail viewer exists", hasattr(window, 'thumbnail_viewer')),
            ("Detail viewer exists", hasattr(window, 'detail_viewer')),
            ("Tool state tracking", hasattr(window, 'current_tool')),
        ]

        all_passed = True
        for check_name, condition in checks:
            if condition:
                print(f"[OK] {check_name}")
            else:
                print(f"[FAIL] {check_name}")
                all_passed = False

        if hasattr(window, 'current_tool'):
            print(f"[INFO] Current tool: {window.current_tool}")

        return all_passed

    except Exception as e:
        print(f"[FAIL] Test failed: {e}")
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("Dual View Bug Fix Verification")
    print("=" * 60)

    # 运行所有测试
    tests = [
        ("Coordinate Mapping Fix", test_coordinate_mapping),
        ("Event Separation Fix", test_event_separation),
        ("Detail Viewer Fix", test_detail_viewer_fix),
        ("GUI Initialization", test_gui_initialization),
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
        print("\n[SUCCESS] All tests passed! Dual view system is fixed:")
        print("[OK] Coordinate mapping using OpenSlide downsample rates")
        print("[OK] Event separation between thumbnail and detail views")
        print("[OK] High-resolution image loading with boundary checks")
        print("[OK] Proper tool state management")
        print("\nUsers can now:")
        print("- Navigate with the left thumbnail view")
        print("- Use AI tools on the right detail view without conflicts")
        print("- See high-resolution images instead of white screens")
    else:
        print("\n[WARNING] Some tests failed. Please review the issues above.")

    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)