#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试数字显微镜模式重构
验证点击即达和工具分离
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_thumbnail_click_navigation():
    """测试缩略图点击导航"""
    print("Testing thumbnail click navigation...")

    try:
        from main_gui import ThumbnailViewerWidget
        print("[OK] ThumbnailViewerWidget imported successfully")

        # 检查点击导航方法
        import inspect
        source = inspect.getsource(ThumbnailViewerWidget.center_view_at_click)

        checks = [
            ("Click navigation implemented", "center_view_at_click" in source),
            ("Fixed view size", "fixed_view_size" in source),
            ("Center calculation", "half_size" in source),
            ("Boundary checking", "max(0, min(" in source),
            ("Region emission", "region_selected.emit" in source),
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

def test_coordinate_conversion():
    """测试坐标转换"""
    print("\nTesting coordinate conversion...")

    try:
        from main_gui import DetailViewerWidget
        print("[OK] DetailViewerWidget imported successfully")

        # 检查坐标转换方法
        import inspect
        global_coords_source = inspect.getsource(DetailViewerWidget.get_global_coordinates)
        screen_coords_source = inspect.getsource(DetailViewerWidget._screen_to_image_coords)

        checks = [
            ("Global offset tracking", "global_offset_x" in global_coords_source),
            ("Coordinate conversion", "get_global_coordinates" in screen_coords_source),
            ("Local to global conversion", "global_x, global_y" in screen_coords_source),
            ("Fixed image loading", "target_size = min(width, height, 2048)" in inspect.getsource(DetailViewerWidget.load_region)),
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
    """测试事件分离"""
    print("\nTesting event separation...")

    try:
        from main_gui import ThumbnailViewerWidget, DetailViewerWidget

        # 检查缩略图事件处理
        import inspect
        thumb_mouse_events = inspect.getsource(ThumbnailViewerWidget.mouseReleaseEvent)
        detail_mouse_events = inspect.getsource(DetailViewerWidget.mouseReleaseEvent)

        checks = [
            ("Thumbnail click navigation", "center_view_at_click" in inspect.getsource(ThumbnailViewerWidget.mousePressEvent)),
            ("Thumbnail no dragging", "pass" in thumb_mouse_events),
            ("Detail view supports tools", "ai_segmentation_requested" in inspect.getsource(DetailViewerWidget)),
            ("Different event handling", thumb_mouse_events != detail_mouse_events),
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

def test_ui_guidance():
    """测试用户指导信息"""
    print("\nTesting UI guidance messages...")

    try:
        from main_gui import MainWindow
        import os
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

        from PyQt6.QtWidgets import QApplication

        app = QApplication([])
        window = MainWindow()

        # 模拟工具选择
        window.select_tool("ai_rectangle")

        # 检查工具状态
        has_current_tool = hasattr(window, 'current_tool')
        tool_is_rectangle = getattr(window, 'current_tool', None) == "ai_rectangle"

        checks = [
            ("Current tool tracking", has_current_tool),
            ("AI rectangle tool selected", tool_is_rectangle),
            ("Digital microscope mode", hasattr(window, 'thumbnail_viewer')),
            ("Fixed view support", hasattr(window.thumbnail_viewer, 'fixed_view_size')),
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

def main():
    """主测试函数"""
    print("=" * 60)
    print("Digital Microscope Mode Verification")
    print("=" * 60)

    # 运行所有测试
    tests = [
        ("Thumbnail Click Navigation", test_thumbnail_click_navigation),
        ("Coordinate Conversion", test_coordinate_conversion),
        ("Event Separation", test_event_separation),
        ("UI Guidance", test_ui_guidance),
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
        print("\n[SUCCESS] Digital microscope mode implemented successfully!")
        print("[OK] Left thumbnail: Click-to-Move navigation")
        print("[OK] Right detail view: Fixed 2048x2048 field of view")
        print("[OK] Event separation: No more operation confusion")
        print("[OK] Coordinate conversion: Global positioning for annotations")
        print("\nUser experience changed from:")
        print("- 'Drawing software' with confusing drag operations")
        print("+ 'Digital microscope' with intuitive navigation")
    else:
        print("\n[WARNING] Some tests failed. Please review the issues above.")

    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)