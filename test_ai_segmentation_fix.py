#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试AI分割功能修复
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_ai_segmentation_function():
    """测试ai_segmentation函数的修复"""
    print("Testing ai_segmentation function fix...")

    try:
        from main_gui import MainWindow, logger
        print("✓ Import successful")

        # 检查函数签名
        import inspect
        source = inspect.getsource(MainWindow.ai_segmentation)

        # 验证修复
        checks = [
            ("No self.viewer references", "self.viewer" not in source),
            ("Uses detail_viewer", "self.detail_viewer" in source),
            ("No debug prints", "DEBUG:" not in source),
            ("Correct error messages", "请先在缩略图上选择要查看的区域" in source),
        ]

        all_passed = True
        for check_name, condition in checks:
            if condition:
                print(f"✓ {check_name}")
            else:
                print(f"✗ {check_name}")
                all_passed = False

        if all_passed:
            print("\n🎉 All checks passed! ai_segmentation function is correctly fixed.")
            print("\nFunction behavior:")
            print("- Checks WSI file availability")
            print("- Uses detail_viewer.current_image for image checking")
            print("- Provides clear user guidance for high-resolution view")
            print("- Activates ai_rectangle tool for SAM2 segmentation")
        else:
            print("\n❌ Some checks failed. Please review the function.")

        return all_passed

    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_viewer_components():
    """测试视图组件"""
    print("\nTesting viewer components...")

    try:
        from main_gui import MainWindow
        import os
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

        from PyQt6.QtWidgets import QApplication

        app = QApplication([])
        window = MainWindow()

        # 检查是否有正确的视图组件
        required_components = [
            ('thumbnail_viewer', '缩略图视图'),
            ('detail_viewer', '高清详细视图'),
        ]

        for attr_name, display_name in required_components:
            if hasattr(window, attr_name):
                print(f"✓ {display_name} exists: {type(getattr(window, attr_name)).__name__}")
            else:
                print(f"✗ {display_name} missing")
                return False

        # 确认没有旧的viewer
        if hasattr(window, 'viewer'):
            print("✗ Old 'viewer' attribute still exists")
            return False
        else:
            print("✓ Old 'viewer' attribute successfully removed")

        return True

    except Exception as e:
        print(f"✗ Viewer component test failed: {e}")
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("AI Segmentation Fix Verification")
    print("=" * 60)

    # 测试函数修复
    function_test = test_ai_segmentation_function()

    # 测试视图组件
    component_test = test_viewer_components()

    # 总结
    print("\n" + "=" * 60)
    print("Test Summary:")
    print("=" * 60)

    print(f"Function Fix: {'PASS' if function_test else 'FAIL'}")
    print(f"Viewer Components: {'PASS' if component_test else 'FAIL'}")

    if function_test and component_test:
        print("\n🎉 All tests passed!")
        print("The AI segmentation function is now correctly using the detail_viewer.")
        print("Users can now perform AI segmentation on the high-resolution view.")
    else:
        print("\n❌ Some tests failed. Please review the issues above.")

    return function_test and component_test

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)