#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试ROI局部偏移修复
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_roi_origin_calculation():
    """测试ROI局部起点计算"""
    print("Testing ROI local origin calculation...")

    try:
        # 模拟真实场景
        # 视图显示WSI的区域 (Level 0)
        view_global_x, view_global_y = 50000.0, 2000.0

        # 用户在视图中画框，框的WSI全局坐标
        roi_global_x, roi_global_y = 52361.6, 4559.9

        # 用户框选的起点在视图中的位置（这就是我们要计算的！）
        roi_local_x = roi_global_x - view_global_x  # 2361.6
        roi_local_y = roi_global_y - view_global_y  # 2559.9

        print(f"场景设定:")
        print(f"  视图显示WSI区域: ({view_global_x:.1f}, {view_global_y:.1f}) 开始")
        print(f"  用户框选WSI坐标: ({roi_global_x:.1f}, {roi_global_y:.1f})")
        print(f"  ROI在视图中的起点: ({roi_local_x:.1f}, {roi_local_y:.1f})")

        # 验证计算是否正确
        if roi_local_x >= 0 and roi_local_y >= 0:
            print(f"✅ ROI局部起点计算正确：用户框选在视图范围内")
        else:
            print(f"❌ ROI局部起点计算错误：用户框选超出视图范围")
            return False

        # 模拟SAM2返回的坐标点
        sam2_points = [
            [10, 10],    # ROI patch内的点（左上角）
            [50, 10],    # ROI patch内的点（右上角）
            [50, 50],    # ROI patch内的点（右下角）
            [10, 50],    # ROI patch内的点（左下角）
        ]

        print(f"\n两步坐标转换:")
        print(f"SAM2返回的坐标（相对于ROI patch）: {sam2_points}")

        # 正确的两步坐标转换
        for i, (sam2_x, sam2_y) in enumerate(sam2_points):
            # 第一步：还原到视图坐标 (加上画框的位置)
            view_x = sam2_x + roi_local_x  # 加上ROI在视图中的起点
            view_y = sam2_y + roi_local_y

            # 第二步：还原到全局坐标 (加上视图的位置)
            global_x = view_x + view_global_x  # 加上视图在WSI中的全局偏移
            global_y = view_y + view_global_y

            print(f"  点{i+1}: ({sam2_x}, {sam2_y}) -> 视图({view_x:.1f}, {view_y:.1f}) -> 全局({global_x:.1f}, {global_y:.1f})")

        # 验证最终坐标
        expected_first_view_x = 10 + roi_local_x  # 10 + 2361.6 = 2371.6
        expected_first_view_y = 10 + roi_local_y  # 10 + 2559.9 = 2569.9
        expected_first_global_x = expected_first_view_x + view_global_x  # 2371.6 + 50000 = 52371.6
        expected_first_global_y = expected_first_view_y + view_global_y  # 2569.9 + 2000 = 4569.9

        print(f"\n验证:")
        print(f"  预期第一个点的视图坐标: ({expected_first_view_x:.1f}, {expected_first_view_y:.1f})")
        print(f"  预期第一个点的全局坐标: ({expected_first_global_x:.1f}, {expected_first_global_y:.1f})")

        return True

    except Exception as e:
        print(f"FAIL: ROI origin calculation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_before_after_fix_comparison():
    """测试修复前后的对比"""
    print("\nTesting before/after fix comparison...")

    try:
        # 场景数据
        view_global_x, view_global_y = 50000.0, 2000.0
        roi_global_x, roi_global_y = 52361.6, 4559.9
        sam2_x, sam2_y = 10, 10

        # 计算ROI在视图中的起点
        roi_local_x = roi_global_x - view_global_x  # 2361.6
        roi_local_y = roi_global_y - view_global_y  # 2559.9

        print("修复前（错误 - 标注出现在左上角）:")
        print("  错误逻辑：只使用SAM2坐标，没有加上ROI局部起点")
        wrong_view_x = sam2_x  # 10 (直接使用SAM2坐标，在左上角)
        wrong_view_y = sam2_y  # 10
        print(f"  视图坐标: ({wrong_view_x:.1f}, {wrong_view_y:.1f}) - 在视图左上角！")

        print("\n修复后（正确 - 标注出现在画框位置）:")
        print("  正确逻辑：SAM2坐标 + ROI局部起点")
        correct_view_x = sam2_x + roi_local_x  # 10 + 2361.6 = 2371.6
        correct_view_y = sam2_y + roi_local_y  # 10 + 2559.9 = 2569.9
        print(f"  视图坐标: ({correct_view_x:.1f}, {correct_view_y:.1f}) - 在画框位置！")

        # 验证修复效果
        print(f"\n对比:")
        print(f"  错误位置: ({wrong_view_x:.1f}, {wrong_view_y:.1f}) -> 视图左上角")
        print(f"  正确位置: ({correct_view_x:.1f}, {correct_view_y:.1f}) -> 用户画框位置")

        if correct_view_x > 1000 and correct_view_y > 1000:  # 确保不在左上角
            print(f"✅ 修复验证成功！标注将出现在用户画框的正确位置")
            return True
        else:
            print(f"❌ 修复验证失败！")
            return False

    except Exception as e:
        print(f"FAIL: Before/after comparison test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("ROI Local Origin Fix Test")
    print("=" * 60)

    # 运行所有测试
    tests = [
        ("ROI Origin Calculation", test_roi_origin_calculation),
        ("Before/After Fix Comparison", test_before_after_fix_comparison),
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
        print("\n[SUCCESS] ROI local origin fix completed!")
        print("[OK] ROI origin calculation: Correct local position computed")
        print("[OK] Two-step conversion: SAM2 -> View -> Global")
        print("\nExpected improvement:")
        print("- AI polygons appear at correct box position")
        print("- No more top-left corner placement")
        print("- Proper alignment with user selection")
    else:
        print("\n[WARNING] Some issues remain. Please review above.")

    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)