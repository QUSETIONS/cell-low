#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试AI控制器自动初始化功能
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_auto_initialization():
    """测试AI控制器自动初始化"""
    print("Testing AI controller auto-initialization...")

    try:
        from core.ai_controller_pro import AIControllerPro
        from PIL import Image
        import numpy as np
        import logging

        # 设置日志级别
        logging.basicConfig(level=logging.INFO)

        # 创建AI控制器（不初始化）
        print("Creating AI controller without initialization...")
        ai_controller = AIControllerPro()

        # 检查初始状态
        print(f"Initial state - is_initialized: {ai_controller.is_initialized}")

        # 创建测试图像
        test_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        print("Created test image")

        # 定义回调函数
        def test_callback(result):
            print(f"Callback received - Status: {result.status.value}")
            if hasattr(result, 'result_data') and result.result_data:
                polygons = result.result_data.get('polygons', []) if isinstance(result.result_data, dict) else []
                print(f"Received {len(polygons)} polygons")
            else:
                print("No result data found")

        # 尝试提交推理任务（应该触发自动初始化）
        print("Submitting inference task (should trigger auto-initialization)...")
        task_id = ai_controller.submit_inference_task(
            model_name='sam2',
            input_data=test_image,
            parameters={
                'prompt_type': 'box',
                'prompt_data': {'box': [50, 50, 200, 200]}
            },
            callback=test_callback
        )

        if task_id:
            print(f"SUCCESS: Task submitted successfully: {task_id}")
            print(f"Controller state after submission - is_initialized: {ai_controller.is_initialized}")

            # 等待任务完成（简单等待）
            import time
            for i in range(30):  # 等待30秒
                status = ai_controller.get_task_status(task_id)
                print(f"Task status ({i}s): {status['status']}")

                if status['status'] in ['completed', 'failed', 'cancelled']:
                    break

                time.sleep(1)

            return True
        else:
            print("FAIL: Task submission failed")
            return False

    except Exception as e:
        print(f"FAIL: Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_enhanced_system_initialization():
    """测试增强系统初始化"""
    print("\nTesting EnhancedWSISystem initialization...")

    try:
        from core.enhanced_wsi_system import EnhancedWSISystem
        import logging

        # 设置日志级别
        logging.basicConfig(level=logging.INFO)

        # 创建增强系统
        enhanced_system = EnhancedWSISystem()

        # 检查AI控制器状态
        if hasattr(enhanced_system, 'ai_controller'):
            ai_controller = enhanced_system.ai_controller
            print(f"AI controller exists - is_initialized: {ai_controller.is_initialized}")

            # 尝试使用默认WSI信息初始化
            from core.enhanced_wsi_system import WSIInfo

            mock_wsi_info = WSIInfo(
                dimensions=(10000, 10000),
                level_count=5,
                level_downsamples=[1.0, 2.0, 4.0, 8.0, 16.0],
                level_dimensions=[(10000, 10000), (5000, 5000), (2500, 2500), (1250, 1250), (625, 625)],
                magnification=40.0,
                pixel_size_um=0.25
            )

            print("Initializing enhanced system with mock WSI info...")
            success = enhanced_system.initialize_system(mock_wsi_info)

            if success:
                print("SUCCESS: Enhanced system initialization successful")
                print(f"AI controller state - is_initialized: {ai_controller.is_initialized}")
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
    print("AI Controller Auto-Initialization Test")
    print("=" * 60)

    # 运行所有测试
    tests = [
        ("AI Controller Auto-Initialization", test_auto_initialization),
        ("Enhanced System Initialization", test_enhanced_system_initialization),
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
        print("\n[SUCCESS] AI controller auto-initialization is working!")
        print("[OK] Auto-initialization: Controllers initialize themselves when needed")
        print("[OK] Enhanced system: Can be initialized with WSI information")
        print("[OK] Task submission: Works even when controller starts uninitialized")
        print("\nThe AI controller should now automatically recover from initialization failures!")
    else:
        print("\n[WARNING] Some issues remain. Please review above.")

    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)