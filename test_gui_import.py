#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试GUI导入和基本功能
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_imports():
    """测试模块导入"""
    print("Testing imports...")

    try:
        from main_gui import logger, REPORT_MODULES_AVAILABLE, ActiveLearner, ReportWidget
        print("[OK] main_gui imports successful")

        from active_learner import ActiveLearner as AL
        print("[OK] active_learner imports successful")

        from heatmap_generator import HeatmapGenerator
        print("[OK] heatmap_generator imports successful")

        from report_generator import ReportGenerator
        print("[OK] report_generator imports successful")

        from report_integration import ReportWidget as RW
        print("[OK] report_integration imports successful")

        return True

    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_active_learner():
    """测试ActiveLearner基本功能"""
    try:
        from active_learner import ActiveLearner

        print("\nTesting ActiveLearner...")
        learner = ActiveLearner(db_path="test_wsi_data.db")

        # 生成测试数据
        cells = learner.generate_mock_data(n_cells=100, tumor_ratio=0.3)
        print(f"[OK] Generated {len(cells)} mock cells")

        # 训练模型
        metrics = learner.train_model()
        if metrics:
            print(f"[OK] Model trained successfully: {metrics}")
        else:
            print("[WARN] Model training failed (not enough data)")

        return True

    except Exception as e:
        print(f"[FAIL] ActiveLearner test failed: {e}")
        return False

def test_heatmap_generator():
    """测试热力图生成器"""
    try:
        from heatmap_generator import HeatmapGenerator
        import numpy as np

        print("\nTesting HeatmapGenerator...")
        generator = HeatmapGenerator()

        # 模拟预测数据
        predictions = [
            {'x': 100, 'y': 100, 'predicted_label': 1, 'confidence': 0.9, 'tumor_probability': 0.85},
            {'x': 200, 'y': 150, 'predicted_label': 0, 'confidence': 0.8, 'tumor_probability': 0.1},
            {'x': 300, 'y': 200, 'predicted_label': 1, 'confidence': 0.7, 'tumor_probability': 0.6}
        ]

        # 生成热力图
        heatmap = generator.generate_heatmap(
            predictions, 500, 400, grid_size=50, mode='density'
        )

        print(f"✓ Heatmap generated: {heatmap.shape}")

        return True

    except Exception as e:
        print(f"✗ HeatmapGenerator test failed: {e}")
        return False

def test_report_generator():
    """测试报告生成器"""
    try:
        from report_generator import ReportGenerator

        print("\nTesting ReportGenerator...")
        generator = ReportGenerator()

        # 模拟数据
        predictions = [
            {'x': 100, 'y': 100, 'predicted_label': 1, 'confidence': 0.9, 'tumor_probability': 0.85},
            {'x': 200, 'y': 150, 'predicted_label': 0, 'confidence': 0.8, 'tumor_probability': 0.1}
        ]

        statistics = {
            'total_cells': 2,
            'tumor_cells': 1,
            'normal_cells': 1,
            'tumor_burden': 0.5,
            'avg_confidence': 0.85
        }

        training_history = []
        visualizations = {}

        # 生成报告（保存到临时目录）
        import tempfile
        temp_dir = tempfile.mkdtemp()
        report_path = os.path.join(temp_dir, "test_report.html")

        generator.generate_final_report(
            predictions=predictions,
            statistics=statistics,
            training_history=training_history,
            visualizations=visualizations,
            output_path=report_path
        )

        if os.path.exists(report_path):
            print(f"✓ Report generated: {report_path}")
            return True
        else:
            print("✗ Report file not created")
            return False

    except Exception as e:
        print(f"✗ ReportGenerator test failed: {e}")
        return False

def cleanup():
    """清理测试文件"""
    try:
        import os
        test_files = ["test_wsi_data.db"]

        for file in test_files:
            if os.path.exists(file):
                os.remove(file)
                print(f"✓ Cleaned up {file}")

    except Exception as e:
        print(f"⚠ Cleanup failed: {e}")

def main():
    """主测试函数"""
    print("=" * 60)
    print("GUI Integration Test Suite")
    print("=" * 60)

    tests = [
        ("Module Imports", test_imports),
        ("ActiveLearner", test_active_learner),
        ("HeatmapGenerator", test_heatmap_generator),
        ("ReportGenerator", test_report_generator)
    ]

    results = []

    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))

    # 显示结果摘要
    print("\n" + "=" * 60)
    print("Test Results Summary:")
    print("=" * 60)

    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {test_name}: {status}")
        if result:
            passed += 1

    print(f"\nTotal: {passed}/{len(results)} tests passed")

    if passed == len(results):
        print("🎉 All tests passed! The system is ready to use.")
    else:
        print("⚠ Some tests failed. Please check the errors above.")

    # 清理
    print("\nCleaning up test files...")
    cleanup()

if __name__ == "__main__":
    main()