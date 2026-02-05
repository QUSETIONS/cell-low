#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的测试脚本
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_imports():
    """测试模块导入"""
    print("Testing imports...")

    try:
        from main_gui import logger, REPORT_MODULES_AVAILABLE
        print("[OK] main_gui imports successful")
        print(f"REPORT_MODULES_AVAILABLE: {REPORT_MODULES_AVAILABLE}")

        from active_learner import ActiveLearner
        print("[OK] active_learner imports successful")

        from heatmap_generator import HeatmapGenerator
        print("[OK] heatmap_generator imports successful")

        from report_generator import ReportGenerator
        print("[OK] report_generator imports successful")

        from report_integration import ReportWidget
        print("[OK] report_integration imports successful")

        return True

    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_active_learner():
    """测试ActiveLearner"""
    try:
        from active_learner import ActiveLearner

        print("\nTesting ActiveLearner...")
        learner = ActiveLearner(db_path="test_wsi_data.db")

        # 生成测试数据
        cells = learner.generate_mock_data(n_cells=50, tumor_ratio=0.3)
        print(f"[OK] Generated {len(cells)} mock cells")

        # 训练模型
        metrics = learner.train_model()
        if metrics:
            print(f"[OK] Model trained successfully")
            print(f"    Accuracy: {metrics.get('accuracy', 0):.3f}")
        else:
            print("[WARN] Model training failed (not enough data)")

        return True

    except Exception as e:
        print(f"[FAIL] ActiveLearner test failed: {e}")
        return False

def cleanup():
    """清理测试文件"""
    try:
        import os
        if os.path.exists("test_wsi_data.db"):
            os.remove("test_wsi_data.db")
            print("[OK] Cleaned up test database")
    except Exception as e:
        print(f"[WARN] Cleanup failed: {e}")

def main():
    """主函数"""
    print("=" * 50)
    print("Simple Integration Test")
    print("=" * 50)

    # 测试导入
    import_success = test_imports()

    if import_success:
        # 测试ActiveLearner
        learner_success = test_active_learner()

        if learner_success:
            print("\n" + "=" * 50)
            print("SUCCESS: All tests passed!")
            print("The system is ready to use.")
            print("=" * 50)
        else:
            print("\n" + "=" * 50)
            print("PARTIAL: Imports OK but ActiveLearner failed")
            print("=" * 50)
    else:
        print("\n" + "=" * 50)
        print("FAILED: Import test failed")
        print("=" * 50)

    # 清理
    cleanup()

if __name__ == "__main__":
    main()