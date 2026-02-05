#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能病理报告系统演示脚本
展示完整的流程：数据生成 -> 模型训练 -> 全片推理 -> 热力图生成 -> 报告导出
"""

import os
import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

try:
    from active_learner import ActiveLearner, CellData
    from heatmap_generator import HeatmapGenerator
    from report_generator import ReportGenerator
    import numpy as np
    from PIL import Image
    import webbrowser
    import time
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure all required modules are available")
    sys.exit(1)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_mock_wsi_thumbnail(width=1000, height=800) -> np.ndarray:
    """创建模拟WSI缩略图"""
    # 创建一个渐变的模拟图像
    x = np.linspace(0, 255, width)
    y = np.linspace(0, 255, height)
    X, Y = np.meshgrid(x, y)

    # 创建RGB图像
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = (X + Y) / 2  # Red channel
    img[:, :, 1] = X           # Green channel
    img[:, :, 2] = Y           # Blue channel

    return img

def demo_complete_workflow():
    """演示完整的工作流程"""
    print("🚀 启动智能病理报告系统演示...")
    print("=" * 60)

    try:
        # 1. 初始化系统
        print("\n📋 步骤 1: 初始化AI学习系统")
        active_learner = ActiveLearner(db_path="demo_wsi_data.db")
        heatmap_generator = HeatmapGenerator()
        report_generator = ReportGenerator()

        # 2. 生成模拟数据
        print("\n📊 步骤 2: 生成模拟细胞数据")
        n_cells = 2000  # 2000个细胞
        tumor_ratio = 0.35  # 35%肿瘤细胞

        cells = active_learner.generate_mock_data(
            n_cells=n_cells,
            tumor_ratio=tumor_ratio
        )
        print(f"✅ 已生成 {len(cells)} 个模拟细胞 (肿瘤细胞: {int(n_cells * tumor_ratio)})")

        # 3. 训练模型
        print("\n🧠 步骤 3: 训练AI模型")
        metrics = active_learner.train_model()

        if metrics:
            print(f"✅ 模型训练成功:")
            print(f"   - 准确率: {metrics['accuracy']:.3f}")
            print(f"   - 精确率: {metrics['precision']:.3f}")
            print(f"   - 召回率: {metrics['recall']:.3f}")
            print(f"   - F1分数: {metrics['f1_score']:.3f}")
        else:
            print("❌ 模型训练失败，数据不足")
            return

        # 4. 全片推理
        print("\n🔍 步骤 4: 执行全片推理")
        print(f"正在分析 {active_learner.count_unlabeled_cells()} 个未标记细胞...")

        def progress_callback(progress, processed, total):
            print(f"   进度: {progress*100:.1f}% ({processed:,}/{total:,})", end='\r')

        result = active_learner.predict_whole_slide(progress_callback=progress_callback)
        predictions = result['predictions']
        statistics = result['statistics']

        print(f"\n✅ 推理完成:")
        print(f"   - 总细胞数: {statistics['total_cells']:,}")
        print(f"   - 肿瘤细胞: {statistics['tumor_cells']:,}")
        print(f"   - 正常细胞: {statistics['normal_cells']:,}")
        print(f"   - 肿瘤负荷: {statistics['tumor_burden']:.1%}")

        # 5. 生成热力图
        print("\n🔥 步骤 5: 生成热力图")

        # 创建模拟缩略图
        slide_width, slide_height = 10000, 8000
        thumbnail = create_mock_wsi_thumbnail(1000, 800)

        # 生成可视化
        visualizations = heatmap_generator.generate_composite_visualization(
            predictions=predictions,
            slide_width=slide_width,
            slide_height=slide_height,
            thumbnail=thumbnail
        )

        # 保存热力图
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        heatmap_files = {}

        for viz_name, viz_img in visualizations.items():
            if isinstance(viz_img, np.ndarray) and len(viz_img.shape) == 3:
                filename = f"demo_{viz_name}_{timestamp}.png"
                filepath = f"reports/{filename}"
                os.makedirs("reports", exist_ok=True)

                success = heatmap_generator.save_visualization(viz_img, filepath)
                if success:
                    heatmap_files[viz_name] = filepath
                    print(f"   ✅ 保存 {viz_name}: {filepath}")

        # 6. 生成HTML报告
        print("\n📄 步骤 6: 生成HTML诊断报告")

        # 准备WSI信息
        wsi_info = {
            'filename': 'demo_wsi.svs',
            'dimensions': [slide_width, slide_height],
            'magnification': '40x',
            'vendor': 'Demo Systems'
        }

        report_path = report_generator.generate_final_report(
            predictions=predictions,
            statistics=statistics,
            training_history=active_learner.get_training_history(),
            visualizations=heatmap_files,
            wsi_info=wsi_info
        )

        print(f"✅ 报告生成成功: {report_path}")

        # 7. 显示结果摘要
        print("\n📋 演示完成! 结果摘要:")
        print("=" * 60)
        print(f"📊 数据统计:")
        print(f"   • 总细胞数: {statistics['total_cells']:,}")
        print(f"   • 肿瘤负荷: {statistics['tumor_burden']:.1%}")
        print(f"   • 平均置信度: {statistics['avg_confidence']:.3f}")
        print(f"   • 高风险细胞: {statistics['high_risk_cells']:,}")

        # 风险评估
        tumor_burden = statistics['tumor_burden']
        if tumor_burden >= 0.5:
            risk_level = "高风险"
        elif tumor_burden >= 0.2:
            risk_level = "中等风险"
        elif tumor_burden >= 0.05:
            risk_level = "低风险"
        else:
            risk_level = "极低风险"

        print(f"\n🎯 诊断评估:")
        print(f"   • 风险等级: {risk_level}")
        print(f"   • 建议措施: {'积极治疗' if tumor_burden > 0.3 else '定期观察'}")

        print(f"\n📁 输出文件:")
        for name, path in heatmap_files.items():
            print(f"   • {name}: {path}")
        print(f"   • HTML报告: {report_path}")

        # 8. 自动打开报告
        try:
            print(f"\n🌐 正在打开HTML报告...")
            webbrowser.open(f'file://{os.path.abspath(report_path)}')
        except Exception as e:
            print(f"⚠️  无法自动打开报告: {e}")
            print(f"   请手动打开: {report_path}")

        print(f"\n🎉 演示完成! 您可以在浏览器中查看详细的诊断报告。")

    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"\n❌ 演示过程中发生错误: {e}")
        return False

    return True

def cleanup_demo_files():
    """清理演示文件"""
    print("\n🧹 清理演示文件...")
    try:
        import shutil
        if os.path.exists("reports"):
            shutil.rmtree("reports")
            print("✅ 已清理报告文件夹")

        if os.path.exists("demo_wsi_data.db"):
            os.remove("demo_wsi_data.db")
            print("✅ 已清理数据库文件")

    except Exception as e:
        print(f"⚠️  清理文件时出错: {e}")

def main():
    """主函数"""
    print("=" * 80)
    print("🏥 智能病理诊断报告系统 - 完整演示")
    print("=" * 80)

    while True:
        print("\n请选择操作:")
        print("1. 🚀 运行完整演示")
        print("2. 🧹 清理演示文件")
        print("3. ❌ 退出")

        choice = input("\n请输入选项 (1-3): ").strip()

        if choice == "1":
            success = demo_complete_workflow()
            if not success:
                print("演示失败，请检查错误信息")

        elif choice == "2":
            cleanup_demo_files()

        elif choice == "3":
            print("👋 再见!")
            break

        else:
            print("❌ 无效选项，请重新选择")

if __name__ == "__main__":
    main()