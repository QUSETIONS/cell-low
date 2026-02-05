#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能病理标注助手启动脚本
提供快速启动选项和环境检查
"""

import sys
import os
from pathlib import Path

def print_banner():
    """打印启动横幅"""
    print("=" * 60)
    print("[智能病理标注助手] - Enhanced Pro")
    print("=" * 60)
    print("版本: 1.0.0")
    print("功能: WSI图像加载 + 智能标注 + AI分割")
    print("=" * 60)

def check_environment():
    """检查运行环境"""
    print("[CHECK] 环境检查中...")

    # 检查Python版本
    if sys.version_info < (3, 8):
        print("[ERROR] Python版本过低，需要Python 3.8+")
        return False
    else:
        print(f"[OK] Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

    # 检查依赖
    required_modules = {
        'PyQt6': 'PyQt6',
        'numpy': 'numpy',
        'PIL': 'Pillow',
        'torch': 'torch'
    }

    missing_modules = []
    for module_name, package_name in required_modules.items():
        try:
            __import__(module_name)
            print(f"[OK] {module_name}")
        except ImportError:
            print(f"[ERROR] {module_name} (pip install {package_name})")
            missing_modules.append(package_name)

    if missing_modules:
        print(f"\n[WARNING] 缺少依赖，请安装:")
        print(f"pip install {' '.join(missing_modules)}")
        return False

    return True

def check_models():
    """检查AI模型"""
    print("\n[AI] AI模型检查...")

    models_dir = Path("models")
    model_files = [
        "sam2.1_hiera_large.pt",
        "sam2.1_hiera_base_plus.pt",
        "sam2.1_hiera_small.pt",
        "sam2.1_hiera_tiny.pt"
    ]

    found = False
    for model_file in model_files:
        if (models_dir / model_file).exists():
            print(f"[OK] 找到模型: {model_file}")
            found = True
            break

    if not found:
        print("[WARNING] 未找到AI模型文件")
        print("[INFO] AI功能将被禁用，仅可使用手动标注")
        print("[INFO] 模型下载指南: SAM2_MODEL_DOWNLOAD_GUIDE.md")
    else:
        print("[OK] AI功能可用")

    return found

def launch_gui():
    """启动GUI应用"""
    print("\n[LAUNCH] 启动GUI应用...")

    try:
        # 添加项目路径
        project_root = Path(__file__).parent
        sys.path.insert(0, str(project_root))

        # 导入并启动
        from main_gui import main as gui_main

        print("[OK] GUI模块加载成功")
        print("[INFO] 正在启动应用程序...")
        print("[INFO] 如需退出，请关闭窗口或按 Ctrl+C")
        print("-" * 60)

        gui_main()

    except KeyboardInterrupt:
        print("\n[INFO] 用户中断，应用程序已退出")
    except ImportError as e:
        print(f"[ERROR] 模块导入失败: {e}")
        print("[INFO] 请检查依赖是否正确安装")
        return False
    except Exception as e:
        print(f"[ERROR] 启动失败: {e}")
        print("[INFO] 请查看错误信息并解决问题")
        return False

    return True

def show_help():
    """显示帮助信息"""
    print("""
[HELP] 使用说明:

1. 直接启动:
   python launch_gui.py

2. 环境检查:
   python launch_gui.py --check

3. 仅检查模型:
   python launch_gui.py --models

[FILES] 文件说明:
- main_gui.py: 主GUI应用程序
- test_gui_startup.py: 系统测试脚本
- SAM2_MODEL_DOWNLOAD_GUIDE.md: AI模型下载指南

[TROUBLESHOOTING] 故障排除:
1. 如果缺少依赖，请运行:
   pip install PyQt6 numpy pillow torch torchvision

2. 如果AI功能不可用，请:
   - 查看 SAM2_MODEL_DOWNLOAD_GUIDE.md
   - 下载SAM2模型文件到 models/ 目录

3. 如果出现导入错误，请:
   - 检查Python路径设置
   - 确保在项目根目录运行

[SUPPORT] 技术支持:
- 日志文件: gui_app.log
- 项目文档: README.md
""")

def main():
    """主函数"""
    print_banner()

    # 解析命令行参数
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg in ['--help', '-h']:
            show_help()
            return
        elif arg == '--check':
            check_environment()
            check_models()
            return
        elif arg == '--models':
            check_models()
            return

    # 环境检查
    if not check_environment():
        print("\n[ERROR] 环境检查失败，请解决问题后重试")
        return

    # 模型检查
    check_models()

    # 启动GUI
    try:
        success = launch_gui()
        if success:
            print("\n[SUCCESS] 应用程序正常退出")
        else:
            print("\n[ERROR] 应用程序异常退出")
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    except Exception as e:
        print(f"\n[ERROR] 未处理的异常: {e}")

if __name__ == "__main__":
    main()