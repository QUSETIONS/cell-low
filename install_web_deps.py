#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web应用依赖安装脚本
安装Flask和相关依赖包
"""

import subprocess
import sys
from pathlib import Path

def install_package(package):
    """安装单个包"""
    try:
        print(f"📦 安装 {package}...")
        result = subprocess.run([
            sys.executable, '-m', 'pip', 'install', package
        ], capture_output=True, text=True, timeout=300)

        if result.returncode == 0:
            print(f"✅ {package} 安装成功")
            return True
        else:
            print(f"❌ {package} 安装失败:")
            print(result.stderr)
            return False

    except subprocess.TimeoutExpired:
        print(f"❌ {package} 安装超时")
        return False
    except Exception as e:
        print(f"❌ {package} 安装出错: {e}")
        return False

def main():
    """主函数"""
    print("🏥 智能病理标注助手 - Web应用依赖安装")
    print("=" * 50)

    # Web应用所需依赖
    packages = [
        'flask>=2.3.0',
        'flask-cors>=4.0.0',
        'opencv-python>=4.7.0',
        'numpy>=1.21.0',
        'pillow>=9.0.0',
        'matplotlib>=3.5.0'
    ]

    print("📋 将安装以下依赖包:")
    for package in packages:
        print(f"   - {package}")
    print()

    # 安装每个包
    failed_packages = []
    for package in packages:
        if not install_package(package):
            failed_packages.append(package)

    print("\n" + "=" * 50)

    if failed_packages:
        print(f"❌ 以下包安装失败: {', '.join(failed_packages)}")
        print("请手动安装失败的包:")
        for package in failed_packages:
            print(f"   pip install {package}")
        sys.exit(1)
    else:
        print("✅ 所有依赖包安装成功！")
        print()
        print("🚀 现在可以启动Web应用:")
        print("   python run_web_app.py")
        print()
        print("📍 访问地址: http://localhost:5000")

if __name__ == "__main__":
    main()