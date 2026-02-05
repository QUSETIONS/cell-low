#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安装GUI依赖包
"""

import subprocess
import sys

def install_package(package):
    """安装Python包"""
    try:
        print(f"正在安装 {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ {package} 安装成功")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {package} 安装失败: {e}")
        return False

def main():
    """主函数"""
    print("=== 安装GUI依赖包 ===")

    # GUI需要的包
    packages = [
        "streamlit",
        "matplotlib",
        "pillow",
        "plotly"  # 额外的可视化包
    ]

    success_count = 0
    total_count = len(packages)

    for package in packages:
        if install_package(package):
            success_count += 1

    print("\n" + "=" * 40)
    print(f"安装完成: {success_count}/{total_count} 个包安装成功")

    if success_count == total_count:
        print("\n✅ 所有依赖安装成功！")
        print("\n现在可以运行GUI:")
        print("streamlit run gui/streamlit_app.py")
    else:
        print("\n⚠️ 部分依赖安装失败，请检查错误信息")

    # 验证安装
    print("\n=== 验证安装 ===")
    try:
        import streamlit
        print(f"✅ Streamlit - {streamlit.__version__}")
    except ImportError:
        print("❌ Streamlit - 未安装")

    try:
        import matplotlib
        print(f"✅ Matplotlib - {matplotlib.__version__}")
    except ImportError:
        print("❌ Matplotlib - 未安装")

    try:
        import PIL
        print(f"✅ PIL - {PIL.__version__}")
    except ImportError:
        print("❌ PIL - 未安装")

if __name__ == "__main__":
    main()