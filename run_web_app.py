#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
启动Web应用脚本
快速启动前后端分离的智能病理标注助手
"""

import os
import sys
import subprocess
from pathlib import Path

def check_dependencies():
    """检查必要的依赖"""
    # 包名和对应的导入名映射
    package_import_map = {
        'flask': 'flask',
        'flask-cors': 'flask_cors',
        'opencv-python': 'cv2',
        'numpy': 'numpy',
        'pillow': 'PIL',
        'matplotlib': 'matplotlib'
    }

    missing_packages = []
    for package, import_name in package_import_map.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print(f"❌ 缺少以下依赖包: {', '.join(missing_packages)}")
        print("请运行以下命令安装依赖:")
        print(f"pip install {' '.join(missing_packages)}")
        return False

    print("✅ 所有依赖包检查通过")
    return True

def setup_environment():
    """设置环境"""
    # 切换到web目录
    web_dir = Path(__file__).parent / 'web'
    if not web_dir.exists():
        print("❌ web目录不存在")
        return False

    os.chdir(web_dir)
    print(f"✅ 工作目录切换到: {web_dir.absolute()}")
    return True

def start_flask_app():
    """启动Flask应用"""
    print("🚀 启动Flask Web应用...")
    print("=" * 50)
    print("📍 本地访问地址: http://localhost:5000")
    print("🌐 网络访问地址: http://[您的IP]:5000")
    print("🔴 按 Ctrl+C 停止应用")
    print("=" * 50)

    try:
        # 启动Flask应用
        subprocess.run([sys.executable, 'app.py'], check=True)
    except KeyboardInterrupt:
        print("\n👋 应用已停止")
    except subprocess.CalledProcessError as e:
        print(f"❌ 应用启动失败: {e}")
    except FileNotFoundError:
        print("❌ 找不到app.py文件，请确保在正确的目录中")

def main():
    """主函数"""
    # 设置UTF-8编码以支持中文字符显示
    if sys.platform.startswith('win'):
        import locale
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.detach())
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.detach())

    print("🏥 智能病理标注助手 - Web应用启动器")
    print("=" * 50)

    # 检查依赖
    if not check_dependencies():
        sys.exit(1)

    # 设置环境
    if not setup_environment():
        sys.exit(1)

    # 启动应用
    start_flask_app()

if __name__ == "__main__":
    main()