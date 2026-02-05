#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版Web应用启动脚本
避免Windows控制台编码问题
"""

import os
import sys
from pathlib import Path

def main():
    """启动Flask应用"""
    # 切换到web目录
    web_dir = Path(__file__).parent / 'web'
    if not web_dir.exists():
        print("Error: web directory does not exist")
        return False

    os.chdir(web_dir)
    print(f"Working directory: {web_dir.absolute()}")
    print("Starting web application...")
    print("Access URL: http://localhost:5000")
    print("Press Ctrl+C to stop")
    print("-" * 50)

    try:
        # 直接导入并运行Flask应用
        from simple_app import app
        app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please install required packages:")
        print("pip install flask flask-cors opencv-python numpy pillow matplotlib")
        return False
    except Exception as e:
        print(f"Error starting application: {e}")
        return False

if __name__ == "__main__":
    main()