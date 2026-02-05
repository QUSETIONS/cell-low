#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载SAM2模型文件脚本
"""

import os
import requests
from pathlib import Path

def download_sam2_models():
    """下载SAM2模型文件"""
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)

    # 模型下载链接
    models = {
        "sam2.1_hiera_large.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2.1_hiera_large.pt",
        "sam2.1_hiera_base_plus.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2.1_hiera_base_plus.pt"
    }

    for model_name, url in models.items():
        model_path = models_dir / model_name

        if model_path.exists():
            print(f"✅ {model_name} 已存在 ({model_path.stat().st_size / (1024*1024):.1f} MB)")
            continue

        print(f"📥 正在下载 {model_name}...")
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0

            with open(model_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)

                        # 显示进度
                        if total_size > 0:
                            progress = downloaded / total_size * 100
                            print(f"\r   进度: {progress:.1f}%", end='', flush=True)

            size_mb = model_path.stat().st_size / (1024 * 1024)
            print(f"\n✅ {model_name} 下载完成 ({size_mb:.1f} MB)")

        except Exception as e:
            print(f"\n❌ {model_name} 下载失败: {e}")
            return False

    return True

def main():
    """主函数"""
    print("🚀 开始下载SAM2模型文件...")
    print("=" * 50)

    success = download_sam2_models()

    if success:
        print("\n🎉 所有模型下载完成！")
        print("现在可以使用完整的SAM2功能了。")
    else:
        print("\n⚠️ 部分模型下载失败，仍可使用备用分割方法。")

    print("=" * 50)

if __name__ == "__main__":
    main()