# SAM2 模型下载指南

## 🎯 概述

本指南将帮助您下载和配置 SAM2 (Segment Anything Model 2) 模型文件，以启用智能病理标注助手的 AI 功能。

## 📋 模型要求

### 支持的模型文件
- **sam2_hiera_large.pt** - 推荐: 高精度大模型 (约 600MB)
- **sam2_base_plus.pt** - 平衡: 中等精度模型 (约 200MB)
- **sam2_small.pt** - 轻量: 快速处理模型 (约 80MB)
- **sam2_tiny.pt** - 迷你: 最小模型 (约 40MB)

### 存储位置
```
/pathology_annotator/models/
```
如果目录不存在，请创建：
```bash
mkdir -p pathology_annotator/models
```

## 🔗 官方下载链接

### 方法一：GitHub 官方仓库（推荐）

1. **访问 SAM2 官方 GitHub 仓库**:
   ```
   https://github.com/facebookresearch/segment-anything-2
   ```

2. **下载模型文件**:
   - 在仓库页面找到 "Model Checkpoints" 部分
   - 或者直接访问 releases 页面:
     ```
     https://github.com/facebookresearch/segment-anything-2/releases
     ```

3. **模型下载链接**（2024年12月版本）:
   ```bash
   # Large 模型（推荐）
   wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_hiera_large.pt

   # Base Plus 模型
   wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_base_plus.pt

   # Small 模型
   wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_small.pt

   # Tiny 模型
   wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_tiny.pt
   ```

### 方法二：Hugging Face 镜像

如果 GitHub 下载速度慢，可以使用 Hugging Face 镜像：

1. **访问 Hugging Face 仓库**:
   ```
   https://huggingface.co/facebook/sam2-hiera-large
   ```

2. **使用 Git LFS 下载**:
   ```bash
   git lfs install
   git clone https://huggingface.co/facebook/sam2-hiera-large
   cp sam2-hiera-large/sam2_hiera_large.pt pathology_annotator/models/
   ```

### 方法三：pip 自动下载（如果已配置）

```bash
cd pathology_annotator
python download_models.py
```

## 📥 下载步骤详解

### Windows 用户

1. **创建模型目录**:
   ```cmd
   mkdir pathology_annotator\models
   cd pathology_annotator\models
   ```

2. **使用浏览器下载**:
   - 点击上述链接中的任一模型文件
   - 选择下载到 `models` 目录

3. **验证下载**:
   ```cmd
   dir *.pt
   ```
   应该能看到下载的 `.pt` 文件

### Linux/Mac 用户

1. **创建模型目录**:
   ```bash
   mkdir -p pathology_annotator/models
   cd pathology_annotator/models
   ```

2. **使用 wget 下载**:
   ```bash
   # 下载推荐的大模型
   wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_hiera_large.pt
   ```

3. **验证下载**:
   ```bash
   ls -la *.pt
   ```

## ✅ 验证安装

### 方法一：通过 GUI 应用验证

1. **启动 GUI 应用**:
   ```bash
   cd pathology_annotator
   python main_gui.py
   ```

2. **检查状态**:
   - 在右侧控制面板查看 "AI功能" 组
   - 如果模型正确加载，AI 按钮应该可用（非灰色）
   - 查看状态信息中的 "模型状态"

### 方法二：通过命令行验证

```bash
cd pathology_annotator
python -c "
import os
models_dir = 'models'
required_files = ['sam2_hiera_large.pt', 'sam2_base_plus.pt']

print('模型文件检查:')
for file in required_files:
    path = os.path.join(models_dir, file)
    if os.path.exists(path):
        size = os.path.getsize(path) / (1024*1024)  # MB
        print(f'✅ {file}: {size:.1f} MB')
    else:
        print(f'❌ {file}: 未找到')
"
```

## 🔧 故障排除

### 问题 1: 下载速度慢

**解决方案**:
- 使用 VPN 或代理
- 选择更小的模型文件（如 sam2_small.pt）
- 使用 Hugging Face 镜像
- 在非高峰时段下载

### 问题 2: 模型文件损坏

**解决方案**:
```bash
# 计算文件 MD5 校验值（Linux/Mac）
md5sum sam2_hiera_large.pt

# Windows
certutil -hashfile sam2_hiera_large.pt MD5

# 重新下载文件
```

### 问题 3: 权限问题

**解决方案**:
```bash
# Linux/Mac
chmod 644 pathology_annotator/models/*.pt

# Windows（以管理员身份运行命令提示符）
icacls "pathology_annotator\models\*.pt" /grant Users:F
```

### 问题 4: 存储空间不足

**解决方案**:
- 选择较小的模型文件
- 清理磁盘空间
- 将模型文件移动到其他驱动器并创建符号链接

## 📊 模型性能对比

| 模型 | 文件大小 | 内存占用 | 推理速度 | 分割精度 | 推荐场景 |
|------|----------|----------|----------|----------|----------|
| sam2_hiera_large | ~600MB | ~8GB | 慢 | 最高 | 高精度研究 |
| sam2_base_plus | ~200MB | ~4GB | 中等 | 高 | 日常使用 |
| sam2_small | ~80MB | ~2GB | 快 | 中等 | 实时应用 |
| sam2_tiny | ~40MB | ~1GB | 最快 | 低 | 测试演示 |

## 🚀 快速启动脚本

### 自动下载脚本（Linux/Mac）

```bash
#!/bin/bash
# auto_download_sam2.sh

echo "正在下载 SAM2 模型..."

# 创建目录
mkdir -p pathology_annotator/models

# 选择模型（可修改）
MODEL_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_base_plus.pt"
MODEL_NAME="sam2_base_plus.pt"

# 下载
cd pathology_annotator/models
wget -O $MODEL_NAME $MODEL_URL

if [ $? -eq 0 ]; then
    echo "✅ 模型下载成功: $MODEL_NAME"
else
    echo "❌ 模型下载失败"
    exit 1
fi

echo "🎉 SAM2 模型安装完成！"
```

### Windows 批处理脚本

```batch
@echo off
REM auto_download_sam2.bat

echo 正在下载 SAM2 模型...

REM 创建目录
if not exist "pathology_annotator\models" mkdir "pathology_annotator\models"

REM 选择下载工具
echo 选择下载方式:
echo 1. 使用 curl (推荐)
echo 2. 使用 wget
set /p choice="请输入选择 (1 或 2): "

if "%choice%"=="1" (
    curl -L -o "pathology_annotator\models\sam2_base_plus.pt" "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_base_plus.pt"
) else if "%choice%"=="2" (
    wget -O "pathology_annotator\models\sam2_base_plus.pt" "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2_base_plus.pt"
)

if %errorlevel% equ 0 (
    echo ✅ 模型下载成功
) else (
    echo ❌ 模型下载失败
    pause
    exit /b 1
)

echo 🎉 SAM2 模型安装完成！
pause
```

## 📞 技术支持

如果遇到问题，请：

1. **检查日志文件**: `pathology_annotator/gui_app.log`
2. **访问官方文档**: [SAM2 GitHub](https://github.com/facebookresearch/segment-anything-2)
3. **查看系统要求**: 确保满足 CUDA 和 PyTorch 版本要求

## ⚡ 系统要求

### 最低要求
- Python 3.8+
- PyTorch 1.12+
- 4GB RAM (小模型)
- 2GB 可用磁盘空间

### 推荐配置
- Python 3.9+
- PyTorch 2.0+ with CUDA
- 16GB RAM
- NVIDIA GPU with 8GB+ VRAM
- 10GB 可用磁盘空间

---

**🎉 完成后，您就可以享受 SAM2 带来的智能分割功能了！**