<div align="center">

# 🔬 CellLow — 智能病理图像标注工具

**AI-Powered Pathology Image Intelligent Annotation Platform**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyQt6](https://img.shields.io/badge/PyQt6-Desktop_GUI-41CD52?style=for-the-badge&logo=qt&logoColor=white)](https://www.riverbankcomputing.com/software/pyqt/)
[![SAM2](https://img.shields.io/badge/SAM2-Segmentation-FF6F00?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/segment-anything-2)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

*基于 SAM2 的全切片病理图像智能标注系统，支持人机协同工作流、IHC-HE 配准、相似性检索与主动学习*

---

[功能特性](#-功能特性) · [系统架构](#-系统架构) · [快速开始](#-快速开始) · [使用指南](#-使用指南) · [API 文档](#-api-文档) · [测试结果](#-测试结果)

</div>

---

## 📖 项目概述

**CellLow** 是一个面向病理学研究的智能图像标注平台，集成了最先进的 AI 分割模型（SAM2）与传统图像处理方法，实现了从全切片图像（WSI）加载、交互式标注、AI 辅助传播到结果导出的完整工作流程。

### 🎯 核心理念

> **「标一识百」**—— 只需手动标注少量典型细胞，AI 自动识别并标注全切片中所有相似区域。

```
📍 手动标注 1 个细胞  →  🤖 AI 自动发现 100+ 相似区域  →  👁️ 人工审核确认  →  📤 导出标注数据
```

---

## ✨ 功能特性

<table>
<tr>
<td align="center" width="33%">

### 🔬 SAM2 智能分割
基于 Meta 的 Segment Anything Model 2，支持点标注和框标注的精确细胞分割，自动回退 OpenCV 方案

</td>
<td align="center" width="33%">

### 🗺️ WSI 全切片支持
高效加载 `.svs` `.tiff` `.ndpi` `.mrxs` `.scn` 格式，金字塔式多级别浏览，智能组织区域检测

</td>
<td align="center" width="33%">

### 🔗 IHC-HE 图像配准
ORB 特征点 + RANSAC 仿射变换，自动完成 IHC 与 HE 切片配准，支持棋盘格可视化评估

</td>
</tr>
<tr>
<td align="center">

### 🔍 相似性检索
ResNet50 / DINOv2 特征提取 + FAISS 加速搜索，实现「标一识百」智能区域发现

</td>
<td align="center">

### 🧠 主动学习
随机森林分类器 + 不确定性采样策略，智能推荐最具标注价值的区域

</td>
<td align="center">

### 📊 报告生成
自动生成密度热力图、概率分布图、统计报告，支持 COCO / JSON / CSV 格式导出

</td>
</tr>
</table>

---

## 🏗️ 系统架构

```mermaid
graph TB
    subgraph GUI["🖥️ PyQt6 桌面应用"]
        TV["📎 缩略图导航"]
        DV["🔍 高清详细视图"]
        AT["🛠️ 标注工具栏"]
        RP["📋 审核面板"]
    end

    subgraph CORE["⚙️ 核心引擎"]
        WSI["📂 WSI 加载器<br/>OpenSlide 多格式支持"]
        SEG["🤖 SAM2 分割器<br/>点标注 / 框标注"]
        REG["🔗 图像配准<br/>ORB + RANSAC"]
        SIM["🔍 相似性检索<br/>FAISS 加速"]
    end

    subgraph AI["🧠 AI 增强模块"]
        AL["📈 主动学习<br/>不确定性采样"]
        FE["🧬 特征提取<br/>ResNet50 / DINOv2"]
        AC["🎮 AI 控制器<br/>任务调度"]
    end

    subgraph DATA["💾 数据管理"]
        DB["🗄️ SQLite 持久化"]
        EXP["📤 COCO/JSON/CSV 导出"]
        RPT["📊 热力图 & 报告"]
    end

    GUI --> CORE
    CORE --> AI
    AI --> DATA
    GUI --> DATA

    style GUI fill:#1a1a2e,stroke:#16213e,color:#e94560
    style CORE fill:#0f3460,stroke:#16213e,color:#e2e8f0
    style AI fill:#533483,stroke:#16213e,color:#e2e8f0
    style DATA fill:#1a1a2e,stroke:#16213e,color:#e94560
```

---

## 🔄 人机协同工作流

CellLow 采用状态机驱动的迭代式标注流程，让人类专家与 AI 紧密协作：

```mermaid
stateDiagram-v2
    [*] --> 初始化: 加载 WSI 图像
    初始化 --> 手动标注: 选择标注工具
    手动标注 --> AI传播: 触发 "标一识百"
    AI传播 --> 人工审核: AI 生成建议标注
    人工审核 --> 确认导出: 全部审核完成
    人工审核 --> 修正标注: 发现需要修改
    修正标注 --> AI传播: 重新传播
    确认导出 --> [*]: 导出 COCO/JSON

    note right of AI传播
        SAM2 分割 + 相似性检索
        自动发现相似区域
    end note

    note right of 人工审核
        逐个/批量审核
        接受/拒绝/修改
    end note
```

### 工作流统计

每轮迭代自动记录以下指标：

| 指标 | 说明 |
|------|------|
| 📝 手动标注数 | 用户手动创建的标注数量 |
| 🤖 AI 建议数 | AI 自动传播的建议标注数量 |
| ✅ 接受率 | 用户接受 AI 建议的比例 |
| ✏️ 修正率 | 用户修正 AI 建议的比例 |
| ⏱️ 处理时间 | 单轮迭代的耗时 |

---

## 📸 效果展示

### SAM2 vs OpenCV 分割对比

<div align="center">

<img src="docs/images/comparison_opencv_vs_sam2.png" width="90%" alt="SAM2 vs OpenCV 分割对比" />

*上排：OpenCV 传统分割 | 下排：SAM2 智能分割 — SAM2 能更精确地识别组织边界*

</div>

### SAM2 全切片细胞检测

<div align="center">

<img src="docs/images/cellsam_wsi_results_sam2.png" width="90%" alt="SAM2 全切片细胞检测结果" />

*SAM2 在多个 WSI patch 上的细胞检测结果，展示了不同区域的分割能力*

</div>

### 网格策略分析

<div align="center">

<img src="docs/images/grid_strategy_result.png" width="80%" alt="网格策略分析" />

*智能网格采样策略，优化全切片扫描效率*

</div>

### 热力图分析

<div align="center">

<table>
<tr>
<td><img src="docs/images/density_heatmap.png" width="100%" alt="密度热力图" /></td>
<td><img src="docs/images/probability_heatmap.png" width="100%" alt="概率热力图" /></td>
</tr>
<tr>
<td align="center"><em>细胞密度分布热力图</em></td>
<td align="center"><em>阳性概率分布热力图</em></td>
</tr>
</table>

</div>

---

## 🚀 快速开始

### 环境要求

- **Python** 3.8+
- **PyTorch** 1.12+（支持 GPU 或 CPU）
- **操作系统**：Windows / Linux / macOS

### 1️⃣ 克隆项目

```bash
git clone https://github.com/QUSETIONS/cell-low.git
cd cell-low/pathology_annotator
```

### 2️⃣ 创建虚拟环境

```bash
# 使用 Python venv
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 3️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

<details>
<summary>📦 <strong>主要依赖清单</strong>（点击展开）</summary>

| 包名 | 用途 |
|------|------|
| `PyQt6` | 桌面 GUI 框架 |
| `torch` / `torchvision` | 深度学习推理 |
| `opencv-python` | 图像处理与备用分割 |
| `openslide-python` | WSI 全切片图像加载 |
| `transformers` | DINOv2 特征提取（可选）|
| `numpy` / `scipy` / `pandas` | 数值计算与数据处理 |
| `Pillow` | 图像 I/O |
| `psutil` | 系统资源监控 |

</details>

### 4️⃣ 下载 SAM2 模型

```bash
python download_models.py
```

> 💡 模型文件会自动下载到 `models/` 目录。如遇网络问题，请参考 [SAM2 模型下载指南](SAM2_MODEL_DOWNLOAD_GUIDE.md)。

### 5️⃣ 启动应用

```bash
# 方式一：通过启动脚本
python launch_gui.py

# 方式二：直接运行主程序
python main_gui.py

# 方式三：Windows 用户可双击
Start_Nuclei_App.bat
```

---

## 📖 使用指南

### 桌面应用 GUI

<div align="center">

```
┌─────────────────────────────────────────────────────────────┐
│  🔬 CellLow - 智能病理标注助手                   ⚙️ 🌙 ❌   │
├─────────────┬───────────────────────────────────────────────┤
│             │                                               │
│  📎 缩略图  │            🔍 高清详细视图                      │
│  ┌───────┐  │                                               │
│  │       │  │     点击/框选进行                               │
│  │  WSI  │  │     AI 辅助标注                                │
│  │       │  │                                               │
│  └───────┘  │                                               │
│             │                                               │
│  🛠️ 工具   │                                               │
│  ├ 👁️ 查看  │───────────────────────────────────────────────│
│  ├ 📍 点选  │  📋 标注列表  │  🔍 AI审核  │  📤 导出          │
│  ├ ⬜ 框选  │  · Cell_001 ✅│  ⊙ 待审核:12│  COCO JSON CSV   │
│  └ ✋ 拖拽  │  · Cell_002 ✅│  ✅ 已确认:8 │                   │
│             │  · Cell_003 🔄│  ❌ 已拒绝:2 │                   │
├─────────────┴───────────────┴──────────────┴────────────────┤
│  📊 状态: 已加载 example.svs │ 标注: 23 │ AI建议: 45 │ GPU ✅  │
└─────────────────────────────────────────────────────────────┘
```

</div>

#### 标注工作流

1. **📂 加载图像** — 支持 WSI（.svs, .tiff, .ndpi, .mrxs, .scn）和常规图像（.jpg, .png）
2. **🔍 导航浏览** — 使用缩略图快速定位，滚轮缩放，拖拽平移
3. **📍 点选标注** — 点击目标细胞，SAM2 自动完成精确分割
4. **⬜ 框选标注** — 框选区域，SAM2 自动分割区域内的细胞
5. **🤖 AI 传播** — 一键触发相似性检索，自动标注所有相似区域
6. **👁️ 审核确认** — 逐个或批量审核 AI 建议（接受/拒绝/修改）
7. **📤 导出数据** — 支持 COCO、JSON、CSV 格式导出

---

## 🧪 API 文档

### WSI 加载器

```python
from core.wsi_loader import WSILoader

with WSILoader("example.svs") as wsi:
    # 获取图像元数据
    metadata = wsi.get_metadata()
    print(f"图像尺寸: {metadata['dimensions']}")
    
    # 获取缩略图预览
    thumbnail = wsi.get_thumbnail((1024, 1024))
    
    # 读取指定区域 patch
    patch = wsi.read_patch(x=1000, y=1000, patch_size=(512, 512))
    
    # 智能提取组织区域（自动排除背景）
    tissue_patches = wsi.get_tissue_patches(
        patch_size=(512, 512),
        overlap=0.1,
        tissue_threshold=0.1
    )
    print(f"发现 {len(tissue_patches)} 个组织区域")
```

### SAM2 图像分割

```python
from core.segmentation import SAM2Segmenter

# 创建分割器（SAM2 不可用时自动启用 OpenCV 备用方案）
segmenter = SAM2Segmenter(fallback_enabled=True)

# 📍 点标注分割 — 点击细胞，自动分割
result = segmenter.segment_with_point(
    image, 
    points=[(256, 256)],   # 用户点击位置
    labels=[1]              # 前景点
)

# ⬜ 框标注分割 — 框选区域，自动识别
result = segmenter.segment_with_box(
    image, 
    boxes=[(x1, y1, x2, y2)]  # 边界框坐标
)

# 可视化分割结果
vis_image = segmenter.visualize_result(image, result)
print(f"分割置信度: {result['confidence']:.3f}")
```

### IHC-HE 图像配准

```python
from core.registration import register_ihc_to_he

# 自动配准 IHC 到 HE
registrar, registered_ihc, result = register_ihc_to_he(
    ihc_image, he_image,
    orb_n_features=3000,
    ransac_threshold=3.0
)

print(f"内点比例: {result['inlier_ratio']:.1%}")
print(f"PSNR: {result['psnr']:.2f} dB")

# 创建棋盘格对比可视化
checkerboard = registrar.create_checkerboard(he_image, registered_ihc)
```

### 相似性检索（标一识百）

```python
from core.similarity import create_similarity_finder

# 创建相似性查找器
finder = create_similarity_finder(
    patch_size=(256, 256),
    extractor_type="resnet50",  # 或 "dinov2"
    similarity_threshold=0.7
)

# 构建全切片索引
finder.build_similarity_index(wsi_image)

# 🔍 查找所有相似区域
result = finder.find_similar_regions(
    annotated_region,   # 用户标注的区域
    max_results=50
)

print(f"找到 {len(result.coordinates)} 个相似区域")
vis = finder.visualize_similar_regions(wsi_image, result)
```

---

## 🧪 测试结果

### ✅ 性能基准

<table>
<tr><th>模块</th><th>指标</th><th>结果</th></tr>
<tr>
<td rowspan="3">🔗 图像配准</td>
<td>匹配特征点</td><td><strong>1,133</strong> 个</td>
</tr>
<tr><td>内点比例</td><td><strong>91.6%</strong></td></tr>
<tr><td>SSIM</td><td><strong>0.829</strong></td></tr>
<tr>
<td rowspan="3">🔍 相似性检索</td>
<td>检索相似度</td><td><strong>0.927 ~ 0.984</strong></td>
</tr>
<tr><td>索引构建（529 patches）</td><td><strong>14.74s</strong></td></tr>
<tr><td>单次搜索</td><td><strong>0.06s</strong></td></tr>
<tr>
<td rowspan="2">🔄 工作流引擎</td>
<td>4轮迭代，40个标注</td><td><strong>0.28s</strong></td>
</tr>
<tr><td>标注吞吐量</td><td><strong>112~233 个/秒</strong></td></tr>
</table>

### 运行测试

```bash
# 环境验证
python verify_env.py

# 配准功能测试
python run_real_wsi_test.py

# SAM2 分割测试
python run_sam2_wsi_test.py

# AI 功能演示
python examples/ai_capabilities_example.py

# 工作流演示
python examples/workflow_example.py
```

---

## 📁 项目结构

```
cell-low/
└── pathology_annotator/
    ├── 🖥️ main_gui.py                # 主 GUI 应用程序（PyQt6）
    ├── 🚀 launch_gui.py              # 启动脚本
    ├── 📋 requirements.txt           # Python 依赖清单
    │
    ├── core/                          # ⚙️ 核心引擎模块
    │   ├── wsi_loader.py             #   WSI 全切片加载器
    │   ├── segmentation.py           #   SAM2 图像分割引擎
    │   ├── registration.py           #   IHC-HE 图像配准
    │   ├── similarity.py             #   FAISS 相似性检索
    │   ├── ai_controller_pro.py      #   AI 控制器（任务调度）
    │   ├── annotation_manager_pro.py #   标注数据管理器
    │   ├── coordinate_mapper_pro.py  #   坐标映射系统
    │   ├── enhanced_wsi_system.py    #   增强版 WSI 系统
    │   ├── cell_feature_extractor.py #   细胞特征提取器
    │   └── active_learning_system.py #   主动学习系统
    │
    ├── workflow/                      # 🔄 人机协同工作流
    │   ├── annotation.py             #   标注数据结构 & SQLite 持久化
    │   └── state_machine.py          #   工作流状态机
    │
    ├── examples/                      # 📝 使用示例
    │   ├── ai_capabilities_example.py
    │   ├── image_processing_example.py
    │   └── workflow_example.py
    │
    ├── gui/                           # 🌐 Streamlit Web 界面（替代方案）
    │   └── streamlit_app.py
    │
    ├── models/                        # 🤖 AI 模型文件（git 忽略）
    ├── docs/images/                   # 📸 文档图片
    └── tests/                         # 🧪 测试套件
```

---

## 🔧 高级配置

### GPU 加速

```bash
# 检查 GPU 可用性
python check_gpu.py

# 安装 CUDA 版 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### SAM2 模型选择

| 模型 | 大小 | 精度 | 速度 | 推荐场景 |
|------|------|------|------|---------|
| `sam2.1_hiera_tiny` | ~40MB | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 快速预览，低配机器 |
| `sam2.1_hiera_small` | ~100MB | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 日常使用 |
| `sam2.1_hiera_base_plus` | ~300MB | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | 高精度分割 |

### 数据导出格式

```python
from workflow.annotation import AnnotationStore

store = AnnotationStore("annotations.db")

# COCO 格式（兼容主流标注工具）
store.export_coco("output.json")

# CSV 格式（便于数据分析）
store.export_csv("output.csv")
```

---

## ❓ 常见问题

<details>
<summary><strong>OpenSlide 安装失败怎么办？</strong></summary>

```bash
# Windows: 需要 Visual C++ Redistributable
pip uninstall openslide-python
pip install openslide-python --only-binary=openslide-python

# Linux:
sudo apt-get install openslide-tools
pip install openslide-python
```

</details>

<details>
<summary><strong>CUDA 无法使用？</strong></summary>

```bash
# 检查 CUDA 安装
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# CellLow 会自动回退到 CPU 模式，不影响使用
# SAM2 不可用时自动切换到 OpenCV 备用分割方案
```

</details>

<details>
<summary><strong>处理大型 WSI 时内存不足？</strong></summary>

- 减小 patch 尺寸（如从 512×512 降至 256×256）
- 使用较低的金字塔层级进行预览
- 减少批量处理的 patch 数量
- 关闭不必要的后台程序

</details>

---

## 🤝 贡献指南

欢迎参与项目开发！

1. **Fork** 本仓库
2. 创建特性分支：`git checkout -b feature/amazing-feature`
3. 提交更改：`git commit -m 'Add amazing feature'`
4. 推送分支：`git push origin feature/amazing-feature`
5. 发起 **Pull Request**

---

## 📄 许可证

本项目采用 [MIT License](LICENSE) 开源协议。

> ⚠️ **声明**: 本项目仅用于研究和教育目的，不建议直接用于临床诊断。

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请 Star 支持一下！⭐**

Made with ❤️ by [QUSETIONS](https://github.com/QUSETIONS)

</div>