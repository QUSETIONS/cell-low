# 病理图像智能标注工具

## 项目概述

本项目是一个专门用于病理图像智能标注的工具，支持全切片图像(WSI)加载、IHC-HE图像配准等核心功能。

## 功能特性

### 核心模块

#### 1. WSI加载器 (`core/wsi_loader.py`)
- **支持的格式**: .svs, .tiff, .ndpi, .mrxs, .scn
- **核心功能**:
  - 高效的Patch切块读取，避免内存溢出
  - 多级别金字塔图像访问
  - 智能组织区域检测
  - 缩略图生成
  - 批量patch处理

#### 2. 图像配准 (`core/registration.py`)
- **配准算法**: ORB特征点 + RANSAC + 仿射变换
- **适用场景**: IHC与HE图像配准
- **主要功能**:
  - 自动特征点检测和匹配
  - 鲁棒的变换估计
  - 配准质量评估
  - 坐标变换函数
  - 棋盘格可视化

#### 3. SAM2图像分割 (`core/segmentation.py`)
- **分割算法**: SAM2 (Segment Anything Model 2)
- **支持方式**: 点标注分割 + 框标注分割
- **核心功能**:
  - 统一的分割接口 (`segment_with_point()`, `segment_with_box()`)
  - 自动备用方法（OpenCV）
  - 多掩码输出和置信度评分
  - 边界框提取和可视化
  - 灵活的参数配置

#### 4. 相似性检索 (`core/similarity.py`)
- **特征提取器**: ResNet50 / DINOv2
- **搜索算法**: FAISS加速的相似性搜索
- **核心功能**:
  - "标一识百"：给定标注区域，返回所有相似区域
  - 高效的特征索引和检索
  - 可调节的相似度阈值
  - 批量图像块处理
  - 坐标变换函数

#### 5. 人机协同工作流 (`workflow/`)
- **标注数据结构** (`workflow/annotation.py`):
  - 完整的标注数据模型（id, 区域, 类别, 来源, 置信度, 审核状态）
  - SQLite数据持久化
  - 支持COCO格式导出
  - 丰富的查询和统计功能

- **工作流状态机** (`workflow/state_machine.py`):
  - 完整的状态转换：初始化 → 手动标注 → AI传播 → 人工审核 → 确认/修正
  - 轮次统计记录：手动数、AI建议数、接受率、修正率
  - 事件驱动架构，支持回调函数
  - 可配置的工作流参数
  - 与AI模块的无缝集成

#### 6. 测试模块
- **配准测试** (`tests/test_registration.py`):
  - 合成图像配准测试
  - WSI缩略图配准测试
  - 可视化效果展示
  - 配准质量评估报告

- **相似性测试** (`tests/test_similarity.py`):
  - 模式相似性检索测试
  - 病理图像相似性测试
  - "标一识百"功能演示
  - 详细的分析可视化

- **工作流测试** (`tests/test_workflow.py`):
  - 基本工作流程测试
  - 多轮迭代测试
  - 性能和可扩展性测试
  - 完整的状态机验证

## 环境要求

- Python 3.8+
- PyTorch (GPU或CPU版本)
- OpenSlide
- OpenCV
- scikit-image
- NumPy
- Streamlit
- FAISS (相似性搜索)
- transformers (可选，DINOv2支持)

## 安装说明

1. **克隆项目**:
```bash
git clone <repository_url>
cd pathology_annotator
```

2. **创建虚拟环境**:
```bash
# 使用Python venv
python -m venv pathology_env
pathology_env\Scripts\activate  # Windows
# 或
source pathology_env/bin/activate  # Linux/Mac
```

3. **安装依赖**:
```bash
pip install torch torchvision  # 根据需要选择GPU/CPU版本
pip install openslide-python opencv-python streamlit scikit-image numpy matplotlib scipy
pip install faiss-cpu  # 或 faiss-gpu 如果有GPU
pip install transformers  # 可选，用于DINOv2
```

4. **验证环境**:
```bash
python test_env_simple.py
```

## 快速开始

### WSI加载示例

```python
from core.wsi_loader import WSILoader

# 加载WSI文件
with WSILoader("example.svs") as wsi:
    # 获取元数据
    metadata = wsi.get_metadata()

    # 读取缩略图
    thumbnail = wsi.get_thumbnail((1024, 1024))

    # 读取指定patch
    patch = wsi.read_patch(1000, 1000, (512, 512))

    # 获取组织区域patches
    tissue_patches = wsi.get_tissue_patches(
        patch_size=(512, 512),
        overlap=0.1,
        tissue_threshold=0.1
    )
```

### 图像配准示例

```python
from core.registration import register_ihc_to_he

# 执行IHC到HE的配准
registrar, registered_ihc, result = register_ihc_to_he(
    ihc_image, he_image,
    orb_n_features=3000,
    ransac_threshold=3.0
)

print(f"配准结果: {result['inlier_ratio']:.1%} 内点")

# 创建棋盘格可视化
checkerboard = registrar.create_checkerboard(he_image, registered_ihc)
```

### SAM2图像分割示例

```python
from core.segmentation import SAM2Segmenter

# 创建分割器
segmenter = SAM2Segmenter(fallback_enabled=True)

# 点标注分割
points = [(x, y)]  # 用户点击位置
result = segmenter.segment_with_point(image, points)

# 框标注分割
boxes = [(x1, y1, x2, y2)]  # 边界框
result = segmenter.segment_with_box(image, boxes)

# 可视化分割结果
vis_image = segmenter.visualize_result(image, result)
```

### 相似性检索示例（标一识百）

```python
from core.similarity import create_similarity_finder

# 创建相似性查找器
finder = create_similarity_finder(
    patch_size=(256, 256),
    extractor_type="resnet50",
    similarity_threshold=0.7
)

# 构建图像索引
finder.build_similarity_index(wsi_image)

# 查找相似区域
query_region = annotated_region  # 用户标注的区域
result = finder.find_similar_regions(query_region, max_results=50)

print(f"找到 {len(result.coordinates)} 个相似区域")

# 可视化相似区域
vis_image = finder.visualize_similar_regions(wsi_image, result)
```

## 项目结构

```
pathology_annotator/
├── core/                       # 核心功能模块
│   ├── wsi_loader.py          # WSI加载器
│   ├── registration.py        # 图像配准
│   ├── segmentation.py        # SAM2图像分割
│   └── similarity.py          # 相似性检索
├── workflow/                  # 人机协同工作流
│   ├── annotation.py          # 标注数据结构
│   └── state_machine.py       # 工作流状态机
├── tests/                     # 测试模块
│   ├── test_registration.py   # 配准测试
│   ├── test_similarity.py     # 相似性测试
│   └── test_workflow.py       # 工作流测试
├── examples/                  # 使用示例
│   ├── image_processing_example.py  # 图像处理示例
│   ├── ai_capabilities_example.py   # AI功能演示
│   └── workflow_example.py         # 工作流演示
├── gui/                       # 用户界面
│   ├── streamlit_app.py       # Streamlit GUI应用
│   └── components/            # GUI组件
├── models/                    # 模型存储
│   ├── sam2.1_hiera_large.pt
│   └── sam2.1_hiera_base_plus.pt
├── pathology_env/             # 虚拟环境
├── test_env_simple.py         # 环境验证
├── run_registration_test.py   # 运行配准测试
├── run_similarity_test.py     # 运行相似性测试
├── run_workflow_test.py       # 运行工作流测试
├── run_gui.py                 # 启动GUI应用
└── README.md                  # 项目说明
```

## 运行测试

### 环境验证
```bash
python test_env_simple.py
```

### 配准功能测试
```bash
# 运行完整测试套件
python run_registration_test.py

# 或单独运行
python tests/test_registration.py
```

### 相似性检索测试
```bash
# 运行相似性检索测试
python run_similarity_test.py

# 或单独运行
python tests/test_similarity.py
```

### 人机协同工作流测试
```bash
# 运行工作流测试
python run_workflow_test.py

# 或单独运行
python tests/test_workflow.py
```

### AI功能演示
```bash
# 运行AI核心能力演示
python examples/ai_capabilities_example.py
```

### 工作流演示
```bash
# 运行人机协同工作流演示
python examples/workflow_example.py
```

### 示例程序
```bash
# 基础图像处理示例
python examples/image_processing_example.py
```

## GUI用户界面

### 启动Web界面
```bash
# 启动Streamlit GUI应用
python run_gui.py

# 或直接使用streamlit命令
streamlit run gui/streamlit_app.py
```

### GUI功能特性

#### 🏥 智能病理标注助手
- **中文界面**: 完全中文化的用户操作界面
- **实时交互**: 支持拖拽上传、点击标注等实时交互操作
- **多格式支持**: WSI格式(.svs, .tiff, .ndpi, .mrxs, .scn)和常规图像(.jpg, .png)

#### 📁 界面布局
- **左侧边栏**: 图像上传、缩略图导航、工具选择
- **主视图区**: 图像显示、标注操作、实时预览
- **底部工具栏**: AI传播、标注管理、视图控制
- **状态栏**: 实时显示图像信息、标注数量、工作流状态

#### 🛠️ 标注工具
- **👁️ 查看工具**: 图像浏览和导航
- **📍 点标注**: 点击触发SAM2自动分割
- **⬜ 框标注**: 框选触发SAM2区域分割
- **✋ 拖拽工具**: 图像平移和缩放

#### 🚀 AI功能
- **智能分割**: 基于SAM2的精确图像分割
- **AI传播**: "标一识百"智能相似区域识别
- **置信度评估**: 自动计算分割和匹配置信度
- **自动备用**: SAM2不可用时自动切换OpenCV方法

#### 👀 审核流程
- **待审核列表**: 显示所有AI建议的标注
- **批量操作**: 支持全部接受/拒绝/修改
- **单个审核**: 逐个审核AI建议，支持详细查看
- **状态管理**: 实时更新标注状态（待审核/已批准/已拒绝/已修改）

#### 📤 数据导出
- **COCO格式**: 标准的COCO标注格式导出
- **JSON格式**: 完整的工作流数据和统计信息
- **CSV格式**: 简化的标注列表格式
- **统计报告**: 详细的工作流执行统计报告

#### 📊 工作流管理
- **多轮迭代**: 支持多轮标注改进流程
- **实时统计**: 手动标注数、AI建议数、接受率、修正率
- **状态追踪**: 完整的工作流状态转换管理
- **数据持久化**: SQLite数据库安全存储所有标注数据

### GUI使用流程

1. **上传图像**: 在左侧边栏点击上传区域，选择WSI或常规图像文件
2. **选择工具**: 从工具下拉菜单选择标注工具（点选/框选）
3. **添加标注**: 在主视图区域点击图像添加标注，系统自动执行分割
4. **AI传播**: 点击"AI传播"按钮，系统自动识别相似区域
5. **审核建议**: 切换到"审核"标签页，审核AI生成的建议
6. **导出数据**: 在"导出"标签页选择格式导出标注数据

### 界面截图和效果
- **响应式设计**: 适配不同屏幕尺寸的设备
- **实时预览**: 标注操作即时显示在图像上
- **中文界面**: 所有按钮、提示、信息均使用中文
- **状态提示**: 详细的操作反馈和错误提示

## 测试结果

### 图像配准测试
配准测试已验证以下性能指标：
- **匹配点数量**: 1133
- **内点比例**: 91.6%
- **PSNR**: 23.89 dB
- **SSIM**: 0.8290
- **相关系数**: 0.9649

### 相似性检索测试
"标一识百"功能已验证：
- **模式相似性**: 找到30个相似区域（相似度0.927-0.984）
- **病理图像**: 找到9个相似区域（相似度0.653-0.706）
- **索引构建**: 529个patch，耗时14.74秒
- **搜索速度**: 0.06秒完成相似性搜索

### SAM2分割测试
- **备用分割**: OpenCV分割方法已验证可用
- **置信度**: 0.706（基础分割质量）
- **可视化**: 分割结果和边界框提取正常

### 人机协同工作流测试
完整工作流程已验证：
- **基本工作流**: 成功完成2个标注，0.05秒处理时间
- **多轮工作流**: 完成4轮迭代，40个标注，0.28秒处理时间
- **性能测试**: 标注吞吐量112-233个/秒，支持不同图像规模
- **状态转换**: 所有状态机转换正常工作
- **数据持久化**: SQLite数据库存储和导出功能正常

### 生成文件
测试会生成以下可视化结果：
- **配准测试**:
  - `synthetic_he.jpg` - HE参考图像
  - `synthetic_ihc.jpg` - IHC移动图像
  - `synthetic_feature_matches.jpg` - 特征匹配可视化
  - `synthetic_checkerboard_before.jpg` - 配准前棋盘格
  - `synthetic_checkerboard_after.jpg` - 配准后棋盘格

- **相似性测试**:
  - `pattern_test_image.jpg` - 模式测试图像
  - `query_pattern.jpg` - 查询区域
  - `pattern_similarity_result.jpg` - 相似区域可视化
  - `pattern_analysis.png` - 详细分析图表

- **AI功能演示**:
  - `original_image.jpg` - 原始图像
  - `segmentation_result.jpg` - 分割结果
  - `similarity_result.jpg` - 相似性检索结果
  - `comprehensive_analysis.png` - 综合分析图表

- **工作流测试**:
  - `workflow_test_results/` - 工作流测试结果目录
  - `workflow_demo_results.json` - 工作流演示数据
  - SQLite数据库文件和统计报告

## API文档

### WSILoader类

```python
class WSILoader:
    def __init__(self, wsi_path: str)
    def get_dimensions(self, level: int = 0) -> Tuple[int, int]
    def read_region(self, location: Tuple[int, int], level: int, size: Tuple[int, int]) -> np.ndarray
    def read_patch(self, patch_x: int, patch_y: int, patch_size: Tuple[int, int], level: int) -> np.ndarray
    def get_patches(self, patch_size: Tuple[int, int], overlap: float, level: int) -> List[Tuple[int, int]]
    def get_tissue_patches(self, patch_size: Tuple[int, int], overlap: float, tissue_threshold: float) -> List[Tuple[int, int, np.ndarray]]
    def get_thumbnail(self, max_size: Tuple[int, int]) -> np.ndarray
    def get_metadata(self) -> dict
```

### ImageRegistration类

```python
class ImageRegistration:
    def __init__(self, orb_n_features: int, ransac_threshold: float, ...)
    def register_images(self, moving_image: np.ndarray, fixed_image: np.ndarray) -> Dict
    def apply_transformation(self, image: np.ndarray) -> np.ndarray
    def transform_points(self, points: np.ndarray) -> np.ndarray
    def create_checkerboard(self, image1: np.ndarray, image2: np.ndarray, grid_size: int) -> np.ndarray
    def evaluate_registration(self, moving_image: np.ndarray, fixed_image: np.ndarray) -> Dict
```

## 性能优化建议

1. **WSI处理**:
   - 使用较低的级别进行快速预览
   - 根据内存情况调整patch大小
   - 利用组织区域检测减少无用patch处理

2. **配准优化**:
   - 调整ORB特征点数量以平衡速度和精度
   - 根据图像质量调整RANSAC阈值
   - 对于大图像，可先在低分辨率上进行粗配准

## 故障排除

### 常见问题

1. **OpenSlide导入错误**:
   ```bash
   # Windows可能需要安装Visual C++ Redistributable
   pip uninstall openslide-python
   pip install openslide-python --only-binary=openslide-python
   ```

2. **CUDA不可用**:
   ```bash
   # 检查CUDA安装
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **内存不足**:
   - 减小patch尺寸
   - 使用更低的图像级别
   - 减少批量处理的数量

## 贡献指南

欢迎提交Issue和Pull Request来改进项目。

## 许可证

[待添加许可证信息]

## 联系方式

[待添加联系方式]

---

**注意**: 本项目仅用于研究和教育目的，不建议直接用于临床诊断。