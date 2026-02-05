# 智能病理标注助手 - GUI应用程序

## 🚀 快速启动

### 方法一：使用启动脚本（推荐）
```bash
cd pathology_annotator
python launch_gui.py
```

### 方法二：直接启动
```bash
cd pathology_annotator
python main_gui.py
```

### 方法三：系统检查
```bash
cd pathology_annotator
python test_gui_startup.py
```

## 📋 功能特性

### 🖥️ 图像查看器
- **WSI支持**: 支持 `.svs`, `.tiff`, `.ndpi`, `.mrxs`, `.scn` 格式
- **常规图像**: 支持 `.jpg`, `.jpeg`, `.png`, `.tif` 格式
- **交互操作**:
  - 鼠标拖拽平移
  - 滚轮缩放
  - 右键取消操作

### 🛠️ 标注工具
- **点标注**: 单点标记
- **矩形标注**: 框选区域
- **圆形标注**: 圆形区域标记
- **多边形标注**: 自定义形状
- **画笔标注**: 自由绘制
- **平移工具**: 浏览图像

### 🤖 AI功能（需要模型文件）
- **智能分割**: SAM2模型自动分割
- **传播标注**: AI识别相似区域并批量标注
- **实时预览**: 分割结果实时显示

### 📊 状态管理
- **实时状态**: 显示当前工具、标注数量、AI状态
- **操作日志**: 记录所有用户操作
- **进度指示**: 长时间操作的进度条

### 💾 数据管理
- **标注导出**: 支持JSON、CSV格式
- **撤销重做**: 完整的操作历史
- **文件信息**: 显示当前文件详情

## 🛠️ 系统要求

### 最低配置
- **Python**: 3.8+
- **操作系统**: Windows 10+, macOS 10.14+, Linux
- **内存**: 4GB RAM
- **存储**: 2GB 可用空间

### 推荐配置
- **Python**: 3.9+
- **内存**: 16GB RAM
- **显卡**: NVIDIA GPU with CUDA
- **存储**: 10GB 可用空间

## 📦 依赖安装

### 核心依赖
```bash
pip install PyQt6 numpy pillow torch torchvision
```

### WSI支持（可选）
```bash
pip install openslide-python
```

### AI功能（可选）
```bash
pip install transformers ultralytics
```

## 🤖 AI模型配置

### 自动下载
```bash
python download_models.py
```

### 手动下载
1. 查看 `SAM2_MODEL_DOWNLOAD_GUIDE.md`
2. 下载模型文件到 `models/` 目录
3. 支持的模型：
   - `sam2_hiera_large.pt` (推荐)
   - `sam2_base_plus.pt`
   - `sam2_small.pt`
   - `sam2_tiny.pt`

## 🎯 使用指南

### 1. 启动应用
```bash
python launch_gui.py
```

### 2. 加载图像
- 点击 "文件" → "打开文件"
- 或者点击工具栏的 "打开" 按钮
- 选择WSI文件或常规图像

### 3. 选择标注工具
- 在右侧控制面板选择工具
- 或者点击工具栏按钮
- 可用工具：平移、点、矩形、圆形、多边形、画笔

### 4. 创建标注
- **点标注**: 在图像上点击
- **矩形标注**: 按住鼠标左键拖拽
- **圆形标注**: 从中心点拖拽到边缘
- **多边形标注**: 连续点击形成多边形
- **画笔标注**: 按住鼠标自由绘制

### 5. 使用AI功能
- **智能分割**: 点击 "AI智能分割"，然后在目标区域点击
- **传播标注**: 创建一个标注后，点击 "AI传播标注"

### 6. 导出结果
- 点击 "导出标注"
- 选择导出格式（JSON/CSV）
- 选择保存位置

## 🔧 故障排除

### 问题1: GUI无法启动
**症状**: 运行脚本后无反应或报错
**解决方案**:
```bash
# 检查依赖
python launch_gui.py --check

# 安装缺失依赖
pip install PyQt6 numpy pillow
```

### 问题2: AI功能不可用
**症状**: AI按钮为灰色状态
**解决方案**:
```bash
# 检查模型文件
python launch_gui.py --models

# 下载模型文件
# 参考 SAM2_MODEL_DOWNLOAD_GUIDE.md
```

### 问题3: WSI文件加载失败
**症状**: 打开.svs文件时报错
**解决方案**:
```bash
# 安装OpenSlide
pip install openslide-python

# Windows用户可能需要安装OpenSlide二进制文件
# https://openslide.org/download/
```

### 问题4: 内存不足
**症状**: 处理大图像时应用崩溃
**解决方案**:
- 使用较小的模型文件
- 分批处理大图像
- 增加系统虚拟内存

## 📁 文件结构

```
pathology_annotator/
├── main_gui.py              # 主GUI应用程序
├── launch_gui.py            # 启动脚本
├── test_gui_startup.py      # 系统测试脚本
├── GUI_README.md            # 本文档
├── SAM2_MODEL_DOWNLOAD_GUIDE.md  # AI模型下载指南
├── core/                    # 增强版后端模块
│   ├── annotation_manager_pro.py
│   ├── ai_controller_pro.py
│   ├── coordinate_mapper_pro.py
│   └── enhanced_wsi_system.py
├── models/                  # AI模型存储目录
├── gui_app.log             # 应用日志文件
└── examples/               # 示例文件
```

## 🎮 快捷键

### 通用操作
- `Ctrl+O`: 打开文件
- `Ctrl+Z`: 撤销
- `Ctrl+Y`: 重做
- `Ctrl+Q`: 退出应用

### 图像操作
- `鼠标左键`: 当前工具操作
- `鼠标右键`: 取消当前操作
- `鼠标滚轮`: 缩放图像
- `鼠标拖拽`: 平移图像（平移工具模式下）

## 📞 技术支持

### 日志文件
- 位置: `gui_app.log`
- 包含详细的错误信息和操作记录

### 常见问题
1. **依赖安装问题**: 使用虚拟环境
2. **权限问题**: 以管理员身份运行
3. **路径问题**: 确保在项目根目录运行

### 开发者信息
- **架构**: PyQt6 + 增强版后端系统
- **线程安全**: 使用RLock和信号槽机制
- **异常处理**: 完整的错误恢复机制
- **内存管理**: 智能垃圾回收和监控

---

**🎉 祝您使用愉快！**