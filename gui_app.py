import sys
import os
import time
import numpy as np
import cv2
import openslide
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, 
    QHBoxLayout, QLabel, QPushButton, QFileDialog, 
    QSplitter, QStatusBar, QMessageBox, QProgressDialog,
    QScrollArea, QSizePolicy
)
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QMouseEvent, QAction, QIcon
from PySide6.QtCore import Qt, QThread, Signal, QPoint, QSize

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

# Import Interactive Engine
try:
    from interactive_engine import PathologyPredictor
except ImportError:
    QMessageBox.critical(None, "错误", "无法导入 interactive_engine 模块！")
    sys.exit(1)

# Fix OpenSlide DLL for Windows
if hasattr(os, 'add_dll_directory'):
    # Try common paths or environment variables
    possible_paths = [
        r"C:\openslide-win64\bin",
        os.path.join(project_root, "openslide_bin"),
        os.path.join(sys.prefix, "Lib", "site-packages", "openslide_bin")
    ]
    for p in possible_paths:
        if os.path.exists(p):
            try:
                os.add_dll_directory(p)
                print(f"Added DLL path: {p}")
            except Exception as e:
                print(f"Failed to add DLL path {p}: {e}")

class AIWorker(QThread):
    """
    后台工作线程：防止界面在运行耗时AI任务时卡死
    """
    finished = Signal(list, float) # masks, time_taken
    error = Signal(str)

    def __init__(self, predictor, image_patch):
        super().__init__()
        self.predictor = predictor
        self.image_patch = image_patch

    def run(self):
        t0 = time.time()
        try:
            # 运行我们在 interactive_engine 中定义的优化版网格分割
            # 参数已调优：stride=32, iou_thresh=0.1 (H&E zero-shot), nms=0.3
            results = self.predictor.run_custom_grid_segmentation(
                self.image_patch, 
                stride=32, 
                batch_size=64, 
                iou_thresh=0.1, 
                nms_thresh=0.3
            )
            dt = time.time() - t0
            self.finished.emit(results, dt)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))

class ImageLabel(QLabel):
    """
    自定义标签，支持鼠标点击事件
    """
    clicked = Signal(QPoint, Qt.MouseButton)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True) # Optional

    def mousePressEvent(self, event: QMouseEvent):
        # 转换坐标到图像坐标系
        # 如果 QLabel 对图像进行了缩放（setScaledContents(True)），这里需要按比例映射
        # 本项目中我们保持 1:1 显示 Patch，或者手动处理缩放
        self.clicked.emit(event.pos(), event.button())

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能病理标注助手 (CellSAM + SAM2) - v1.0")
        self.resize(1280, 800)

        # 核心数据
        self.slide = None
        self.predictor = None
        self.current_patch = None # RGB Numpy Array (512x512)
        self.current_patch_coord = (0, 0) # (x, y) in WSI
        self.current_masks = [] # List of mask dicts or boolean arrays
        self.thumbnail_scale = 1.0
        self.thumbnail_img = None
        
        # UI 初始化
        self.init_ui()
        self.init_status_bar()
        
        # 延迟加载模型 (避免启动太慢)
        self.status_label.setText("正在加载 SAM2 模型，请稍候...")
        # 使用 QTimer 触发模型加载，让界面先显示出来
        from PySide6.QtCore import QTimer
        QTimer.singleShot(100, self.load_model)

    def init_ui(self):
        # --- Toolbar ---
        toolbar = self.addToolBar("Main")
        
        action_open = QAction("📂 打开 WSI 文件", self)
        action_open.triggered.connect(self.open_file)
        toolbar.addAction(action_open)

        toolbar.addSeparator()

        self.btn_auto = QAction("⚡ 智能全自动分析 (网格模式)", self)
        self.btn_auto.triggered.connect(self.run_auto_segmentation)
        self.btn_auto.setEnabled(False)
        toolbar.addAction(self.btn_auto)

        self.btn_save = QAction("💾 保存当前标注", self)
        self.btn_save.triggered.connect(self.save_annotation)
        self.btn_save.setEnabled(False)
        toolbar.addAction(self.btn_save)

        self.btn_clear = QAction("🗑️ 清空标注", self)
        self.btn_clear.triggered.connect(self.clear_annotations)
        self.btn_clear.setEnabled(False)
        toolbar.addAction(self.btn_clear)

        toolbar.addSeparator()

        self.btn_export = QAction("📄 导出分析报告", self)
        self.btn_export.triggered.connect(self.export_report)
        self.btn_export.setEnabled(False)
        toolbar.addAction(self.btn_export)

        # --- Main Layout ---
        splitter = QSplitter(Qt.Horizontal)

        
        # 1. Left Panel (Thumbnail)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("WSI 缩略图导航"))
        
        self.thumbnail_label = ImageLabel()
        self.thumbnail_label.setStyleSheet("border: 1px solid gray; background: #f0f0f0;")
        self.thumbnail_label.setAlignment(Qt.AlignCenter)
        self.thumbnail_label.clicked.connect(self.on_thumbnail_click)
        left_layout.addWidget(self.thumbnail_label)
        left_layout.addStretch()
        
        # 2. Right Panel (Patch View)
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.addWidget(QLabel("高清视野 (左键: 加细胞 / 右键: 删细胞)"))
        
        self.scroll_area = QScrollArea()
        self.patch_label = ImageLabel()
        self.patch_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.patch_label.clicked.connect(self.on_patch_click)
        self.scroll_area.setWidget(self.patch_label)
        self.scroll_area.setWidgetResizable(True) # Let label resize? No, label size fixed to image
        
        right_layout.addWidget(self.scroll_area)

        # Splitter config
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 4) # Right side bigger
        
        self.setCentralWidget(splitter)

    def init_status_bar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        self.status_label = QLabel("准备就绪")
        self.coord_label = QLabel("坐标: -")
        self.count_label = QLabel("细胞数: 0")
        
        self.status_bar.addWidget(self.status_label, 1) # Stretch
        self.status_bar.addPermanentWidget(self.coord_label)
        self.status_bar.addPermanentWidget(self.count_label)

    def load_model(self):
        try:
            # 实例化预测器
            self.predictor = PathologyPredictor(model_size="large")
            self.status_label.setText("SAM2 模型加载完成。请打开 WSI 文件。")
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", f"无法加载 SAM2 模型:\n{str(e)}\n\n请检查环境配置。")
            self.status_label.setText("模型加载失败")

    def open_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "打开病理切片", "", "WSI Files (*.svs *.ndpi *.tiff *.tif);;All Files (*.*)")
        if not file_path:
            return

        try:
            self.status_label.setText(f"正在读取: {os.path.basename(file_path)}...")
            self.slide = openslide.OpenSlide(file_path)
            
            # Load Thumbnail
            w, h = self.slide.dimensions
            target_h = 600
            scale = target_h / h
            thumb_w = int(w * scale)
            
            self.thumbnail_img = self.slide.get_thumbnail((thumb_w, target_h))
            self.thumbnail_scale = w / thumb_w # Ratio of Real / Thumb
            
            # Display Thumbnail
            q_thumb = self.pil_to_qpixmap(self.thumbnail_img)
            self.thumbnail_label.setPixmap(q_thumb)
            self.thumbnail_label.resize(q_thumb.width(), q_thumb.height())
            
            self.status_label.setText(f"已加载: {os.path.basename(file_path)} ({w}x{h})")
            
            # Load Center Patch by default
            self.load_patch(w // 2, h // 2)
            
            self.btn_auto.setEnabled(True)
            self.btn_save.setEnabled(True)
            self.btn_clear.setEnabled(True)
            self.btn_export.setEnabled(True)
            
        except Exception as e:
            QMessageBox.critical(self, "读取失败", f"无法打开文件:\n{e}")

    def load_patch(self, center_x, center_y):
        if not self.slide: return
        
        patch_size = 512
        x = max(0, int(center_x - patch_size // 2))
        y = max(0, int(center_y - patch_size // 2))
        
        # Read Region
        try:
            region = self.slide.read_region((x, y), 0, (patch_size, patch_size))
            self.current_patch = np.array(region.convert("RGB"))
            self.current_patch_coord = (x, y)
            
            # Reset Masks
            self.current_masks = []
            
            # Encode Image for SAM2 (Important for interactive click)
            # This might take 0.1s, acceptable on main thread? 
            # Better to do it? Yes, for click readiness.
            if self.predictor:
                self.predictor.set_image(self.current_patch)
            
            self.update_view()
            self.update_thumbnail_roi(x, y, patch_size)
            
            self.coord_label.setText(f"坐标: ({x}, {y})")
            self.count_label.setText("细胞数: 0")
            
        except Exception as e:
            self.status_label.setText(f"读取 Patch 失败: {e}")

    def on_thumbnail_click(self, pos, button):
        if not self.slide: return
        
        # Map click to WSI coordinates
        thumb_x, thumb_y = pos.x(), pos.y()
        real_x = thumb_x * self.thumbnail_scale
        real_y = thumb_y * self.thumbnail_scale
        
        self.load_patch(real_x, real_y)

    def on_patch_click(self, pos, button):
        """
        交互式点击逻辑
        """
        if self.predictor is None or self.current_patch is None:
            return

        # Map label coordinates
        # Assuming label is 1:1 with image
        x, y = pos.x(), pos.y()
        
        if x >= 512 or y >= 512: return

        label = 1 if button == Qt.LeftButton else 0 # 1=Pos, 0=Neg (Background) 
        
        t0 = time.time()
        try:
            # Call Predictor
            # Currently predict_click returns raw masks
            masks, scores = self.predictor.predict_click([(x, y)], [label], multimask=True)
            
            # Select best mask
            best_mask = masks[np.argmax(scores)]
            
            # Add to current masks list
            # Note: For real interactivity, we might want to edit existing object or add new.
            # Here we assume "Adding new object" mode.
            # To avoid duplicates, we could check overlap?
            # Simple logic: Just add it.
            
            self.current_masks.append({
                'segmentation': best_mask,
                'score': float(np.max(scores))
            })
            
            dt = time.time() - t0
            self.status_label.setText(f"点击推理完成 ({dt*1000:.1f}ms)")
            self.update_view()
            
        except Exception as e:
            self.status_label.setText(f"推理出错: {e}")

    def run_auto_segmentation(self):
        if self.predictor is None or self.current_patch is None:
            return

        self.btn_auto.setEnabled(False)
        self.status_label.setText("正在运行全自动网格分割 (可能需要几秒钟)...")
        
        # Start Worker Thread
        self.worker = AIWorker(self.predictor, self.current_patch)
        self.worker.finished.connect(self.on_auto_seg_finished)
        self.worker.error.connect(self.on_auto_seg_error)
        self.worker.start()

    def on_auto_seg_finished(self, results, dt):
        self.current_masks = results # Replace or Extend? Let's Replace for "Auto"
        self.update_view()
        self.status_label.setText(f"全自动分割完成: 耗时 {dt:.2f}s")
        self.btn_auto.setEnabled(True)

    def on_auto_seg_error(self, err_msg):
        QMessageBox.warning(self, "错误", f"全自动分割失败: {err_msg}")
        self.btn_auto.setEnabled(True)
        self.status_label.setText("分割失败")

    def update_view(self):
        """
        绘制原图 + Mask
        """
        if self.current_patch is None: return
        
        # 1. Base Image
        h, w, c = self.current_patch.shape
        bytes_per_line = 3 * w
        # QImage needs data to be kept alive
        self._qimg_data = self.current_patch.copy() 
        qimg = QImage(self._qimg_data.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        
        # 2. Draw Masks
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        
        count = len(self.current_masks)
        self.count_label.setText(f"细胞数: {count}")

        if count > 0:
            # Create a shared mask overlay for transparency
            # Or draw contours
            pen = QPen(QColor(0, 255, 0), 2)
            brush = QColor(0, 255, 0, 50) # Transparent Green
            painter.setPen(pen)
            # painter.setBrush(brush) # Brush makes it filled

            for ann in self.current_masks:
                mask = ann['segmentation']
                # Mask to Contours via OpenCV for faster drawing path?
                # Converting every mask to contour is slow for 200+ cells?
                # Actually, finding contours on 512x512 is fast.
                
                mask_uint8 = mask.astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for cnt in contours:
                    # Convert numpy points to QPolygon
                    # cnt shape: (N, 1, 2)
                    pts = [QPoint(pt[0][0], pt[0][1]) for pt in cnt]
                    if len(pts) > 2:
                        painter.drawPolygon(pts)

        painter.end()
        self.patch_label.setPixmap(pixmap)
        self.patch_label.resize(w, h)

    def update_thumbnail_roi(self, x, y, size):
        if self.thumbnail_img is None: return
        
        q_thumb = self.pil_to_qpixmap(self.thumbnail_img)
        
        # Draw ROI Rect
        scale = 1.0 / self.thumbnail_scale
        tx = int(x * scale)
        ty = int(y * scale)
        ts = int(size * scale)
        
        painter = QPainter(q_thumb)
        painter.setPen(QPen(Qt.red, 2))
        painter.drawRect(tx, ty, ts, ts)
        painter.end()
        
        self.thumbnail_label.setPixmap(q_thumb)

    def save_annotation(self):
        if not self.current_masks: return
        # Simple Save visualization
        save_path, _ = QFileDialog.getSaveFileName(self, "保存标注图", "annotation_result.png", "Images (*.png)")
        if save_path:
            self.patch_label.pixmap().save(save_path)
            self.status_label.setText(f"已保存至: {save_path}")

    def clear_annotations(self):
        self.current_masks = []
        self.update_view()

    def export_report(self):
        """生成 HTML 分析报告并导出"""
        if not self.current_patch is None:
            # 1. 准备数据
            filename = "Unknown"
            if self.slide: 
                # OpenSlide object doesn't always expose filename easily directly unless stored
                # But we can assume it's the opened one. 
                # Let's just use "Current Slide" for now or store filename in self.
                filename = "Current_Slide.svs"
                
            cell_count = len(self.current_masks)
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            coord_text = f"X: {self.current_patch_coord[0]}, Y: {self.current_patch_coord[1]}"
            
            # 2. 截图 (带标注)
            # Use grab() on the label to get exactly what's shown
            screenshot = self.patch_label.grab()
            img_filename = f"report_img_{int(time.time())}.png"
            # Save temporarily in current dir
            screenshot.save(img_filename)
            
            # 3. 生成 HTML
            html_content = f"""
            <!DOCTYPE html>
            <html lang="zh-CN">
            <head>
                <meta charset="UTF-8">
                <title>Nuclei.io 病理分析报告</title>
                <style>
                    body {{ font-family: 'Segoe UI', Arial, sans-serif; background-color: #f4f6f9; color: #333; margin: 0; padding: 20px; }}
                    .container {{ max-width: 900px; margin: 0 auto; background: white; padding: 40px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); border-radius: 8px; }}
                    .header {{ border-bottom: 2px solid #007bff; padding-bottom: 20px; margin-bottom: 30px; }}
                    .header h1 {{ margin: 0; color: #007bff; font-size: 28px; }}
                    .meta-info {{ display: flex; justify-content: space-between; color: #666; margin-bottom: 30px; }}
                    .stats-box {{ display: flex; gap: 20px; margin-bottom: 30px; }}
                    .card {{ flex: 1; background: #f8f9fa; padding: 20px; border-radius: 6px; border-left: 5px solid #28a745; }}
                    .card h3 {{ margin: 0 0 10px 0; font-size: 16px; color: #555; }}
                    .card .value {{ font-size: 32px; font-weight: bold; color: #333; }}
                    .image-container {{ text-align: center; border: 1px solid #ddd; padding: 10px; border-radius: 4px; }}
                    .image-container img {{ max-width: 100%; height: auto; }}
                    .footer {{ margin-top: 50px; text-align: center; font-size: 12px; color: #aaa; border-top: 1px solid #eee; padding-top: 20px; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <div class="header">
                        <h1>Nuclei.io 智能病理分析报告</h1>
                    </div>
                    
                    <div class="meta-info">
                        <div><strong>分析时间:</strong> {timestamp}</div>
                        <div><strong>文件源:</strong> {filename}</div>
                        <div><strong>视野坐标:</strong> {coord_text}</div>
                    </div>

                    <div class="stats-box">
                        <div class="card">
                            <h3>检测细胞总数</h3>
                            <div class="value">{cell_count}</div>
                        </div>
                        <div class="card" style="border-left-color: #17a2b8;">
                            <h3>图像尺寸</h3>
                            <div class="value">512 x 512 px</div>
                        </div>
                        <div class="card" style="border-left-color: #ffc107;">
                            <h3>平均密度 (估算)</h3>
                            <div class="value">{cell_count / (512*512/1000000):.1f} / Mpx</div>
                        </div>
                    </div>

                    <div class="image-container">
                        <img src="{img_filename}" alt="Annotated Patch">
                        <p>图示：AI 自动分割结果 (绿色轮廓)</p>
                    </div>

                    <div class="footer">
                        Generated by Nuclei.io | Powered by SAM2 AI Model
                    </div>
                </div>
            </body>
            </html>
            """
            
            # 4. 保存文件
            report_path = f"analysis_report_{int(time.time())}.html"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(html_content)
                
            # 5. 反馈
            reply = QMessageBox.question(self, "导出成功", 
                                       f"报告已生成：\n{os.path.abspath(report_path)}\n\n是否立即在浏览器中打开？",
                                       QMessageBox.Yes | QMessageBox.No)
            
            if reply == QMessageBox.Yes:
                import webbrowser
                webbrowser.open(os.path.abspath(report_path))
    
    @staticmethod
    def pil_to_qpixmap(pil_img):
        """Helper to convert PIL Image to QPixmap"""
        if pil_img.mode == "RGB":
            r, g, b = pil_img.split()
            pil_img = cv2.merge([np.array(r), np.array(g), np.array(b)])
            h, w, c = pil_img.shape
            qimg = QImage(pil_img.data, w, h, 3*w, QImage.Format_RGB888)
            return QPixmap.fromImage(qimg)
        elif pil_img.mode == "RGBA":
            # Handle RGBA thumbnail
            data = np.array(pil_img)
            h, w, c = data.shape
            qimg = QImage(data.data, w, h, 4*w, QImage.Format_RGBA8888)
            return QPixmap.fromImage(qimg)
        return QPixmap()

def main():
    app = QApplication(sys.argv)
    
    # Optional: Set Style
    app.setStyle("Fusion")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
