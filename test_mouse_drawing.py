#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试DetailViewerWidget鼠标绘制功能
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_mouse_drawing():
    """测试鼠标绘制功能"""
    print("Testing DetailViewerWidget mouse drawing...")

    try:
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtCore import QTimer, Qt, QPoint
        from PyQt6.QtGui import QPainter, QPen, QColor
        from main_gui import DetailViewerWidget
        from PIL import Image, ImageDraw
        import os
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

        # 创建应用和视图
        app = QApplication([])
        viewer = DetailViewerWidget()

        # 创建一个测试图像
        test_image = Image.new('RGB', (1000, 1000), color=(255, 255, 255))
        draw = ImageDraw.Draw(test_image)
        draw.rectangle([100, 100, 900, 900], outline=(200, 200, 200), width=2)
        viewer.current_image = test_image
        viewer.current_region = (0, 0, 1000, 1000)  # 模拟WSI区域

        # 设置AI工具
        viewer.set_tool("ai_rectangle")
        print(f"Tool set to: {viewer.current_tool}")

        # 模拟完整的鼠标绘制序列
        print("Simulating mouse drawing sequence...")

        # 1. 鼠标按下
        from PyQt6.QtGui import QMouseEvent
        from PyQt6.QtCore import QPointF

        press_pos = QPointF(100, 100)
        press_event = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            press_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier
        )
        viewer.mousePressEvent(press_event)

        print(f"After press - is_dragging: {viewer.is_dragging}")
        print(f"After press - drawing_annotation: {viewer.drawing_annotation is not None}")
        if viewer.drawing_annotation:
            print(f"Annotation type: {viewer.drawing_annotation.type}")
            print(f"Start pos: {viewer.annotation_start_pos}")

        # 2. 鼠标移动
        move_pos = QPointF(300, 200)
        move_event = QMouseEvent(
            QMouseEvent.Type.MouseMove,
            move_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier
        )
        viewer.mouseMoveEvent(move_event)

        print(f"After move - coordinates: {viewer.drawing_annotation.coordinates if viewer.drawing_annotation else None}")

        # 3. 鼠标释放
        release_pos = QPointF(300, 200)
        release_event = QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            release_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier
        )
        viewer.mouseReleaseEvent(release_event)

        print(f"After release - is_dragging: {viewer.is_dragging}")
        print(f"After release - annotations count: {len(viewer.annotations)}")

        # 测试绘制
        print("Testing paint event...")
        viewer.update()  # 触发paintEvent

        # 检查绘制方法
        print("Checking drawing methods...")
        has_paint = hasattr(viewer, 'paintEvent')
        has_draw_drawing = hasattr(viewer, '_draw_drawing_annotation')
        print(f"Has paintEvent: {has_paint}")
        print(f"Has _draw_drawing_annotation: {has_draw_drawing}")

        return True

    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("DetailViewerWidget Mouse Drawing Test")
    print("=" * 60)

    success = test_mouse_drawing()

    print("\n" + "=" * 60)
    if success:
        print("[SUCCESS] Mouse drawing test completed!")
        print("If drawing still doesn't work, the issue might be:")
        print("1. Image display scaling/offset issues")
        print("2. Event propagation problems")
        print("3. Widget hierarchy issues")
    else:
        print("[FAIL] Mouse drawing test failed!")
    print("=" * 60)

    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)