"""Interactive synchronized image viewer with cursor-centered zoom, middle-drag pan, and overlays."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QToolTip,
)

from core.models import DefectRecord


DEFECT_COLORS = {
    "White Ink Point": QColor("#ef4444"),
    "Black Ink Dot": QColor("#f97316"),
    "Ink Residue": QColor("#eab308"),
    "Ink Bubble": QColor("#ec4899"),
    "Roller Effect": QColor("#38bdf8"),
    "Card Edge Unprint": QColor("#38bdf8"),
}


def numpy_rgb_to_qimage(arr: np.ndarray) -> QImage:
    """Convert contiguous HxWx3 uint8 numpy array to QImage (deep-copied for safety)."""
    arr_c = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, ch = arr_c.shape
    fmt = QImage.Format.Format_RGBA8888 if ch == 4 else QImage.Format.Format_RGB888
    qimg = QImage(arr_c.data, w, h, ch * w, fmt)
    return qimg.copy()


class SyncedImageViewer(QGraphicsView):
    """High-resolution image viewer supporting cursor-centered zoom, middle-click pan,
    right-click reset, defect bounding box overlays, edge mask overlay, and view sync.
    """

    view_changed = pyqtSignal(float, float, float)  # (rel_zoom, norm_cx, norm_cy)
    defect_clicked = pyqtSignal(int)               # defect_id
    pixel_hovered = pyqtSignal(str)                # Ctrl+Hover pixel readout text

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setZValue(0)
        self._scene.addItem(self._pixmap_item)

        self._mask_item = QGraphicsPixmapItem()
        self._mask_item.setZValue(5)
        self._mask_item.setVisible(False)
        self._scene.addItem(self._mask_item)

        self._defect_region_item = QGraphicsPixmapItem()
        self._defect_region_item.setZValue(7)
        self._defect_region_item.setVisible(False)
        self._scene.addItem(self._defect_region_item)

        self._overlay_items: List[object] = []

        self._img_w = 0
        self._img_h = 0
        self._has_image = False
        self._is_panning = False
        self._enable_left_pan = False
        self._pan_start = QPoint()
        self._suppress_sync = False
        self._selected_defect_id: Optional[int] = None
        self._image_rgb: Optional[np.ndarray] = None
        self._contrast_map: Optional[np.ndarray] = None
        self._delta_e_map: Optional[np.ndarray] = None
        self._is_diff_mode: bool = False
        self._is_delta_e_mode: bool = False
        self._contrast_label: str = "Gray Diff (ΔI)"
        self.setMouseTracking(True)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("background-color: #0b0f17; border-radius: 6px;")

    def clear_image(self) -> None:
        self._pixmap_item.setPixmap(QPixmap())
        self._mask_item.setPixmap(QPixmap())
        self._mask_item.setVisible(False)
        self._defect_region_item.setPixmap(QPixmap())
        self._defect_region_item.setVisible(False)
        self.clear_defects()
        self._img_w = 0
        self._img_h = 0
        self._has_image = False
        self._image_rgb = None
        self._contrast_map = None
        self._delta_e_map = None
        self._is_diff_mode = False
        self._is_delta_e_mode = False
        self._contrast_label = "Gray Diff (ΔI)"
        self._scene.setSceneRect(QRectF())

    def set_image(
        self,
        rgb_array: Optional[np.ndarray],
        preserve_view: bool = False,
        contrast_map: Optional[np.ndarray] = None,
        is_diff_mode: bool = False,
        delta_e_map: Optional[np.ndarray] = None,
        is_delta_e_mode: bool = False,
        contrast_label: str = "Gray Diff (ΔI)",
    ) -> None:
        if rgb_array is None or rgb_array.size == 0:
            self.clear_image()
            return

        prev_state = self.get_normalized_view() if (preserve_view and self._has_image) else None
        qimg = numpy_rgb_to_qimage(rgb_array)
        pix = QPixmap.fromImage(qimg)
        self._img_h, self._img_w = rgb_array.shape[:2]
        self._image_rgb = rgb_array
        self._contrast_map = contrast_map
        self._delta_e_map = delta_e_map
        self._is_diff_mode = bool(is_diff_mode)
        self._is_delta_e_mode = bool(is_delta_e_mode)
        self._contrast_label = contrast_label
        self._pixmap_item.setPixmap(pix)
        self._scene.setSceneRect(QRectF(0, 0, self._img_w, self._img_h))
        self._has_image = True

        if prev_state is not None:
            self.apply_normalized_view(*prev_state, emit=False)
        else:
            self.reset_zoom(emit=False)

    def set_edge_mask_overlay(self, rgba_array: Optional[np.ndarray], visible: bool) -> None:
        if rgba_array is None or not visible or not self._has_image:
            self._mask_item.setVisible(False)
            return
        qimg = numpy_rgb_to_qimage(rgba_array)
        self._mask_item.setPixmap(QPixmap.fromImage(qimg))
        self._mask_item.setVisible(True)

    def set_defect_region_overlay(self, rgba_array: Optional[np.ndarray], visible: bool) -> None:
        if rgba_array is None or not visible or not self._has_image:
            self._defect_region_item.setVisible(False)
            return
        qimg = numpy_rgb_to_qimage(rgba_array)
        self._defect_region_item.setPixmap(QPixmap.fromImage(qimg))
        self._defect_region_item.setVisible(True)

    def clear_defects(self) -> None:
        for item in self._overlay_items:
            self._scene.removeItem(item)
        self._overlay_items.clear()

    def set_left_pan(self, enabled: bool) -> None:
        self._enable_left_pan = bool(enabled)

    def set_defects(
        self,
        defects: List[DefectRecord],
        visible: bool = True,
        rect_pad: float = 0.0,
        selected_id: Optional[int] = None,
    ) -> None:
        self._selected_defect_id = selected_id
        self.clear_defects()
        if not visible or not defects or not self._has_image:
            return

        for d in defects:
            r1, c1, r2, c2 = d.bbox_rc
            pad = float(rect_pad)
            raw_w = float(c2 - c1 + 1) + 2.0 * pad
            raw_h = float(r2 - r1 + 1) + 2.0 * pad
            cx = 0.5 * (float(c1) + float(c2) + 1.0)
            cy = 0.5 * (float(r1) + float(r2) + 1.0)
            w = max(8.0, raw_w)
            h = max(8.0, raw_h)
            x = max(0.0, cx - 0.5 * w)
            y = max(0.0, cy - 0.5 * h)
            if self._img_w > 0 and x + w > self._img_w:
                x = max(0.0, float(self._img_w) - w)
            if self._img_h > 0 and y + h > self._img_h:
                y = max(0.0, float(self._img_h) - h)

            is_sel = selected_id is not None and d.defect_id == selected_id
            color = QColor("#22d3ee") if is_sel else DEFECT_COLORS.get(d.defect_type, QColor("#ef4444"))
            pen = QPen(color, 3.0 if is_sel else 2.0)
            pen.setCosmetic(True)
            fill = QColor(color)
            fill.setAlpha(60 if is_sel else 32)

            rect_item = QGraphicsRectItem(x, y, w, h)
            rect_item.setPen(pen)
            rect_item.setBrush(QBrush(fill))
            rect_item.setZValue(12 if is_sel else 10)
            rect_item.setToolTip(
                f"#{d.defect_id} {d.defect_type}\n"
                f"Area: {d.area_px} px ({d.width_px}x{d.height_px})\n"
                f"Contrast: {d.local_contrast:.1f} | CNR: {d.cnr:.2f}\n"
                f"Method: {d.methodology}"
            )
            rect_item.setData(0, d.defect_id)
            self._scene.addItem(rect_item)
            self._overlay_items.append(rect_item)

            # Small crisp tag above box
            tag = QGraphicsSimpleTextItem(f"#{d.defect_id}")
            tag.setBrush(QBrush(color))
            tag.setFlag(tag.GraphicsItemFlag.ItemIgnoresTransformations, True)
            tag.setPos(x, max(0.0, y - 16.0))
            tag.setZValue(13 if is_sel else 11)
            tag.setData(0, d.defect_id)
            self._scene.addItem(tag)
            self._overlay_items.append(tag)

    def _fit_scale(self) -> float:
        if not self._has_image or self._img_w <= 0 or self._img_h <= 0:
            return 1.0
        vw = max(1, self.viewport().width())
        vh = max(1, self.viewport().height())
        return min(vw / float(self._img_w), vh / float(self._img_h))

    def get_normalized_view(self) -> Tuple[float, float, float]:
        if not self._has_image:
            return (1.0, 0.5, 0.5)
        cur_scale = self.transform().m11()
        fit_sc = max(1e-6, self._fit_scale())
        rel_zoom = cur_scale / fit_sc
        center_scene = self.mapToScene(self.viewport().rect().center())
        norm_cx = center_scene.x() / max(1.0, float(self._img_w))
        norm_cy = center_scene.y() / max(1.0, float(self._img_h))
        return (rel_zoom, norm_cx, norm_cy)

    def apply_normalized_view(
        self, rel_zoom: float, norm_cx: float, norm_cy: float, emit: bool = False
    ) -> None:
        if not self._has_image:
            return
        self._suppress_sync = True
        try:
            fit_sc = max(1e-6, self._fit_scale())
            target_scale = max(0.03, min(35.0, rel_zoom * fit_sc))
            self.resetTransform()
            self.scale(target_scale, target_scale)
            self.centerOn(norm_cx * self._img_w, norm_cy * self._img_h)
            if emit:
                self._emit_view()
        finally:
            self._suppress_sync = False

    def focus_on_bbox(self, bbox_rc: Tuple[int, int, int, int], zoom: float = 4.0) -> None:
        if not self._has_image:
            return
        r1, c1, r2, c2 = bbox_rc
        cx = 0.5 * (float(c1) + float(c2) + 1.0)
        cy = 0.5 * (float(r1) + float(r2) + 1.0)
        z = max(0.5, min(35.0, float(zoom)))
        self._suppress_sync = True
        try:
            self.resetTransform()
            self.scale(z, z)
            self.centerOn(cx, cy)
        finally:
            self._suppress_sync = False
        self._emit_view()

    def reset_zoom(self, emit: bool = True) -> None:
        if not self._has_image:
            return
        self._suppress_sync = True
        try:
            self.resetTransform()
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        finally:
            self._suppress_sync = False
        if emit:
            self._emit_view()

    def _emit_view(self) -> None:
        if self._suppress_sync or not self._has_image:
            return
        rel_zoom, ncx, ncy = self.get_normalized_view()
        self.view_changed.emit(rel_zoom, ncx, ncy)

    def resizeEvent(self, event) -> None:
        was_fit = False
        if self._has_image:
            rel_z, _, _ = self.get_normalized_view()
            was_fit = abs(rel_z - 1.0) < 0.05
        super().resizeEvent(event)
        if was_fit and self._has_image:
            self.reset_zoom(emit=False)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._has_image:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        cur_scale = self.transform().m11()
        new_scale = cur_scale * factor
        fit_sc = self._fit_scale()
        if new_scale < fit_sc * 0.4:
            factor = (fit_sc * 0.4) / max(1e-6, cur_scale)
        elif new_scale > 35.0:
            factor = 35.0 / max(1e-6, cur_scale)

        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.scale(factor, factor)
        self._emit_view()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._has_image:
            self._is_panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self._has_image:
            self.reset_zoom(emit=True)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._has_image:
            item = self.itemAt(event.pos())
            if isinstance(item, (QGraphicsRectItem, QGraphicsSimpleTextItem)) and item.data(0) is not None:
                self.defect_clicked.emit(int(item.data(0)))
                event.accept()
                return
            if self._enable_left_pan:
                self._is_panning = True
                self._pan_start = event.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def _format_ctrl_hover_text(self, col: int, row: int) -> str:
        """Build Ctrl+Hover pixel readout: Contrast (ΔI) in Difference mode, Gray value otherwise."""
        if not self._has_image or self._image_rgb is None:
            return ""
        if row < 0 or row >= self._img_h or col < 0 or col >= self._img_w:
            return ""
        if self._is_diff_mode:
            if self._is_delta_e_mode and self._delta_e_map is not None:
                dh, dw = self._delta_e_map.shape[:2]
                if 0 <= row < dh and 0 <= col < dw:
                    de_val = float(self._delta_e_map[row, col])
                    if self._contrast_map is not None:
                        ch, cw = self._contrast_map.shape[:2]
                        if 0 <= row < ch and 0 <= col < cw:
                            cval = int(self._contrast_map[row, col])
                            return f"({col}, {row}) | ΔE: {de_val:.1f} | Gray Diff (ΔI): {cval}"
                    return f"({col}, {row}) | ΔE: {de_val:.1f}"
            if self._contrast_map is not None:
                ch, cw = self._contrast_map.shape[:2]
                if 0 <= row < ch and 0 <= col < cw:
                    cval = int(self._contrast_map[row, col])
                    return f"({col}, {row}) | {self._contrast_label}: {cval}"
        px = self._image_rgb[row, col]
        if self._image_rgb.ndim == 3 and self._image_rgb.shape[2] >= 3:
            r, g, b = int(px[0]), int(px[1]), int(px[2])
            gray = int(round(0.299 * r + 0.587 * g + 0.114 * b))
            return f"({col}, {row}) | Gray: {gray} | RGB: ({r}, {g}, {b})"
        gray = int(px)
        return f"({col}, {row}) | Gray: {gray}"

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._is_panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            hbar = self.horizontalScrollBar()
            vbar = self.verticalScrollBar()
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())
            self._emit_view()
            event.accept()
            return
        mods = event.modifiers() | QApplication.keyboardModifiers()
        if self._has_image and (mods & Qt.KeyboardModifier.ControlModifier):
            scene_pt = self.mapToScene(event.pos())
            col = int(np.floor(scene_pt.x()))
            row = int(np.floor(scene_pt.y()))
            txt = self._format_ctrl_hover_text(col, row)
            if txt:
                QToolTip.showText(self.viewport().mapToGlobal(event.pos()), txt, self.viewport())
                self.pixel_hovered.emit(txt)
            else:
                QToolTip.hideText()
                self.pixel_hovered.emit("")
        else:
            self.pixel_hovered.emit("")
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        QToolTip.hideText()
        self.pixel_hovered.emit("")
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton) and self._is_panning:
            self._is_panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)
