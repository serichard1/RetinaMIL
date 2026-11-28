from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from .overlay import (
    FUNDUS_GRID,
    OCT_GRID,
    GridOverlayItem,
    GridProjectionCalculator,
    OverlayGrid,
)


class ImageViewerWidget(QGraphicsView):
    """Visionneuse d'image réutilisable basée sur QGraphicsView"""

    _instances = []
    _projection_calculator = GridProjectionCalculator()

    def __init__(self, parent=None, grid_sync_group="main"):
        """Initialise la scène graphique, les réglages de rendu et l'état de zoom/panoramique."""
        super().__init__(parent)
        self._grid_sync_group = grid_sync_group
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._scene.setBackgroundBrush(QColor(13, 18, 25))
        self._pix_item = None
        self._current_pix = None
        self._overlay_item = None
        self._overlay_grid = FUNDUS_GRID
        self._cell_colors = {}

        try:
            self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        except Exception:
            try:
                self.setRenderHint(QPainter.Antialiasing, True)
            except Exception:
                pass

        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)

        try:
            self.horizontalScrollBar().setInvertedAppearance(False)
            self.verticalScrollBar().setInvertedAppearance(False)
            try:
                self.horizontalScrollBar().setInvertedControls(False)
                self.verticalScrollBar().setInvertedControls(False)
            except Exception:
                pass
            try:
                self.horizontalScrollBar().setSingleStep(20)
                self.verticalScrollBar().setSingleStep(20)
                self.horizontalScrollBar().setPageStep(200)
                self.verticalScrollBar().setPageStep(200)
            except Exception:
                pass
        except Exception:
            pass

        self._pan = False
        self._last_pos = QPointF()
        self._scale = 1.0
        self._show_grid = False

        ImageViewerWidget._instances.append(self)

    def _grid_for_kind(self, image_kind):
        """Retourne la grille adaptée au type d'image: OCT_GRID pour les coupes, FUNDUS_GRID sinon."""
        kind = (image_kind or "fundus").lower()
        if kind in {"oct", "retina_oct", "volume"}:
            return OCT_GRID
        return FUNDUS_GRID

    def set_image(self, path, image_kind="fundus"):
        """Charge une image, calcule la projection de la grille du modèle et met en place la surcouche."""
        pix = QPixmap(path)
        if pix.isNull():
            return

        self._current_pix = pix
        self._overlay_grid = self._grid_for_kind(image_kind)
        self._cell_colors = {}

        self._scene.clear()
        self._pix_item = QGraphicsPixmapItem(pix)
        self._scene.addItem(self._pix_item)

        projection = self._projection_calculator.project(
            self._overlay_grid,
            pix.width(),
            pix.height(),
        )

        self._pix_item.setPos(projection.image_rect.topLeft())
        self._pix_item.setScale(projection.image_rect.width() / pix.width())
        self._scene.setSceneRect(projection.scene_rect)
        self._overlay_item = GridOverlayItem(projection)
        self._overlay_item.set_cell_colors(self._cell_colors)
        self._overlay_item.set_show_grid(self._show_grid)
        self._scene.addItem(self._overlay_item)

        self.reset_view()

    def set_grid_cell_colors(self, cell_colors):
        """Applique les couleurs des cellules surlignées sur la surcouche de grille."""
        self._cell_colors = {
            coord: QColor(color) for coord, color in cell_colors.items()
        }
        if self._overlay_item is not None:
            self._overlay_item.set_cell_colors(self._cell_colors)
            self.viewport().update()

    def clear_image(self):
        """Vide la scène et réinitialise le zoom."""
        self._current_pix = None
        self._pix_item = None
        self._overlay_item = None
        self._scene.clear()
        self.resetTransform()
        self._scale = 1.0

    def reset_view(self):
        """Recentre et ajuste l'image dans la vue (proportions conservées)."""
        self._scale = 1.0
        self.resetTransform()
        if self._pix_item:
            self.fitInView(self._pix_item, Qt.AspectRatioMode.KeepAspectRatio)
        else:
            scene_rect = self._scene.sceneRect()
            if scene_rect.isValid() and not scene_rect.isNull():
                self.fitInView(scene_rect, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        """Zoom progressif à la molette, centré sous le curseur."""
        delta = event.angleDelta().y()
        factor = 1.0 + (0.0015 * delta)
        self._scale *= factor
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        """Démarre le panoramique au clic gauche (curseur main fermée)."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._pan = True
            self._last_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """Déplace la vue pendant le panoramique en suivant le curseur."""
        if self._pan:
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """Termine le panoramique au relâchement du clic gauche."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._pan = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        """Réinitialise la vue (zoom/position) au double-clic."""
        self.reset_view()
        super().mouseDoubleClickEvent(event)

    def set_show_grid(self, show):
        """Affiche ou masque la surcouche de grille."""
        self._show_grid = bool(show)
        if self._overlay_item is not None:
            self._overlay_item.set_show_grid(self._show_grid)
            self.viewport().update()

    def toggle_grid(self):
        """Inverse la visibilité de la grille."""
        self.set_show_grid(not self._show_grid)

    @classmethod
    def set_group_grid(cls, value, group="main"):
        """Applique la visibilité de la grille à toutes les visionneuses du même groupe de synchronisation."""
        for inst in list(cls._instances):
            try:
                if getattr(inst, "_grid_sync_group", "main") == group:
                    inst.set_show_grid(bool(value))
            except Exception:
                pass

    def closeEvent(self, event):
        """Retire cette visionneuse du registre des instances à la fermeture."""
        try:
            ImageViewerWidget._instances.remove(self)
        except ValueError:
            pass
        super().closeEvent(event)
