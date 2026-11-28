from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
    QLabel,
)
from PySide6.QtGui import QColor

from ..core.i18n import tr
from ..styles.theme import GLOBAL_QSS
from ..styles.colors import C
from ..styles.fonts import F

from ..components.image_viewer import ImageViewerWidget


class DetachedViewerWindow(QMainWindow):
    def __init__(self, images, index=0, parent=None, image_kinds=None, cell_colors=None):
        """Fenêtre indépendante de visualisation avec navigation entre images et bascule de grille."""
        super().__init__(parent)
        self.setWindowTitle(tr("Visionneuse"))
        if isinstance(images, (list, tuple)):
            self._images = list(images)
        else:
            self._images = [images]
        self._index = max(0, min(len(self._images) - 1, index))

        if image_kinds:
            self._image_kinds = list(image_kinds)
        else:
            self._image_kinds = []

        if cell_colors:
            self._cell_colors = [dict(colors) for colors in cell_colors]
        else:
            self._cell_colors = []

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        # Visionneuse principale.
        self.viewer = ImageViewerWidget(grid_sync_group="detached")
        # Appliquer le thème de l'application à cette fenêtre détachée.
        try:
            self.setStyleSheet(GLOBAL_QSS)
        except Exception:
            pass
        root.addWidget(self.viewer, stretch=1)

        # Barre de contrôle.
        ctrl = QHBoxLayout()
        self._prev = QPushButton("◀")
        self._next = QPushButton("▶")
        self._eye = QPushButton("👁")
        self._eye.setToolTip(tr("Afficher / masquer la grille"))
        self._attention = QPushButton("◐")
        self._attention.setCheckable(True)
        self._attention.setChecked(True)
        self._attention.setToolTip(tr("Afficher / masquer la carte d'attention"))
        self._attention.setStyleSheet(f"QPushButton:checked {{ color: {C.CYAN}; border: 1px solid {C.CYAN}; }}")
        self._label = QLabel()
        for b in (self._prev, self._next, self._eye, self._attention):
            b.setFixedSize(36, 28)

        # Harmoniser les boutons et le libellé avec l'application.
        try:
            for btn in (self._prev, self._next, self._eye, self._attention):
                btn.setFont(F.LABEL)
            self._label.setFont(F.SMALL)
            self._label.setStyleSheet(f"color: {C.TXT_MID};")
        except Exception:
            pass

        self._prev.clicked.connect(lambda: self._move(-1))
        self._next.clicked.connect(lambda: self._move(1))
        self._eye.clicked.connect(self._toggle_grid)
        self._attention.toggled.connect(lambda _: self._show_current())

        ctrl.addWidget(self._prev)
        ctrl.addWidget(self._next)
        ctrl.addStretch()
        ctrl.addWidget(self._label)
        ctrl.addStretch()
        ctrl.addWidget(self._attention)
        ctrl.addWidget(self._eye)
        root.addLayout(ctrl)

        self._show_current()

    def _show_current(self):
        """Affiche l'image courante avec son type (fundus/oct) et ses couleurs de cellules."""
        if not self._images:
            return
        path = self._images[self._index]
        if self._index < len(self._image_kinds):
            image_kind = self._image_kinds[self._index]
        elif self._index == 0:
            image_kind = "fundus"
        else:
            image_kind = "oct"
        self.viewer.set_image(path, image_kind=image_kind)
        if self._attention.isChecked() and self._index < len(self._cell_colors):
            self.viewer.set_grid_cell_colors(self._cell_colors[self._index])
        else:
            self.viewer.set_grid_cell_colors({})
        self._label.setText(f"{self._index+1}/{len(self._images)}")

    def _move(self, step):
        """Passe à l'image précédente/suivante (parcours circulaire)."""
        if not self._images:
            return
        self._index = (self._index + step) % len(self._images)
        self._show_current()

    def _toggle_grid(self):
        """Affiche/masque la grille de la visionneuse."""
        self.viewer.toggle_grid()
