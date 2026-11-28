from pathlib import Path

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QScrollArea,
    QFrame,
    QPushButton,
    QSizePolicy,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap, QDragEnterEvent, QDropEvent
from PySide6.QtGui import QColor

from ..core.i18n import tr
from ..core.image_services import IMAGE_EXTS, resolve_images_from_path
from ..styles.colors import C
from ..styles.fonts import F
from .image_viewer import ImageViewerWidget


def _patch_oct_blue():
    return QColor(96, 168, 255, 120)

def _to_qcolor(color):
    """Conversion vers un QColor."""
    if isinstance(color, QColor):
        return QColor(color)
    if isinstance(color, tuple):
        if len(color) == 3:
            return QColor(*color)
        if len(color) == 4:
            return QColor(*color)
    return QColor(color)

class ImageCard(QFrame):
    THUMB_W = 200
    THUMB_H = 100
    clicked = Signal(int)
    contextRequested = Signal(int, object)

    def __init__(self, image_path, index, parent=None):
        """Initialise une vignette cliquable pour une image de la galerie OCT."""
        super().__init__(parent)
        self.image_path = image_path
        self.index = index
        self._build()

    def _build(self):
        """Construit la vignette: miniature, badge d'index et nom de fichier tronqué."""
        self.setFixedSize(self.THUMB_W + 8, self.THUMB_H + 28)
        self.setObjectName("ImageCard")
        self.setStyleSheet(f"""
            #ImageCard {{
                background: {C.BG_CARD};
                border: 1px solid {C.BORDER};
                border-radius: 6px;
            }}
            #ImageCard:hover {{
                background: {C.BG_HOVER};
                border: 1px solid {C.BORDER_ACC};
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        thumb = QLabel()
        thumb.setFixedSize(self.THUMB_W, self.THUMB_H)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setStyleSheet(f"background: {C.BG_DEEP}; border-radius: 4px;")

        pixmap = QPixmap(self.image_path)
        if not pixmap.isNull():
            thumb.setPixmap(
                pixmap.scaled(
                    self.THUMB_W,
                    self.THUMB_H,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            thumb.setText("⚠")
        layout.addWidget(thumb)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        badge = QLabel(f"{self.index:02d}")
        badge.setFixedSize(22, 15)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFont(F.BADGE)
        badge.setStyleSheet(f"""
            background: {C.CYAN_DIM}; color: {C.BG_DEEP};
            border-radius: 3px;
        """)

        name = QLabel()
        name.setFont(F.SMALL)
        name.setStyleSheet(f"color: {C.TXT_LO};")
        name.setText(
            name.fontMetrics().elidedText(
                Path(self.image_path).name,
                Qt.TextElideMode.ElideMiddle,
                self.THUMB_W - 32,
            )
        )

        row.addWidget(badge)
        row.addWidget(name)
        row.addStretch()
        layout.addLayout(row)

    def mousePressEvent(self, event):
        """Mémorise le bouton pressé sans déclencher la sélection tout de suite."""
        self._pressed_button = event.button()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        """Émet le signal `clicked` uniquement sur un relâchement du clic gauche."""
        if (
            event.button() == Qt.MouseButton.LeftButton
            and getattr(self, "_pressed_button", None) == Qt.MouseButton.LeftButton
        ):
            self.clicked.emit(self.index - 1)
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        """Relaye le clic droit au parent via le signal `contextRequested` (ouverture en fenêtre détachée)."""
        try:
            self.contextRequested.emit(self.index - 1, event.globalPos())
        except Exception:
            pass
        super().contextMenuEvent(event)


class GalleryDropZone(QWidget):
    images_changed = Signal(list)

    COLS = 4
    MODEL_SLICES = 18  # nbr coupes vues par RetinaMIL OCT

    def __init__(self, parent=None):
        """Initialise la zone de dépôt du dossier OCT (galerie de vignettes + visionneuse intégrée)."""
        super().__init__(parent)
        self._images = []
        self._patch_colors = {}
        # Appelé avec le chemin déposé fourni par la fenêtre principale, et aussi on vérifie que les imgs qui sont chargées provennent d'un seul examen (ci-ref MainWindow.import_cfp / import_oct).
        self.import_hook = None
        self.open_viewer_hook = None
        self._build()
        self.setAcceptDrops(True)

    def _build(self):
        """Construit l'interface: zone de dépôt, barre de statut, grille de vignettes et visionneuse."""
        self.setStyleSheet("background: transparent;")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.hint = _DropHint(tr("Déposez le dossier OCT ici\n(img_0.tiff, img_1.tiff, ...)"))
        root.addWidget(self.hint)

        status_row = QHBoxLayout()
        self.status_lbl = QLabel()
        self.status_lbl.setFont(F.LABEL_B)
        self.status_lbl.hide()

        self.reset_btn = _GhostButton(tr("↺  Réinitialiser"))
        self.reset_btn.hide()
        self.reset_btn.clicked.connect(self.reset)
        self.detach_btn = _GhostButton(tr("⧉  Fenêtre détachée"))
        self.detach_btn.setToolTip(tr("Ouvrir dans une fenêtre séparée (déplaçable sur un second écran)"))
        self.detach_btn.hide()

        status_row.addWidget(self.status_lbl)
        status_row.addStretch()
        status_row.addWidget(self.detach_btn)
        status_row.addWidget(self.reset_btn)
        root.addLayout(status_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
        )

        self._grid_w = QWidget()
        self._grid_w.setStyleSheet("background: transparent;")
        self._grid = QGridLayout(self._grid_w)
        self._grid.setSpacing(6)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self._grid_w)
        self.scroll.hide()
        root.addWidget(self.scroll, stretch=1)

        # Visionneuse intégrée pour naviguer image par image.
        self._viewer = QFrame()
        self._viewer.setStyleSheet(f"background: {C.BG_CARD}; border-radius: 8px;")
        self._viewer.hide()
        v_layout = QVBoxLayout(self._viewer)
        v_layout.setContentsMargins(8, 8, 8, 8)
        v_layout.setSpacing(6)

        # Barre supérieure avec l'indice courant et la fermeture.
        top = QHBoxLayout()
        self._viewer_idx_lbl = QLabel("")
        self._viewer_idx_lbl.setFont(F.SMALL)
        self._viewer_idx_lbl.setStyleSheet(f"color: {C.TXT_MID};")
        top.addWidget(self._viewer_idx_lbl)
        top.addStretch()
        self._close_btn = QPushButton("✕")
        self._close_btn.setFixedSize(28, 28)
        self._close_btn.clicked.connect(self._hide_viewer)
        top.addWidget(self._close_btn)
        v_layout.addLayout(top)

        # Visionneuse d'image dédiée au focus OCT.
        self._viewer_img = ImageViewerWidget()
        self._viewer_img.setStyleSheet("background: transparent;")
        self._viewer_img.setMinimumSize(200, 200)
        v_layout.addWidget(self._viewer_img, stretch=1)

        # Navigation entre les coupes.
        nav = QHBoxLayout()
        self._prev_btn = QPushButton("‹")
        self._next_btn = QPushButton("›")
        for b in (self._prev_btn, self._next_btn):
            b.setFixedSize(36, 36)
        self._prev_btn.clicked.connect(lambda: self._viewer_move(-1))
        self._next_btn.clicked.connect(lambda: self._viewer_move(1))
        nav.addStretch()
        nav.addWidget(self._prev_btn)
        nav.addSpacing(8)
        nav.addWidget(self._next_btn)
        nav.addStretch()
        v_layout.addLayout(nav)

        root.addWidget(self._viewer, stretch=1)

        self._viewer_index = None
        # Fenêtre détachée: sur la coupe affichée dans la visionneuse intégrée, sinon la première.
        self.detach_btn.clicked.connect(lambda: self._on_card_context(self._viewer_index or 0, None))

    def dragEnterEvent(self, event):
        """Accepte le glisser-déposer d'URLs locales et active le style de survol."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.hint.set_hover(True)

    def dragLeaveEvent(self, event):
        """Désactive le style de survol quand le glisser quitte la zone."""
        self.hint.set_hover(False)

    def _on_card_context(self, index, global_pos):
        # Déléguer l'ouverture de la fenêtre détachée au parent.
        """Ouvre la fenêtre détachée sur la coupe cliquée (clic droit), via le hook fourni par le parent."""
        try:
            _ = self._images[index]
        except Exception:
            return
        if not self.open_viewer_hook:
            return

        image_kinds = ["oct"] * len(self._images)
        cell_colors = [
            dict(self._patch_colors.get(gallery_index, {}))
            for gallery_index in range(len(self._images))
        ]
        try:
            self.open_viewer_hook(list(self._images), index, image_kinds, cell_colors)
        except Exception:
            return

    def dropEvent(self, event):
        """Traite le dépôt d'un dossier/fichier après confirmation éventuelle du hook d'import."""
        self.hint.set_hover(False)
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if self.import_hook:
                self.import_hook(path)
            else:
                self._process(path)

    def _process(self, path):
        """Résout les images du chemin déposé et les affiche si au moins une est exploitable."""
        images = resolve_images_from_path(path)
        if images:
            self._show(images)

    def _show(self, images):
        """Affiche la galerie de vignettes pour la liste d'images donnée et émet `images_changed`."""
        self._clear_grid()
        self._images = images
        self._patch_colors = {}

        for index, path in enumerate(images):
            card = ImageCard(path, index + 1)
            card.clicked.connect(self._on_card_clicked)
            card.contextRequested.connect(self._on_card_context)
            self._grid.addWidget(card, index // self.COLS, index % self.COLS)

        self.hint.hide()
        self.scroll.show()
        self._update_status(len(images))
        self.images_changed.emit(images)

    def _on_card_clicked(self, index):
        # Ouvrir la visionneuse sur l'index demandé.
        """Ouvre la visionneuse intégrée sur la vignette cliquée."""
        if index < 0 or index >= len(self._images):
            return
        self._show_viewer(index)

    def _show_viewer(self, index):
        """Bascule de la grille vers la visionneuse intégrée à l'index demandé."""
        self._viewer_index = index
        self.scroll.hide()
        self._viewer.show()
        self._display_viewer_image()

    def _hide_viewer(self):
        """Ferme la visionneuse intégrée et réaffiche la grille de vignettes."""
        self._viewer_index = None
        self._viewer.hide()
        self.scroll.show()

    def _viewer_move(self, step):
        """Navigue vers la coupe précédente/suivante (parcours circulaire)."""
        if self._viewer_index is None:
            return
        new = (self._viewer_index + step) % len(self._images)
        self._viewer_index = new
        self._display_viewer_image()

    def _display_viewer_image(self):
        """Affiche la coupe courante dans la visionneuse avec ses couleurs de cellules."""
        if self._viewer_index is None:
            return
        path = self._images[self._viewer_index]
        # Mettre à jour le libellé d'index.
        try:
            total = len(self._images)
            self._viewer_idx_lbl.setText(f"OCT {self._viewer_index+1}/{total}")
        except Exception:
            pass

        try:
            self._viewer_img.set_image(path, image_kind="oct")
            self._viewer_img.set_grid_cell_colors(
                self._patch_colors.get(self._viewer_index, {})
            )
            # S'assurer que l'image tient correctement dans la visionneuse.
            try:
                self._viewer_img.reset_view()
            except Exception:
                pass
        except Exception:
            # Repli sur un affichage minimal si la visionneuse échoue.
            pix = QPixmap(path)
            if pix.isNull():
                return
            try:
                self._viewer_img.set_image(path, image_kind="oct")
            except Exception:
                pass

    def resizeEvent(self, event):
        """Recalibre l'image affichée quand la zone est redimensionnée."""
        super().resizeEvent(event)
        # Recalibrer l'image affichée quand la zone est redimensionnée.
        try:
            if self._viewer.isVisible():
                self._viewer_img.reset_view()
        except Exception:
            pass

    def _clear_grid(self):
        """Supprime toutes les vignettes de la grille."""
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _update_status(self, count):
        """Met à jour le badge de statut"""
        ok = count >= self.MODEL_SLICES
        if ok:
            color = C.NEG
            icon = "✓"
        else:
            color = C.WARN
            icon = "⚠"
        if self._images:
            folder = Path(self._images[0]).parent.name
        else:
            folder = ""
        message = f"{icon}  " + tr("{folder}: {n} coupe(s), {m} analysée(s)").format(
            folder=folder, n=count, m=min(count, self.MODEL_SLICES)
        )
        if not ok:
            message += tr(" (coupes centrales dupliquées)")
        self.status_lbl.setText(message)
        self.status_lbl.setStyleSheet(f"""
            color: {color};
            background: transparent;
            border: 1px solid {color};
            border-radius: 5px;
            padding: 3px 8px;
        """)
        self.status_lbl.show()
        self.reset_btn.show()
        self.detach_btn.show()

    def reset(self):
        """Vide la galerie et revient à l'état initial (zone de dépôt visible)."""
        self._clear_grid()
        self._images = []
        self._patch_colors = {}
        self.hint.show()
        self.scroll.hide()
        self.status_lbl.hide()
        self.reset_btn.hide()
        self.detach_btn.hide()
        self.hint.set_hover(False)
        self.images_changed.emit([])

    @property
    def images(self):
        """Copie de la liste des chemins d'images chargées."""
        return list(self._images)

    @property
    def grid_cell_colors(self):
        """Copie des couleurs de cellules par index de coupe OCT."""
        return {index: dict(colors) for index, colors in self._patch_colors.items()}

    def set_patch_selections(self, patch_selections, patch_colors=None):
        """Applique les cellules à surligner (et leurs couleurs) sur chaque coupe OCT ; couleur par défaut si non fournie."""
        if patch_colors is not None:
            self._patch_colors = {}
            for index, coords in enumerate(patch_selections):
                if index < len(patch_colors):
                    color_map = patch_colors[index]
                else:
                    color_map = {}
                if color_map:
                    self._patch_colors[index] = {
                        coord: _to_qcolor(color) for coord, color in color_map.items()
                    }
                elif coords:
                    self._patch_colors[index] = {
                        coord: _patch_oct_blue() for coord in coords
                    }
        else:
            self._patch_colors = {
                index: {coord: _patch_oct_blue() for coord in coords}
                for index, coords in enumerate(patch_selections)
                if coords
            }
        if self._viewer_index is not None:
            self._display_viewer_image()

    @property
    def is_ready(self):
        """Vrai si au moins une coupe OCT est chargée."""
        return bool(self._images)


class SingleImageDropZone(QWidget):
    image_changed = Signal(str)
    about_to_reset = Signal(str)

    def __init__(self, parent=None):
        """Initialise la zone de dépôt du fond d'oeil (image unique)."""
        super().__init__(parent)
        self._path = None
        self._grid_cell_colors = {}
        self.import_hook = None
        self.open_viewer_hook = None
        self.setAcceptDrops(True)
        self._build()

    def _build(self):
        """Construit l'interface: visionneuse, étiquette de dépôt et barre de statut."""
        self.setStyleSheet("background: transparent;")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self._viewer = ImageViewerWidget()
        self._viewer.setMinimumHeight(80)
        self._viewer.hide()
        root.addWidget(self._viewer, stretch=1)

        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img_lbl.setMinimumHeight(80)
        root.addWidget(self._img_lbl, stretch=1)

        status_row = QHBoxLayout()
        self.status_lbl = QLabel()
        self.status_lbl.setFont(F.LABEL_B)
        self.status_lbl.hide()

        self.reset_btn = _GhostButton(tr("↺  Réinitialiser"))
        self.reset_btn.hide()
        self.reset_btn.clicked.connect(self.reset)
        self.detach_btn = _GhostButton(tr("⧉  Fenêtre détachée"))
        self.detach_btn.setToolTip(tr("Ouvrir dans une fenêtre séparée (déplaçable sur un second écran)"))
        self.detach_btn.hide()

        status_row.addWidget(self.status_lbl)
        status_row.addStretch()
        status_row.addWidget(self.detach_btn)
        status_row.addWidget(self.reset_btn)
        root.addLayout(status_row)

        self.detach_btn.clicked.connect(self._open_detached)
        self._set_empty()

    def _set_empty(self):
        """Revient à l'état vide: aucune image, invite de dépôt visible."""
        self._path = None
        self._grid_cell_colors = {}
        try:
            self._viewer.clear_image()
        except Exception:
            pass
        self._viewer.hide()
        self._img_lbl.setText(tr("Déposez le fond d'oeil ici\n(.jpg / .png / .tif)"))
        self._img_lbl.setFont(F.LABEL)
        self._img_lbl.setStyleSheet(f"""
            QLabel {{
                background: {C.BG_CARD};
                border: 2px dashed {C.BORDER};
                border-radius: 12px;
                color: {C.TXT_LO};
            }}
        """)
        self._img_lbl.show()
        self.status_lbl.hide()
        self.reset_btn.hide()
        self.detach_btn.hide()

    def _set_hover(self, on):
        """Applique/retire le style de survol pendant un glisser-déposer."""
        if on:
            background = "rgba(61,214,200,0.08)"
            border = C.CYAN
        else:
            background = C.BG_CARD
            border = C.BORDER
        self._img_lbl.setStyleSheet(f"""
            QLabel {{
                background: {background};
                border: 2px dashed {border};
                border-radius: 12px;
                color: {C.TXT_MID};
            }}
        """)

    def _set_image(self, path):
        """Charge et affiche l'image de fond d'oeil, avec repli sur l'étiquette en cas d'échec de la visionneuse."""
        pixmap = QPixmap(path)
        if pixmap.isNull():
            return
        self._path = path
        self._grid_cell_colors = {}
        self._img_lbl.hide()
        self._viewer.show()
        try:
            self._viewer.set_image(path, image_kind="fundus")
            self._viewer.set_grid_cell_colors(self._grid_cell_colors)
        except Exception:
            # Repli sur l'étiquette si la visionneuse ne peut pas être utilisée.
            self._viewer.hide()
            self._img_lbl.show()
            return

        short_name = Path(path).name
        if len(short_name) > 30:
            short = short_name[:28] + "…"
        else:
            short = short_name
        loaded = tr("1 image chargée")
        self.status_lbl.setText(f"✓  {loaded}: {short}")
        self.status_lbl.setStyleSheet(f"""
            color: {C.NEG};
            background: transparent;
            border: 1px solid {C.NEG};
            border-radius: 5px;
            padding: 3px 8px;
        """)
        self.status_lbl.show()
        self.reset_btn.show()
        self.detach_btn.show()

    def _rescale(self):
        # La visionneuse gère elle-même le recalage.
        """Demande à la visionneuse de recadrer l'image (après redimensionnement)."""
        if self._viewer and self._viewer.isVisible():
            try:
                # Déclencher un recalage visuel.
                self._viewer.reset_view()
            except Exception:
                pass

    def resizeEvent(self, event):
        """Recadre l'image affichée quand le widget est redimensionné."""
        super().resizeEvent(event)
        self._rescale()

    def dragEnterEvent(self, event):
        """Accepte le glisser-déposer d'un fichier image local et active le style de survol."""
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            if Path(urls[0].toLocalFile()).suffix.lower() in IMAGE_EXTS:
                event.acceptProposedAction()
                self._set_hover(True)

    def dragLeaveEvent(self, event):
        """Désactive le style de survol quand le glisser quitte la zone."""
        self._set_hover(False)

    def dropEvent(self, event):
        """Charge l'image déposée après confirmation éventuelle du hook d'import, puis émet `image_changed`."""
        self._set_hover(False)
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if self.import_hook:
                self.import_hook(path)
            else:
                self._set_image(path)
                self.image_changed.emit(path)

    def contextMenuEvent(self, event):
        # Déléguer l'ouverture de la fenêtre détachée au parent.
        """Ouvre la fenêtre détachée sur le fond d'oeil (clic droit), via le hook fourni par le parent."""
        if self._path:
            event.accept()
        self._open_detached()

    def _open_detached(self):
        """Ouvre le fond d'oeil dans la fenêtre détachée (bouton ou clic droit), via le hook du parent."""
        try:
            if not self._path or not self.open_viewer_hook:
                return
            imgs = [self._path]
            image_kinds = ["fundus"]
            cell_colors = [dict(self._grid_cell_colors)]
            try:
                self.open_viewer_hook(imgs, 0, image_kinds, cell_colors)
            except Exception:
                pass
        except Exception:
            pass

    def _reset_internal(self, track_history):
        """Réinitialise la zone ; mémorise l'image retirée pour l'annulation si `track_history`."""
        if track_history and self._path:
            self.about_to_reset.emit(self._path)
        self._set_empty()
        self.image_changed.emit("")

    def reset(self):
        """Réinitialise la zone en mémorisant l'image pour l'annulation (Ctrl+Z)."""
        self._reset_internal(track_history=True)

    def reset_without_history(self):
        """Réinitialise la zone sans alimenter la pile d'annulation."""
        self._reset_internal(track_history=False)

    def restore_image(self, path):
        """Restaure une image précédemment retirée (annulation) ; retourne False si le fichier n'existe plus."""
        if not path:
            return False
        p = Path(path)
        if not p.exists() or not p.is_file():
            return False
        self._set_image(str(p))
        self.image_changed.emit(str(p))
        return True

    @property
    def grid_cell_colors(self):
        """Copie des couleurs de cellules appliquées au fond d'oeil."""
        return dict(self._grid_cell_colors)

    def set_patch_selections(self, patch_selections, patch_colors=None):
        """Applique les cellules à surligner (et leurs couleurs) sur le fond d'oeil ; couleur par défaut si non fournie."""
        if patch_colors is not None:
            self._grid_cell_colors = {
                coord: _to_qcolor(color) for coord, color in patch_colors.items()
            }
            if not self._grid_cell_colors:
                self._grid_cell_colors = {
                    coord: _patch_oct_blue() for coord in patch_selections
                }
        else:
            self._grid_cell_colors = {
                coord: _patch_oct_blue() for coord in patch_selections
            }
        if self._path:
            try:
                self._viewer.set_grid_cell_colors(self._grid_cell_colors)
            except Exception:
                pass

    @property
    def is_ready(self):
        """Vrai si un fond d'oeil est chargé."""
        return self._path is not None

    @property
    def image_path(self):
        """Chemin de l'image de fond d'oeil chargée, ou None."""
        return self._path


class _DropHint(QLabel):
    def __init__(self, text, parent=None):
        """Étiquette d'invite de dépôt (texte centré, cadre en pointillés)."""
        super().__init__(parent)
        self._text = text
        self.setMinimumHeight(80)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFont(F.LABEL)
        self.set_hover(False)

    def set_hover(self, on):
        """Met à jour le style (couleurs, bordure) selon l'état de survol du glisser-déposer."""
        if on:
            color = C.CYAN
            border = C.CYAN
            background = C.CYAN_GLOW
        else:
            color = C.TXT_LO
            border = C.BORDER
            background = C.BG_CARD
        self.setStyleSheet(f"""
            QLabel {{
                background: {background};
                border: 2px dashed {border};
                border-radius: 10px;
                color: {color};
            }}
        """)
        self.setText(self._text)


class _GhostButton(QPushButton):
    def __init__(self, text, parent=None):
        """Bouton discret (fond transparent, bordure fine) pour les actions secondaires."""
        super().__init__(text, parent)
        self.setFont(F.LABEL)
        self.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                color: {C.TXT_LO};
                border: 1px solid {C.BORDER};
                border-radius: 5px;
                padding: 3px 10px;
            }}
            QPushButton:hover {{
                color: {C.TXT_MID};
                border-color: rgba(255,255,255,0.2);
            }}
        """)
