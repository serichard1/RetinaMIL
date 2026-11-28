from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QFrame, QLabel, QPushButton, QSplitter
from PySide6.QtCore import Qt, Signal

from ..core.i18n import tr
from ..components.drop_zones import GalleryDropZone, SingleImageDropZone
from ..styles.colors import C
from ..styles.fonts import F


class Interface(QWidget):
    fundus_ready_changed = Signal(bool)
    gallery_ready_changed = Signal(bool)
    attention_toggled = Signal(bool)

    def __init__(self, parent=None):
        """Vue "Données": zones de dépôt du fond d'oeil et du dossier OCT."""
        super().__init__(parent)
        self._build()

    def _build(self):
        """Construit l'en-tête et le splitter vertical contenant les deux zones de dépôt."""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setStyleSheet(f"""
            QFrame {{
                background: {C.BG_PANEL};
            }}
        """)
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(16, 14, 16, 14)
        header_layout.setSpacing(4)

        section_label = QLabel(tr("DONNÉES"))
        section_label.setFont(F.SMALL)
        section_label.setStyleSheet(f"color: {C.CYAN}; letter-spacing: 2px;")

        title = QLabel(tr("Images à analyser"))
        title.setFont(F.TITLE)
        title.setStyleSheet(f"color: {C.TXT_HI};")

        self.attention_btn = QPushButton(tr("◐  Carte d'attention"))
        self.attention_btn.setCheckable(True)
        self.attention_btn.setChecked(True)
        self.attention_btn.setFont(F.SMALL)
        self.attention_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.attention_btn.setToolTip(
            tr("Afficher / masquer la contribution de chaque zone à la prédiction du signe sélectionné "
               "(bleu = en faveur de sa présence, jaune = en défaveur)")
        )
        self.attention_btn.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                color: {C.TXT_LO};
                border: 1px solid {C.BORDER};
                border-radius: 5px;
                padding: 3px 10px;
            }}
            QPushButton:checked {{
                color: {C.CYAN};
                border-color: {C.CYAN};
            }}
        """)
        self.attention_btn.toggled.connect(self.attention_toggled.emit)

        title_row = QHBoxLayout()
        title_row.addWidget(title)
        title_row.addStretch()
        title_row.addWidget(self.attention_btn)

        header_layout.addWidget(section_label)
        header_layout.addLayout(title_row)
        root.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setStyleSheet(f"""
            QSplitter::handle {{
                background: {C.BORDER};
                height: 1px;
            }}
        """)

        fundus_w = QWidget()
        fundus_w.setStyleSheet(f"background: {C.BG_DEEP};")
        fundus_layout = QVBoxLayout(fundus_w)
        fundus_layout.setContentsMargins(12, 10, 12, 6)
        fundus_layout.setSpacing(6)

        fundus_title = _SectionLabel(tr("Fond d'oeil"))
        self.fundus_drop = SingleImageDropZone()
        self.fundus_drop.image_changed.connect(self._on_fundus_changed)

        fundus_layout.addWidget(fundus_title)
        fundus_layout.addWidget(self.fundus_drop, stretch=1)

        gallery_w = QWidget()
        gallery_w.setStyleSheet(f"background: {C.BG_DEEP};")
        gallery_layout = QVBoxLayout(gallery_w)
        gallery_layout.setContentsMargins(12, 6, 12, 10)
        gallery_layout.setSpacing(6)

        gallery_title = _SectionLabel(tr("OCT: B-scans"))
        self.gallery_drop = GalleryDropZone()
        self.gallery_drop.images_changed.connect(self._on_gallery_changed)

        gallery_layout.addWidget(gallery_title)
        gallery_layout.addWidget(self.gallery_drop, stretch=1)

        splitter.addWidget(fundus_w)
        splitter.addWidget(gallery_w)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        root.addWidget(splitter, stretch=1)

    def _on_fundus_changed(self, path):
        """Relaye le chargement/retrait du fond d'oeil via `fundus_ready_changed`."""
        self.fundus_ready_changed.emit(bool(path))

    def _on_gallery_changed(self, images):
        """Relaye l'état de la galerie: prête dès qu'au moins une coupe est chargée."""
        self.gallery_ready_changed.emit(bool(images))

    def reset(self):
        """Réinitialise les deux zones de dépôt."""
        self.fundus_drop.reset()
        self.gallery_drop.reset()


class _SectionLabel(QLabel):
    def __init__(self, text, parent=None):
        """Titre de section en majuscules avec soulignement fin."""
        super().__init__(text.upper(), parent)
        self.setFont(F.BADGE)
        self.setStyleSheet(f"""
            color: {C.TXT_MID};
            letter-spacing: 1px;
            padding-bottom: 2px;
            border-bottom: 1px solid {C.BORDER};
        """)
