from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
)
from PySide6.QtCore import Qt

from ..core.i18n import tr
from ..styles.colors import C
from ..styles.fonts import F


class HomePage(QWidget):
    def __init__(self, start_callback, open_callback, parent=None):
        """Page d'accueil: logo, titre et carte d'actions (nouveau projet / ouvrir)."""
        super().__init__(parent)
        self.setStyleSheet(f"background: {C.BG_DEEP};")
        self._build(start_callback, open_callback)

    def _build(self, start_cb, open_cb):
        """Construit la page: logo, titres, boutons d'action et pied de page de version."""
        root = QVBoxLayout(self)
        root.addStretch(2)

        logo = QLabel("◎")
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet(f"color: {C.CYAN}; font-size: 42px;")
        root.addWidget(logo)

        title = QLabel("RetinaMIL interface")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(F.TITLE)
        title.setStyleSheet(f"color: {C.TXT_HI}; letter-spacing: 4px;")
        root.addWidget(title)

        root.addSpacing(32)

        card = QFrame()
        card.setFixedWidth(320)
        card.setStyleSheet(f"""
            QFrame {{
                background: {C.BG_CARD};
                border: 1px solid {C.BORDER_ACC};
                border-radius: 12px;
            }}
        """)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 20, 24, 20)
        card_layout.setSpacing(10)

        btn_new = _ActionButton(tr("Nouveau projet"), primary=True)
        btn_open = _ActionButton(tr("Charger un projet existant"), primary=False)

        btn_new.clicked.connect(start_cb)
        btn_open.clicked.connect(open_cb)

        card_layout.addWidget(btn_new)
        card_layout.addWidget(btn_open)

        centered = QHBoxLayout()
        centered.addStretch()
        centered.addWidget(card)
        centered.addStretch()
        root.addLayout(centered)

        root.addStretch(3)

        footer = QLabel("v1.0")
        footer.setAlignment(Qt.AlignCenter)
        footer.setFont(F.SMALL)
        footer.setStyleSheet(f"color: {C.TXT_LO}; padding-bottom: 10px;")
        root.addWidget(footer)


class _ActionButton(QPushButton):
    def __init__(self, text, primary, parent=None):
        """Bouton d'action de la page d'accueil, en variante primaire (dégradé) ou secondaire (contour)."""
        super().__init__(text, parent)
        self.setMinimumHeight(38)
        self.setFont(F.LABEL_B)
        if primary:
            self.setStyleSheet(f"""
                QPushButton {{
                    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                        stop:0 {C.CYAN_DIM}, stop:1 #1a5450);
                    color: {C.BG_DEEP};
                    border: none;
                    border-radius: 7px;
                }}
                QPushButton:hover {{
                    background: {C.CYAN};
                    color: {C.BG_DEEP};
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QPushButton {{
                    background: transparent;
                    color: {C.TXT_MID};
                    border: 1px solid {C.BORDER};
                    border-radius: 7px;
                }}
                QPushButton:hover {{
                    color: {C.TXT_HI};
                    border-color: rgba(255,255,255,0.2);
                }}
            """)
