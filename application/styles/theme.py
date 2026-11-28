from .colors import C

GLOBAL_QSS = f"""
QMainWindow, QWidget {{
    background: {C.BG_DEEP};
    color: {C.TXT_HI};
    font-family: 'Courier New', monospace;
}}
QMenuBar {{
    background: {C.BG_PANEL};
    color: {C.TXT_MID};
    border-bottom: 1px solid {C.BORDER};
    font-size: 11px;
    padding: 2px 4px;
    spacing: 4px;
}}
QMenuBar::item:selected {{
    background: {C.CYAN_GLOW};
    color: {C.CYAN};
    border-radius: 4px;
}}
QMenu {{
    background: {C.BG_CARD};
    color: {C.TXT_HI};
    border: 1px solid {C.BORDER_ACC};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{ padding: 5px 20px 5px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {C.CYAN_GLOW}; color: {C.CYAN}; }}
QMenu::separator {{ height: 1px; background: {C.BORDER}; margin: 4px 8px; }}
QScrollBar:vertical {{
    background: transparent; width: 4px;
}}
QScrollBar::handle:vertical {{
    background: {C.CYAN_DIM}; border-radius: 2px; min-height: 20px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QStatusBar {{
    background: {C.BG_PANEL};
    color: {C.TXT_LO};
    border-top: 1px solid {C.BORDER};
    font-size: 10px;
    font-family: 'Courier New';
}}
"""
