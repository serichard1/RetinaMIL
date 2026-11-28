from PySide6.QtWidgets import QWidget, QSizePolicy
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QFontMetrics
from PySide6.QtCore import Qt, QRect

from ..core.i18n import tr
from ..core.result_catalog import UNCERTAIN_MARGIN
from ..styles.colors import C


class ProbabilityBar(QWidget):
    EDGE_RATIO = 0.07
    YELLOW_RATIO = 0.075
    UNK_MARGIN = UNCERTAIN_MARGIN  # on peut pas trancher = zone jaune = on affiche explicitement "incertain" 
    BAR_H = 14
    RADIUS = 4
    LABEL_H = 15
    IND_W = 2
    PRED_W = 10

    def __init__(
        self,
        prob=0.5,
        threshold=0.5,
        low_threshold=None,
        high_threshold=None,
        parent=None,
    ):
        """Barre de probabilité avec seuil de décision et zones de confiance colorées."""
        super().__init__(parent)
        self._prob = max(0.0, min(1.0, prob))
        self._threshold = max(0.0, min(1.0, threshold))
        self._low_threshold = low_threshold
        self._high_threshold = high_threshold
        h = self.LABEL_H + self.BAR_H + self.LABEL_H + 8
        self.setFixedHeight(h)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    @property
    def prob(self):
        """Probabilité affichée (0..1)."""
        return self._prob

    @prob.setter
    def prob(self, v):
        """Met à jour la probabilité (bornée à [0, 1]) et redessine."""
        self._prob = max(0.0, min(1.0, v))
        self.update()

    @property
    def threshold(self):
        """Seuil de décision affiché (0..1)."""
        return self._threshold

    @threshold.setter
    def threshold(self, v):
        """Met à jour le seuil (borné à [0, 1]) et redessine."""
        self._threshold = max(0.0, min(1.0, v))
        self.update()

    @property
    def low_threshold(self):
        """Borne basse de la zone de confiance, ou None."""
        return self._low_threshold

    @low_threshold.setter
    def low_threshold(self, v):
        """Met à jour la borne basse (bornée à [0, 1]) et redessine."""
        if v is None:
            self._low_threshold = None
        else:
            self._low_threshold = max(0.0, min(1.0, v))
        self.update()

    @property
    def high_threshold(self):
        """Borne haute de la zone de confiance, ou None."""
        return self._high_threshold

    @high_threshold.setter
    def high_threshold(self, v):
        """Met à jour la borne haute (bornée à [0, 1]) et redessine."""
        if v is None:
            self._high_threshold = None
        else:
            self._high_threshold = max(0.0, min(1.0, v))
        self.update()

    def _segments(self, w, threshold_x):
        """Calcule les segments colorés de la barre (vert/jaune/rouge) autour du seuil."""
        e = max(4, int(w * self.EDGE_RATIO))
        if self._low_threshold is None:
            low_x = e
        else:
            low_x = int(self._low_threshold * w)
        if self._high_threshold is None:
            high_x = w - e
        else:
            high_x = int(self._high_threshold * w)
        yellow_left = max(threshold_x - int(w * self.UNK_MARGIN), e)
        yellow_right = min(threshold_x + int(w * self.UNK_MARGIN), w - e)
        low_x = max(0, min(low_x, yellow_left))
        high_x = max(yellow_right, min(high_x, w))
        return [
            (QColor(C.BAR_G_DARK), 0, low_x),
            (QColor(C.BAR_G_MID), low_x, max(0, yellow_left - low_x)),
            (QColor(C.BAR_YELLOW), yellow_left, max(0, yellow_right - yellow_left)),
            (QColor(C.BAR_R_MID), yellow_right, max(0, high_x - yellow_right)),
            (QColor(C.BAR_R_DARK), high_x, max(0, w - high_x)),
        ]

    def paintEvent(self, _event):
        """Dessine la barre segmentée puis les indicateurs de seuil et de prédiction."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width = self.width()

        bar_top_y = self.LABEL_H + 2
        bar_bottom_y = bar_top_y + self.BAR_H
        threshold_x = int(self._threshold * width)
        prediction_x = int(self._prob * width)

        painter.setPen(Qt.NoPen)
        for color, start_x, segment_width in self._segments(width, threshold_x):
            if segment_width <= 0:
                continue
            painter.setBrush(color)
            painter.drawRect(QRect(start_x, bar_top_y, segment_width, self.BAR_H))

        if prediction_x >= threshold_x:
            prediction_side = "right"
            threshold_side = "left"
        else:
            prediction_side = "left"
            threshold_side = "right"
        self._draw_indicator(
            painter,
            threshold_x,
            bar_top_y,
            bar_bottom_y,
            color=QColor("white"),
            text_color=QColor("white"),
            top_lbl=tr("seuil"),
            bot_lbl=f"{self._threshold:.2f}",
            side=threshold_side,
            dashed=True,
        )

        self._draw_indicator(
            painter,
            prediction_x,
            bar_top_y,
            bar_bottom_y,
            color=QColor("black"),
            text_color=QColor("white"),
            top_lbl=tr("préd."),
            bot_lbl=f"{self._prob:.2f}",
            side=prediction_side,
        )
        painter.end()

    def _draw_indicator(
        self,
        painter,
        x,
        bar_top_y,
        bar_bottom_y,
        color,
        text_color,
        top_lbl,
        bot_lbl,
        side,
        dashed=False,
    ):
        """Dessine un indicateur vertical (ligne pointillée ou rectangle) avec ses libellés haut/bas,
        du côté `side` de l'indicateur, ou de l'autre côté s'il n'y a pas la place."""
        font = QFont("Courier New", 7, QFont.Bold)
        fm = QFontMetrics(font)
        margin = max(8, self.PRED_W // 2 + 4)

        if dashed:
            line_style = Qt.DashLine
        else:
            line_style = Qt.SolidLine
        pen = QPen(color, self.IND_W, line_style)
        if dashed:
            pen.setDashPattern([3, 3])
        painter.setPen(pen)
        if dashed:
            painter.drawLine(x, 0, x, self.height())
        else:
            half_w = self.PRED_W // 2
            rect_x = max(0, x - half_w)
            rect_w = min(self.PRED_W, self.width() - rect_x)
            painter.setBrush(QColor("white"))
            painter.drawRect(QRect(rect_x, 0, rect_w, self.height()))

        if not dashed:
            painter.setBrush(Qt.NoBrush)

        painter.setFont(font)
        painter.setPen(text_color)
        if dashed:
            extra_gap = 0
        else:
            extra_gap = max(6, self.PRED_W // 2 + 2)
        for label, base_y in [
            (top_lbl, bar_top_y - 6),
            (bot_lbl, bar_bottom_y + fm.ascent() + 1),
        ]:
            if base_y <= bar_top_y:
                y_offset = base_y - extra_gap
            else:
                y_offset = base_y + extra_gap
            y_offset = max(fm.ascent(), min(self.height() - fm.descent(), y_offset))  # reste dans le widget
            label_width = fm.horizontalAdvance(label)
            right = x + margin
            left = x - margin - label_width
            if side == "right":
                if right + label_width <= self.width():
                    label_x = right
                else:
                    label_x = left
            else:
                if left >= 0:
                    label_x = left
                else:
                    label_x = right

            label_x = max(0, min(self.width() - label_width, label_x))
            painter.drawText(label_x, y_offset, label)
