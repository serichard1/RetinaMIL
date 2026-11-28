from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QBrush, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem

class OverlayGrid:
    # on "remappe" la grille dans le bon canvas (de l'image
    # d'origine).

    def __init__(self, rows, cols, cell_w, cell_h, target_w, target_h,
                 resize_mode="stretch", name=""):
        self.rows = rows
        self.cols = cols
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.target_w = target_w
        self.target_h = target_h
        self.resize_mode = resize_mode  # "stretch" ou "fundus_canvas"
        self.name = name

    @property
    def logical_w(self):
        return self.cols * self.cell_w

    @property
    def logical_h(self):
        return self.rows * self.cell_h

    @classmethod
    def fundus(cls):
        """On considère une grille 12x12 pour le
          fond d'oeil (canvas 1536x1536, mode `fundus_canvas`)."""
        return cls(
            rows=12,
            cols=12,
            cell_w=128.0,
            cell_h=128.0,
            target_w=1536,
            target_h=1536,
            resize_mode="fundus_canvas",
            name="fundus",
        )

    @classmethod
    def oct(cls):
        """pour oct on considère grille 4x4 (padding if needed 
        puis redimensionnement, mode `stretch`)."""
        return cls(
            rows=4,
            cols=4,
            cell_w=128.0,
            cell_h=128.0,
            target_w=512,
            target_h=512,
            resize_mode="stretch",
            name="oct",
        )


class GridProjection:
    def __init__(self, grid, image_w, image_h, scene_rect, image_rect, x_positions, y_positions,
                 mask_rects=(), cell_rects=(), content_rect=None):
        self.grid = grid
        self.image_w = image_w
        self.image_h = image_h
        self.scene_rect = scene_rect
        self.image_rect = image_rect
        self.x_positions = x_positions
        self.y_positions = y_positions
        self.mask_rects = mask_rects
        self.cell_rects = cell_rects
        # on rajoute ça car en cas d'image de petite taille, notre pipeline habituel
        # de preprocess ajoute padding noir, donc ensuite on se retrouve avec des patch
        # activé en dehors de l'image...
        # les patches colorés sont limités à la zone visible.
        if content_rect is None:
            content_rect = QRectF()
        self.content_rect = content_rect


class GridProjectionCalculator:
    def project(self, grid, image_w, image_h):
        if image_w <= 0 or image_h <= 0:
            empty_rect = QRectF()
            return GridProjection(
                grid=grid,
                image_w=image_w,
                image_h=image_h,
                scene_rect=empty_rect,
                image_rect=empty_rect,
                x_positions=tuple(),
                y_positions=tuple(),
            )

        logical_w = max(1.0, grid.logical_w)
        logical_h = max(1.0, grid.logical_h)
        scale_x = grid.target_w / logical_w
        scale_y = grid.target_h / logical_h

        canvas_x = [index * grid.cell_w * scale_x for index in range(grid.cols + 1)]
        canvas_y = [index * grid.cell_h * scale_y for index in range(grid.rows + 1)]

        if grid.resize_mode == "stretch":
            # c'est pour les OCT = padding jusqu'à target size (le "PadIfNeeded" de pytorch), 
            # puis ici on redimensionne en target_w × target_h (sans garder les proportions des patches, 
            # tels que le modèle les traite.
            canvas_w = max(image_w, grid.target_w)
            canvas_h = max(image_h, grid.target_h)
            scene_rect = QRectF(0.0, 0.0, float(canvas_w), float(canvas_h))
            image_rect = QRectF(
                float((canvas_w - image_w) // 2),
                float((canvas_h - image_h) // 2),
                float(image_w),
                float(image_h),
            )
            x_positions = tuple(
                position * canvas_w / grid.target_w for position in canvas_x
            )
            y_positions = tuple(
                position * canvas_h / grid.target_h for position in canvas_y
            )
            content_rect = image_rect
            mask_rects = tuple(
                rect
                for rect in (
                    QRectF(0.0, 0.0, scene_rect.width(), image_rect.top()),
                    QRectF(0.0, image_rect.bottom(),
                           scene_rect.width(), scene_rect.height() - image_rect.bottom()),
                    QRectF(0.0, 0.0, image_rect.left(), scene_rect.height()),
                    QRectF(image_rect.right(), 0.0,
                           scene_rect.width() - image_rect.right(), scene_rect.height()),
                )
                if not rect.isEmpty()
            )
        elif grid.resize_mode == "fundus_canvas":
            # pour le fond d'oeil = (retinamil/preprocessing.py): on sélectionne le plus grand
            # crop carré qui contient l'intégralité de la rétine:
            # padding if needed, jusqu'à target, ou downsampling si besoin au contraire jusqu'à
            # target. `image_rect` c'est le canvas de l'image d'origine.
            scene_rect = QRectF(0.0, 0.0, float(grid.target_w), float(grid.target_h))
            half = min(image_w, image_h) // 2
            side = 2 * half
            if side > grid.target_w:
                scale = grid.target_w / side
            else:
                scale = 1.0
            pad = max(0, (grid.target_w - side) // 2)
            image_x = pad - (image_w // 2 - half) * scale
            image_y = pad - (image_h // 2 - half) * scale
            image_rect = QRectF(image_x, image_y, image_w * scale, image_h * scale)
            content_rect = QRectF(pad, pad, side * scale, side * scale)

            x_positions = tuple(float(position) for position in canvas_x)
            y_positions = tuple(float(position) for position in canvas_y)

            mask_rects_list = []
            visible_left = max(scene_rect.left(), image_rect.left())
            visible_right = min(scene_rect.right(), image_rect.right())

            if image_rect.left() > scene_rect.left():
                mask_rects_list.append(
                    QRectF(
                        scene_rect.left(),
                        scene_rect.top(),
                        image_rect.left() - scene_rect.left(),
                        scene_rect.height(),
                    )
                )
            if image_rect.right() < scene_rect.right():
                mask_rects_list.append(
                    QRectF(
                        image_rect.right(),
                        scene_rect.top(),
                        scene_rect.right() - image_rect.right(),
                        scene_rect.height(),
                    )
                )
            if image_rect.top() > scene_rect.top() and visible_right > visible_left:
                mask_rects_list.append(
                    QRectF(
                        visible_left,
                        scene_rect.top(),
                        visible_right - visible_left,
                        image_rect.top() - scene_rect.top(),
                    )
                )
            if (
                image_rect.bottom() < scene_rect.bottom()
                and visible_right > visible_left
            ):
                mask_rects_list.append(
                    QRectF(
                        visible_left,
                        image_rect.bottom(),
                        visible_right - visible_left,
                        scene_rect.bottom() - image_rect.bottom(),
                    )
                )

            crop_strip = 20.0
            if image_rect.left() < scene_rect.left():
                mask_rects_list.append(
                    QRectF(
                        scene_rect.left(),
                        scene_rect.top(),
                        crop_strip,
                        scene_rect.height(),
                    )
                )
            if image_rect.right() > scene_rect.right():
                mask_rects_list.append(
                    QRectF(
                        scene_rect.right() - crop_strip,
                        scene_rect.top(),
                        crop_strip,
                        scene_rect.height(),
                    )
                )
            if image_rect.top() < scene_rect.top():
                mask_rects_list.append(
                    QRectF(
                        scene_rect.left(),
                        scene_rect.top(),
                        scene_rect.width(),
                        crop_strip,
                    )
                )
            if image_rect.bottom() > scene_rect.bottom():
                mask_rects_list.append(
                    QRectF(
                        scene_rect.left(),
                        scene_rect.bottom() - crop_strip,
                        scene_rect.width(),
                        crop_strip,
                    )
                )

            mask_rects = tuple(mask_rects_list)
        else:
            raise ValueError(f"Unsupported resize mode: {grid.resize_mode}")

        cell_rects = self._build_cell_rects(
            x_positions,
            y_positions,
            scene_rect,
        )
        return GridProjection(
            grid=grid,
            image_w=image_w,
            image_h=image_h,
            scene_rect=scene_rect,
            image_rect=image_rect,
            x_positions=tuple(x_positions),
            y_positions=tuple(y_positions),
            mask_rects=mask_rects,
            cell_rects=cell_rects,
            content_rect=content_rect,
        )

    def _build_cell_rects(self, x_positions, y_positions, scene_rect):
        rows = []

        for row_index in range(max(0, len(y_positions) - 1)):
            row_cells = []
            y0 = y_positions[row_index]
            y1 = y_positions[row_index + 1]
            top = min(y0, y1)
            height = abs(y1 - y0)
            for col_index in range(max(0, len(x_positions) - 1)):
                x0 = x_positions[col_index]
                x1 = x_positions[col_index + 1]
                left = min(x0, x1)
                width = abs(x1 - x0)
                rect = QRectF(left, top, width, height).intersected(scene_rect)
                row_cells.append(rect)
            rows.append(tuple(row_cells))

        return tuple(rows)


class GridOverlayItem(QGraphicsItem):
    def __init__(self, projection=None, parent=None):
        super().__init__(parent)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(10_000)
        self._projection = projection
        self._grid_color = QColor(61, 214, 200, 96)
        self._fill_color = QColor(61, 214, 200, 24)
        self._mask_color = QColor(255, 255, 255, 28)
        self._mask_edge_color = QColor(255, 255, 255, 70)
        self._thickness = 1.0
        self._cell_colors = {}
        self._show_grid = False  # lignes de la grille et masques ; les cellules colorées sont toujours dessinées

    def set_projection(self, projection):
        self.prepareGeometryChange()
        self._projection = projection
        self.update()

    def set_cell_colors(self, cell_colors):
        self._cell_colors = dict(cell_colors)
        self.update()

    def set_show_grid(self, show):
        self._show_grid = bool(show)
        self.update()

    def set_grid_color(self, color):
        self._grid_color = QColor(color)
        self.update()

    def set_fill_color(self, color):
        self._fill_color = QColor(color)
        self.update()

    def boundingRect(self):
        if self._projection is None:
            return QRectF()
        return self._projection.scene_rect.adjusted(-1.0, -1.0, 1.0, 1.0)

    def paint(self, painter, option, widget=None):  # type: ignore[override]
        if self._projection is None:
            return

        painter.save()
        painter.setClipRect(self._projection.scene_rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        if self._show_grid and self._projection.mask_rects:
            mask_brush = QBrush(self._mask_color, Qt.BrushStyle.Dense4Pattern)
            edge_pen = QPen(self._mask_edge_color)
            edge_pen.setWidthF(1.0)
            painter.setPen(edge_pen)
            for rect in self._projection.mask_rects:
                if rect.isEmpty():
                    continue
                painter.fillRect(rect, mask_brush)
                painter.drawRect(rect)

        if self._cell_colors:
            for (row_index, col_index), color in self._cell_colors.items():
                try:
                    rect = self._projection.cell_rects[row_index][col_index]
                except Exception:
                    continue
                if not self._projection.content_rect.isEmpty():
                    rect = rect.intersected(self._projection.content_rect)
                if rect.isEmpty():
                    continue
                fill = QColor(color)
                if fill.alpha() == 255:
                    fill.setAlpha(self._fill_color.alpha())
                painter.fillRect(rect, QBrush(fill))

        if not self._show_grid:
            painter.restore()
            return

        pen = QPen(self._grid_color)
        pen.setWidthF(self._thickness)
        painter.setPen(pen)

        scene_rect = self._projection.scene_rect
        bottom = scene_rect.bottom()
        right = scene_rect.right()

        for x_pos in self._projection.x_positions:
            painter.drawLine(x_pos, 0.0, x_pos, bottom)

        for y_pos in self._projection.y_positions:
            if y_pos < 0.0 or y_pos > scene_rect.height():
                continue
            painter.drawLine(0.0, y_pos, right, y_pos)

        painter.restore()


FUNDUS_GRID = OverlayGrid.fundus()
OCT_GRID = OverlayGrid.oct()