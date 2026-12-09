"""Layout helpers for panels that may be made narrow: a row of widgets that wraps onto new rows instead of
overlapping, and a check box whose text wraps.

``FlowLayout`` places its widgets left to right and starts a new row when the next one does not fit; each row's
spare width goes to the widgets that can grow (by their stretch, default 1).  ``WrapCheckBox`` draws its text
word-wrapped beside the indicator, so its minimum width is the indicator and its longest word; ``WrapPushButton``
does the same inside the button.
"""
from __future__ import annotations

import re

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QLayout,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QWidget,
    QWidgetItem,
)


class FlowLayout(QLayout):
    """Widgets in rows that wrap to the width; a row's spare width goes to the widgets that can grow."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6):
        super().__init__(parent)
        self._items: list = []
        self._stretch: list[int] = []
        self._space = spacing
        self.setContentsMargins(0, 0, 0, 0)

    # QLayout interface
    def addItem(self, item) -> None:                                   # noqa: N802 (Qt name)
        self._items.append(item)
        self._stretch.append(1)

    def addWidget(self, w: QWidget, stretch: int = 1) -> None:          # noqa: N802
        self.addChildWidget(w)
        self._items.append(QWidgetItem(w))
        self._stretch.append(stretch)
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i: int):                                           # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i: int):                                           # noqa: N802
        if 0 <= i < len(self._items):
            self._stretch.pop(i)
            return self._items.pop(i)
        return None

    def expandingDirections(self):                                      # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:                                # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:                        # noqa: N802
        return self._do(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:                         # noqa: N802
        super().setGeometry(rect)
        self._do(rect, apply=True)

    def sizeHint(self) -> QSize:                                        # noqa: N802
        w = h = 0
        for it in self._visible():
            s = it.sizeHint()
            w += s.width() + (self._space if w else 0)
            h = max(h, s.height())
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self) -> QSize:                                     # noqa: N802
        s = QSize()
        for it in self._visible():
            s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QSize(m.left() + m.right(), m.top() + m.bottom())

    # layout
    def _visible(self) -> list:
        return [it for it in self._items if not (it.widget() and it.widget().isHidden())]

    def _do(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        rows: list[list[int]] = []
        x = 0
        for k, it in enumerate(self._items):
            if it.widget() and it.widget().isHidden():
                continue
            w = it.sizeHint().width()
            if rows and x + self._space + w > r.width():
                rows.append([k])
                x = w
            elif rows:
                rows[-1].append(k)
                x += self._space + w
            else:
                rows.append([k])
                x = w
        y = r.y()
        for row in rows:
            hints = [self._items[k].sizeHint() for k in row]
            used = sum(h.width() for h in hints) + self._space * (len(row) - 1)
            grow = [k for k in row if self._grows(self._items[k])]
            weights = sum(self._stretch[k] for k in grow) or 1
            spare = max(0, r.width() - used)
            widths = [min(h.width() + (spare * self._stretch[k] // weights if k in grow else 0), r.width())
                      for k, h in zip(row, hints)]
            height = max(self._items[k].heightForWidth(wd) if self._items[k].hasHeightForWidth() else h.height()
                         for k, h, wd in zip(row, hints, widths))
            if apply:
                xx = r.x()
                for k, wd in zip(row, widths):
                    self._items[k].setGeometry(QRect(QPoint(xx, y), QSize(wd, height)))
                    xx += wd + self._space
            y += height + self._space
        return y - self._space - rect.y() + m.bottom() if rows else m.top() + m.bottom()

    @staticmethod
    def _grows(item) -> bool:
        w = item.widget()
        return w is not None and bool(w.sizePolicy().horizontalPolicy().value & QSizePolicy.PolicyFlag.GrowFlag.value)


def flow_widget(*widgets: QWidget, stretch: tuple[int, ...] | None = None) -> QWidget:
    """A widget holding *widgets* in a ``FlowLayout``."""
    holder = QWidget()
    lay = FlowLayout(holder)
    for k, w in enumerate(widgets):
        lay.addWidget(w, stretch[k] if stretch else 1)
    return holder


class WrapCheckBox(QCheckBox):
    """A check box whose text wraps beside the indicator when the box is narrow."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

    def _indicator(self) -> int:
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        return (self.style().pixelMetric(QStyle.PM_IndicatorWidth, opt, self)
                + self.style().pixelMetric(QStyle.PM_CheckBoxLabelSpacing, opt, self))

    def _text_rect(self, width: int) -> QRect:
        return self.fontMetrics().boundingRect(QRect(0, 0, max(1, width - self._indicator()), 10_000),
                                               int(Qt.TextWordWrap), self.text())

    def sizeHint(self) -> QSize:                                        # noqa: N802
        return super().sizeHint()

    def minimumSizeHint(self) -> QSize:                                 # noqa: N802
        words = re.split(r"\s+|(?<=-)", self.text()) or [""]       # lines may break after a hyphen too
        longest = max(self.fontMetrics().horizontalAdvance(w) for w in words)
        return QSize(self._indicator() + longest + 2, super().minimumSizeHint().height())

    def hasHeightForWidth(self) -> bool:                                # noqa: N802
        return bool(self.text())

    def heightForWidth(self, width: int) -> int:                        # noqa: N802
        return max(super().sizeHint().height(), self._text_rect(width).height() + 2)

    def paintEvent(self, _event) -> None:                               # noqa: N802
        if self.width() >= super().sizeHint().width():                  # fits on one line: as usual
            super().paintEvent(_event)
            return
        p = QStylePainter(self)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        opt.text = ""
        ind = self.style().subElementRect(QStyle.SE_CheckBoxIndicator, opt, self)
        opt.rect = QRect(ind.x(), ind.y(), ind.width(), ind.height())
        p.drawPrimitive(QStyle.PE_IndicatorCheckBox, opt)
        r = QRect(self._indicator(), 0, self.width() - self._indicator(), self.height())
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(r, int(Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap), self.text())

    def hitButton(self, pos) -> bool:                                   # noqa: N802
        return self.rect().contains(pos)


class WrapPushButton(QPushButton):
    """A push button whose text wraps onto more lines when the button is narrow."""

    _PAD = 16                                                           # px either side of the text

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

    def _text_rect(self, width: int) -> QRect:
        return self.fontMetrics().boundingRect(QRect(0, 0, max(1, width - self._PAD), 10_000),
                                               int(Qt.TextWordWrap), self.text())

    def minimumSizeHint(self) -> QSize:                                 # noqa: N802
        words = re.split(r"\s+|(?<=-)", self.text()) or [""]       # lines may break after a hyphen too
        longest = max(self.fontMetrics().horizontalAdvance(w) for w in words)
        return QSize(longest + self._PAD, super().minimumSizeHint().height())

    def hasHeightForWidth(self) -> bool:                                # noqa: N802
        return bool(self.text())

    def heightForWidth(self, width: int) -> int:                        # noqa: N802
        if width >= super().sizeHint().width():
            return super().sizeHint().height()
        return max(super().sizeHint().height(), self._text_rect(width).height() + 10)

    def paintEvent(self, _event) -> None:                               # noqa: N802
        if self.width() >= super().sizeHint().width():                  # fits on one line: as usual
            super().paintEvent(_event)
            return
        p = QStylePainter(self)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        opt.text = ""
        p.drawControl(QStyle.CE_PushButton, opt)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect().adjusted(self._PAD // 2, 0, -self._PAD // 2, 0),
                   int(Qt.AlignCenter | Qt.TextWordWrap), self.text())
