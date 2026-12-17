"""The Overview tab: one species' computed results at a glance.

A header line (element, ground level, ionization limit), the state of each stage's output (each name opens it),
and a card per stage that has written results, grouped by subject and set out on an even grid. Each card folds
away. Reads the JSON files the pipelines wrote into the output folder; it never recomputes anything.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, ClassVar

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QPalette, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QFrame,
    QGridLayout,
    QGroupBox,
    QBoxLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionHeader,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from qali.core import species_data, stamps
from qali.core.workspace import Workspace

from . import units
from .stages import PIPELINE

# Cards sit on a grid of as many columns of at least this width as fit.
CARD_MIN_WIDTH = 300
MAX_CARD_COLUMNS = 3
# A card's small table (one column per line or state) keeps at most this many value columns.
MAX_GRID_COLUMNS = 4
# A table's last column longer than this (notes, references) may be cut short rather than scroll the table.
LONG_COLUMN = 300
# A long table keeps at least this width before it moves under the card's values.
TABLE_MIN_WIDTH = 420
EV_TO_CM = units.EV_TO_CM
MUB_MHZ_PER_G = 1.39962449361      # Bohr magneton / h, MHz per gauss (CODATA 2018)

# Names shown in the cards for raw data keys, with real subscripts (rich text).
CARD_LABELS = {
    "alpha_0": "α<sub>0</sub>", "alpha_static": "α static", "C6_au": "C<sub>6</sub>", "C6_expt_au": "C<sub>6</sub> (experiment)",
    "magic_wavelength_nm": "Magic wavelength",
    "wl_nm": "Wavelength", "I_kWcm2": "Intensity", "waist_um": "Waist", "trap_depth_uK": "Trap depth",
    "scattering_rate_s-1": "Scattering rate", "recoil_heating_K_s": "Recoil heating", "trap_frequency_Hz": "Trap frequency",
    "isotope_A": "Isotope A", "isotope": "Isotope", "a_bg_default_a0": "Background scattering length a<sub>bg</sub>",
    "C6_source": "C<sub>6</sub> source", "beta6_a0": "β<sub>6</sub>", "a_bar_a0": "Mean scattering length ā",
    "kT_uK": "k<sub>B</sub>T", "mass_amu": "Mass", "mass_source": "Mass source", "k_a0inv": "Wave number k",
}
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

# The data file of each card, after the species name; the first file found is read.
FILES: dict[str, tuple[str, ...]] = {
    "core": (".json",), "rydberg": ("_rydberg.json",), "dhf": ("_dhf.json",), "brueckner": ("_brueckner.json",),
    "cimbpt": ("_cimbpt.json",), "transitions": ("_transitions.json",), "lifetimes": ("_lifetimes.json",),
    "blackbody": ("_blackbody.json",), "polarizability": ("_polarizability.json",), "tweezer": ("_tweezer.json",),
    "stark": ("_stark.json",), "pair": ("_pair.json",), "hyperfine": ("_hyperfine.json",),
    "feshbach": ("_feshbach_out.json", "_feshbach.json"),
}
# Cards by subject, in this order; a card is shown only when its stage has written results.
GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Levels", ("rydberg", "dhf", "brueckner", "cimbpt")),
    ("Radiative", ("transitions", "lifetimes", "cooling", "blackbody")),
    ("Light shifts", ("polarizability", "tweezer")),
    ("Fields and pairs", ("stark", "pair")),
    ("Nuclear and collisions", ("hyperfine", "feshbach")),
)
# Stages left out of the status line: the ORCA re-parse writes the ORCA stage's file; Compare is not per species.
STATUS_SKIP = ("orca_to_json", "compare")
REGION_ORDER = ("Vacuum UV", "UV", "Visible", "Near-IR", "Mid/Far-IR", "Microwave")
SOURCE_NAMES = {"NIST-extrap": "NIST, extrapolated"}
# Lines whose upper level decays to the ground level at least this often are listed as cooling lines.
COOLING_BRANCHING_PCT = 90.0


def plain_label(text: str) -> str:
    """A card label as plain text (for the copied summary): <sub>digits</sub> become subscript digits, other subscripts follow an underscore."""
    return re.sub(r"<sub>(.*?)</sub>", lambda m: m.group(1).translate(_SUB) if m.group(1).isdigit() else "_" + m.group(1), text)


def term_symbol(term: str, J: str) -> str:
    """'2S', '1/2' -> '²S₁/₂'."""
    m = re.match(r"(\d+)([A-Z])$", str(term or ""))
    j = str(J or "").translate(_SUB)
    return f"{m.group(1).translate(_SUP)}{m.group(2)}{j}" if m else f"{term}{j}"


def spin_text(value: Any) -> str:
    """An angular momentum as written: 4.5 -> '9/2', 3.0 -> '3'; anything else as it is."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "—" if value is None else str(value)
    twice = round(2 * x)
    if abs(2 * x - twice) > 1e-6:
        return units.number(x)
    return f"{twice}/2" if twice % 2 else str(twice // 2)


_LS_TERM = re.compile(r"(?<![\w/<>])([1-9])([SPDFGHI])(\d+)(?![\w/])")
_NL_J = re.compile(r"(?<![A-Za-z<>])(\d*[spdfghi])(\d+/2)(?![\d/])")


def rich_notation(text: str) -> str:
    """Level names as written in print, for a rich-text label: 3P0 -> ³P₀ as sup/sub, 5p3/2 -> 5p with a
    subscript 3/2, cm-1 -> cm⁻¹. Text in tags is left alone."""
    text = _LS_TERM.sub(lambda m: f"<sup>{m.group(1)}</sup>{m.group(2)}<sub>{m.group(3)}</sub>", str(text))
    text = _NL_J.sub(lambda m: f"{m.group(1)}<sub>{m.group(2)}</sub>", text)
    return re.sub(r"\bcm-1\b", "cm<sup>−1</sup>", text)


def plain_notation(text: str) -> str:
    """The same in plain text (table cells): ³P₀, 5p₃/₂, cm⁻¹."""
    text = _LS_TERM.sub(lambda m: f"{m.group(1).translate(_SUP)}{m.group(2)}{m.group(3).translate(_SUB)}", str(text))
    text = _NL_J.sub(lambda m: m.group(1) + m.group(2).translate(_SUB), text)
    return re.sub(r"\bcm-1\b", "cm⁻¹", text)


_NUMBER = re.compile(r"^\s*[−+-]?(\d+/\d+|(\d+\.?\d*|\.\d+)([eE][−+-]?\d+)?)(\s.*)?$")


def is_number(text: str) -> bool:
    """The cell holds a number (with or without a unit): it is centred."""
    return bool(_NUMBER.match(str(text)))


def ket_text(text: str) -> str:
    """'|3,+3> + |3,+3>' -> '|3,+3⟩ + |3,+3⟩': a state written as a ket."""
    return re.sub(r"\|([^|<>]*)>", "|\\1⟩", str(text))


def _plain_text(html_text: str) -> str:
    """Rich text as plain text."""
    return re.sub(r"<[^>]+>", "", (html_text or "").replace("<br>", "\n"))


def _muted(widget: QWidget, weight: float = 0.68) -> str:
    """A colour between the text (weight 1) and the background (0), for labels, headings and rules."""
    pal = widget.palette()
    fg, bg = pal.color(QPalette.WindowText), pal.color(QPalette.Window)
    return QColor(int(fg.red() * weight + bg.red() * (1 - weight)), int(fg.green() * weight + bg.green() * (1 - weight)),
                  int(fg.blue() * weight + bg.blue() * (1 - weight))).name()


class RichHeader(QHeaderView):
    """A horizontal table header whose labels are rich text (g<sub>F</sub>, a<sub>0</sub>), drawn in the style's
    header section with the header's text colour, centred."""

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.rich: list[str] = []
        self.setSectionsClickable(False)
        self.setDefaultAlignment(Qt.AlignCenter)

    def _doc(self, index: int) -> QTextDocument:
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(self.font())
        colour = self.palette().color(QPalette.ButtonText).name()
        text = self.rich[index] if 0 <= index < len(self.rich) else ""
        doc.setHtml(f'<span style="color:{colour}">{text}</span>')
        return doc

    def paintSection(self, painter, rect, index):
        if not rect.isValid():
            return
        opt = QStyleOptionHeader()
        self.initStyleOption(opt)
        opt.rect = rect
        opt.section = index
        opt.text = ""
        opt.textAlignment = Qt.AlignCenter
        painter.save()
        self.style().drawControl(QStyle.CE_Header, opt, painter, self)
        painter.restore()
        doc = self._doc(index)
        width, height = doc.idealWidth(), doc.size().height()
        painter.save()
        painter.setClipRect(rect.adjusted(2, 0, -2, 0))
        painter.translate(rect.x() + max(4.0, (rect.width() - width) / 2), rect.y() + (rect.height() - height) / 2)
        doc.drawContents(painter)
        painter.restore()

    def sectionSizeFromContents(self, index):
        doc = self._doc(index)
        base = super().sectionSizeFromContents(index)
        return QSize(int(doc.idealWidth()) + 16, max(base.height(), int(doc.size().height()) + 8))


class CopyableTable(QTableWidget):
    """Read-only table whose selection copies as tab-separated text (Ctrl+C or right-click)."""

    def __init__(self, *args):
        super().__init__(*args)
        self.setHorizontalHeader(RichHeader(self))
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)

    def fit_rows(self) -> None:
        """Columns follow their contents and the style in use (the last takes what is left); the height
        follows the rows, so every row shows without a vertical scroll bar."""
        header = self.horizontalHeader()
        for c in range(self.columnCount()):
            header.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.verticalHeader().hide()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setSizeAdjustPolicy(QAbstractScrollArea.AdjustIgnored)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setTextElideMode(Qt.ElideRight)
        self._fitted = True
        for signal in (header.sectionResized, self.verticalHeader().sectionResized):
            signal.connect(lambda *_: self.updateGeometry())
        self.horizontalScrollBar().rangeChanged.connect(lambda *_: self.updateGeometry())

    def _column_need(self, c: int) -> int:
        return max(self.horizontalHeader().sectionSizeHint(c), self.sizeHintForColumn(c))

    def resizeEvent(self, event):
        """The last column takes the room left. When the columns do not all fit, a long last column (notes,
        references) is cut short and keeps its tooltip; otherwise the table scrolls sideways."""
        super().resizeEvent(event)
        if not getattr(self, "_fitted", False) or not self.columnCount():
            return
        last = self.columnCount() - 1
        room = self.viewport().width()
        others = sum(self._column_need(c) for c in range(last))
        fits = others + self._column_need(last) <= room
        elide = not fits and self._column_need(last) > LONG_COLUMN and others + LONG_COLUMN // 2 <= room
        mode = QHeaderView.Stretch if fits or elide else QHeaderView.ResizeToContents
        if self.horizontalHeader().sectionResizeMode(last) != mode:
            self.horizontalHeader().setSectionResizeMode(last, mode)

    def content_width(self) -> int:
        """The width at which every column shows in full (the last at its contents)."""
        header = self.horizontalHeader()
        cols = range(self.columnCount())
        return sum(max(header.sectionSizeHint(c), self.sizeHintForColumn(c)) for c in cols) + 2 * self.frameWidth() + 2

    def sizeHint(self):
        hint = super().sizeHint()
        if not getattr(self, "_fitted", False):
            return hint
        height = (self.horizontalHeader().height() or self.horizontalHeader().sizeHint().height())
        height += self.verticalHeader().length() + 2 * self.frameWidth() + 2
        if self.horizontalScrollBar().maximum() > 0:
            height += self.horizontalScrollBar().sizeHint().height()
        return QSize(min(self.content_width(), 2000), height)

    def minimumSizeHint(self):
        if not getattr(self, "_fitted", False):
            return super().minimumSizeHint()
        return QSize(min(self.content_width(), 240), self.sizeHint().height())

    def selected_text(self) -> str:
        cells = {(i.row(), i.column()) for i in self.selectedIndexes()}
        if not cells:
            return ""
        rows = sorted({r for r, _ in cells})
        cols = sorted({c for _, c in cells})
        lines = []
        for r in rows:
            lines.append("\t".join(
                (self.item(r, c).text() if (r, c) in cells and self.item(r, c) else "") for c in cols))
        return "\n".join(lines)

    def copy_selection(self) -> None:
        QGuiApplication.clipboard().setText(self.selected_text())

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Copy):
            self.copy_selection()
        elif event.matches(QKeySequence.SelectAll):
            self.selectAll()
        else:
            super().keyPressEvent(event)

    def _menu(self, pos):
        menu = QMenu(self)
        menu.addAction("Copy", self.copy_selection).setEnabled(bool(self.selectedIndexes()))
        menu.addAction("Select all", self.selectAll)
        menu.exec(self.viewport().mapToGlobal(pos))


class Card(QGroupBox):
    """One stage's results: a title that folds the card, then labelled rows, small sections and tables.

    Rows sit on a grid (labels in the first column, values in the second); a section starts with a small
    heading; a small table has a header row and one column per item."""

    def __init__(self, key: str, title: str, expanded: bool = True):
        super().__init__()
        self.key = key
        self.title_text = title
        self.rows: list[tuple[str, str]] = []           # (plain label, plain value); a section's rows are prefixed
        self.summary: list[str] = [title]
        self._section = ""
        self._labels: list[QLabel] = []
        self._values: list[QLabel] = []
        self._muted = _muted(self)
        self._rule_colour = _muted(self, 0.22)
        self.setObjectName("overviewCard")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 10)
        outer.setSpacing(4)
        self.toggle = QToolButton()
        self.toggle.setObjectName("overviewCardToggle")
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setAutoRaise(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setToolTip("Shows or hides this card's values")
        self.toggle.setStyleSheet("QToolButton#overviewCardToggle { border: none; background: transparent; "
                                  "padding: 0px; font-weight: bold; }")
        self.body = QWidget()
        self._columns = QBoxLayout(QBoxLayout.LeftToRight, self.body)   # the values; a long table beside them
        self._columns.setContentsMargins(0, 2, 0, 0)
        self._columns.setSpacing(28)
        self.body_layout = QVBoxLayout()
        self.body_layout.setSpacing(6)
        self._columns.addLayout(self.body_layout, 1)
        self._side: QVBoxLayout | None = None
        self._grid: QGridLayout | None = None
        outer.addWidget(self.toggle, 0, Qt.AlignLeft)
        outer.addWidget(self.body)
        outer.addStretch(1)
        self.toggle.toggled.connect(self.set_open)
        self.toggle.setChecked(expanded)
        self.set_open(expanded)

    # -- folding

    def set_open(self, shown: bool) -> None:
        self.toggle.setArrowType(Qt.DownArrow if shown else Qt.RightArrow)
        self.body.setVisible(shown)
        if self.toggle.isChecked() != shown:
            self.toggle.setChecked(shown)

    def is_open(self) -> bool:
        return self.toggle.isChecked()

    def resizeEvent(self, event):
        """A long table sits beside the values while both fit, and under them when the card is narrow."""
        if self._side is not None:
            values = self.body_layout.sizeHint().width()
            beside = event.size().width() >= values + self._columns.spacing() + TABLE_MIN_WIDTH + 40
            direction = QBoxLayout.LeftToRight if beside else QBoxLayout.TopToBottom
            if self._columns.direction() != direction:
                self._columns.setDirection(direction)
        super().resizeEvent(event)

    # -- content

    def _value_label(self, text: str, wrap: bool = True) -> QLabel:
        label = QLabel(rich_notation(text))
        self._values.append(label)
        label.setWordWrap(wrap)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        return label

    def _name_label(self, text: str) -> QLabel:
        label = QLabel(rich_notation(text))
        label.setStyleSheet(f"color: {self._muted};")
        label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        return label

    def _rows_grid(self) -> QGridLayout:
        if self._grid is None:
            self._grid = QGridLayout()
            self._grid.setHorizontalSpacing(12)
            self._grid.setVerticalSpacing(3)
            self._grid.setColumnStretch(1, 1)
            self.body_layout.addLayout(self._grid)
        return self._grid

    def add_section(self, title: str, layout: QVBoxLayout | None = None) -> None:
        """A small heading; the rows after it belong to it."""
        heading = QLabel(rich_notation(title))
        heading.setObjectName("overviewSection")
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        heading.setStyleSheet(f"color: {self._muted};")
        self._grid = None
        target = layout or self.body_layout
        if target.count():                               # a thin rule between one section and the next
            target.addSpacing(2)
            target.addWidget(self._rule())
        target.addWidget(heading)
        self._section = plain_label(title)
        self.summary.append(f"  {self._section}")

    def _rule(self) -> QFrame:
        line = QFrame()
        line.setObjectName("overviewRule")
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {self._rule_colour}; border: none;")
        return line

    def add_row(self, label: str, value: Any) -> None:
        grid = self._rows_grid()
        r = grid.rowCount()
        name = self._name_label(label)
        self._labels.append(name)
        grid.addWidget(name, r, 0)
        grid.addWidget(self._value_label(str(value)), r, 1)
        plain = plain_label(str(label))
        self.rows.append(((f"{self._section} / " if self._section else "") + plain, plain_label(str(value))))
        self.summary.append(f"  {'  ' if self._section else ''}{plain}: {plain_label(str(value))}")

    def add_grid(self, headers: list[str], rows: list[list[str]]) -> None:
        """A small table: a header row (the first header names the row labels' column), then a row per quantity."""
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(3)
        for c, text in enumerate(headers):
            head = self._name_label(text)
            font = head.font()
            font.setBold(True)
            head.setFont(font)
            if c:
                head.setAlignment(Qt.AlignHCenter | Qt.AlignBottom)
            grid.addWidget(head, 0, c)
        grid.addWidget(self._rule(), 1, 0, 1, len(headers))
        for r, row in enumerate(rows, start=2):
            for c, text in enumerate(row):
                cell = self._name_label(str(text)) if c == 0 else self._value_label(str(text), wrap=False)
                if c == 0:
                    self._labels.append(cell)
                else:
                    cell.setAlignment(Qt.AlignCenter)
                grid.addWidget(cell, r, c)
            label = plain_label(str(row[0]))
            for c, text in enumerate(row[1:], start=1):
                self.rows.append(((f"{self._section} / " if self._section else "")
                                  + f"{label} / {plain_label(str(headers[c]))}", plain_label(str(text))))
        grid.setColumnStretch(len(headers), 1)
        self._grid = None
        self.body_layout.addLayout(grid)
        pad = "    " if self._section else "  "
        self.summary += [pad + "\t".join(plain_label(h) for h in headers)]
        self.summary += [pad + "\t".join(plain_label(str(x)) for x in row) for row in rows]

    def add_note(self, text: str) -> None:
        label = QLabel(text)
        label.setWordWrap(True)
        self._grid = None
        self.body_layout.addWidget(label)
        self.summary.append(f"  {text}")

    def add_table(self, caption: str, headers: list[str], rows: list[list[str]]) -> CopyableTable:
        """A table of every row, as tall as its rows and as wide as its columns, beside the card's values; the
        card takes a full-width row."""
        if self._side is None:
            self._side = QVBoxLayout()
            self._side.setSpacing(6)
            self._columns.setStretch(0, 0)
            self._columns.addLayout(self._side, 1)
        if caption:
            self.add_section(caption, self._side)
        table = CopyableTable()
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels([plain_label(h) for h in headers])
        header = table.horizontalHeader()
        if isinstance(header, RichHeader):
            header.rich = [rich_notation(h) for h in headers]
        table.setRowCount(len(rows))
        table.setWordWrap(False)
        numeric = [all(is_number(row[c]) or str(row[c]) in ("—", "") for row in rows) and any(is_number(row[c]) for row in rows)
                   for c in range(len(headers))]
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                shown = str(value) if headers[c] == "Reference" else plain_notation(str(value))
                item = QTableWidgetItem(shown)
                item.setToolTip(shown)
                item.setTextAlignment(Qt.AlignCenter if numeric[c] or str(value) == "—" else Qt.AlignLeft | Qt.AlignVCenter)
                table.setItem(r, c, item)
        table.fit_rows()
        self._grid = None
        self._side.addWidget(table)
        self._side.addStretch(1)
        self.setProperty("wide", True)
        pad = "    " if caption else "  "
        self.summary += [pad + "\t".join(plain_label(h) for h in headers)] + [pad + "\t".join(map(str, row)) for row in rows]
        return table

    def finish(self) -> Card:
        """Give every label column the same width, so the values line up through the card."""
        if self._labels:
            width = max(label.sizeHint().width() for label in self._labels)
            for label in self._labels:
                label.setMinimumWidth(width)
        if self._side is not None:            # beside a table the values keep to one line each
            for label in self._values:
                label.setWordWrap(False)
        self.body_layout.addStretch(1)
        return self

    def summary_text(self) -> str:
        return "\n".join(self.summary)


class SpeciesOverviewWidget(QWidget):
    """Compact species dashboard for the selected species."""

    # (path, kind) of an output to show in the Viewer: kind "PLOT" for a page, "JSON" for data.
    open_output = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.root = Path(".")
        self.species = ""
        self._cards: list[Card] = []
        self._grouped: list[tuple[str, list[Card]]] = []
        self._closed: set[str] = set()              # cards folded by the user; kept across refreshes
        self._headings: list[QWidget] = []
        self._column_count = 0
        self._stage_files: dict[str, list[Path]] = {}
        self._status_lines: list[str] = []
        self._files: dict[str, dict] = {}

        self._root_widget = QWidget(self)
        root_layout = QVBoxLayout(self._root_widget)
        root_layout.setSpacing(6)
        self.header = QLabel()
        self.header.setObjectName("overviewHeader")
        self.header.setWordWrap(True)
        self.header.setTextFormat(Qt.RichText)
        self.header.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.status = QLabel()
        self.status.setObjectName("overviewStatus")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.RichText)
        self.status.setToolTip("The state of each stage's output for this species; a stage's name opens its output")
        self.status.linkActivated.connect(self._open_link)
        root_layout.addWidget(self.header)
        root_layout.addWidget(self.status)
        self._groups_layout = QVBoxLayout()
        self._groups_layout.setSpacing(6)
        root_layout.addLayout(self._groups_layout)
        root_layout.addStretch(1)

        outer = QVBoxLayout(self)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._root_widget)
        self._scroll.viewport().installEventFilter(self)
        self._scroll.setMinimumHeight(24)        # a panel holding it can be dragged down to a few lines
        outer.addWidget(self._scroll)

        btn_row = QHBoxLayout()
        refresh_btn = QPushButton("Refresh overview")
        refresh_btn.clicked.connect(self._refresh_from_button)
        copy_btn = QPushButton("Copy summary")
        copy_btn.setToolTip("Copies the header, the stage states and every card as plain text")
        copy_btn.clicked.connect(self._copy_summary)
        self.fold_btn = QPushButton("Fold all")
        self.fold_btn.setToolTip("Folds every card, or opens them all again")
        self.fold_btn.clicked.connect(self._fold_all)
        btn_row.addWidget(refresh_btn)
        btn_row.addWidget(copy_btn)
        btn_row.addWidget(self.fold_btn)
        btn_row.addStretch(1)
        outer.addLayout(btn_row)

        self._empty_state()

    # ------------------------------------------------------------------ actions

    def _refresh_from_button(self):
        self.refresh(self.root, self.species)

    def summary_text(self) -> str:
        parts = [_plain_text(self.header.text()), *self._status_lines]
        parts += [card.summary_text() for card in self._cards]
        return "\n\n".join(p for p in parts if p)

    def _copy_summary(self):
        text = self.summary_text()
        if text:
            QApplication.clipboard().setText(text)

    def _fold_all(self):
        shut = any(card.is_open() for card in self._cards)
        for card in self._cards:
            card.set_open(not shut)
        self._sync_fold_button()
        self._layout_cards()

    def _sync_fold_button(self):
        self.fold_btn.setText("Fold all" if any(c.is_open() for c in self._cards) or not self._cards else "Open all")
        self.fold_btn.setEnabled(bool(self._cards))

    def _card_toggled(self, card: Card, shown: bool):
        (self._closed.discard if shown else self._closed.add)(card.key)
        self._sync_fold_button()
        self._layout_cards()                 # a folded card gives up its row height

    def _open_link(self, link: str):
        scheme, _, stage_id = link.partition(":")
        if scheme != "stage":
            return
        files = self._stage_files.get(stage_id) or []
        pages = [p for p in files if p.suffix.lower() == ".html"]
        choices = pages or files
        if choices:
            target = choices[0]
            self.open_output.emit(str(target), "PLOT" if target.suffix.lower() == ".html" else "JSON")

    # ------------------------------------------------------------------ layout

    def _empty_state(self):
        self._clear_cards()
        self._status_lines = []
        self._stage_files = {}
        self.header.setText("Select a species to view its computed results.")
        self.status.setText("")
        self.status.hide()
        self._sync_fold_button()

    def _clear_cards(self):
        self._take_cards_out_of_layouts()
        for card in self._cards:
            card.hide()
            card.setParent(None)
            card.deleteLater()
        self._cards = []
        self._grouped = []

    def _take_cards_out_of_layouts(self):
        """Empty the layouts; the cards stay alive to be placed again."""
        for heading in self._headings:
            heading.hide()
            heading.deleteLater()
        self._headings = []
        while self._groups_layout.count():
            item = self._groups_layout.takeAt(0)
            grid = item.layout()
            if grid is None:
                continue
            while grid.count():
                grid.takeAt(0)
            grid.deleteLater()

    def _show_cards(self, grouped: list[tuple[str, list[Card]]]):
        self._grouped = grouped
        self._cards = [card for _name, cards in grouped for card in cards]
        for card in self._cards:
            card.toggle.toggled.connect(lambda shown, card=card: self._card_toggled(card, shown))
        self._layout_cards()
        self._sync_fold_button()

    def _columns_that_fit(self):
        width = self._scroll.viewport().width()
        return max(1, min(MAX_CARD_COLUMNS, width // CARD_MIN_WIDTH))

    def _heading(self, name: str) -> QWidget:
        box = QWidget()
        layout = QHBoxLayout(box)
        layout.setContentsMargins(0, 8, 0, 0)
        label = QLabel(name)
        label.setObjectName("overviewGroup")
        font = label.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.08)
        label.setFont(font)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(label)
        layout.addWidget(line, 1)
        return box

    def _layout_cards(self):
        """Each group: its heading, then its cards on an even grid, row by row; a card with a long table takes
        a whole row. Cards in a row share its height; a folded card keeps only its title's."""
        self._take_cards_out_of_layouts()
        self._column_count = cols = self._columns_that_fit()
        for name, cards in self._grouped:
            if name:
                heading = self._heading(name)
                self._headings.append(heading)
                self._groups_layout.addWidget(heading)
            grid = QGridLayout()
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(10)
            for c in range(cols):
                grid.setColumnStretch(c, 1)
            r = c = 0
            for card in cards:
                align = Qt.Alignment() if card.is_open() else Qt.AlignTop
                if card.property("wide"):
                    if c:
                        r, c = r + 1, 0
                    grid.addWidget(card, r, 0, 1, cols, align)
                    r += 1
                    continue
                grid.addWidget(card, r, c, align)
                c += 1
                if c == cols:
                    r, c = r + 1, 0
            self._groups_layout.addLayout(grid)
            for card in cards:
                card.show()

    def eventFilter(self, watched, event):
        """Follow the visible width: never wider than it, reflowing as it changes."""
        if watched is self._scroll.viewport() and event.type() == QEvent.Resize:
            self._root_widget.setMaximumWidth(event.size().width())
            if self._cards and self._columns_that_fit() != self._column_count:
                self._layout_cards()
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------ formatting

    @staticmethod
    def _number(value):
        if isinstance(value, bool):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    # stored units that Preferences > Units and numbers converts; anything else is shown as stored
    _KIND_OF_UNIT: ClassVar[dict[str, str]] = {"eV": "energy", "nm": "wavelength", "s": "time",
                                               "Hz": "frequency", "a0": "length"}

    @classmethod
    def _with_unit(cls, value, unit, kind=None):
        kind = kind or cls._KIND_OF_UNIT.get(unit)
        if kind and isinstance(value, (int, float)) and not isinstance(value, bool):
            return units.show(value, kind)
        text = cls._format_value(value)
        return f"{text} {unit}" if unit and value is not None and not isinstance(value, str) else text

    @staticmethod
    def _format_value(value):
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "Yes" if value else "No"
        if isinstance(value, (int, float)):
            return units.number(float(value))
        return str(value)

    @classmethod
    def _pm(cls, value, sigma, kind=None, unit=""):
        """'value ± sigma unit', converted as *kind*; '' when value is missing."""
        x = cls._number(value)
        if x is None:
            return ""
        s = cls._number(sigma)
        if kind:
            shown, u = units.convert(x, kind)
            err = f" ± {units.number(units.convert(s, kind)[0])}" if s else ""
            return f"{units.number(shown)}{err} {u}"
        err = f" ± {units.number(s)}" if s else ""
        return f"{units.number(x)}{err}{' ' + unit if unit else ''}"

    @staticmethod
    def _find_value(data, keys):
        if isinstance(data, dict):
            for key in keys:
                if key in data and not isinstance(data[key], (dict, list)):
                    return data[key]
            for value in data.values():
                found = SpeciesOverviewWidget._find_value(value, keys)
                if found is not None:
                    return found
        elif isinstance(data, list):
            for value in data:
                found = SpeciesOverviewWidget._find_value(value, keys)
                if found is not None:
                    return found
        return None

    @staticmethod
    def _load_json(path):
        """(document, None), or (None, reason) when it is unreadable or not an object."""
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            return None, str(exc)
        if not isinstance(data, dict):
            return None, f"expected a JSON object, found {type(data).__name__}"
        return data, None

    @staticmethod
    def _energy_cm(value_cm) -> str:
        return units.show(float(value_cm) / EV_TO_CM, "energy")

    def _card(self, key: str, title: str) -> Card:
        return Card(key, title, expanded=key not in self._closed)

    # ------------------------------------------------------------------ header and status

    def _header_html(self, files: dict) -> str:
        sp = self.species
        bits = [f"<b>{sp}</b>"]
        z = next((d.get("Z") for d in (files.get("core"), files.get("dhf"), files.get("cimbpt"), files.get("brueckner"))
                  if isinstance(d, dict) and isinstance(d.get("Z"), int)), None)
        if z:
            bits.append(f"Z = {z}")
        if species_data.structure_mode(sp) == "two":
            bits.append("two valence electrons")
        ground = ""
        ryd = files.get("rydberg") or {}
        gs = ryd.get("ground_state") if isinstance(ryd, dict) else None
        if isinstance(gs, dict) and gs.get("term"):
            ground = f"{gs.get('label_pretty') or gs.get('label', '')} {term_symbol(gs['term'], gs.get('J', ''))}".strip()
        elif isinstance(files.get("cimbpt"), dict) and files["cimbpt"].get("levels"):
            ground = str(files["cimbpt"]["levels"][0].get("label", ""))
        elif isinstance(files.get("dhf"), dict) and files["dhf"].get("valence"):
            ground = str(files["dhf"]["valence"])
        if ground:
            bits.append(f"ground level {rich_notation(ground)}")
        limit = self._limit_text(files)
        if limit:
            bits.append(f"ionization limit {limit}")
        return " · ".join(bits)

    def _limit_text(self, files: dict) -> str:
        for key in ("rydberg", "lifetimes", "transitions"):
            d = files.get(key)
            if isinstance(d, dict) and self._number(d.get("ionization_energy_eV")) is not None:
                src = str(d.get("ionization_energy_source") or "")
                where = " (published value; NIST levels kept)" if "rydberg_defects" in src else ""
                return units.show(d["ionization_energy_eV"], "energy") + where
        for key in ("dhf", "brueckner"):
            d = files.get(key)
            if isinstance(d, dict) and self._number(d.get("ionization_cm")) is not None:
                src = str((d.get("inputs") or {}).get("ionization_source") or "")
                where = " (published value; NIST levels kept)" if "rydberg_defects" in src else ""
                return self._energy_cm(d["ionization_cm"]) + where
        return ""

    def _stage_states(self, ws: Workspace) -> list[tuple[dict, str, list[Path]]]:
        """(stage, 'current' | 'outdated' | 'unchecked' | 'not run', existing outputs) for each stage that can run."""
        sp = self.species
        two = species_data.structure_mode(sp) == "two"
        out: list[tuple[dict, str, list[Path]]] = []
        for stage in PIPELINE:
            sid = str(stage["id"])
            if sid in STATUS_SKIP or species_data.stage_unavailable(sid, sp) or (sid == "cimbpt" and not two):
                continue
            paths = [ws.output_path(str(t).format(el=sp)) for t in stage["outputs"]]  # type: ignore[attr-defined]
            present = [p for p in paths if p.exists()]
            if not present:
                out.append((stage, "not run", []))
                continue
            states = set()
            for p in present:
                try:
                    states.add(stamps.status(p)[0])
                except OSError:
                    states.add("unknown")
            state = "outdated" if "outdated" in states else "current" if states == {"current"} else "unchecked"
            out.append((stage, state, present))
        return out

    def _status_html(self, rows) -> str:
        muted = _muted(self)
        groups = (("current", "Results"), ("outdated", "Outdated"), ("unchecked", "Not checked"),
                  ("not run", "Not run"))
        lines_html, self._status_lines = [], []
        for state, title in groups:
            these = [(stage, files) for stage, s, files in rows if s == state]
            if not these:
                continue
            names = [str(stage["label"]) for stage, _f in these]
            self._status_lines.append(f"{title}: {', '.join(names)}")
            if state == "not run":
                body = f'<span style="color:{muted}">{" · ".join(names)}</span>'
            else:
                body = " · ".join(f'<a href="stage:{stage["id"]}">{stage["label"]}</a>' for stage, _f in these)
            lines_html.append(f"<b>{title}:</b> {body}")
        return "<br>".join(lines_html)

    # ------------------------------------------------------------------ cards

    def _neutral_one_electron(self) -> bool:
        """The species is a neutral atom with one valence electron (the published series are for those)."""
        try:
            sid, el = species_data.resolve(self.species)
        except Exception:        # noqa: BLE001 - an unknown name has no published series
            return False
        return sid == el and species_data.structure_mode(self.species) != "two"

    def _rydberg_card(self, d: dict) -> Card:
        card = self._card("rydberg", "Rydberg series")
        if d.get("mode") == "two-electron":
            return self._rydberg_two_card(card, d)
        n0, n1 = d.get("n_start"), d.get("n_max")
        if n0 is not None and n1 is not None:
            card.add_row("n range", f"{n0}–{n1}")
        published = self._published_defects() if self._neutral_one_electron() else []
        if published:
            card.add_section("Quantum defects (published series)")
            card.add_grid(["Series", "δ<sub>0</sub>", "δ<sub>2</sub>", "From n"], published)
            return card
        fitted: dict = d["quantum_defects_ritz"] if isinstance(d.get("quantum_defects_ritz"), dict) else {}
        rows = [[str(l), units.number(v["delta0"]), units.number(v.get("delta2", 0.0)), f"{v.get('n_min')}–{v.get('n_max')}"]
                for l, v in fitted.items() if isinstance(v, dict) and self._number(v.get("delta0")) is not None]
        if rows:
            card.add_section("Quantum defects (fitted to NIST levels)")
            card.add_grid(["l", "δ<sub>0</sub>", "δ<sub>2</sub>", "n fitted"], rows)
        return card

    def _published_defects(self) -> list[list[str]]:
        """[series, δ0, δ2, from n] of the published Rydberg series of a neutral one-electron atom."""
        from qali.physics import qdt_radial

        try:
            prec = qdt_radial.precision_series(self.species)
        except Exception:            # noqa: BLE001 - a broken table shows no rows, the stages report it
            return []
        if not prec:
            return []
        rows = []
        for key, coeffs in prec[1].items():
            if not isinstance(coeffs, (list, tuple)) or not coeffs:
                continue
            d2 = coeffs[1] if len(coeffs) > 1 else 0.0
            rows.append([str(key), f"{float(coeffs[0]):.6g}", units.number(float(d2)),
                         str(qdt_radial.precision_n_min(prec, str(key)[0]))])
        return rows
    def _rydberg_two_card(self, card: Card, d: dict) -> Card:
        """A two-valence atom: LS series over the ion core, each a modified Ritz fit with its own range."""
        levels = d.get("levels") or []
        if levels:
            card.add_row("Levels", str(len(levels)))
        if d.get("n_max") is not None:
            card.add_row("n up to", str(d["n_max"]))
        if d.get("core"):
            card.add_row("Ion core", str(d["core"]))
        series = d.get("series") if isinstance(d.get("series"), dict) else {}
        if series:
            card.add_row("Series", f"{len(series)}: {', '.join(series)}")
        check: dict = d["nist_check"] if isinstance(d.get("nist_check"), dict) else {}
        rms = [(v.get("rms_cm"), k) for k, v in check.items() if isinstance(v, dict) and self._number(v.get("rms_cm")) is not None]
        if rms:
            worst = max(rms)
            card.add_row("Largest rms vs NIST", f"{self._energy_cm(worst[0])} ({worst[1]})")
        if isinstance(d.get("mqdt"), dict):
            card.add_row("Mixed series", "MQDT model")
        return card

    def _ab_initio_card(self, key: str, title: str, d: dict) -> Card:
        card = self._card(key, title)
        comparison = [r for r in d.get("nist_comparison") or [] if isinstance(r, dict)]
        fitted = [r for r in comparison if r.get("fitted")]
        free = [r for r in comparison if not r.get("fitted") and self._number(r.get("diff_cm")) is not None]
        if free:
            card.add_row("Compared with NIST", f"{len(free)} levels" + (f" ({len(fitted)} more fitted)" if fitted else ""))
            worst = max(free, key=lambda r: abs(r["diff_cm"]))
            rel = self._number(worst.get("rel_percent"))
            card.add_row("Largest difference", (f"{rel:+.3g} % " if rel is not None else "")
                         + f"({worst.get('state', '')})")
        if key == "brueckner" and d.get("scaling"):
            card.add_row("Σ² scaling", "fitted to NIST" if d["scaling"] == "fit" else str(d["scaling"]))
        valence = d.get("valence")
        if self._number(d.get("alpha0_au")) is not None:
            card.add_row(f"α<sub>0</sub> ({valence or 'ground'})", units.show(d["alpha0_au"], "polarizability"))
        if self._number(d.get("alpha_core_au")) is not None:
            card.add_row("Core α", units.show(d["alpha_core_au"], "polarizability"))
        taus = {r.get("state"): self._number(r.get("tau_ns")) for r in d.get("lifetimes") or [] if isinstance(r, dict)}
        lines = [t for t in d.get("transitions") or [] if isinstance(t, dict) and t.get("lower") == valence
                 and "p" in str(t.get("upper", ""))[:3]]
        lines.sort(key=lambda t: -(self._number(t.get("wavelength_nm_vac")) or 0))
        lines = lines[:2]
        if lines:
            card.add_section(f"Resonance lines from {valence}")
            tau_cells = []
            for t in lines:
                tau = taus.get(t.get("upper"))
                tau_cells.append(units.show(tau * 1e-9, "time") if tau is not None else "—")
            card.add_grid([""] + [str(t["upper"]) for t in lines],
                          [["Dipole d"] + [f"{units.number(t['reduced_dipole_au'])} a.u." for t in lines],
                           ["Lifetime"] + tau_cells])
        return card
    def _cimbpt_card(self, d: dict) -> Card:
        card = self._card("cimbpt", "CI+MBPT")
        model = str(d.get("terms") or d.get("model") or "")
        if model:
            card.add_row("Model", model.replace("Sigma1", "Σ₁").replace("Sigma2", "Σ₂").replace("+", " + "))
        scaling = (d.get("inputs") or {}).get("scaling")
        if scaling:
            card.add_row("Σ₁", scaling)
        if d.get("levels"):
            card.add_row("Levels", str(len(d["levels"])))
        if d.get("lines"):
            card.add_row("Lines", str(len(d["lines"])))
        if self._number(d.get("removal_cm")) is not None:
            card.add_row("Removal energy", self._energy_cm(d["removal_cm"]))
        comparison = [r for r in d.get("nist_comparison") or [] if self._number((r or {}).get("rel_percent")) is not None]
        if comparison:
            card.add_row("Compared with NIST", str(len(comparison)))
            worst = max(comparison, key=lambda r: abs(r["rel_percent"]))
            card.add_row("Largest difference", f"{worst['rel_percent']:+.3g} % ({worst.get('state', '')})")
        clock = d.get("clock")
        if isinstance(clock, dict):
            card.add_section(f"Clock line {clock.get('ground')}–{clock.get('excited')}")
            card.add_row(f"α<sub>0</sub> ({clock.get('ground')})", units.show(clock.get("alpha0_ground"), "polarizability"))
            card.add_row(f"α<sub>0</sub> ({clock.get('excited')})", units.show(clock.get("alpha0_excited"), "polarizability"))
            if self._number(clock.get("bbr_shift_hz")) is not None:
                card.add_row("BBR shift (300 K)", units.show(clock["bbr_shift_hz"], "frequency"))
            magic = [m for m in clock.get("magic_nm") or [] if self._number(m) is not None]
            if magic:
                card.add_row("Magic wavelengths", ", ".join(units.show(m, "wavelength") for m in magic[:4])
                             + (f" (+{len(magic) - 4})" if len(magic) > 4 else ""))
        return card

    def _transitions_card(self, d: dict) -> Card:
        card = self._card("transitions", "Transitions")
        rows = [r for r in d.get("transitions") or [] if isinstance(r, dict)]
        card.add_row("Lines", str(d.get("total_transitions", len(rows))))
        ryd = self._files.get("rydberg") or {}
        gs = ryd.get("ground_state", {}).get("label") if isinstance(ryd.get("ground_state"), dict) else None
        if not gs or not rows or not self._neutral_one_electron():
            return card
        # the D2-type intermediate level: the lowest p3/2 (or p) reached from the ground level
        mids = sorted((r for r in rows if r.get("lower_label") == gs and r.get("upper_l") == "p"
                       and str(r.get("upper_J") or "3/2") == "3/2"), key=lambda r: r.get("upper_n", 99))
        mid = mids[0]["upper_label"] if mids else None
        ns = sorted({int(r["upper_n"]) for r in rows if isinstance(r.get("upper_n"), int) and r["upper_n"] >= 20})
        picks = [n for n in (30, 50, 70, 100) if n in ns] or ns[-1:]

        def wl(lower, n, l):
            """The line lower -> n l, the highest J where the levels are split."""
            found = [r for r in rows if r.get("lower_label") == lower and r.get("upper_n") == n and r.get("upper_l") == l
                     and self._number(r.get("wavelength_nm"))]
            if not found:
                return "—"
            best = max(found, key=lambda r: str(r.get("upper_J") or ""))
            return units.show(float(best["wavelength_nm"]), "wavelength")

        headers = ["n", f"{gs} → np"] + ([f"{mid} → ns", f"{mid} → nd"] if mid else [])
        grid = [[str(n), wl(gs, n, "p")] + ([wl(mid, n, "s"), wl(mid, n, "d")] if mid else []) for n in picks]
        grid = [row for row in grid if any(cell != "—" for cell in row[1:])]
        if grid:
            card.add_section("Rydberg excitation")
            card.add_grid(headers, grid)
        return card
    def _state_row(self, rows: list, n: int, l: str, j: str = "") -> dict | None:
        """The row of level n l (j where the data split it) in a list of state rows."""
        best = None
        for r in rows:
            if not isinstance(r, dict) or r.get("n") != n or str(r.get("l", ""))[:1] != l:
                continue
            label = str(r.get("state", r.get("label", "")))
            if j and label.endswith(j):
                return r
            if best is None or not any(label.endswith(x) for x in ("1/2", "3/2", "5/2", "7/2")):
                best = r
        return best

    def _lifetimes_card(self, d: dict) -> Card:
        card = self._card("lifetimes", "Radiative lifetimes")
        rows = [r for r in d.get("lifetimes") or d.get("states") or [] if isinstance(r, dict)]
        meta = d.get("metastable")
        if isinstance(meta, list) and meta:
            card.add_row("Metastable", ", ".join(map(str, meta)))
        overrides = d.get("user_lifetime_overrides")
        if isinstance(overrides, (list, dict)) and overrides:
            card.add_row("Your overrides", str(len(overrides)))
        energy = {}
        ryd = self._files.get("rydberg") or {}
        for x in ryd.get("excitations") or []:
            if isinstance(x, dict) and self._number(x.get("energy_eV")) is not None:
                energy[str(x.get("label"))] = float(x["energy_eV"])
        def order(r):
            e = self._number(r.get("energy_cm"))
            return e if e is not None else energy.get(str(r.get("state")), 1e9)
        low = sorted((r for r in rows if self._number(r.get("lifetime_s")) is not None), key=order)[:6]
        if low:
            card.add_section("Lowest excited levels")
            grid = []
            for r in low:
                main = r.get("dominant_decay")
                pct = self._number(r.get("dominant_branching_pct"))
                grid.append([str(r.get("state", "")), units.show(r["lifetime_s"], "time"),
                             f"{main} ({pct:.0f} %)" if main and pct is not None else "—"])
            card.add_grid(["Level", "Lifetime", "Main decay"], grid)
        if any(isinstance(r.get("n"), int) and r["n"] >= 20 for r in rows):
            bb = self._files.get("blackbody") or {}
            rates: dict = bb["rates"] if isinstance(bb.get("rates"), dict) else {}
            hot = [r for r in rates.get("states") or [] if isinstance(r, dict)]
            T = self._number(rates.get("T_K")) or self._number(bb.get("T_K"))
            grid = []
            for n in (30, 50):
                for l, j in (("s", "1/2"), ("p", "3/2"), ("d", "5/2")):
                    row = self._state_row(rows, n, l, j)
                    if row is None or self._number(row.get("lifetime_s")) is None:
                        continue
                    h = self._state_row(hot, n, l, j)
                    warm = units.show(h["tau_eff_s"], "time") if h and self._number(h.get("tau_eff_s")) else "—"
                    grid.append([str(row.get("state")), units.show(row["lifetime_s"], "time")] + ([warm] if hot else []))
            if grid:
                card.add_section("Rydberg levels")
                card.add_grid(["Level", "0 K"] + ([f"{units.number(T or 300)} K (blackbody)"] if hot else []), grid)
        if not card.rows:
            card.add_note("No lifetimes in this file.")
        return card
    def _cooling_card(self, d: dict) -> Card | None:
        """The strong lines to the ground level: lifetime, natural width, saturation intensity, Doppler limit."""
        rows = [r for r in d.get("lifetimes") or [] if isinstance(r, dict)]
        names = {str(r.get("state")) for r in rows}
        meta = {str(m) for m in d.get("metastable") or []}
        lines = [r for r in rows if r.get("dominant_decay") and str(r["dominant_decay"]) not in names
                 and str(r["dominant_decay"]) not in meta
                 and (self._number(r.get("dominant_branching_pct")) or 0) >= COOLING_BRANCHING_PCT
                 and self._number(r.get("dominant_wl_nm")) is not None]
        if not lines:
            return None
        lines.sort(key=lambda r: -float(r["dominant_wl_nm"]))
        lines = lines[:MAX_GRID_COLUMNS]
        card = self._card("cooling", "Lines to the ground level")

        def cell(r, key, kind=None, unit="", scale=1.0):
            x = self._number(r.get(key))
            return "—" if x is None else units.show(x * scale, kind) if kind else f"{units.number(x * scale)} {unit}".strip()

        quantities = (("Wavelength", "dominant_wl_nm", "wavelength", "", 1.0), ("Lifetime", "lifetime_s", "time", "", 1.0),
                      ("Γ/2π", "delta_nu_nat_Hz", "frequency", "", 1.0),
                      ("I<sub>sat</sub>", "I_sat_nat_mWcm2", None, "mW/cm²", 1.0),
                      ("Doppler limit", "T_dop_uK", None, "µK", 1.0),
                      ("Recoil velocity", "v_rec_ms", None, "mm/s", 1e3),
                      ("Recoil E<sub>r</sub>/k<sub>B</sub>", "E_rec_nK", None, "nK", 1.0))
        card.add_grid([f"To {lines[0]['dominant_decay']}"] + [str(r.get("state", "")) for r in lines],
                      [[label] + [cell(r, key, kind, unit, scale) for r in lines]
                       for label, key, kind, unit, scale in quantities])
        return card
    def _blackbody_card(self, d: dict) -> Card:
        card = self._card("blackbody", "Blackbody radiation")
        T = self._number(d.get("T_K"))
        if T is not None:
            card.add_row("Temperature", f"{units.number(T)} K")
        cont: dict = d["continuum"] if isinstance(d.get("continuum"), dict) else {}
        hot = [r for r in cont.get("states") or [] if isinstance(r, dict)]
        r50 = self._state_row(hot, 50, "s", "1/2") or self._state_row(hot, 30, "s", "1/2")
        if r50 and self._number(r50.get("Gamma_ion_s")) is not None:
            card.add_row(f"Photoionization of {r50.get('state')}", f"{units.number(r50['Gamma_ion_s'])} s⁻¹")
        gs, ex = d.get("gs_label"), d.get("excited_label")
        shifts = []
        for tag, label in (("gs", gs), ("ex", ex), ("diff", f"{gs}–{ex}" if gs and ex else None)):
            s, dyn = self._number(d.get(f"shift_{tag}_hz_at_T")), self._number(d.get(f"dyn_{tag}_hz_at_T"))
            if label and (s is not None or dyn is not None):
                shifts.append([str(label), units.show(s, "frequency") if s is not None else "—",
                               units.show(dyn, "frequency") if dyn is not None else "—"])
        if shifts:
            card.add_section("Shifts")
            card.add_grid(["", "Static", "With dynamic"], shifts)
        if not card.rows:
            card.add_note("No summary values in this file.")
        return card
    def _polarizability_card(self, d: dict) -> Card:
        card = self._card("polarizability", "Polarizability")
        gs, ex = d.get("gs_label", "ground"), d.get("excited_label")
        table = []
        a0 = self._pm(d.get("alpha0_au"), d.get("alpha0_sigma_au"), "polarizability")
        if a0:
            expt = self._number(d.get("alpha0_expt_au"))
            table.append([f"α<sub>0</sub> ({gs})", a0, units.show(expt, "polarizability") if expt else "—"])
        if self._number(d.get("alpha0_ex_au")) is not None:
            table.append([f"α<sub>0</sub> ({ex})", units.show(d["alpha0_ex_au"], "polarizability"), "—"])
        c6 = self._pm(d.get("C6_au"), d.get("C6_sigma_au"), unit="a.u.")
        if c6:
            expt = self._number(d.get("C6_expt_au"))
            table.append(["C<sub>6</sub>", c6, f"{units.number(expt)} a.u." if expt else "—"])
        if table:
            card.add_grid(["", "Qali", "Experiment"], table)
        magic = [m for m in d.get("magic_wavelengths") or [] if isinstance(m, dict) and self._number(m.get("wl_nm"))]
        if magic:
            pool = [m for m in magic if m.get("practical")] or magic
            best = sorted(pool, key=lambda m: -(self._number(m.get("window_ghz")) or 0))[:3]
            card.add_section(f"Magic wavelengths, {gs}–{ex} ({len(magic)} found)" if ex else "Magic wavelengths")
            rows = []
            for m in best:
                window = self._number(m.get("window_ghz"))
                rows.append([units.show(m["wl_nm"], "wavelength"),
                             units.show(window * 1e9, "frequency") if window else "—",
                             str(m.get("nearby_resonance_label") or "—")])
            card.add_grid(["Wavelength", "Window", "Near"], rows)
        if not card.rows:
            card.add_note("No summary values in this file.")
        return card
    def _tweezer_card(self, d: dict) -> Card:
        card = self._card("tweezer", "Optical tweezer")
        p: dict = d["point"] if isinstance(d.get("point"), dict) else d
        num = {k: self._number(p.get(k)) for k in ("wl_nm", "I_kWcm2", "I_Wm2", "waist_um", "U_uK", "U_kHz_h",
                                                    "R_sc_Hz", "heating_uK_s", "nu_r_Hz", "nu_z_Hz", "zR_um",
                                                    "alpha_re_au")}
        if num["wl_nm"] is not None:
            card.add_row("Wavelength", units.show(num["wl_nm"], "wavelength"))
        if num["waist_um"] is not None:
            card.add_row("Waist", f"{units.number(num['waist_um'])} µm")
        intensity = num["I_Wm2"] if num["I_Wm2"] is not None else (num["I_kWcm2"] * 1e7 if num["I_kWcm2"] is not None else None)
        if intensity is not None and num["waist_um"] is not None:
            power_mw = intensity * 3.141592653589793 * (num["waist_um"] * 1e-6) ** 2 / 2 * 1e3
            card.add_row("Beam power", f"{units.number(power_mw)} mW")
        if num["I_kWcm2"] is not None:
            card.add_row("Peak intensity", f"{units.number(num['I_kWcm2'])} kW/cm²")
        if num["alpha_re_au"] is not None:
            card.add_row(f"α at this wavelength ({d.get('gs_label', 'ground')})", units.show(num["alpha_re_au"], "polarizability"))
        if num["U_uK"] is not None:
            card.add_section("Trap")
            card.add_row("Depth", f"{units.number(num['U_uK'])} µK")
            if num["U_kHz_h"] is not None:
                card.add_row("Depth / h", units.show(num["U_kHz_h"] * 1e3, "frequency"))
        for key, label in (("nu_r_Hz", "Radial frequency"), ("nu_z_Hz", "Axial frequency")):
            if num[key] is not None:
                card.add_row(label, units.show(num[key], "frequency"))
        for key, label, unit in (("R_sc_Hz", "Scattering rate", "s⁻¹"), ("heating_uK_s", "Recoil heating", "µK/s")):
            if num[key] is not None:
                card.add_row(label, f"{units.number(num[key])} {unit}")
        if not card.rows:
            card.add_note("No summary values in this file.")
        return card
    def _stark_card(self, d: dict) -> Card:
        card = self._card("stark", "Stark map")
        if d.get("state"):
            card.add_row("State", str(d["state"]))
        if self._number(d.get("mj")) is not None:
            card.add_row("m<sub>j</sub>", spin_text(d["mj"]))
        fields = [f for f in d.get("fields_V_cm") or [] if self._number(f) is not None]
        if fields:
            card.add_row("Field range", f"{units.number(min(fields))}–{units.number(max(fields))} V/cm")
            card.add_row("Field", "ac" if d.get("mode") == "ac" else "dc")
        pol = d.get("polarizability")
        if isinstance(pol, dict) and self._number(pol.get("alpha0")) is not None:
            unit = str(pol.get("unit", "MHz/(V/cm)^2")).replace("^2", "²")
            card.add_section("Polarizability")
            card.add_row("α<sub>0</sub>", f"{units.number(pol['alpha0'])} {unit}")
            if self._number(pol.get("alpha2")):
                card.add_row("α<sub>2</sub>", f"{units.number(pol['alpha2'])} {unit}")
        it = self._number(d.get("inglis_teller_V_cm"))
        ion: dict = d["ionisation"] if isinstance(d.get("ionisation"), dict) else {}
        crossings = [c for c in d.get("crossings") or [] if isinstance(c, dict)]
        if it is not None or self._number(ion.get("onset_V_cm")) is not None or crossings:
            card.add_section("Fields")
        if it is not None:
            card.add_row("Inglis–Teller", f"{units.number(it)} V/cm")
        if self._number(ion.get("onset_V_cm")) is not None:
            rate = self._number(ion.get("rate_MHz"))
            card.add_row("Ionisation onset", f"{units.number(ion['onset_V_cm'])} V/cm"
                         + (f" ({units.number(rate)} MHz)" if rate is not None else ""))
        if crossings:
            c = crossings[0]
            card.add_row("First crossing", f"{self._format_value(c.get('field_V_cm'))} V/cm")
            if self._number(c.get("gap_MHz")) is not None:
                card.add_row("Its gap", units.show(float(c["gap_MHz"]) * 1e6, "frequency"))
        return card

    def _pair_card(self, d: dict) -> Card:
        card = self._card("pair", "Pair potential")
        if d.get("state1"):
            card.add_row("Pair", f"{d['state1']} + {d.get('state2')}")
            card.add_row("m<sub>j</sub>", f"{spin_text(d.get('mj1'))}, {spin_text(d.get('mj2'))}")
            card.add_row("θ", f"{units.number(d.get('theta_deg') or 0)}°")
        c6 = d.get("c6")
        if isinstance(c6, dict) and self._number(c6.get("chosen")) is not None:
            card.add_row("C<sub>6</sub>", f"{units.number(c6['chosen'])} {str(c6.get('unit', 'GHz µm^6')).replace('^6', '⁶')}")
        c3 = d.get("c3")
        if isinstance(c3, dict) and c3.get("resonant") and self._number(c3.get("chosen")) is not None:
            card.add_row("C<sub>3</sub>", f"{units.number(c3['chosen'])} {str(c3.get('unit', 'GHz µm^3')).replace('^3', '³')}")
        block = d.get("blockade")
        if isinstance(block, dict) and self._number(block.get("R_diagonalised_um")) is not None:
            rabi = self._number(block.get("rabi_MHz"))
            card.add_row("Blockade radius", f"{units.number(block['R_diagonalised_um'])} µm"
                         + (f" (Ω/2π = {units.number(rabi)} MHz)" if rabi is not None else ""))
        leroy = self._number(d.get("leroy_um"))
        if leroy is not None:
            card.add_row("Le Roy radius", f"{units.number(leroy)} µm")
        field, b = self._number(d.get("field_V_cm")), self._number(d.get("b_gauss"))
        if field:
            card.add_row("Electric field", f"{units.number(field)} V/cm")
        if b:
            card.add_row("Magnetic field", f"{units.number(b)} G")
        channels = [c for c in d.get("channels") or [] if isinstance(c, dict) and self._number(c.get("share")) is not None]
        if channels:
            top = max(channels, key=lambda c: c["share"])
            card.add_section("Main Förster channel")
            card.add_row("Pair", str(top.get("pair")))
            if self._number(top.get("forster_ghz")) is not None:
                card.add_row("Defect", units.show(float(top["forster_ghz"]) * 1e9, "frequency"))
            card.add_row("Share of C<sub>6</sub>", f"{100 * top['share']:.0f} %")
        return card

    def _hyperfine_card(self, d: dict) -> Card:
        card = self._card("hyperfine", "Hyperfine / Zeeman")
        nucleus = [(label, d[k], unit) for label, k, unit in (
            ("Isotope", "isotope_A", ""), ("Nuclear spin I", "I", "spin"), ("Magnetic moment μ<sub>I</sub>", "mu_I", "μN"),
            ("Quadrupole moment Q", "Q_barn", "barn"))
            if k in d and not isinstance(d[k], (dict, list))]
        special: dict = d["special"] if isinstance(d.get("special"), dict) else {}
        clock: dict = special["microwave_clock"] if isinstance(special.get("microwave_clock"), dict) else {}
        line: dict = special["cycling_line"] if isinstance(special.get("cycling_line"), dict) else {}
        if nucleus:
            card.add_section("Nucleus")
            for label, value, unit in nucleus:
                card.add_row(label, spin_text(value) if unit == "spin" else self._with_unit(value, unit))
        if clock or line:
            card.add_section("Clock and cycling lines")
        if clock:
            hz = self._number(clock.get("frequency_Hz"))
            if hz is None and self._number(clock.get("frequency_MHz")) is not None:
                hz = float(clock["frequency_MHz"]) * 1e6
            card.add_row("Clock transition", f"{clock.get('state', 'ground')} F = {spin_text(clock.get('F_upper'))} ↔ "
                         f"{spin_text(clock.get('F_lower'))}")
            if hz is not None:
                card.add_row("Clock frequency", units.show(hz, "frequency"))
        if line:
            card.add_row("Cycling transition", f"{line.get('lower')} F = {spin_text(line.get('F_lower'))} → "
                         f"{line.get('upper')} F′ = {spin_text(line.get('F_upper'))}")
        states = [s for s in d.get("states") or [] if isinstance(s, dict)]
        if states:
            has_c = any(self._number(s.get("C_kHz")) for s in states)
            rows = []
            for s in states:
                prev = None
                for f in s.get("F_levels") or [{}]:
                    e, g = self._number(f.get("E_MHz")), self._number(f.get("gF"))
                    step = units.number(e - prev) if e is not None and prev is not None else "—"
                    prev = e
                    rows.append([s.get("label", ""), spin_text(s.get("J")), self._format_value(s.get("A_MHz")),
                                 self._format_value(s.get("B_MHz"))] + ([self._format_value(s.get("C_kHz"))] if has_c else [])
                                + [spin_text(f.get("F")), self._format_value(e), step, self._format_value(g),
                                   units.number(g * MUB_MHZ_PER_G) if g is not None else "—"])
            card.add_table("Hyperfine constants and F-levels",
                           ["State", "J", "A (MHz)", "B (MHz)"] + (["C (kHz)"] if has_c else [])
                           + ["F", "E (MHz)", "From F − 1 (MHz)", "g<sub>F</sub>", "g<sub>F</sub> μ<sub>B</sub>/h (MHz/G)"],
                           rows)
        if not states and not clock:
            card.add_note("No states or clock transition in this file.")
        return card
    def _feshbach_card(self, d: dict) -> Card:
        card = self._card("feshbach", "Feshbach resonances")
        for key, label, unit in (("isotope_A", "Isotope", ""), ("a_bg_default_a0", "a<sub>bg</sub>", "a0"),
                                 ("a_bar_a0", "Mean scattering length ā", "a0")):
            if key in d and self._number(d[key]) is not None:
                card.add_row(label, self._with_unit(d[key], unit))
        resonances = [r for r in d.get("resonances") or [] if isinstance(r, dict)]
        if resonances:
            b0s = [float(r["B0_G"]) for r in resonances if self._number(r.get("B0_G")) is not None]
            card.add_row("Resonances", str(len(resonances)))
            if b0s:
                card.add_row("Field range", f"{min(b0s):.1f} to {max(b0s):.1f} G")
            wide = [r for r in resonances if self._number(r.get("Delta_G")) is not None]
            if wide:
                w = max(wide, key=lambda r: abs(float(r["Delta_G"])))
                card.add_row("Widest", f"{self._format_value(w.get('B0_G'))} G, Δ = {units.number(w['Delta_G'])} G"
                             + (f", {w.get('partial_wave')}-wave" if w.get("partial_wave") else ""))
            rows = [[r.get("label", ""), ket_text(r.get("channel", "")), r.get("partial_wave", ""),
                     self._format_value(r.get("B0_G")), self._format_value(r.get("Delta_G")),
                     self._format_value(r.get("a_bg_a0")), r.get("ref", "")] for r in resonances]
            card.add_table("All resonances", ["Label", "Channel", "Partial wave", "B<sub>0</sub> (G)", "Δ (G)",
                                              "a<sub>bg</sub> (a<sub>0</sub>)", "Reference"], rows)
        else:
            card.add_note("No resonances in this file.")
        return card
    def _build_card(self, key: str, files: dict) -> Card | None:
        d = files.get("lifetimes" if key == "cooling" else key)
        if not isinstance(d, dict):
            return None
        builders = {
            "rydberg": self._rydberg_card, "cimbpt": self._cimbpt_card, "transitions": self._transitions_card,
            "lifetimes": self._lifetimes_card, "cooling": self._cooling_card, "blackbody": self._blackbody_card,
            "polarizability": self._polarizability_card, "tweezer": self._tweezer_card, "stark": self._stark_card,
            "pair": self._pair_card, "hyperfine": self._hyperfine_card, "feshbach": self._feshbach_card,
            "dhf": lambda data: self._ab_initio_card("dhf", "DHF + core polarisation", data),
            "brueckner": lambda data: self._ab_initio_card("brueckner", "Brueckner (DHF + Σ²)", data),
        }
        card = builders[key](d)
        return card.finish() if card is not None else None

    # ------------------------------------------------------------------ refresh

    def _read_files(self) -> tuple[dict, list[tuple[str, str]]]:
        files: dict[str, dict] = {}
        errors = []
        data_dir = Workspace(root=self.root).data_json_dir
        for key, suffixes in FILES.items():
            for suffix in suffixes:
                path = data_dir / f"{self.species}{suffix}"
                if not path.exists():
                    continue
                data, error = self._load_json(path)
                if error:
                    errors.append((path.name, error))
                else:
                    files[key] = data
                break
        return files, errors

    def refresh(self, root, species):
        self.root = Path(root)
        self.species = str(species or "").strip()
        if not self.species:
            self._empty_state()
            return

        files, errors = self._read_files()
        self._files = files
        self._clear_cards()
        ws = Workspace(root=self.root)
        rows = self._stage_states(ws)
        self._stage_files = {stage["id"]: present for stage, _s, present in rows}
        self.header.setText(self._header_html(files))
        self.status.setText(self._status_html(rows))
        self.status.setVisible(bool(rows))

        grouped: list[tuple[str, list[Card]]] = []
        if errors:
            bad = self._card("unreadable", "Unreadable files")
            for name, reason in errors:
                bad.add_row(name, reason)
            grouped.append(("", [bad.finish()]))
        for name, keys in GROUPS:
            cards = [c for c in (self._build_card(k, files) for k in keys) if c is not None]
            if cards:
                grouped.append((name, cards))
        if not grouped:
            note = self._card("none", "No results yet")
            note.add_note("No stage has written results for this species in this folder.")
            grouped.append(("", [note]))
        self._show_cards(grouped)


def card_titles(view: SpeciesOverviewWidget) -> list[str]:
    """The titles of the cards shown, in order (for tests and scripts)."""
    return [card.title_text for card in view._cards]
