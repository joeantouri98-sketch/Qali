"""Preferences > Tables and variables: Qali's built-in numbers, viewable and editable.

Constant tables (values written in the code) are edited in place and saved as overrides on Apply/OK; packaged data
files (NIST lines and levels, moments, extrapolation anchors) open read-only with Ctrl+F and are edited as a copy.
The packaged originals are never changed (see :mod:`qali.core.user_tables`).
"""

from __future__ import annotations

import csv
import math
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qali.core import species_data, user_tables

PUBLISHED_NOTICE_KEY = "tables/hide_published_lines_notice"


def _fallback_text(el: str, line: str, D_alt: float | None, src_alt: str | None) -> str:
    """What an unticked line of *el* uses, for a hover."""
    from qali.physics.polarizability_core import PUBLISHED_LINES

    if not D_alt:
        return "Unticked, the line has no value from another source."
    if src_alt in ("NIST", "precision"):
        return f"Unticked, it uses NIST's value, |D| = {D_alt:.4g}."
    what = "the literature multiplet average" if src_alt == "literature" else f"the {src_alt} model value"
    same = abs(D_alt - PUBLISHED_LINES.get(el, {}).get(line, 0.0)) < 1e-3
    return f"Unticked, it uses {what}, |D| = {D_alt:.4g}" + (", the same as the published value." if same else ".")


def _line_name(key: str) -> str:
    """``"Cs / 6p1/2-5d3/2"`` -> ``"Cs 6p1/2-5d3/2"``."""
    return key.replace(" / ", " ", 1)
from qali.core.paths import OVERRIDABLE_TREES, resource_root

from .dataset_editor import DatasetEditorDialog
from .find_bar import with_find_bar
from .theme import mono_font

_FILE_SUFFIXES = {".csv", ".json", ".txt"}
_SKIP = {("extrapolation", "model_params.json")}          # has its own page (Extrapolator)
_MARK = QColor(255, 213, 79, 70)


def _species_of_rows(table_id: str, keys) -> list[str]:
    """The species a table's rows belong to, in order of first appearance; [] if any row is not keyed by a species."""
    from qali.core.species import parse_species_id

    out: list[str] = []
    for key in keys:
        part = user_tables.element_of(table_id, key)
        try:
            ok = parse_species_id(part)[0] == part
        except Exception:
            ok = False
        if not ok:
            return []
        if part not in out:
            out.append(part)
    return out


def _fmt(v: float) -> str:
    return f"{v:.10g}"


def data_files() -> dict[str, list[tuple[str, ...]]]:
    """Packaged files the user may edit, by tree: ``{"f_values": [("f_values", "Cs_lines.csv"), ...]}``."""
    out: dict[str, list[tuple[str, ...]]] = {}
    for tree in OVERRIDABLE_TREES:
        base = resource_root() / tree
        files = []
        for p in sorted(base.rglob("*")) if base.is_dir() else []:
            rel = p.relative_to(resource_root()).parts
            if p.is_file() and p.suffix.lower() in _FILE_SUFFIXES and rel[1:2] != ("tables",) and rel not in _SKIP:
                files.append(rel)
        if files:
            out[tree] = files
    return out


class AddRowDialog(QDialog):
    """Name and value of one new row; refuses a row the table already has."""

    def __init__(self, table_id: str, existing: dict[str, float | None], parent=None, element: str | None = None):
        super().__init__(parent)
        self.table_id, self.existing = table_id, existing
        info = user_tables.BY_ID[table_id]
        self.setWindowTitle(f"Add to {info.title}")
        form = QFormLayout(self)
        self.boxes = [QLineEdit() for _ in user_tables.key_fields(table_id)]
        for label, box in zip(user_tables.key_fields(table_id), self.boxes):
            form.addRow(label, box)
        if element:
            self.boxes[0].setText(element)
            self.boxes[0].setReadOnly(True)
        self.value = QLineEdit()
        self.fields: dict[str, QLineEdit] = {}
        if user_tables.ADDABLE[table_id].kind == "record":
            holder = QWidget()
            inner = QFormLayout(holder)
            for name, kind in user_tables.record_fields(table_id):
                box = QLineEdit("user" if name == "source" else "")
                unit = user_tables.unit(table_id, name)
                inner.addRow(name + (f" ({unit})" if unit else ""), box)
                self.fields[name] = box
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(holder)
            area.setMinimumSize(420, 320)
            form.addRow(area)
        else:
            self.value.setPlaceholderText(info.unit or "number")
            label = "|D|" if user_tables.ADDABLE[table_id].kind == "line" else "Value"
            form.addRow(label + (f" ({info.unit})" if info.unit else ""), self.value)
        self.sigma: QLineEdit | None = None
        if user_tables.ADDABLE[table_id].kind == "line":
            self.sigma = QLineEdit()
            self.sigma.setPlaceholderText("optional; 10 % of |D| if left empty")
            form.addRow(f"Uncertainty ({info.unit})", self.sigma)
        self.source = QLineEdit()
        self.source.setPlaceholderText("optional, e.g. paper or measurement")
        form.addRow("Source", self.source)
        self.use = QCheckBox("Use instead of the computed value")
        if table_id in user_tables.FLAGGABLE:
            form.addRow(self.use)
        if table_id == "published.lines":
            self.use.setText("Use in Polarizability and Lifetimes")
            self.use.setChecked(True)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #d9534f;")
        form.addRow(self.error)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self.result_row: tuple[str, float | dict, str] | None = None

    def accept(self) -> None:
        try:
            key, _path = user_tables.make_key(self.table_id, [b.text() for b in self.boxes])
            if user_tables.ADDABLE[self.table_id].kind == "line":     # the same line written the other way round
                el, line = key.split(" / ", 1)
                flipped = f"{el} / " + "-".join(reversed(line.split("-", 1)))
                if flipped.lower() in {k.lower() for k in self.existing}:
                    key = next(k for k in self.existing if k.lower() == flipped.lower())
            if key.lower() in {k.lower() for k in self.existing}:
                have = self.existing[next(k for k in self.existing if k.lower() == key.lower())]
                raise ValueError(f"{key} is already in this table" + (f" ({_fmt(have)})" if have is not None else "") + ". Edit its rows instead.")
            value: dict | float
            if self.fields:
                value = user_tables.check_record(self.table_id, key, {n: b.text() for n, b in self.fields.items()})
            else:
                value = user_tables.check_value(self.table_id, self.value.text())
            self.sigma_value = None
            if self.sigma is not None and self.sigma.text().strip():
                try:
                    self.sigma_value = float(self.sigma.text().replace(",", "."))
                except ValueError:
                    raise ValueError("Uncertainty must be a number.") from None
                if not math.isfinite(self.sigma_value) or self.sigma_value < 0:
                    raise ValueError("Uncertainty must be zero or more.")
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.result_row = (key, value, self.source.text().strip())
        super().accept()


class TablesPage(QWidget):
    changed = Signal()

    def __init__(self, root: Path, parent=None, element: str | None = None, species: str | None = None):
        super().__init__(parent)
        self.root = Path(root)
        self.species_id = species or element        # the id the data files are named after (Na_c1.csv)
        self.element = element                      # None: every table; a symbol: only that element's rows and files
        self._overrides: dict[str, dict] = {t: dict(r) for t, r in user_tables.load_overrides().items()}
        self._additions: dict[str, dict] = {t: {k: dict(r) for k, r in rows.items()} for t, rows in user_tables.load_additions().items()}
        self._flags: dict[str, dict[str, bool]] = {t: dict(r) for t, r in user_tables.load_flags().items()}
        self._at_open = deepcopy((self._overrides, self._additions, self._flags))    # for Cancel after Apply
        self.applied = False
        self._table_id: str | None = None
        self._file: tuple[str, ...] | None = None
        self._building = False
        self._bulk: list[str] | None = None          # rows ticked by Override all / none, for one note
        self._notice: QMessageBox | None = None
        self._notice_check: QCheckBox | None = None

        outer = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split)

        left = QWidget()
        left.setMinimumWidth(340)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter tables and files")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_tree)
        lv.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.currentItemChanged.connect(self._picked)
        lv.addWidget(self.tree, 1)
        split.addWidget(left)

        self.stack = QStackedWidget()
        self.intro = QLabel("Pick a table or a file.")
        self.intro.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.intro.setTextFormat(Qt.RichText)
        self.intro.setWordWrap(True)
        self.intro.setContentsMargins(16, 4, 8, 8)
        self.stack.addWidget(self.intro)                                              # 0
        split.addWidget(self.stack)
        split.setStretchFactor(1, 1)
        split.setSizes([360, 660])
        self._build_table_view()                                                       # 1
        self._build_file_view()                                                        # 2
        self._fill_tree()
        self._update_intro()

    def _update_intro(self) -> None:
        """The page shown before anything is picked: this element's data, or what has been edited."""
        if self.element:
            self.intro.setText(self.summary())
            return
        edited = [user_tables.BY_ID[t].title for t in (info.table_id for info in user_tables.TABLES)
                  if self._is_edited(t)]
        if edited:
            self.intro.setText("<b>Edited tables</b><br>" + "<br>".join(f"&middot; {t}" for t in edited)
                               + "<br><br>Pick a table or a file.")
        else:
            self.intro.setText("Nothing edited yet.<br><br>Pick a table or a file.")

    # --- tree --------------------------------------------------------------------------
    def _fill_tree(self) -> None:
        self.tree.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        for info in user_tables.TABLES:
            have = bool(self.element and user_tables.element_rows(info.table_id, self.element))
            if self.element and not have and info.table_id not in user_tables.ADDABLE:
                continue
            g = groups.get(info.group) or QTreeWidgetItem(self.tree, [info.group])
            groups[info.group] = g
            unused = bool(self.species_id) and not species_data.table_used(info.table_id, self.species_id or "")
            tag = ("  ·  edited" if self._is_edited(info.table_id) else "  ·  not used" if self.element and unused
                   else "  ·  missing" if self.element and not have else "")
            item = QTreeWidgetItem(g, [info.title + tag])
            item.setData(0, Qt.UserRole, ("table", info.table_id))
        files = QTreeWidgetItem(self.tree, ["Data files"])
        pattern = user_tables.element_file_pattern(self.element) if self.element else None
        for tree, paths in data_files().items():
            paths = [q for q in paths if pattern is None or pattern.match(q[-1])]
            if not paths:
                continue
            node = QTreeWidgetItem(files, [tree])
            for parts in paths:
                edited = user_tables.file_override(parts) is not None
                leaf = QTreeWidgetItem(node, ["/".join(parts[1:]) + ("  ·  edited" if edited else "")])
                leaf.setData(0, Qt.UserRole, ("file", parts))
        if self.element and not files.childCount():
            self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(files))
        for i in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(i).setExpanded(self.tree.topLevelItem(i).text(0) != "Data files" or bool(self.element))
        self._filter_tree()

    def summary(self) -> str:
        """What this element has and lacks, for the page shown before anything is picked."""
        el = self.element
        sid = self.species_id or el or ""
        two = species_data.structure_mode(sid) == "two"
        unused: list[str] = []
        lines = [f"<b>{el}</b>", "", "<b>Values</b>"]
        for info in user_tables.TABLES:
            n = len([r for r in user_tables.packaged_rows(info.table_id) if user_tables.element_of(info.table_id, r[0]) == el])
            for akey, rec in self._additions.get(info.table_id, {}).items():
                if user_tables.element_of(info.table_id, akey) == el:
                    n += len(user_tables.flatten({akey: rec["record"]})) if "record" in rec else 1
            if two and not species_data.table_used(info.table_id, sid):
                if n or info.table_id in user_tables.ADDABLE:
                    unused.append(info.title)
            elif n:
                lines.append(f"&#10003; {info.title}: {n} value{'s' if n != 1 else ''}")
            elif info.table_id in user_tables.ADDABLE:
                lines.append(f"&#10007; {info.title}: missing, use Add...")
        lines += ["", "<b>Data files</b>"]
        for item in (i for i in species_data.ITEMS if i.kind == "file"):
            if two and not species_data.item_used(item, sid):
                unused.append(item.label)
            elif self.species_id and species_data.present(item, self.species_id, el or ""):
                lines.append(f"&#10003; {item.label}" + (" (two-valence, bundled)" if two and item.key == "levels" else ""))
            else:
                lines.append(f"&#10007; {item.label}: missing (use Set up missing data...)")
        if two:
            from qali.core.workspace import Workspace

            ci = Workspace(root=self.root).data_json_dir / f"{sid}_cimbpt.json"
            lines += ["", "<b>Computed data</b>",
                      f"&#10003; CI+MBPT run ({ci.name})" if ci.is_file() else
                      "&#10007; CI+MBPT run: not yet. Run CI+MBPT first; Lifetimes, Polarizability, Blackbody "
                      "and Tweezer read it."]
            if unused:
                lines += ["", f"<b>Not used for {sid}</b> (two valence electrons: the one-electron stages do not apply)"]
                lines += [f"&ndash; {t}" for t in unused]
        return "<br>".join(lines)

    def _filter_tree(self, *_) -> None:
        needle = self.search.text().strip().lower()

        def show(item: QTreeWidgetItem) -> bool:
            kids = [show(item.child(i)) for i in range(item.childCount())]
            hit = (not needle) or needle in item.text(0).lower() or any(kids)
            item.setHidden(not hit)
            if needle and any(kids):
                item.setExpanded(True)
            return hit

        for i in range(self.tree.topLevelItemCount()):
            show(self.tree.topLevelItem(i))

    def _picked(self, item, _prev=None) -> None:
        data = item.data(0, Qt.UserRole) if item is not None else None
        if not data:
            self.stack.setCurrentIndex(0)
        elif data[0] == "table":
            self._show_table(data[1])
        else:
            self._show_file(tuple(data[1]))

    # --- constant tables -----------------------------------------------------------------
    def _build_table_view(self) -> None:
        page = QWidget()
        v = QVBoxLayout(page)
        head = QHBoxLayout()
        self.table_title = QLabel("")
        f = self.table_title.font()
        f.setBold(True)
        self.table_title.setFont(f)
        head.addWidget(self.table_title)
        head.addStretch(1)
        self.species_filter = QComboBox()                  # tables keyed by species: one species' rows at a time
        self.species_filter.setToolTip("Show the rows of one species")
        self.species_filter.currentIndexChanged.connect(self._species_picked)
        self.species_filter.setVisible(False)
        head.addWidget(self.species_filter)
        self.row_filter = QLineEdit()
        self.row_filter.setPlaceholderText("Filter rows")
        self.row_filter.setClearButtonEnabled(True)
        self.row_filter.textChanged.connect(self._filter_rows)
        head.addWidget(self.row_filter)
        self.ovr_all = QPushButton("Override all")
        self.ovr_all.setToolTip("Tick Override on the rows shown")
        self.ovr_all.clicked.connect(lambda: self._tick_all(True))
        self.ovr_none = QPushButton("Override none")
        self.ovr_none.setToolTip("Untick Override on the rows shown")
        self.ovr_none.clicked.connect(lambda: self._tick_all(False))
        head.addWidget(self.ovr_all)
        head.addWidget(self.ovr_none)
        self.add_btn = QPushButton("Add...")
        self.add_btn.clicked.connect(self._add_row)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setToolTip("Remove the selected row you added")
        self.remove_btn.clicked.connect(self._remove_row)
        head.addWidget(self.add_btn)
        head.addWidget(self.remove_btn)
        reset = QPushButton("Reset table")
        reset.clicked.connect(self.reset_table)
        head.addWidget(reset)
        v.addLayout(head)
        self.grid = QTableWidget(0, 6)
        self.grid.setHorizontalHeaderLabels(["Name", "Packaged", "Value", "Unit", "Override", "Source"])
        # Source (Published matrix elements only) is column 5 but shown right after Name: the other columns keep
        # their numbers
        self.grid.horizontalHeader().moveSection(5, 1)
        self.grid.setColumnHidden(5, True)
        self.grid.horizontalHeaderItem(4).setToolTip("Use this value instead of the computed one")
        self.grid.setColumnHidden(4, True)
        self.grid.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.grid.verticalHeader().setVisible(False)
        self.grid.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.grid.itemChanged.connect(self._cell_edited)
        self.grid.itemSelectionChanged.connect(self._update_buttons)
        v.addWidget(with_find_bar(self.grid), 1)
        self.stack.addWidget(page)

    def _show_table(self, table_id: str) -> None:
        self._table_id, self._file = table_id, None
        info = user_tables.BY_ID[table_id]
        self.table_title.setText(info.title)
        self.row_filter.clear()
        self._building = True
        rows = user_tables.packaged_rows(table_id)
        if self.element:
            rows = [r for r in rows if user_tables.element_of(table_id, r[0]) == self.element]
        mine = self._overrides.get(table_id, {})
        added = self._additions.get(table_id, {})
        added_rows: list[tuple[str, float, str]] = []              # (flat key, value, source) of what the user added
        for akey, rec in added.items():
            if self.element and user_tables.element_of(table_id, akey) != self.element:
                continue
            if "record" in rec:
                added_rows += [(k, v, rec.get("source", "")) for k, (_p, v) in user_tables.flatten({akey: rec["record"]}).items()]
            else:
                added_rows.append((akey, rec["value"], rec.get("source", "")))
        published = table_id == "published.lines"
        self._extra_lines: dict[str, tuple[str, ...]] = {}       # added lines, looked up with the packaged ones
        for akey in added if published else ():
            el, _sep, line = akey.partition(" / ")
            self._extra_lines[el] = (*self._extra_lines.get(el, ()), line)
        self.grid.setHorizontalHeaderLabels(["Name", *(("NIST", "Published") if published else ("Packaged", "Value")),
                                             "Unit", "Override", "Source"])
        self.grid.setColumnHidden(5, not published)
        self.grid.clearContents()                          # no cells left over from the table shown before
        self.grid.setRowCount(len(rows) + len(added_rows))
        for r, (key, packaged, _now) in enumerate(rows):
            name, pk = QTableWidgetItem(key), QTableWidgetItem(_fmt(packaged))
            for it in (name, pk):
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self._put_row(r, key, name, pk, _fmt(mine.get(key, packaged)), key in mine)
            if published:
                self._published_cells(r, key, packaged if key in mine else None)
        for r, (key, value, source) in enumerate(added_rows, start=len(rows)):
            name, pk = QTableWidgetItem(key), QTableWidgetItem("added")
            for it in (name, pk):
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            if source:
                name.setToolTip(source)
            self._put_row(r, key, name, pk, _fmt(value), True)
            if published:
                self._published_cells(r, key, None, added=added.get(key))
        self.grid.resizeColumnToContents(1)
        self.grid.resizeColumnToContents(2)
        hdr = self.grid.horizontalHeader()                 # Published: the reference takes the spare width
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents if published else QHeaderView.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch if published else QHeaderView.Interactive)
        self._building = False
        self._fill_species_filter(table_id)
        self._filter_rows("")
        flaggable = table_id in user_tables.FLAGGABLE
        self.grid.setColumnHidden(4, not flaggable)
        self.ovr_all.setVisible(flaggable)
        self.ovr_none.setVisible(flaggable)
        self.add_btn.setVisible(table_id in user_tables.ADDABLE)
        self.remove_btn.setVisible(table_id in user_tables.ADDABLE)
        self._update_buttons()
        self.stack.setCurrentIndex(1)

    def _published_cells(self, r: int, key: str, packaged: float | None, added: dict | None = None) -> None:
        """Row *r* of "Published matrix elements": NIST's |D| in column 1, the value's source in column 5 (shown after
        Name) and as the hover of column 2."""
        from qali.physics import polarizability_core as P

        el, _sep, line = key.partition(" / ")
        lines = getattr(self, "_extra_lines", {}).get(el, ())
        D_alt, src_alt = P.published_line_alternatives(el, lines if line in lines else (*lines, line)).get(line, (None, None))
        nist = self.grid.item(r, 1)
        if src_alt in ("NIST", "precision") and D_alt:
            nist.setText(_fmt(round(D_alt, 4)))
            nist.setToolTip("NIST's f-value as |D|. Used when this row is unticked.")
        else:
            nist.setText("\u2014")
            nist.setToolTip("No NIST value for this line.\n" + _fallback_text(el, line, D_alt, src_alt))
        if added is not None:
            ref = str(added.get("source") or "added by you")
            sigma = added.get("sigma")
            tip = f"{ref}\n\u00b1 {_fmt(sigma)} a.u." if sigma is not None else f"{ref}\n\u00b1 10 % (no uncertainty given)"
        else:
            ref, sigma = P.published_line_sources(el).get(line, ("", None))
            tip = (ref or "No source recorded") + (f"\n\u00b1 {_fmt(sigma)} a.u." if sigma else "")
            if packaged is not None:
                tip += f"\nPackaged value: {_fmt(packaged)}"
        self.grid.item(r, 2).setToolTip(tip)
        src = QTableWidgetItem(ref or "")
        src.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        src.setToolTip(ref or "")
        self.grid.setItem(r, 5, src)

    def _put_row(self, r: int, key: str, name, pk, value_text: str, marked: bool) -> None:
        self.grid.setItem(r, 0, name)
        self.grid.setItem(r, 1, pk)
        self.grid.setItem(r, 2, QTableWidgetItem(value_text))
        assert self._table_id is not None                  # rows are only put when a table is shown
        unit = QTableWidgetItem(user_tables.unit(self._table_id, key))
        unit.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        self.grid.setItem(r, 3, unit)
        if self._table_id in user_tables.FLAGGABLE:
            box = QCheckBox()                          # a real check box, centred, drawn by the app's own style
            box.setChecked(self._flags.get(self._table_id, {}).get(key, False))
            box.toggled.connect(lambda on, k=key: self._ticked(k, on))
            holder = QWidget()
            lay = QHBoxLayout(holder)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setAlignment(Qt.AlignCenter)
            lay.addWidget(box)
            self.grid.setCellWidget(r, 4, holder)
        self._style(r, marked)

    def _is_edited(self, table_id: str) -> bool:
        default = {k: True for k in user_tables.default_flags(table_id)}
        return bool(self._overrides.get(table_id) or self._additions.get(table_id)
                    or self._flags.get(table_id, {}) != default)

    def _set_flag(self, key: str, on: bool) -> None:
        tid = self._table_id
        assert tid is not None
        rows = self._flags.setdefault(tid, {})
        if on:
            rows[key] = True
        else:
            rows.pop(key, None)
        if not rows:
            self._flags.pop(tid, None)

    def override_box(self, row: int) -> QCheckBox | None:
        holder = self.grid.cellWidget(row, 4)
        return holder.findChild(QCheckBox) if holder is not None else None

    def _ticked(self, key: str, on: bool) -> None:
        if not self._building and self._table_id is not None:
            self._set_flag(key, on)
            self._mark_tree_item()
            if self._bulk is None:
                self._explain_tick([key], on)
            else:
                self._bulk.append(key)

    def _tick_all(self, on: bool) -> None:
        self._bulk = []
        try:
            for r in range(self.grid.rowCount()):
                box = self.override_box(r)
                if box is not None and not self.grid.isRowHidden(r):
                    box.setChecked(on)
            changed = self._bulk
        finally:
            self._bulk = None
        if changed:
            self._explain_tick(changed, on)

    def _explain_tick(self, keys: list[str], on: bool) -> None:
        """A short note on what ticking or unticking a row of "Published matrix elements" does."""
        if self._table_id != "published.lines" or not keys:
            return
        from .main_window import open_settings

        settings = open_settings()
        if settings.value(PUBLISHED_NOTICE_KEY, False, type=bool):
            return
        from qali.physics.polarizability_core import published_line_alternatives

        srcs = []
        for k in keys:
            el, _sep, line = k.partition(" / ")
            lines = getattr(self, "_extra_lines", {}).get(el, ())
            srcs.append(published_line_alternatives(el, lines if line in lines else (*lines, line)).get(line, (None, None))[1])
        n_nist = sum(s in ("NIST", "precision") for s in srcs)
        stages = "in Polarizability and Lifetimes"
        if len(keys) == 1:
            what = _line_name(keys[0])
            if on:
                text = f"{what} now uses the published matrix element {stages}."
            elif n_nist:
                text = f"{what} now uses NIST's value {stages}, in place of the published one."
            elif srcs[0] == "literature":
                text = f"NIST has no value for {what}: unticked, it uses the literature multiplet average {stages}."
            elif srcs[0]:
                text = f"NIST has no value for {what}: unticked, it uses the {srcs[0]} model value {stages}."
            else:
                text = f"{what} is no longer used: {stages} take this line from their other sources, if any."
        elif on:
            text = f"These {len(keys)} lines now use the published matrix elements {stages}."
        else:
            text = (f"These {len(keys)} lines now use NIST's value {stages} where NIST has one ({n_nist} of them), "
                    "else the literature multiplet average or a model value.")
        if not on and any(k.startswith("Cs / 6p") and "-5d" in k for k in keys):
            text += ("\n\nFor Cs 6p-5d, NIST's value puts the 6p polarizabilities 5-8 % above the Stark-shift"
                     " measurements and the 5d5/2 lifetime 5 % below the 2020 measurement.")
        text += "\n\nApplies after OK or Apply, at the next run of either stage."
        box = QMessageBox(QMessageBox.Information, "Published matrix elements", text, QMessageBox.Ok, self)
        # Keep our own reference: PySide6 does not keep the check box alive once setCheckBox returns, and reading it
        # back through box.checkBox() after OK then crashes.
        self._notice_check = QCheckBox("Don't show this again", box)
        box.setCheckBox(self._notice_check)
        box.finished.connect(self._notice_closed)
        self._notice = box                          # kept alive while open; open() does not block
        box.open()

    def _notice_closed(self, _result: int) -> None:
        check = self._notice_check
        if check is not None and check.isChecked():
            from .main_window import open_settings

            open_settings().setValue(PUBLISHED_NOTICE_KEY, True)

    def _owner(self, table_id: str | None, key: str | None) -> str | None:
        """The added entry a grid row belongs to (a whole element for a record table), or None."""
        if not table_id or not key or table_id not in user_tables.ADDABLE:
            return None
        added = self._additions.get(table_id, {})
        name = key.split(" / ")[0] if user_tables.ADDABLE[table_id].kind == "record" else key
        return name if name in added else None

    def _update_buttons(self) -> None:
        row = self.grid.currentRow()
        key = self.grid.item(row, 0).text() if row >= 0 and self.grid.item(row, 0) else None
        self.remove_btn.setEnabled(self._owner(self._table_id, key) is not None)

    def _add_row(self) -> None:
        tid = self._table_id
        if tid not in user_tables.ADDABLE:
            return
        existing: dict[str, float | None]
        if user_tables.ADDABLE[tid].kind == "record":
            existing = {el: None for el in user_tables.defaults_top(tid)}
            existing.update({el: None for el in self._additions.get(tid, {})})
        else:
            existing = {k: now for k, _pk, now in user_tables.packaged_rows(tid)}
            existing.update({k: r["value"] for k, r in self._additions.get(tid, {}).items()})
        dlg = AddRowDialog(tid, existing, self, element=self.element)
        if dlg.exec() and dlg.result_row:
            key, value, source = dlg.result_row
            self._additions.setdefault(tid, {})[key] = {("record" if isinstance(value, dict) else "value"): value, "source": source}
            if getattr(dlg, "sigma_value", None) is not None:
                self._additions[tid][key]["sigma"] = dlg.sigma_value
            if dlg.use.isChecked() and tid in user_tables.FLAGGABLE:
                self._table_id = tid
                self._set_flag(key, True)
            self._show_table(tid)
            self._mark_tree_item()
            self.grid.selectRow(self.grid.rowCount() - 1)

    def _remove_row(self) -> None:
        row, tid = self.grid.currentRow(), self._table_id
        key = self._owner(tid, self.grid.item(row, 0).text() if row >= 0 else None)
        if tid and key is not None:
            del self._additions[tid][key]
            if tid in user_tables.FLAGGABLE:
                self._set_flag(self.grid.item(row, 0).text(), False)
            if not self._additions[tid]:
                del self._additions[tid]
            self._show_table(tid)
            self._mark_tree_item()

    def _style(self, row: int, edited: bool) -> None:
        item = self.grid.item(row, 2)
        font = QFont(item.font())
        font.setBold(edited)
        item.setFont(font)
        item.setBackground(_MARK if edited else QColor(0, 0, 0, 0))

    def _cell_edited(self, item) -> None:
        if self._building or self._table_id is None:
            return
        if item.column() != 2:
            return
        key = self.grid.item(item.row(), 0).text()
        owner = self._owner(self._table_id, key)
        if owner is not None:                                         # a row the user added
            rec = self._additions[self._table_id][owner]
            node, *path = (rec["record"], *key.split(" / ")[1:]) if "record" in rec else (rec, "value")
            for k in path[:-1]:
                node = node[k]
            try:
                if "record" in rec:
                    new = user_tables.check_record_value(node[path[-1]], item.text())
                else:
                    new = user_tables.check_value(self._table_id, item.text())
                node[path[-1]] = new
            except ValueError:
                pass
            self._building = True
            item.setText(_fmt(node[path[-1]]))
            self._building = False
            return
        packaged = float(self.grid.item(item.row(), 1).text())
        try:
            value = float(item.text())
            if not math.isfinite(value):
                raise ValueError
        except ValueError:
            self._building = True
            item.setText(_fmt(self._overrides.get(self._table_id, {}).get(key, packaged)))
            self._building = False
            return
        rows = self._overrides.setdefault(self._table_id, {})
        if value == packaged:
            rows.pop(key, None)
        else:
            rows[key] = value
        if not rows:
            self._overrides.pop(self._table_id, None)
        self._style(item.row(), value != packaged)
        self._mark_tree_item()

    def _mark_tree_item(self) -> None:
        item = self.tree.currentItem()
        if item is not None and self._table_id:
            item.setText(0, user_tables.BY_ID[self._table_id].title + ("  ·  edited" if self._is_edited(self._table_id) else ""))
        self._update_intro()
        self.changed.emit()

    def _species_picked(self, _index: int) -> None:
        self._filter_rows(self.row_filter.text())

    def _fill_species_filter(self, table_id: str) -> None:
        """A species choice above tables whose rows belong to two or more species, some with several rows (not in one
        element's dialog)."""
        keys = [self.grid.item(r, 0).text() for r in range(self.grid.rowCount())]
        species = [] if self.element else _species_of_rows(table_id, keys)
        box = self.species_filter
        box.blockSignals(True)
        box.clear()
        box.addItem("All species", "")
        for sp in species:
            n = sum(1 for k in keys if user_tables.element_of(table_id, k) == sp)
            box.addItem(f"{sp} ({n})", sp)
        box.setCurrentIndex(0)
        box.blockSignals(False)
        box.setVisible(len(species) > 1 and len(keys) > len(species))      # not for one row per species

    def _filter_rows(self, text: str) -> None:
        needle = text.strip().lower()
        sp = self.species_filter.currentData() if self.species_filter.isVisibleTo(self) else ""
        for r in range(self.grid.rowCount()):
            key = self.grid.item(r, 0).text()
            hide = (bool(needle) and needle not in key.lower()) or (
                bool(sp) and self._table_id is not None and user_tables.element_of(self._table_id, key) != sp)
            self.grid.setRowHidden(r, hide)

    def reset_table(self) -> None:
        """Drop the edits and added rows of the table on screen (of this element only, in a Properties dialog)."""
        tid = self._table_id
        if not tid:
            return
        flags_before = dict(self._flags.get(tid, {}))
        if self.element:
            def mine(key: str) -> bool:
                return user_tables.element_of(tid, key) == self.element

            changed = False
            for store in (self._overrides, self._additions, self._flags):
                rows = store.get(tid, {})
                for k in [k for k in rows if mine(k)]:
                    del rows[k]
                    changed = True
                if tid in store and not store[tid]:
                    del store[tid]
        else:
            changed = (self._overrides.pop(tid, None) is not None) | (self._additions.pop(tid, None) is not None) \
                | (self._flags.pop(tid, None) is not None)
        for k in user_tables.default_flags(tid):          # the rows that start ticked are ticked again
            if not self.element or user_tables.element_of(tid, k) == self.element:
                self._flags.setdefault(tid, {})[k] = True
        changed = changed or self._flags.get(tid, {}) != flags_before
        if changed:
            self._show_table(tid)
            self._mark_tree_item()

    # --- data files ------------------------------------------------------------------------
    def _build_file_view(self) -> None:
        page = QWidget()
        v = QVBoxLayout(page)
        head = QHBoxLayout()
        self.file_title = QLabel("")
        f = self.file_title.font()
        f.setBold(True)
        self.file_title.setFont(f)
        head.addWidget(self.file_title)
        head.addStretch(1)
        self.edit_btn = QPushButton("Edit...")
        self.edit_btn.clicked.connect(self._edit_file)
        self.revert_btn = QPushButton("Restore original")
        self.revert_btn.clicked.connect(self._revert_file)
        head.addWidget(self.edit_btn)
        head.addWidget(self.revert_btn)
        v.addLayout(head)
        self.viewer = QPlainTextEdit()
        self.viewer.setReadOnly(True)
        self.viewer.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.viewer.setFont(mono_font())
        v.addWidget(with_find_bar(self.viewer), 1)
        self.stack.addWidget(page)

    def _effective(self, parts: tuple[str, ...]) -> Path:
        return user_tables.file_override(parts) or resource_root().joinpath(*parts)

    def _show_file(self, parts: tuple[str, ...]) -> None:
        self._file, self._table_id = parts, None
        path = self._effective(parts)
        edited = user_tables.file_override(parts) is not None
        self.file_title.setText("/".join(parts[1:]) + ("  (edited copy)" if edited else ""))
        try:
            self.viewer.setPlainText(path.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            self.viewer.setPlainText(f"Could not read {path.name}: {exc}")
        self.edit_btn.setEnabled(path.suffix.lower() in (".json", ".csv"))
        self.edit_btn.setToolTip("" if self.edit_btn.isEnabled() else "Only JSON and CSV files can be edited.")
        self.revert_btn.setEnabled(edited)
        self.stack.setCurrentIndex(2)

    def _edit_file(self) -> None:
        parts = self._file
        if parts is None:
            return
        src, target = self._effective(parts), user_tables.override_file_path(parts)
        kind = "json" if src.suffix.lower() == ".json" else "csv"
        try:
            text: str | list[list[str]]
            if kind == "json":
                text = src.read_text(encoding="utf-8")
            else:
                with src.open("r", encoding="utf-8", newline="") as fh:
                    text = list(csv.reader(fh))
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "Edit", f"Could not open {src.name}:\n\n{exc}")
            return
        DatasetEditorDialog(self, dataset_name=src.stem, dataset_type=kind, initial_text=text,
                            default_path=target.parent, file_path=target, root=self.root).exec()
        self._after_file_change(parts)

    def _revert_file(self) -> None:
        parts = self._file
        if parts is None or user_tables.file_override(parts) is None:
            return
        if QMessageBox.question(self, "Restore original", f"Discard your edited copy of {parts[-1]}?") == QMessageBox.Yes:
            user_tables.revert_file(parts)
            self._after_file_change(parts)

    def _after_file_change(self, parts: tuple[str, ...]) -> None:
        clear_caches()
        item = self.tree.currentItem()
        if item is not None:
            item.setText(0, "/".join(parts[1:]) + ("  ·  edited" if user_tables.file_override(parts) else ""))
        self._show_file(parts)
        self.changed.emit()

    # --- Preferences hooks -----------------------------------------------------------------
    def apply(self) -> list[str]:
        """Save the constant-table edits and put them in force in this process; returns what could not be saved."""
        before = set(user_tables.load_overrides()) | set(user_tables.load_additions())
        try:
            user_tables.save_overrides(self._overrides)
            user_tables.save_additions(self._additions)
            user_tables.save_flags(self._flags)
        except (OSError, ValueError) as exc:
            return [f"Tables and variables: {exc}"]
        for table_id in before | set(self._overrides) | set(self._additions):
            try:
                user_tables.reload(table_id)
            except Exception:
                pass
        self.applied = True
        return []

    def undo_apply(self) -> None:
        """Save the tables back as they were when the page opened (Cancel after Apply)."""
        self._overrides, self._additions, self._flags = deepcopy(self._at_open)
        self.apply()
        self.applied = False

    def changed_count(self) -> int:
        """Edited tables plus edited data files."""
        tables = sum(self._is_edited(info.table_id) for info in user_tables.TABLES)
        files = sum(user_tables.file_override(parts) is not None
                    for paths in data_files().values() for parts in paths)
        return tables + files

    def search_texts(self) -> list[str]:
        texts = [info.title for info in user_tables.TABLES] + sorted({info.group for info in user_tables.TABLES})
        texts += ["/".join(parts[1:]) for paths in data_files().values() for parts in paths]
        return texts

    def highlight(self, needle: str) -> int:
        """Filter the tree to what holds *needle*; returns the number of matching tables and files."""
        self.search.setText(needle.strip())
        needle = needle.strip().lower()
        return sum(needle in t.lower() for t in self.search_texts()) if needle else 0

    def reset_everything(self) -> None:
        """Drop every table edit, added row and override tick (kept until Apply, like any edit)."""
        self._overrides, self._additions = {}, {}
        self._flags = {tid: {k: True for k in keys} for tid in user_tables.FLAGGABLE
                       if (keys := user_tables.default_flags(tid))}
        self._fill_tree()
        self.stack.setCurrentIndex(0)
        self._table_id = self._file = None
        self._update_intro()
        self.changed.emit()

    def reset_all(self) -> None:
        """Restore Defaults: the table on screen, or the edited copy of the file on screen."""
        if self._file is not None:
            self._revert_file()
        else:
            self.reset_table()


def clear_caches() -> None:
    """Forget cached reads of the packaged files so an edited copy is picked up at once."""
    try:
        from qali.physics.extrapolation import params
        params._anchor_config_base.cache_clear()
    except Exception:
        pass
