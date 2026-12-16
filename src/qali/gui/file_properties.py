"""Right-click > Properties... on a Plots / Data / Shared entry: dates, size, version stamp and status."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from qali.core import stamps

_STATUS_TEXT = {"current": "Current", "outdated": "Outdated", "unknown": "Unknown"}
_INPUT_TEXT = {"unchanged": "unchanged", "changed": "changed", "rerun": "rerun since", "gone": "gone"}
_TIP_REASONS = 3
_INPUT_ORDER = ("rerun", "changed", "gone", "unchanged")
_ALL_INPUTS_ROWS = 10                       # the full list shows this many rows, then scrolls
_SUMMARY_KEYS = ("species_id", "element", "label", "kind", "charge", "method", "n_start", "n_max", "n_states",
                 "n_transitions", "gs_label", "isotope", "alpha0_au", "C6_au", "T_K", "units")


def _size(size: int) -> str:
    n = float(size)
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{int(n):,} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return str(size)


def _local(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def created_time(st: os.stat_result) -> float | None:
    """The file's creation time where the system records one (Windows, macOS, some Linux file systems)."""
    birth = getattr(st, "st_birthtime", None)
    if birth:
        return float(birth)
    return float(st.st_ctime) if sys.platform == "win32" else None


def file_summary(path: Path) -> dict:
    """Everything the dialog shows, as plain values (also used by the tests)."""
    st = path.stat()
    out: dict[str, Any] = {"name": path.name, "folder": str(path.parent), "size": _size(st.st_size),
           "created": (_local(c) if (c := created_time(st)) else "not recorded by this system"),
           "modified": _local(st.st_mtime), "stamp": stamps.read_stamp(path)}
    out["status"], out["reasons"] = stamps.status(path)
    out["inputs"] = stamps.input_report(path, out["stamp"]) if out["stamp"] else []
    fields = {}
    if path.suffix.lower() == ".json" and st.st_size < 64 * 1024 * 1024:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            fields = {k: data[k] for k in _SUMMARY_KEYS
                      if data.get(k) is not None and not isinstance(data[k], (dict, list))}
            inputs = data.get("inputs")
            if isinstance(inputs, dict) and inputs:
                fields["inputs"] = ", ".join(f"{k}: {v}" for k, v in inputs.items() if not isinstance(v, (dict, list)))
    out["fields"] = fields
    return out


class FilePropertiesDialog(QDialog):
    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Properties: {path.name}")
        self.setMinimumWidth(600)
        info = file_summary(path)
        v = QVBoxLayout(self)

        def form(title: str) -> QFormLayout:
            box = QGroupBox(title)
            f = QFormLayout(box)
            f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            v.addWidget(box)
            return f

        def value(text: str) -> QLabel:
            lab = QLabel(text)
            lab.setWordWrap(len(text) > 48)       # short values on one line; paths, commands and reasons wrap
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            return lab

        f = form("File")
        for key, label in (("name", "Name"), ("folder", "Folder"), ("size", "Size"), ("created", "Created"),
                           ("modified", "Modified")):
            f.addRow(label, value(info[key]))

        f = form("Made by")
        st = info["stamp"]
        if st:
            gen = st.get("generated_utc", "")
            try:
                gen = datetime.fromisoformat(gen).astimezone().strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                pass
            now = stamps.STAGE_REVISIONS.get(st.get("stage", ""), 1)
            f.addRow("Qali version", value(str(st.get("version", "?"))))
            f.addRow("Stage", value(str(st.get("stage", "?"))))
            f.addRow("Stage revision", value(f"{st.get('revision', '?')} (current: {now})"))
            f.addRow("Generated", value(gen))
            f.addRow("Command", value(str(st.get("command", ""))))
        elif not info["reasons"]:
            f.addRow(value("No version stamp."))
        status = QLabel(_STATUS_TEXT.get(info["status"], info["status"]))
        status.setObjectName("fileStatus")
        f.addRow("Status", status)
        for reason in info["reasons"]:
            f.addRow("", value(reason))

        if info["inputs"]:
            v.addWidget(_inputs_box(info["inputs"], value))

        if info["fields"]:
            f = form("Contents")
            for k, val in info["fields"].items():
                f.addRow(k, value(str(val)))

        self.adjustSize()
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        v.addWidget(buttons)


def input_counts(rows: list[dict]) -> str:
    """'26 unchanged, 1 rerun since': the inputs by state, the ones that matter first."""
    counts = {s: sum(r["state"] == s for r in rows) for s in _INPUT_ORDER}
    return ", ".join(f"{n} {_INPUT_TEXT[s]}" for s, n in counts.items() if n)


def _state_text(row: dict) -> str:
    text = _INPUT_TEXT.get(row["state"], row["state"])
    return f"{text}, {row['note']}" if row["note"] else text


def _inputs_box(rows: list[dict], value: Callable[[str], QLabel]) -> QGroupBox:
    """The inputs: a count line, the ones not unchanged, and the full list folded away."""
    box = QGroupBox("Inputs")
    lay = QVBoxLayout(box)
    lay.addWidget(QLabel(f"{len(rows)} files and tables read: {input_counts(rows)}."))
    flagged = sorted((r for r in rows if r["state"] != "unchanged"), key=lambda r: _INPUT_ORDER.index(r["state"])
                     if r["state"] in _INPUT_ORDER else 0)
    if flagged:
        f = QFormLayout()
        f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        for row in flagged:
            f.addRow(value(row["name"]), value(_state_text(row)))
        lay.addLayout(f)
    toggle = QToolButton()
    toggle.setObjectName("allInputsToggle")
    toggle.setCheckable(True)
    toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    toggle.setArrowType(Qt.RightArrow)
    toggle.setText(f"All {len(rows)} inputs")
    toggle.setAutoRaise(True)
    tree = QTreeWidget()
    tree.setObjectName("allInputs")
    tree.setHeaderLabels(["Input", "State"])
    tree.setRootIsDecorated(False)
    tree.setAlternatingRowColors(True)
    tree.setSelectionMode(QAbstractItemView.NoSelection)
    tree.setFocusPolicy(Qt.NoFocus)
    for row in sorted(rows, key=lambda r: (_INPUT_ORDER.index(r["state"]) if r["state"] in _INPUT_ORDER else 0,
                                           r["name"].lower())):
        tree.addTopLevelItem(QTreeWidgetItem([row["name"], _state_text(row)]))
    tree.resizeColumnToContents(0)
    row_h = tree.sizeHintForRow(0) if tree.sizeHintForRow(0) > 0 else tree.fontMetrics().height() + 4
    tree.setFixedHeight(row_h * min(len(rows), _ALL_INPUTS_ROWS) + tree.header().sizeHint().height()
                        + 2 * tree.frameWidth() + 2)
    tree.setVisible(False)

    def show(on: bool) -> None:
        toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        tree.setVisible(on)
        if box.window() is not None:
            box.window().adjustSize()

    toggle.toggled.connect(show)
    lay.addWidget(toggle)
    lay.addWidget(tree)
    return box


def status_mark(path: Path) -> tuple[str, str, bool]:
    """(prefix for the list entry, tooltip, italic) for an output file in the Plots / Data / Shared lists."""
    state, reasons = stamps.status(path)
    st = stamps.read_stamp(path)
    if state == "outdated":
        more = len(reasons) - _TIP_REASONS
        return "⚠ ", "Outdated. " + " ".join(reasons[:_TIP_REASONS]) + (f" +{more} more." if more > 0 else ""), False
    if st is None or state == "unknown":
        return "", " ".join(reasons[:_TIP_REASONS]), bool(reasons)
    when = st.get("generated_utc", "")[:10]
    return "", f"Made by Qali {st.get('version')} ({st.get('stage')}), {when}.", False


__all__ = ["FilePropertiesDialog", "created_time", "file_summary", "input_counts", "status_mark"]
