"""What a stage produces, for the panel under its description: its page and the page's tabs, its data
file, the stages that read that file and the Figures templates drawn from it, for the species' mode."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

from qali.core import species_data
from qali.core.workspace import Workspace

from .stages import PIPELINE

# The page template each stage writes, whose tabs are listed.
PAGE_TEMPLATE = {
    "cimbpt": "cimbpt_page.html", "blackbody": "plotinteractive_bbr.html", "hyperfine": "hyperfine_page.html",
    "feshbach": "feshbach_page.html", "spectra": "spectrum_page.html", "response": "plotinteractive_response.html",
    "orbital3d": "orbital3d.html", "stark": "stark_page.html", "pair": "pair_page.html",
    "compare": "compare_page.html",
}
# Tabs a two-valence atom's page has (the others are one-electron blocks it leaves out).
TWO_TABS = {"blackbody": ("Shifts vs T", "Depopulation")}
# Data-only stages whose numbers are drawn on another stage's page.
SHOWN_ON = {"polarizability": "Polarizability page (Polarizability, Magic wavelengths)",
            "tweezer": "Polarizability page (Tweezer)"}
_TAB = re.compile(r'role="tab"[^>]*>([^<]+)<')


@dataclass(frozen=True)
class Line:
    kind: str                 # "page" | "data" | "shown" | "read" | "figures" | "replot"
    text: str
    detail: str = ""          # after the file name: a page's tabs
    path: Path | None = None  # the file, when it is one
    exists: bool = False


def page_tabs(stage_id: str, two: bool) -> tuple[str, ...]:
    if two and stage_id in TWO_TABS:
        return TWO_TABS[stage_id]
    name = PAGE_TEMPLATE.get(stage_id)
    if not name:
        return ()
    from qali.report_templates import load

    try:
        return tuple(html.unescape(t).strip() for t in _TAB.findall(load(name)))
    except OSError:
        return ()


def _flag_names(stage: dict, mode: str) -> set[str]:
    return {f["name"] for f in stage.get("flags", []) if f.get("mode") in (None, mode)}


def readers(data_stem: str, mode: str) -> list[str]:
    """Labels of the stages (for this mode) with an option to read <species>_<data_stem>.json."""
    flag = f"--{'orca' if data_stem == '' else data_stem.removesuffix('_out')}-file"
    skip = [x for x in species_data.ONE_ELECTRON_ONLY if x != "rydberg"] if mode == "two" else ["cimbpt"]
    return [str(s["label"]) for s in PIPELINE if s.get("id") not in skip and flag in _flag_names(s, mode)]


def figure_templates(data_stem: str, species: str) -> list[str]:
    from qali.figures import templates as T

    out = []
    for name, (title, _fn) in T.TEMPLATES.items():
        if name != "builder" and data_stem in T.inputs_of(name, {}, species):
            out.append(title.split(" (")[0].split(":")[0])
    return out


def produces(stage: dict, species: str, root: Path | str | None) -> list[Line]:
    """What *stage* writes for *species* (blank: no species picked), with which files are there already."""
    two = bool(species) and species_data.structure_mode(species) == "two"
    mode = "two" if two else "one"
    el = species or "<el>"
    ws = Workspace(root=Path(root)) if root else None
    lines: list[Line] = []
    stems: list[str] = []
    for rel in stage.get("outputs", []):
        path = ws.output_path(rel.format(el=el)) if ws and species else None
        name = rel.format(el=el).rsplit("/", 1)[-1]
        have = bool(path and path.is_file())
        if rel.endswith(".html"):
            lines.insert(0, Line("page", name, path=path, exists=have, detail=" · ".join(page_tabs(stage["id"], two))))
        else:
            lines.append(Line("data", name, path=path, exists=have))
            m = re.match(r"^data/\{el\}_?(.*)\.json$", rel)
            if m:
                stems.append(m.group(1))
    if stage["id"] in SHOWN_ON:
        lines.append(Line("shown", SHOWN_ON[stage["id"]]))
    read = [r for s in stems for r in readers(s, mode) if r != stage["label"]]
    if read:
        lines.append(Line("read", ", ".join(dict.fromkeys(read))))
    figs = [f for s in stems if s for f in figure_templates(s, species)]
    if figs:
        lines.append(Line("figures", ", ".join(dict.fromkeys(figs))))
    if stage.get("replot"):
        lines.append(Line("replot", "Generate plot from... redraws their page, no calculation"))
    return lines


_HEAD = {"page": "Page", "data": "Data", "shown": "Shown on", "read": "Read by", "figures": "Figures",
         "replot": "Saved runs"}


def produces_html(lines: list[Line]) -> str:
    """The panel text: one point per line; an existing file is a link (plot: or json: and its path)."""
    if not lines:
        return ""
    rows = ["<b>Produces</b>"]
    for ln in lines:
        text = html.escape(ln.text)
        if ln.path is not None and ln.exists:
            scheme = "plot" if ln.kind == "page" else "json"
            text = f'&#10003; <a href="{scheme}:{html.escape(str(ln.path))}">{text}</a>'
        elif ln.kind in ("page", "data") and ln.path is not None:
            text += " (not yet)"
        if ln.detail:
            text += f"<br>&nbsp;&nbsp;&nbsp;{html.escape(ln.detail)}"
        rows.append(f"{_HEAD[ln.kind]}: {text}")
    return "<br>".join(rows)
