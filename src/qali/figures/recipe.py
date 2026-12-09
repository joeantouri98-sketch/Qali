"""A figure recipe: what to plot and how it looks, saved as a small JSON file (``.qfig``).

A recipe names a template and its parameters, the species, the size (journal and columns) and the style.
The ``axes`` block overrides what the template chose for the first panel (labels, scales, limits, legend).
:func:`resolve` turns a recipe into a :class:`~qali.figures.spec.FigureSpec`.
"""

from __future__ import annotations

import copy
import json
import os

from . import catalog, templates
from .spec import FigureSpec
from .style import default_style, figure_size, latex_problem

VERSION = 2                    # 2: legend_ncol 0 means automatic (version 1 used 1 for that)
LEGEND_LOCS = ["best", "upper right", "upper left", "lower left", "lower right", "center left",
               "center right", "lower center", "upper center", "center"]
LEGEND_CUSTOM = "custom"                              # legend_xy: its upper-left corner, axes fractions
LEGEND_OUTSIDE = {"below the plot": "bottom", "right of the plot": "right"}
SCALES = ["linear", "log", "symlog"]
INSET_SIZE = (0.38, 0.4)                              # width, height as fractions of the axes
INSET_LOCS = {"upper right": (0.58, 0.55), "upper left": (0.08, 0.55),
              "lower right": (0.58, 0.1), "lower left": (0.08, 0.1)}
INSET_CUSTOM = "custom"                               # inset_bounds: [x, y, width, height], axes fractions


def new_recipe(template: str = "builder", species: str = "", journal: str = "aps") -> dict:
    return {
        "qfig": VERSION,
        "template": template,
        "species": species,
        "params": {},
        "inputs": {},                 # {stage: Save as name, or a file path}; missing or "" = the usual output
        "size": {"journal": journal, "columns": 1, "aspect": None, "width_cm": None, "height_cm": None},
        "style": default_style(journal),
        "axes": {"xlabel": "", "ylabel": "", "title": "", "xscale": "", "yscale": "", "linthresh": None,
                 "xmin": None, "xmax": None, "ymin": None, "ymax": None,
                 "xstep": None, "ystep": None,              # spacing of the major ticks; None: automatic
                 "legend": "auto", "legend_loc": "best", "legend_ncol": 0, "legend_frame": False,
                 "legend_xy": None,
                 "inset": "", "inset_loc": "upper right", "inset_bounds": None,      # inset "zoom": the plot again
                 "inset_xlim": None, "inset_ylim": None,
                 "view": {}},           # limits of panels after the first, {"1": {"x": [lo, hi], "y": [lo, hi]}}
    }


def normalized(recipe: dict) -> dict:
    """*recipe* with every key present (older or hand-written files keep working)."""
    base = new_recipe(recipe.get("template", "builder"), recipe.get("species", ""),
                      (recipe.get("size") or {}).get("journal", "aps"))
    out = copy.deepcopy(base)
    old = int(recipe.get("qfig") or VERSION) < 2
    for k, v in recipe.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    if old and int(out["axes"].get("legend_ncol") or 0) == 1:
        out["axes"]["legend_ncol"] = 0                 # version 1: 1 meant the figure's own
    out["qfig"] = VERSION
    return out


def save_recipe(recipe: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(normalized(recipe), f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_recipe(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "qfig" not in data:
        raise ValueError(f"{path} is not a Qali figure recipe.")
    if data.get("template") not in templates.TEMPLATES:
        raise ValueError(f"{path}: unknown template {data.get('template')!r}.")
    return normalized(data)


def resolve(recipe: dict, data_dir: str) -> FigureSpec:
    """The figure *recipe* describes, from the output files in *data_dir*.
    Raises :class:`~qali.figures.templates.TemplateError` with a message for the user when data is missing."""
    r = normalized(recipe)
    name = r["template"]
    if name not in templates.TEMPLATES:
        raise templates.TemplateError(f"Unknown template {name!r}.")
    fn = templates.TEMPLATES[name][1]
    species = r.get("species") or ""
    used = templates.inputs_of(name, r.get("params") or {}, species)
    inputs = {st: v for st, v in (r.get("inputs") or {}).items() if v and st in used}
    for st, v in inputs.items():
        path = catalog.stage_file(species, st, data_dir, v)
        if not os.path.isfile(path):
            raise templates.TemplateError(
                f"No {st} file {path}." if os.path.isabs(v) else
                f"No {species} {st} run named '{v}' in {data_dir}.")
    with catalog.using_inputs(species, inputs):
        res = fn(r.get("params") or {}, species, data_dir, r["style"])
    w, h = figure_size(r["size"], res.aspect)
    spec = FigureSpec(w, h, dict(r["style"]), res.panels, sharex=res.sharex, notes=list(res.notes),
                      table=res.table)
    if inputs:
        spec.notes.append("Input: " + ", ".join(
            f"{st} {os.path.basename(v) if os.path.isabs(v) else repr(v)}" for st, v in inputs.items()) + ".")
    if r["style"].get("usetex") and latex_problem():
        spec.notes.append(latex_problem())
    _apply_axes(spec, r["axes"])
    return spec


def _apply_axes(spec: FigureSpec, ax: dict) -> None:
    if not spec.panels:
        return
    p = spec.panels[0]
    bottom = spec.panels[-1]
    if ax.get("xlabel"):
        bottom.xlabel = ax["xlabel"]
    if ax.get("ylabel"):
        p.ylabel = ax["ylabel"]
    if ax.get("title"):
        p.title = ax["title"]
    for axis in ("x", "y"):
        scale = ax.get(f"{axis}scale")
        if scale in SCALES:
            for q in spec.panels if (axis == "x" and spec.sharex) else [p]:
                setattr(q, f"{axis}scale", scale)
    if ax.get("linthresh"):
        p.linthresh = float(ax["linthresh"])
    for axis in ("x", "y"):
        lo, hi = ax.get(f"{axis}min"), ax.get(f"{axis}max")
        if lo is not None or hi is not None:
            cur = list(getattr(p, f"{axis}lim") or [None, None])
            setattr(p, f"{axis}lim", [lo if lo is not None else cur[0], hi if hi is not None else cur[1]])
            for q in spec.panels if (axis == "x" and spec.sharex) else [p]:
                q.clip = True
    for k, v in (ax.get("view") or {}).items():
        try:
            q = spec.panels[int(k)]
        except (ValueError, IndexError):
            continue
        if isinstance(v, dict):
            if v.get("x"):
                q.xlim = list(v["x"])
            if v.get("y"):
                q.ylim = list(v["y"])
            q.clip = q.clip or bool(v.get("x") or v.get("y"))
    for axis in ("x", "y"):
        step = _positive(ax.get(f"{axis}step"))
        if step:
            for q in spec.panels if (axis == "x" and spec.sharex) else [p]:
                setattr(q, f"{axis}step", step)
    _apply_inset(spec, p, ax)
    mode = ax.get("legend", "auto")
    if mode == "off":
        for q in spec.panels:
            q.legend = None
    elif mode in ("auto", "on"):
        where = ax.get("legend_loc", "best")
        user = int(ax.get("legend_ncol") or 0)
        for q in spec.panels:
            if q.legend is not None or mode == "on":
                own = int((q.legend or {}).get("ncol") or 0)
                leg = {"loc": where if where in LEGEND_LOCS else "best", "ncol": user or (own if own > 1 else 0),   # 0: automatic
                       "frame": bool(ax.get("legend_frame")), "title": (q.legend or {}).get("title")}
                if where in LEGEND_OUTSIDE:
                    leg["outside"] = LEGEND_OUTSIDE[where]
                elif where == LEGEND_CUSTOM:
                    xy = ax.get("legend_xy")
                    if xy and len(xy) == 2 and None not in xy:
                        leg["anchor"] = [float(xy[0]), float(xy[1])]
                q.legend = leg


def _positive(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x > 0 else None


def _range(spec: FigureSpec, raw, what: str):
    """[lo, hi] from the two ends the user typed, or None (with a note when they are equal)."""
    pair = templates._num_pair(raw)
    if raw and len(raw) == 2 and None not in raw and "" not in raw and pair is None:
        spec.notes.append(f"The {what} range was left out: its two ends are equal.")
    return pair


def inset_bounds(ax: dict) -> list[float]:
    """[x, y, width, height] of the inset, as fractions of the axes."""
    where = ax.get("inset_loc") or "upper right"
    b = ax.get("inset_bounds")
    if where == INSET_CUSTOM and b and len(b) == 4 and None not in b:
        return [float(v) for v in b]
    x, y = INSET_LOCS.get(where, INSET_LOCS["upper right"])
    return [x, y, *INSET_SIZE]


ZOOM_SKIPS = {"text", "annotate"}                    # labels and arrows stay on the main plot only


def _apply_inset(spec: FigureSpec, p, ax: dict) -> None:
    """The inset of the first panel: the plot builder's (series on the inset), or a zoom on the plot."""
    has_own = p.inset is not None
    want = ax.get("inset") == "zoom"
    if not has_own and not want:
        return
    xl = _range(spec, ax.get("inset_xlim"), "inset x")
    yl = _range(spec, ax.get("inset_ylim"), "inset y")
    if has_own:
        if (ax.get("inset_loc") or "upper right") != "upper right":      # else the builder's own bounds
            p.inset["bounds"] = inset_bounds(ax)
        if xl:
            p.inset["xlim"] = xl
        if yl:
            p.inset["ylim"] = yl
        return
    if p.axis_break:
        spec.notes.append("No inset: it can't be combined with a broken axis.")
        return
    ops = [copy.deepcopy(o) for o in p.ops if not o.get("on") and o.get("op") not in ZOOM_SKIPS]
    if not ops:
        return
    for o in ops:
        o["on"] = "inset"
    p.ops += ops
    p.inset = {"bounds": inset_bounds(ax), "xlim": xl, "ylim": yl, "xscale": p.xscale, "yscale": p.yscale}
    if not (xl or yl):
        spec.notes.append("The inset shows the whole plot: give it an x or y range to zoom in.")
