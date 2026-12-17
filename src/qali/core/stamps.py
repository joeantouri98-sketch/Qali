"""Version stamps on stage outputs, and what they say about a file being current.

Every JSON a stage writes (through :func:`qali.core.fileio.write_json`) starts with a ``"_qali"`` block,
and every HTML page (through ``report_templates.write_offline_report``) carries the same block in a
``<meta name="qali-stamp">`` tag:

    {"version": "3.0.0", "stage": "lifetimes", "revision": 2, "run_id": "9f1c...", "generated_utc": "...",
     "command": "...", "inputs": [{"at": "out", "p": "Cs_rydberg.json", "id": "...", "n": 2311, "h": "..."},
                                  {"table": "constants.c6_expt", "key": "Cs", "h": "..."}]}

``revision`` is the stage's output revision (:data:`STAGE_REVISIONS`). Bump it whenever a stage's
output changes in a way that makes older files wrong (new levels, changed physics), so the GUI can
tell an outdated file from a current one even when the package version stays the same.

``inputs`` lists everything the run read before writing the file, with a content hash: files (found by an
audit hook on ``open`` while the run is active) and the rows of Preferences tables it looked up
(:class:`TrackedTable`). :func:`status` checks each one again. ``at`` says where a path is relative to:
``out`` the output's own folder, ``res`` the bundled resources, ``tab`` the user's edited copies
(``tables/files``), ``abs`` nowhere.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import uuid
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from datetime import datetime, UTC
from functools import wraps
from pathlib import Path
from typing import Any, cast

STAMP_KEY = "_qali"

# Bump a stage's number when its outputs change meaning or physics (and say why in the CHANGELOG).
STAGE_REVISIONS: dict[str, int] = {
    "orca_to_json": 1,
    "dhf": 2,                 # 2: Rb limit 33690.8000 cm-1 (core/rydberg_defects.json) under the NIST levels
    "brueckner": 3,           # 2: dipoles with structural radiation + normalisation (third order). 3: Rb limit as dhf 2
    "rydberg": 4,             # 2: series with no NIST level start above the core shells of their l (Fr 5f). 3: the missing J partner of a one-J NIST doublet (K 19p-21p1/2, Fr 22d5/2). 4: the Rb limit of core/rydberg_defects.json
    "transitions": 1,
    "lifetimes": 11,         # 2: ground ns->np from the calibrated model (2026-11-17). 3: Numerov inner tail, NIST series outliers (2026-12-10). 4: Na 3s->np from 11p by the model. 5: Fr p<->d model. 6: model potential per J. 7: K lambda 1 with the core pole. 8: Rb lambda 1.10 with the core pole. 9: no J line made from its partner. 10: Cs lambda 0.995. 11: calculation energies, s-p states at them, Li/Na/K s-p model, Fr lambda 0.962
    "polarizability": 12,    # 2: idem; core-polarized continuum dipole. 3: every magic wavelength, practicality. 4: Numerov inner tail. 5: Na 3s->np from 11p by the model. 6: Fr p<->d model. 7: model potential per J. 8: K lambda 1 with the core pole. 9: Rb lambda 1.10 with the core pole. 10: no J line made from its partner. 11: Cs lambda 0.995. 12: calculation energies, s-p states at them, Li/Na/K s-p model, Fr lambda 0.962
    "blackbody": 12,         # 3: shift-vs-T sweep by the exact principal value (no zig-zag above ~600 K). 4: Numerov inner tail. 5: Na 3s->np from 11p. 6: Fr p<->d model. 7: model potential per J. 8: K lambda 1 with the core pole. 9: Rb lambda 1.10 with the core pole. 10: no J line made from its partner. 11: Cs lambda 0.995. 12: calculation energies, s-p states at them, Li/Na/K s-p model, Fr lambda 0.962
    "tweezer": 2, "feshbach": 2, "compare_elements": 2,
    "hyperfine": 1, "plotinteractive": 1, "spectra": 1, "orbital3d": 1,
    "polarizability_page": 2,   # 2: practical-only filter and photons/s for the magic wavelengths
    "scattering_rate": 1, "figure": 1, "runorca": 1,
    "stark": 2,               # 2: s, p, d series and their n_min from core/rydberg_defects.json; NIST levels placed with the NIST limit
    "pair": 2,                # 2: idem (single-atom levels as the Stark stage)
    "cimbpt": 2,             # 2: NIST levels matched by order in each J and parity; repeated labels '#2'
}

# Files made before input lists: which stage writes <El>_<suffix>.json, and the outputs each one reads.
_JSON_STAGE = {
    "rydberg": "rydberg", "transitions": "transitions", "lifetimes": "lifetimes",
    "polarizability": "polarizability", "blackbody": "blackbody", "tweezer": "tweezer",
    "hyperfine": "hyperfine", "feshbach_out": "feshbach", "dhf": "dhf", "brueckner": "brueckner",
    "stark": "stark", "pair": "pair", "cimbpt": "cimbpt",
}
UPSTREAM: dict[str, tuple[str, ...]] = {
    "transitions": ("rydberg",),
    "lifetimes": ("rydberg", "transitions"),
    "polarizability": ("rydberg", "transitions", "lifetimes"),
    "blackbody": ("polarizability", "lifetimes"),
    "tweezer": ("polarizability", "lifetimes"),
    "feshbach_out": ("polarizability",),
}

# Bundled trees that hold data a stage reads; the others (HTMLs, plots, vendor) hold page assets.
DATA_TREES = ("Basis sets", "Moments", "NIST Levels", "core", "data_json", "extrapolation", "f_values",
              "orca_outputs")
_RUNTIME_TREES = ("data", "plots", "orca_outputs")
_CODE_SUFFIXES = frozenset({".py", ".pyc", ".pyd", ".so", ".dll"})

_ACTIVE: ContextVar[dict | None] = ContextVar("qali_stamp", default=None)
_RUN: ContextVar[dict | None] = ContextVar("qali_run", default=None)     # what the active run has read
_QUIET: ContextVar[bool] = ContextVar("qali_quiet", default=False)
_META = re.compile(r'<meta name="qali-stamp" content=\'([^\']*)\'>')
_JSON_HEAD = re.compile(rb'^\{\s*"_qali":\s*')
_HTML_STAMP = re.compile(rb'<meta name="qali-stamp" content=\'[^\']*\'>')
_HEAD = 8192
_MAX_STAMP = 4 * 1024 * 1024


def strip_stamp(data: bytes) -> bytes:
    """The bytes of an output without its stamp (to compare two runs of the same code)."""
    m = _JSON_HEAD.match(data)
    if m:
        try:
            text = data[m.end():].decode("utf-8")
            _obj, end = json.JSONDecoder().raw_decode(text)
        except ValueError:
            return data
        rest = text[end:].lstrip()
        if not rest.startswith(","):
            return data
        return b"{\n  " + rest[1:].lstrip().encode("utf-8")
    return _HTML_STAMP.sub(b"", data, count=1)


# --- the run ------------------------------------------------------------------------------------------
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_HOOKED = False


def _audit(event: str, args: tuple) -> None:
    """Note every file opened for reading while a stage run is active (cheap; filtered when a file is written)."""
    if event != "open":
        return
    run = _RUN.get()
    if run is None or _QUIET.get():
        return
    try:
        path, mode, flags = args[0], args[1], args[2]
        if path is None or isinstance(path, int):
            return
        if mode is not None:
            if any(c in str(mode) for c in "wax+"):
                return
        elif flags and flags & _WRITE_FLAGS:
            return
        run["reads"].setdefault(os.fsdecode(path), None)
    except Exception:                       # never break an open()
        pass


def _install_hook() -> None:
    global _HOOKED
    if not _HOOKED:
        sys.addaudithook(_audit)
        _HOOKED = True


def _new_run_id(stage: str, argv: list[str]) -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH", "")
    if epoch.isdigit():                     # reproducible builds: the same run gets the same id
        return hashlib.sha256("\0".join([stage, *argv, epoch]).encode("utf-8")).hexdigest()[:16]
    return uuid.uuid4().hex[:16]


def _recorder() -> dict:
    return {"reads": {}, "keep": set(), "tables": set()}


@contextlib.contextmanager
def stamping(stage: str, argv: list[str]):
    """Stamp everything written inside the block as an output of *stage* run with *argv*."""
    from qali._version import __version__

    _install_hook()
    token = _ACTIVE.set({"version": __version__, "stage": stage, "revision": STAGE_REVISIONS.get(stage, 1),
                         "run_id": _new_run_id(stage, argv),
                         "command": " ".join(["qali", "--pipeline", stage, *argv])})
    rtok = _RUN.set(_recorder())
    try:
        yield
    finally:
        _RUN.reset(rtok)
        _ACTIVE.reset(token)


def note_input(path: str | os.PathLike) -> None:
    """Record *path* as an input of the active run even if it lies outside the usual folders."""
    run = _RUN.get()
    if run is not None:
        p = os.fspath(path)
        run["reads"].setdefault(p, None)
        run["keep"].add(_norm(p))


def key_text(key: Any) -> str:
    """A table key as text (tuples joined with '-', as in Preferences)."""
    return "-".join(str(k) for k in key) if isinstance(key, tuple) else str(key)


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Nothing read inside the block (files, table rows) is recorded: Qali's own bookkeeping, and tables built
    from files at import, whose rows are recorded when a run looks them up."""
    token = _QUIET.set(True)
    try:
        yield
    finally:
        _QUIET.reset(token)


class TrackedTable(dict):
    """A Preferences table: inside a stage run, the top-level keys looked up are recorded ('*': all of it)."""

    table_id = ""

    def _note(self, key: Any) -> None:
        run = _RUN.get()
        if run is not None and not _QUIET.get():
            run["tables"].add((self.table_id, key_text(key)))

    def __getitem__(self, key):
        self._note(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._note(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._note(key)
        return super().__contains__(key)

    def __iter__(self):
        self._note("*")
        return super().__iter__()

    def keys(self):
        self._note("*")
        return super().keys()

    def items(self):
        self._note("*")
        return super().items()

    def values(self):
        self._note("*")
        return super().values()

    def copy(self):
        self._note("*")
        return dict(super().items())

    def rows_of(self, element: str) -> dict:
        """The rows keyed ``(element, ...)``, recorded as one input (``"<element>-*"``), added rows included."""
        self._note(f"{element}-*")
        return {k: v for k, v in super().items() if isinstance(k, tuple) and k and k[0] == element}


def rows_of(table: dict, element: str) -> dict:
    """The rows of *table* keyed ``(element, ...)``; a :class:`TrackedTable` records them as one input."""
    if isinstance(table, TrackedTable):
        return table.rows_of(element)
    return {k: v for k, v in table.items() if isinstance(k, tuple) and k and k[0] == element}


def remember_reads[F: Callable[..., Any]](fn: F) -> F:
    """Put above a cache decorator: what the first call read (files, table rows) is recorded again on every
    later call, so a cached result still lists its inputs in a second run of the same process."""
    seen: dict[Any, dict] = {}

    @wraps(fn)
    def wrapper(*args, **kwargs):
        outer = _RUN.get()
        if outer is None:
            return fn(*args, **kwargs)
        try:
            key: Any = (args, tuple(sorted(kwargs.items())))
            hash(key)
        except TypeError:
            key = None
        info = getattr(fn, "cache_info", None)
        hits = info().hits if info is not None else 0
        sub = _recorder()
        token = _RUN.set(sub)
        try:
            result = fn(*args, **kwargs)
            hit = info is not None and info().hits > hits
            if hit and key is not None and key not in seen:
                inner = getattr(fn, "__wrapped__", None)      # cached before any run: compute once more to see
                if inner is not None:
                    inner(*args, **kwargs)
        finally:
            _RUN.reset(token)
        if key is not None:
            if key in seen and hit:
                sub = seen[key]
            else:
                seen[key] = sub
        for p in sub["reads"]:
            outer["reads"].setdefault(p, None)
        outer["keep"] |= sub["keep"]
        outer["tables"] |= sub["tables"]
        return result

    if hasattr(fn, "cache_clear"):
        def cache_clear() -> None:
            seen.clear()
            fn.cache_clear()  # type: ignore[attr-defined]
        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
    return cast(F, wrapper)


# --- hashes -----------------------------------------------------------------------------------------
_FILE_HASH: dict[str, tuple[int, int, str]] = {}
_STAMPS: dict[str, tuple[int, int, dict | None]] = {}
_TABLE_HASH: dict[tuple, tuple[tuple, str]] = {}


def _norm(p: str | os.PathLike) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(p)))


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def file_hash(path: str | os.PathLike) -> str | None:
    """Content hash of a file, cached by (size, mtime); None if it cannot be read."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    key = _norm(p)
    hit = _FILE_HASH.get(key)
    if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
        return hit[2]
    try:
        h = _digest(p)
    except OSError:
        return None
    _FILE_HASH[key] = (st.st_size, st.st_mtime_ns, h)
    return h


def _cached_stamp(path: Path) -> dict | None:
    try:
        st = path.stat()
    except OSError:
        return None
    key = _norm(path)
    hit = _STAMPS.get(key)
    if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
        return hit[2]
    stamp = read_stamp(path)
    _STAMPS[key] = (st.st_size, st.st_mtime_ns, stamp)
    return stamp


def _size_mtime(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
    except OSError:
        return 0, 0
    return st.st_size, st.st_mtime_ns


def table_hash(table_id: str, key: str) -> str | None:
    """Hash of one key of a Preferences table as in use now; cached until the user's table files change."""
    from qali.core import user_tables

    if table_id not in user_tables.BY_ID:
        return None
    files = (user_tables.overrides_path(), user_tables.additions_path(), user_tables.flags_path())
    sig = (str(files[0]), *(_size_mtime(f) for f in files))
    hit = _TABLE_HASH.get((table_id, key))
    if hit and hit[0] == sig:
        return hit[1]
    try:
        h = user_tables.key_hash(table_id, key)
    except Exception:
        return None
    _TABLE_HASH[(table_id, key)] = (sig, h)
    return h


# --- writing the stamp ---------------------------------------------------------------------------------
def _roots() -> dict[str, Path | None]:
    out: dict[str, Path | None] = {"tab": None, "res": None, "runtime": None}
    with contextlib.suppress(Exception):
        from qali.core.paths import resource_root
        out["res"] = resource_root()
    with contextlib.suppress(Exception):
        from qali.core.user_tables import tables_dir
        out["tab"] = tables_dir() / "files"
    with contextlib.suppress(Exception):
        from qali.core.workspace import Workspace
        out["runtime"] = Workspace.current().runtime_root
    return out


def _under(p: str, root: Path | None) -> str | None:
    """Absolute path *p* relative to *root* with '/' separators (case kept), or None if it is not inside."""
    if root is None:
        return None
    r = _norm(root).rstrip("\\/")
    if not os.path.normcase(p).startswith(r + os.sep):
        return None
    return p[len(r) + 1:].replace(os.sep, "/")


def _place(raw: str, target: Path, roots: dict, keep: bool) -> tuple[str, str] | None:
    """(at, path) for a file the run read, or None if it is not an input worth recording."""
    p = os.path.abspath(raw)
    name = os.path.basename(p)
    if name.startswith(".") or os.path.splitext(name)[1].lower() in _CODE_SUFFIXES:
        return None
    if (rel := _under(p, roots["tab"])) is not None:
        return "tab", rel
    if (rel := _under(p, roots["res"])) is not None:
        return ("res", rel) if rel.split("/", 1)[0] in DATA_TREES else None
    wanted = keep or _under(p, target.parent) is not None
    if not wanted and (rel := _under(p, roots["runtime"])) is not None:
        wanted = "/" in rel and rel.split("/", 1)[0] in _RUNTIME_TREES
    if not wanted:
        return None
    try:
        return "out", os.path.relpath(os.path.abspath(raw), os.path.abspath(target.parent)).replace(os.sep, "/")
    except ValueError:                      # another drive
        return "abs", os.path.abspath(raw)


def _inputs(run: dict, target: Path, run_id: str) -> list[dict]:
    roots = _roots()
    me = _norm(target)
    files: dict[tuple[str, str], dict] = {}
    for raw in list(run["reads"]):
        if _norm(raw) == me:
            continue
        place = _place(raw, target, roots, _norm(raw) in run["keep"])
        if place is None or place in files:
            continue
        path = Path(raw)
        h = file_hash(path)
        if h is None:
            continue
        entry: dict[str, Any] = {"at": place[0], "p": place[1]}
        if path.suffix.lower() in (".json", ".html"):
            rid = (_cached_stamp(path) or {}).get("run_id")
            if rid == run_id:
                continue                    # written earlier by this same run
            if rid:
                entry["id"] = rid
        entry["n"] = path.stat().st_size
        entry["h"] = h
        files[place] = entry
    tables = []
    with quiet():
        for table_id, key in sorted(run["tables"]):
            th = table_hash(table_id, key)
            if th is not None:
                tables.append({"table": table_id, "key": key, "h": th})
    return [files[k] for k in sorted(files)] + tables


def current(target: str | os.PathLike | None = None) -> dict | None:
    """The stamp for a file written now (with its inputs when *target* is given), or None outside a stage run."""
    base = _ACTIVE.get()
    if base is None:
        return None
    epoch = os.environ.get("SOURCE_DATE_EPOCH", "")       # reproducible builds: a fixed time if asked
    when = datetime.fromtimestamp(int(epoch), UTC) if epoch.isdigit() else datetime.now(UTC)
    st = {**base, "generated_utc": when.isoformat(timespec="seconds")}
    run = _RUN.get()
    if target is not None and run is not None:
        st["inputs"] = _inputs(run, Path(target), base["run_id"])
    return st


def stamp_payload(payload, path: str | os.PathLike | None = None):
    """*payload* with the stamp as its first key (a dict, inside a stage run); unchanged otherwise."""
    st = current(path)
    if st is None or not isinstance(payload, dict):
        return payload
    return {STAMP_KEY: st, **{k: v for k, v in payload.items() if k != STAMP_KEY}}


def stamp_html(html: str, path: str | os.PathLike | None = None) -> str:
    st = current(path)
    if st is None:
        return html
    content = json.dumps(st).replace("&", "&amp;").replace("'", "&#39;")
    tag = f"<meta name=\"qali-stamp\" content='{content}'>"
    k = html.find("<head", 0, 4000)
    if k < 0:                                  # pages that start with their content: the tag goes first,
        d = html.find(">") + 1 if html.lstrip()[:9].lower() == "<!doctype" else 0   # after any doctype
        return html[:d] + tag + html[d:]
    i = html.find(">", k) + 1
    return html[:i] + tag + html[i:]


# --- reading it ------------------------------------------------------------------------------------------
def _decode_json_stamp(text: str) -> dict | None | bool:
    """The stamp at the start of *text*; False if *text* ends before the stamp does."""
    i = text.find(f'"{STAMP_KEY}"')
    if i < 0 or i > 200:
        return None
    j = text.find("{", i)
    if j < 0:
        return False
    try:
        obj, _end = json.JSONDecoder().raw_decode(text[j:])
    except ValueError:
        return False
    return obj if isinstance(obj, dict) else None


def read_stamp(path: str | Path) -> dict | None:
    """The stamp of a JSON or HTML output (read from the start of the file only), or None."""
    p = Path(path)
    is_json = p.suffix.lower() == ".json"
    size = _HEAD
    while True:
        try:
            with p.open(encoding="utf-8", errors="replace") as fh:
                head = fh.read(size)
        except OSError:
            return None
        whole = len(head) < size
        if is_json:
            got = _decode_json_stamp(head)
            if got is not False:
                return cast("dict | None", got)
        else:
            m = _META.search(head)
            if m:
                try:
                    return json.loads(m.group(1).replace("&#39;", "'").replace("&amp;", "&"))
                except ValueError:
                    return None
            if '<meta name="qali-stamp"' not in head:
                return None
        if whole or size >= _MAX_STAMP:
            return None
        size *= 8                               # a long stamp (many inputs): read further


def _species_and_kind(path: Path) -> tuple[str, str]:
    stem = path.stem
    for suffix in sorted(_JSON_STAGE, key=len, reverse=True):
        if stem.endswith("_" + suffix):
            return stem[: -len(suffix) - 1], suffix
    return stem, ""


def _seeded_copy(path: Path) -> bool:
    """True if *path* is still the copy of bundled data the workspace seeding made."""
    from qali.core.workspace import SEEDED_FILE

    try:
        record = json.loads((path.parent / SEEDED_FILE).read_text(encoding="utf-8"))
        st = path.stat()
    except (OSError, ValueError):
        return False
    entry = record.get(path.name)
    return bool(entry) and list(entry.get("copy") or []) == [st.st_size, st.st_mtime_ns]


# --- checking the inputs ---------------------------------------------------------------------------------
def _find_by_id(run_id: str, folders: list[Path], digest: str | None = None) -> Path | None:
    """A stage output stamped with *run_id* in one of *folders* (an input renamed or moved since).

    One run can write several outputs under the same run ID (a ``--all`` run writes every species' file), so with
    *digest* only a file with that very content counts: another output of the same run is not the missing one."""
    seen = set()
    for folder in folders:
        key = _norm(folder)
        if key in seen or not folder.is_dir():
            continue
        seen.add(key)
        for q in sorted(folder.iterdir()):
            if q.suffix.lower() in (".json", ".html") and q.is_file():
                if (_cached_stamp(q) or {}).get("run_id") == run_id and (digest is None or file_hash(q) == digest):
                    return q
    return None


# Runtime folder -> its name in the bundled resources (a page in resources/plots read ../../data/X.json at run time).
_BUNDLED_NAME = {"data": "data_json"}


def _bundled_twin(q: Path) -> Path:
    """For an output inside the bundled resources: *q* with its runtime folder renamed as in the bundle."""
    from qali.core.paths import resource_root

    p = os.path.abspath(q)
    rel = _under(p, resource_root())
    if rel is None or "/" not in rel:
        return q
    top, rest = rel.split("/", 1)
    if top not in _BUNDLED_NAME:
        return q
    return resource_root().joinpath(_BUNDLED_NAME[top], *rest.split("/"))


def _check_file(out: Path, e: dict) -> dict:
    from qali.core.paths import OVERRIDABLE_TREES, resource_root

    at, rel = e.get("at"), str(e.get("p", ""))
    name = rel if at in ("res", "tab") else os.path.basename(rel)
    row: dict[str, Any] = {"name": name, "state": "unchanged", "reason": "", "note": ""}
    parts = tuple(rel.split("/"))
    if at == "res":
        q = resource_root().joinpath(*parts)
        if parts[0] in OVERRIDABLE_TREES:
            from qali.core import user_tables
            if user_tables.file_override(parts) is not None:
                return {**row, "state": "changed", "reason": f"Edited {name} now in use."}
    elif at == "tab":
        from qali.core import user_tables
        q = user_tables.tables_dir().joinpath("files", *parts)
        if not q.is_file() and resource_root().joinpath(*parts).is_file():
            return {**row, "state": "changed", "reason": f"Edited {name} removed."}
    elif at == "abs":
        q = Path(rel)
    else:
        q = out.parent / rel
        if not q.is_file():
            q = _bundled_twin(q)
    if not q.is_file():
        found = None
        if e.get("id"):
            folders = [q.parent, out.parent]
            with contextlib.suppress(Exception):
                from qali.core.workspace import Workspace
                folders.append(Workspace.current().data_json_dir)
            found = _find_by_id(str(e["id"]), folders, e.get("h"))
        if found is None:
            return {**row, "state": "gone", "reason": f"{name} is gone; can't check it."}
        q, row["note"] = found, f"now {found.name}"
    if e.get("id"):
        rid = (_cached_stamp(q) or {}).get("run_id")
        if rid and rid != e["id"]:
            return {**row, "state": "rerun", "reason": f"{name} was rerun since this run."}
    if file_hash(q) != e.get("h"):
        return {**row, "state": "changed", "reason": f"{name} changed since this run."}
    return row


def _check_table(e: dict) -> dict:
    from qali.core import user_tables

    table_id, key = str(e.get("table")), str(e.get("key"))
    info = user_tables.BY_ID.get(table_id)
    title = info.title if info else table_id
    name = f"Preferences: {title}" + ("" if key == "*" else f" ({key.removesuffix('-*')})")
    row = {"name": name, "state": "unchanged", "reason": "", "note": ""}
    h = table_hash(table_id, key)
    if h is not None and h != e.get("h"):
        return {**row, "state": "changed", "reason": f"{name} changed since this run."}
    return row


def input_report(path: str | Path, stamp: dict | None = None) -> list[dict]:
    """One row per recorded input of *path*: {"name", "state", "reason", "note"}, state being unchanged,
    changed, rerun or gone. Empty for a file with no input list (made before 2026-12, or not a stage output)."""
    p = Path(path)
    st = stamp if stamp is not None else read_stamp(p)
    entries = (st or {}).get("inputs")
    if not isinstance(entries, list):
        return []
    rows = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        try:
            rows.append(_check_table(e) if "table" in e else _check_file(p, e))
        except Exception:                   # an unreadable entry is not a reason to call the file outdated
            continue
    return rows


def status(path: str | Path) -> tuple[str, list[str]]:
    """('current' | 'outdated' | 'unknown', reasons) for a stage output.

    Outdated: its stage's revision has moved on, or an input it read has changed (its recorded hash or run id),
    or, for files made before input lists, an output it was built from is newer.
    Unknown: no stamp (made before stamps, by hand, or not a stage output), or an input is gone."""
    p = Path(path)
    st = read_stamp(p)
    species, kind = _species_and_kind(p)
    if st is None:
        if _seeded_copy(p):
            return "current", ["Bundled with this Qali (seeded, unchanged)."]
        if kind or p.suffix.lower() == ".html":
            return "unknown", ["No version stamp: made by a Qali older than 2026-11-17, or edited by hand. "
                               "Rerun its stage to be sure it is current."]
        return "unknown", []
    reasons = []
    now = STAGE_REVISIONS.get(st.get("stage", ""), 1)
    if int(st.get("revision") or 0) < now:
        reasons.append(f"Made by an older {st.get('stage')} stage (revision {st.get('revision')}, now {now}).")
    if isinstance(st.get("inputs"), list):
        rows = input_report(p, st)
        reasons += [r["reason"] for r in rows if r["state"] in ("changed", "rerun")]
        gone = [r["reason"] for r in rows if r["state"] == "gone"]
        if reasons:
            return "outdated", reasons + gone
        return ("unknown", gone) if gone else ("current", [])
    for up in UPSTREAM.get(kind, ()):
        q = p.with_name(f"{species}_{up}.json")
        if not q.is_file():
            continue
        ust = read_stamp(q)
        newer = (ust.get("generated_utc", "") > st.get("generated_utc", "")) if ust else False
        if newer:
            reasons.append(f"{q.name} is newer: rerun {st.get('stage')}.")
    return ("outdated" if reasons else "current"), reasons
