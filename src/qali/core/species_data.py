"""What a species needs before the stages can run on it, and what the user can supply (no Qt).

Used by the dialog that opens when a species with no bundled data is set, and by Properties.
The needs below were checked by running the stages on a species that has only a NIST levels file and a NIST lines file.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from qali.core import user_tables
from qali.core.elements import ALKALI_SYMBOLS
from qali.core.errors import InvalidSpeciesError
from qali.core.paths import reference_path
from qali.core.species import parse_species_id


@dataclass(frozen=True)
class Item:
    key: str
    label: str
    section: str                 # "required" | "recommended" | "optional"
    kind: str                    # "file" | "number" | "record"
    table_id: str = ""           # number / record: the table in Tables and variables
    tree: str = ""               # file: resource tree
    suffix_name: str = ""        # file: name after the species id, e.g. "_lines"
    hint: str = ""


ITEMS = (
    Item("levels", "NIST energy levels", "required", "file", tree="NIST Levels", suffix_name="",
         hint="ASD levels export (.csv or .txt)"),
    Item("lines", "NIST lines and f-values", "required", "file", tree="f_values", suffix_name="_lines",
         hint="ASD lines export (.csv or .txt)"),
    Item("mass", "Atomic mass", "recommended", "number", table_id="constants.alkali_mass"),
    Item("alpha_core", "Ionic core polarizability", "recommended", "number", table_id="polarizability.alpha_core",
         hint="taken as 0 when missing"),
    Item("alpha0", "Static polarizability (experiment)", "optional", "number", table_id="constants.alpha0_expt",
         hint="only a comparison value"),
    Item("tweezer_wl", "Default tweezer wavelength", "optional", "number", table_id="tweezer.default_wavelength"),
    Item("dline", "D-line values", "optional", "record", table_id="spectroscopy.dline",
         hint="for Compare elements"),
    Item("hf", "Hyperfine constants", "optional", "hyperfine", hint="A and B (and C) of each state, for one isotope"),
)
BY_KEY = {i.key: i for i in ITEMS}

# (stage id as in gui.stages, label, items it needs). "orca" and "manual" are not items.
STAGES = (
    ("runorca", "ORCA (TD-DFT / SOC)", ()),
    ("rydberg", "Rydberg series", ("levels",)),
    ("transitions", "Transitions", ("levels",)),
    ("lifetimes", "Lifetimes", ("levels", "lines")),
    ("polarizability", "Polarizability", ("levels", "lines")),
    ("blackbody", "Blackbody (BBR)", ("levels", "lines")),
    ("tweezer", "Optical tweezer", ("levels", "lines")),
    ("spectra", "Spectrum", ("levels",)),
    ("grotrian", "Grotrian diagram and plots", ("orca",)),
    ("compare", "Compare elements", ("dline",)),
    ("hyperfine", "Hyperfine / Zeeman", ("hf",)),
    ("feshbach", "Feshbach resonances", ("manual:feshbach",)),
)
_MANUAL = {"manual:feshbach": "needs a file of resonances that you provide"}

def resolve(species: str) -> tuple[str, str]:
    """``(species id, element symbol)``; raises InvalidSpeciesError for something that is not a species."""
    parsed = parse_species_id(species)
    if parsed is None:
        raise InvalidSpeciesError("Empty species id")
    return parsed[0], parsed[1]


def file_names(item: Item, species_id: str) -> tuple[str, str]:
    base = f"{species_id}{item.suffix_name}"
    return f"{base}.csv", f"{base}.txt"


def has_file(item: Item, species_id: str) -> bool:
    return any(reference_path(item.tree, n).is_file() for n in file_names(item, species_id))


def two_valence_levels(element: str) -> Path:
    """The bundled NIST levels of a neutral two-valence atom (a subfolder, so the one-electron stages skip it)."""
    return reference_path("NIST Levels", "two_valence", f"{element}.csv")


def item_used(item: Item, species: str) -> bool:
    """Whether the stages that can run for *species* read *item* (a two-valence atom needs no lines file,
    core polarizability, D-line values or hyperfine constants: its stages are the CI+MBPT ones)."""
    return not (structure_mode(species) == "two" and item.key in TWO_VALENCE_UNUSED_ITEMS)


def table_used(table_id: str, species: str) -> bool:
    """Whether the stages that can run for *species* read the Preferences table *table_id*."""
    return structure_mode(species) != "two" or table_id in TWO_VALENCE_TABLES


def present(item: Item, species_id: str, element: str, pending: set[str] | frozenset[str] = frozenset(),
            data_dir: Path | None = None) -> bool:
    """Is the item there already (bundled, imported, in a table, or still waiting to be saved)?"""
    if item.key in pending:
        return True
    if item.kind == "file":
        if item.key == "levels" and structure_mode(species_id) == "two" and two_valence_levels(element).is_file():
            return True
        return has_file(item, species_id)
    if item.kind == "hyperfine":
        return data_dir is not None and read_hf_constants(data_dir, species_id)[0] is not None
    if element in user_tables.live_table(item.table_id):
        return True
    return element in user_tables.load_additions().get(item.table_id, {})


def missing_items(species: str, pending=frozenset(), data_dir: Path | None = None) -> list[Item]:
    sid, el = resolve(species)
    return [i for i in ITEMS if item_used(i, sid) and not present(i, sid, el, pending, data_dir)]


def needs_setup(species: str) -> bool:
    """True when *species* is a species Qali has no levels and lines for (a required item is missing)."""
    try:
        sid, el = resolve(species)
    except (InvalidSpeciesError, KeyError, ValueError):
        return False
    return any(not present(i, sid, el) for i in ITEMS if i.section == "required" and item_used(i, sid))


def _stage_states_two(sid: str, el: str, data_dir: Path | None, pending) -> list[tuple[str, str, bool, str]]:
    """stage_states for a two-valence atom: CI+MBPT from the bundled levels, the others from its output."""
    def run(stage: str) -> bool:
        return data_dir is not None and (Path(data_dir) / f"{sid}_{stage}.json").is_file()

    levels = present(BY_KEY["levels"], sid, el, pending, data_dir)
    out = [("runorca", "ORCA (TD-DFT / SOC)", True, ""),
           ("cimbpt", "CI+MBPT (two valence)", levels, "" if levels else "needs NIST energy levels")]
    for stage_id, label, after in (("lifetimes", "Lifetimes", ("cimbpt",)),
                                   ("polarizability", "Polarizability", ("cimbpt",)),
                                   ("blackbody", "Blackbody (BBR)", ("cimbpt", "lifetimes")),
                                   ("tweezer", "Optical tweezer", ("cimbpt", "lifetimes"))):
        todo = [{"cimbpt": "CI+MBPT", "lifetimes": "Lifetimes"}[a] for a in after if not run(a)]
        out.append((stage_id, label, not todo, "run " + " and ".join(todo) + " first" if todo else ""))
    if el in TWO_ELECTRON_RYDBERG:
        out.append(("rydberg", "Rydberg series", levels, "" if levels else "needs NIST energy levels"))
        out.append(("stark", "Stark map", levels, "" if levels else "needs NIST energy levels"))
        out.append(("pair", "Pair potential", levels, "" if levels else "needs NIST energy levels"))
    hf = present(BY_KEY["hf"], sid, el, pending, data_dir)
    out.append(("hyperfine", "Hyperfine / Zeeman", hf, "" if hf else "needs hyperfine constants"))
    for stage_id, label, _needs in STAGES:
        if stage_unavailable(stage_id, sid):
            out.append((stage_id, label, False, "one-electron stage, not for two valence electrons"))
    return out


def stage_states(species: str, data_dir: Path | None = None, pending=frozenset()) -> list[tuple[str, str, bool, str]]:
    """``[(stage id, label, ready, why not)]``; *data_dir* is where the ORCA results would be."""
    sid, el = resolve(species)
    if structure_mode(sid) == "two":
        return _stage_states_two(sid, el, data_dir, pending)
    out = []
    for stage_id, label, needs in STAGES:
        why, lacks = [], []
        for need in needs:
            if need == "orca":
                have = data_dir is not None and any((Path(data_dir) / f"{sid}{s}.json").is_file() for s in ("", "_soc"))
                if not have:
                    why.append("needs ORCA results (run the ORCA stage; the NIST levels are overlaid)")
            elif need.startswith("manual:"):
                why.append(_MANUAL[need])
            elif not present(BY_KEY[need], sid, el, pending, data_dir):
                lacks.append(BY_KEY[need].label)
        if lacks:
            why.insert(0, "needs " + " and ".join(lacks))
        out.append((stage_id, label, not why, "; ".join(why)))
    return out


def is_one_electron(species: str) -> bool:
    return resolve(species)[1] in ALKALI_SYMBOLS


# Neutral atoms with two s electrons over a closed core: their structure comes from the CI+MBPT stage.
TWO_VALENCE = ("Mg", "Ca", "Sr", "Ba")
# Stages built on one-electron levels (nl j, quantum defects, an alkali ground state) that have no two-electron
# mode; the stage list greys them out for Mg, Ca, Sr, Ba.
ONE_ELECTRON_ONLY = ("dhf", "brueckner", "rydberg", "transitions", "feshbach", "grotrian", "spectra",
                     "orbital3d", "stark", "pair")
# What a two-valence atom's stages (CI+MBPT, then the two-electron modes) read: the other Preferences tables
# and species items are shown as not used for it.
TWO_VALENCE_TABLES = frozenset({"constants.alpha0_expt", "constants.c6_expt", "uncertainty.ci_mbpt", "lifetimes.known",
                                "tweezer.default_wavelength", "constants.alkali_mass", "ions.core_alpha",
                                "ions.handbook_levels"})
TWO_VALENCE_UNUSED_ITEMS = frozenset({"lines", "alpha_core", "dline"})
# Where to go instead, for the one-electron stages of a two-valence atom.
_INSTEAD = {"dhf": "pick {el}_c1 for the ion {el}+, or use CI+MBPT", "brueckner": "pick {el}_c1 for the ion {el}+, "
            "or use CI+MBPT", "grotrian": "the CI+MBPT page has the level diagram"}
# Two-valence atoms whose LS Rydberg series (quantum-defect fits) the Rydberg stage has; the others have none yet.
TWO_ELECTRON_RYDBERG = ("Mg", "Ca", "Sr", "Ba")
# Stages that run on those series (greyed out only for the two-valence atoms without one).
TWO_ELECTRON_RYDBERG_STAGES = ("rydberg", "stark", "pair")
# Stages whose two-electron mode (reading <El>_cimbpt.json) is still to come.
TWO_ELECTRON_PENDING: tuple[str, ...] = ()


def structure_mode(species: str) -> str:
    """'two' for a neutral two-valence atom (Mg, Ca, Sr, Ba), else 'one'."""
    try:
        sid, el = resolve(species)
    except (InvalidSpeciesError, KeyError, ValueError):
        return "one"
    return "two" if sid == el and el in TWO_VALENCE else "one"


def stage_unavailable(stage_id: str, species: str) -> bool:
    """Whether *stage_id* cannot run for *species* (greyed out in the stage list)."""
    if not species or structure_mode(species) != "two":
        return False
    if stage_id in TWO_ELECTRON_RYDBERG_STAGES:
        return resolve(species)[1] not in TWO_ELECTRON_RYDBERG
    return stage_id in ONE_ELECTRON_ONLY


def mode_note(stage_id: str, species: str) -> str:
    """A line for the stage panel when the stage and the species' structure do not go together, else ''."""
    two = bool(species) and structure_mode(species) == "two"
    if two and stage_id in TWO_ELECTRON_RYDBERG_STAGES and not stage_unavailable(stage_id, species):
        return ""
    if two and stage_id in TWO_ELECTRON_RYDBERG_STAGES:
        return (f"No two-electron Rydberg series for {species} yet (have: {', '.join(TWO_ELECTRON_RYDBERG)}); "
                "use CI+MBPT for its low levels.")
    if two and stage_id in ONE_ELECTRON_ONLY:
        instead = _INSTEAD.get(stage_id, "use CI+MBPT").format(el=resolve(species)[1])
        return f"One-electron stage: not for {species} (two valence electrons); {instead}."
    if two and stage_id in TWO_ELECTRON_PENDING:
        return f"{species} has two valence electrons: this stage's two-electron mode is not there yet. Use CI+MBPT."
    if not two and stage_id == "cimbpt" and species:
        return f"For the two-valence atoms {', '.join(TWO_VALENCE)}; {species} is a one-electron species."
    return ""


# --- importing the two files --------------------------------------------------------
def _target(item: Item, species_id: str, source: Path) -> tuple[str, ...]:
    ext = ".csv" if source.suffix.lower() == ".csv" else ".txt"
    if item.key == "levels" and structure_mode(species_id) == "two":    # where CI+MBPT reads the neutral levels
        if ext != ".csv":
            raise ValueError("A two-valence atom's levels are read from a NIST ASD export in CSV format.")
        return (item.tree, "two_valence", f"{species_id}.csv")
    return (item.tree, f"{species_id}{item.suffix_name}{ext}")


def check_levels(path: Path) -> str:
    from qali.pipelines.rydberg import parse_nist_asd_term_levels

    try:
        ie, levels = parse_nist_asd_term_levels(str(path))
    except Exception as exc:
        raise ValueError(f"Could not read the levels: {exc}") from exc
    if not levels or ie is None:
        raise ValueError("No levels or no ionization limit found; use the NIST ASD levels export with the Limit line.")
    return f"{len(levels)} levels, ionization energy {ie:.4f} eV"


def check_lines(path: Path, species_id: str) -> str:
    from qali.physics.polarizability_core import load_nist_fvalues

    ext = ".csv" if path.suffix.lower() == ".csv" else ".txt"
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(path, Path(tmp) / f"{species_id}_lines{ext}")
        try:
            res = load_nist_fvalues(species_id, f_values_dir=tmp, verbose=False)
        except Exception as exc:
            raise ValueError(f"Could not read the lines: {exc}") from exc
    n = len(res.get("fosc_line") or {}) or len(res.get("fosc_j") or {}) or len(res.get("fosc") or {})
    if not n:
        raise ValueError("No usable lines found; use the NIST ASD lines export with the gA and fik columns.")
    return f"{n} lines with f-values"


def import_file(key: str, species: str, source: str | Path) -> str:
    """Check *source* and copy it where the stages look for the species' levels or lines; returns a short summary."""
    sid, _el = resolve(species)
    item, src = BY_KEY[key], Path(source)
    if not src.is_file():
        raise ValueError(f"{src} is not a file.")
    summary = check_levels(src) if key == "levels" else check_lines(src, sid)
    target = user_tables.override_file_path(_target(item, sid, src))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, target)
    return summary


# --- hyperfine constants -----------------------------------------------------------------
_HF_LABEL = re.compile(r"^(\d+)([spdfgh])([\d/]+)?$")


def hf_path(data_dir: str | Path, species_id: str) -> Path:
    return Path(data_dir) / f"{species_id}_hf_constants.json"


def read_hf_constants(data_dir: str | Path, species_id: str) -> tuple[int | None, list[tuple[str, float, float, float]]]:
    """``(mass number, [(state, A_MHz, B_MHz, C_kHz)])`` of the file; ``(None, [])`` when it has no states (a template has none)."""
    try:
        raw = json.loads(hf_path(data_dir, species_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, []
    rows = [(k, float(v["A_MHz"]), float(v.get("B_MHz") or 0.0), float(v.get("C_kHz") or 0.0))
            for k, v in raw.items() if not k.startswith("_") and isinstance(v, dict) and isinstance(v.get("A_MHz"), (int, float))]
    if not rows:
        return None, []
    m = re.match(r"\s*[A-Za-z]+-(\d+)", str(raw.get("_isotope", "")))
    return (int(m.group(1)) if m else 0), rows


def nuclear_spin(element: str, mass_number: int) -> float | None:
    """Nuclear spin of an isotope from the bundled nuclear data; None if the isotope is not listed."""
    try:
        data = json.loads(reference_path("data_json", "nuclear_data.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for iso in data.get("isotopes", []):
        if iso.get("symbol") == element and iso.get("A") == mass_number:
            return float(iso.get("I") or 0.0)
    return None


def check_hf(species: str, mass_text: str, rows: list[tuple[str, str, str, str]]) -> tuple[int, list[tuple[str, float, float, float]]]:
    """Validate what the user typed; raises ValueError naming what is wrong."""
    _sid, el = resolve(species)
    try:
        a = int(str(mass_text).strip())
    except ValueError:
        raise ValueError("Mass number is a whole number, such as 25.") from None
    spin = nuclear_spin(el, a)
    if spin is None:
        raise ValueError(f"{el}-{a} is not in the nuclear data (isotopes with spin 0 are not listed).")
    if spin == 0:
        raise ValueError(f"{el}-{a} has nuclear spin 0, so it has no hyperfine structure.")
    out, seen = [], set()
    for label, a_txt, b_txt, c_txt in rows:
        label = label.strip()
        if not label and not a_txt.strip():
            continue                                         # an empty row
        if not _HF_LABEL.match(label):
            raise ValueError(f"State '{label}' looks like 3s1/2 or 3p3/2.")
        if label in seen:
            raise ValueError(f"State {label} appears twice.")
        seen.add(label)
        nums: list[float] = []
        for name, txt in (("A", a_txt), ("B", b_txt), ("C", c_txt)):
            try:
                v = float(txt.strip().replace(",", ".") or ("nan" if name == "A" else "0"))
            except ValueError:
                raise ValueError(f"{name} of {label} must be a number.") from None
            if not math.isfinite(v):
                raise ValueError(f"Fill in A of {label}." if name == "A" else f"{name} of {label} must be a number.")
            nums.append(v)
        out.append((label, nums[0], nums[1], nums[2]))
    if not out:
        raise ValueError("Enter at least one state.")
    return a, out


def write_hf_constants(data_dir: str | Path, species: str, mass_number: int, rows: list[tuple[str, float, float, float]]) -> Path:
    from qali.core.fileio import write_json

    sid, el = resolve(species)
    doc: dict = {"_source": "entered in Qali", "_isotope": f"{el}-{mass_number} (I={nuclear_spin(el, mass_number):g})"}
    for label, a, b, c in rows:
        doc[label] = {"A_MHz": a, "B_MHz": b, "C_kHz": c}
    path = hf_path(data_dir, sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, doc)
    return path
