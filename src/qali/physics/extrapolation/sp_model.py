"""J-resolved s <-> p dipoles of the heavy alkalis from the model calculation, for every pair of levels.

QDT Numerov solves one radial function per (n, l): it has no spin-orbit in the wavefunction and no core
polarisation in the dipole, so its s -> p_J line strengths split exactly 1 : 2. In Rb, Cs and Fr the
p1/2 and p3/2 dipoles from s differ far more than that wherever they nearly cancel: Cs 7s -> np1/2 from
Numerov is 1.25-1.55x the all-order values (n = 8-11), Fr 8s -> 9p1/2 and 10p1/2 1.5x Lassègues et al.

The model of :mod:`exact` (Marinescu potential with the screened spin-orbit term, polarisation-corrected
dipole) has both, and is solved here for any lower s level, not only the ground state. Checked against
published values it was not fitted to (|D| model / published):
  - Cs, Safronova, Safronova & Clark, PRA 94, 012505 (2016), Table I: 23 lines (7s-7p...11p, 8s-7p, 8p,
    9s-7p...9p, 10s-7p...9p), 0.97-1.02.
  - Rb, Safronova & Safronova, PRA 83, 052508 (2011), Table II: 10 lines (6s-6p, 7s-6p...8p, 8s-6p), 1.00-1.01.
  - Fr, Lassègues et al., arXiv:2604.12467 (2026), Table 5 (RCCSDT branching x measured lifetimes): their
    7s rows with Roberts, Fairhall & Ginges' 7s-8p fix lam = 0.947; 8s-9p, 10p, 9s-10p and 10s-10p are 0.83-1.05.

p <-> d (Rb, Cs): Numerov's radial function of the lowest d level misses its core penetration, so np -> that d
comes out 1.17-1.21x (Rb 4d) and 1.5-1.9x (Cs 5d, growing with n) the all-order |D|; it is the largest decay channel
of the np levels, which came out 8-9 % (Rb 8p) and 18-24 % (Cs 8p-10p) short. The same model gives (|D| / published):
  - Cs, Safronova, Safronova & Clark 2016, Table I: 5d, 6d, 7d - 8p, 9p, 10p (24 lines), 0.96-1.09.
  - Rb, Safronova & Safronova 2011, Table II: 4d - 7p, 8p and 5d - 8p (9 lines), 1.00-1.01.
Fr is left out: its d parameters are Cs's (not fitted).

The dipoles are slow to solve (a few tenths of a second per level), so they are packaged as tables
(``extrapolation/tables/sp_table_<El>.json``, built by ``tools/make_sp_tables.py``) of the signed radial
integrals R(ns, n'p_J) = <n'p_J| r (1 - lam s(w) g(r)) |ns> and R(nd_j, n'p_J), with
|<l'j'||D||l j>| = |R| sqrt((2j+1)(2j'+1)) |{l' j' 1/2; j l 1}| sqrt(max(l, l')).
Level energies come from Qali's own Rydberg data (NIST levels, else a Ritz fit per l and J), not from ARC.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np

from qali.core.paths import reference_path
from qali.core.stamps import remember_reads

from .exact import HA_EV, ExactModel, polarization_term
from .params import model_params, params_hash, species_params

SP_SPECIES = ("Rb", "Cs", "Fr")
PD_SPECIES = ("Rb", "Cs")
SP_SOURCE = "s-p model"
PD_SOURCE = "p-d model"
# relative 1-sigma of an f: Rb and Cs s-p lines are within 3 % in |D| of the all-order values, Fr within 17 % of
# Lassègues'; p-d lines within 9 % (Cs 5d-10p)
SP_UNCERTAINTY = {"Rb": 0.10, "Cs": 0.10, "Fr": 0.25}
PD_UNCERTAINTY = {"Rb": 0.10, "Cs": 0.15}
RYDBERG_EV = 13.605693122994
N_MAX = 50
_L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
_LABEL = re.compile(r"^(\d+)([spd])(1/2|3/2|5/2)?$")
_J2 = {"s": (1,), "p": (1, 3), "d": (3, 5)}


class QaliLevels:
    """Level energies (eV, from the ionisation limit) of a neutral alkali from Qali's Rydberg data.

    NIST levels where they exist; else the Ritz expansion delta(n) = d0 + d2/(n - d0)^2 fitted per (l, J) to the
    NIST levels from n_ground + 2 up. The slice of ARC's atom interface the model calculation uses."""

    def __init__(self, element: str, rydberg: dict | None = None):
        if rydberg is None:
            with reference_path("data_json", f"{element}_rydberg.json").open(encoding="utf-8") as fh:
                rydberg = json.load(fh)
        gs = rydberg["ground_state"]
        self.levels: dict[tuple[int, int, float], float] = {
            (int(e["n"]), _L[e["l"]], _j(e["J"])): float(e["energy_eV"])
            for e in rydberg["excitations"] if e.get("source") == "NIST" and e.get("J") and e["l"] in _L}
        self.levels[(int(gs["n"]), _L[gs["l"]], 0.5)] = -float(rydberg["ionization_energy_eV"])
        self.ritz: dict[tuple[int, float], np.ndarray] = {}
        for l, j in {(k[1], k[2]) for k in self.levels}:
            pts = sorted((n, E) for (n, ll, jj), E in self.levels.items() if ll == l and jj == j and n >= gs["n"] + 2)
            if len(pts) < 4:
                continue
            n = np.array([p[0] for p in pts], float)
            d = n - 1.0 / np.sqrt(-np.array([p[1] for p in pts]) / RYDBERG_EV)
            fit = d.copy()
            for _ in range(30):
                a = np.vstack([np.ones_like(n), 1.0 / (n - fit) ** 2]).T
                c, *_ = np.linalg.lstsq(a, d, rcond=None)
                fit = a @ c
            self.ritz[(l, j)] = c

    def getEnergy(self, n: int, l: int, j: float) -> float:       # noqa: N802 (ARC's name)
        key = (int(n), int(l), float(j))
        if key in self.levels:
            return self.levels[key]
        c = self.ritz.get((int(l), float(j)))
        if c is None:
            c = self.ritz.get((int(l), 0.5))
        if c is None:
            raise KeyError(f"no level for n={n} l={l} j={j}")
        return -RYDBERG_EV / (n - (c[0] + c[1] / (n - c[0]) ** 2)) ** 2


def _j(s) -> float:
    a, _, b = str(s).partition("/")
    return float(a) / float(b) if b else float(a)


def angular(l1: int, j1_2: int, l2: int, j2_2: int) -> float:
    """|<l1 j1||r||l2 j2>| / |R| (j as 2j): sqrt((2j1+1)(2j2+1)) |{l1 j1 1/2; j2 l2 1}| sqrt(max(l1, l2))."""
    from qali.physics.atomic_structure.angular import sixj2

    return math.sqrt((j1_2 + 1) * (j2_2 + 1)) * abs(sixj2(2 * l1, j1_2, 1, j2_2, 2 * l2, 2)) * math.sqrt(max(l1, l2))


def radial_sp(model: ExactModel, n_s: int, n_p: int, J: float, l_a: int = 0, j_a: float = 0.5) -> float:
    """Signed R = <n_p p_J| r (1 - lam s(w) g(r)) |n_s l_a j_a> (a.u.) of *model* (tuned); l_a = 0 (s) or 2 (d)."""
    model._tune()
    bs = model._bound(n_s, l_a, j_a, 1.0 / math.sqrt(2 * abs(model.energy_ha(n_s, l_a, j_a))))
    bp = model._bound(n_p, 1, J, model.nu(n_p, J))
    if bs[1][-1] >= bp[1][-1]:
        r, x, base = bs[1], bs[3], bs[2] * np.interp(bs[1], bp[1], bp[2], right=0.0) * bs[1]
    else:
        r, x, base = bp[1], bp[3], bp[2] * np.interp(bp[1], bs[1], bs[2], right=0.0) * bp[1]
    p = model.params
    i0 = np.trapezoid(base * r, x)
    g = polarization_term(p.get("form") or model_params()["form"], r, p["singor_alpha_D"], p["singor_rc"], model._user())
    i1 = np.trapezoid(base * r * g, x)
    om = model.energy_ha(n_p, 1, J) - model.energy_ha(n_s, l_a, j_a)
    wc = p.get("wcore_eV")
    sd = 1.0 / (1.0 - (om / (wc / HA_EV)) ** 2) if wc else 1.0
    return float(i0 - p["lam"] * sd * i1)


def build_sp_table(element: str, out_dir, n_max: int = N_MAX,
                   progress: Callable[[int, int, str], None] | None = None) -> dict:
    """R for every ns (n_ground..n_max) and n'p_J (n_ground..n_max), and (Rb, Cs) every nd_j (lowest d..n_max) and
    n'p_J; writes ``sp_table_<El>.json``."""
    model = ExactModel(element, cache_dir=None)
    model._atom = QaliLevels(element)    # type: ignore[assignment]
    nl = model.nl
    pairs = [(ns, n_p, J) for ns in range(nl, n_max + 1) for n_p in range(nl, n_max + 1) for J in (0.5, 1.5)]
    rows = []
    for i, (ns, n_p, J) in enumerate(pairs):
        rows.append([ns, n_p, int(2 * J), round(radial_sp(model, ns, n_p, J), 7)])
        if progress and i % 200 == 0:
            progress(i, len(pairs), f"{element} {ns}s-{n_p}p")
    pd_rows = []
    if element in PD_SPECIES:
        for nd in range(nl - 1, n_max + 1):                  # from the lowest d: Rb 4d, Cs 5d
            for jd in (1.5, 2.5):
                for n_p in range(nl, n_max + 1):
                    for jp in (0.5, 1.5):
                        if jd - jp > 1:
                            continue
                        pd_rows.append([nd, n_p, int(2 * jd), int(2 * jp),
                                        round(radial_sp(model, nd, n_p, jp, 2, jd), 7)])
    sp = model.params
    table = {"el": element, "hash": params_hash(element), "lam": sp["lam"], "n_min": nl, "n_max": n_max,
             "note": "signed radial integrals of the model calculation (sp_model.py): rows [ns, n'p, 2J_p, R], "
                     "pd_rows [nd, n'p, 2j_d, 2J_p, R]; |D| = |R| x sp_model.angular",
             "rows": rows, "pd_rows": pd_rows}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"sp_table_{element}.json").write_text(json.dumps(table, separators=(",", ":")), encoding="utf-8")
    return table


class SpModel:
    """The packaged s <-> p table of one species, for the stages."""

    def __init__(self, element: str, table: dict):
        self.element = element
        self.n_min, self.n_max = int(table["n_min"]), int(table["n_max"])
        self._r = {(int(a), int(b), int(c)): float(d) for a, b, c, d in table["rows"]}
        self._rd = {(int(a), int(b), int(c), int(d)): float(e) for a, b, c, d, e in table.get("pd_rows") or []}
        sp = species_params(element)
        self.gs = f"{sp['nl']}s"
        # NIST series replaced by the model (Fr: one HFR calculation): {lower label: n_min of the upper level}
        self.over_nist = {d["lower"]: int(d["n_min"]) for d in sp.get("sp_model_over_nist") or []}

    def dipole(self, n_s: int, n_p: int, J2: int) -> float | None:
        """|<n_p p_J||D||n_s s>| (a.u.), J2 = 2J; None outside the table."""
        r = self._r.get((n_s, n_p, J2))
        return None if r is None else abs(r) * math.sqrt((J2 + 1) / 3.0)

    def dipole_pd(self, n_d: int, n_p: int, jd2: int, jp2: int) -> float | None:
        """|<n_p p_J||D||n_d d_j>| (a.u.); None outside the table (or no p-d table)."""
        r = self._rd.get((n_d, n_p, jd2, jp2))
        return None if r is None else abs(r) * angular(1, jp2, 2, jd2)

    def line_strength(self, a_label: str, p_label: str) -> float | None:
        """Sum of |D|^2 over the J of both labels (all J for a label without J): a an s or d label, p a p label."""
        ma, mp = _LABEL.match(a_label or ""), _LABEL.match(p_label or "")
        if not (ma and mp) or mp.group(2) != "p" or ma.group(2) not in ("s", "d"):
            return None
        la = ma.group(2)
        jas = (int(ma.group(3)[0]),) if ma.group(3) else _J2[la]
        jps = (int(mp.group(3)[0]),) if mp.group(3) else _J2["p"]
        total = 0.0
        for ja in jas:
            for jp in jps:
                if abs(ja - jp) > 2:
                    continue
                d = (self.dipole(int(ma.group(1)), int(mp.group(1)), jp) if la == "s"
                     else self.dipole_pd(int(ma.group(1)), int(mp.group(1)), ja, jp))
                if d is None:
                    return None
                total += d * d
        return total

    def source_of(self, lower: str, upper: str) -> str:
        pair = _sp_pair(lower, upper)
        m = _LABEL.match(pair[0]) if pair else None
        return PD_SOURCE if m is not None and m.group(2) == "d" else SP_SOURCE

    def uncertainty(self, lower: str, upper: str) -> float:
        return (PD_UNCERTAINTY if self.source_of(lower, upper) == PD_SOURCE else SP_UNCERTAINTY).get(self.element, 0.25)

    def covers(self, lower: str, upper: str, source: str | None) -> bool:
        """Whether a line from *source* gives way to the model: an s <-> p (or, Rb and Cs, p <-> d) line of this
        table on a model value (Numerov, Coulomb, NIST-series extrapolation), or on a NIST series listed in
        ``sp_model_over_nist``. Ground-state lines stay with the ground model, apart from those listed."""
        pair = _sp_pair(lower, upper)
        if pair is None or (_LABEL.match(pair[0]).group(2) == "d" and not self._rd):      # type: ignore[union-attr]
            return False
        s_lab, _p_lab = pair
        m_up = _LABEL.match(upper)
        listed = m_up is not None and lower in self.over_nist and int(m_up.group(1)) >= self.over_nist[lower]
        if source == "NIST":
            return listed
        if s_lab == self.gs and not listed:
            return False
        return source in ("Numerov", "Coulomb", "Coulomb(approx)", "NIST-extrap", None)

    def f_absorption(self, lower: str, upper: str, omega_au: float, g_lower: float) -> float | None:
        """Absorption f of lower -> upper (J summed for a label without J), at the line's own energy."""
        pair = _sp_pair(lower, upper)
        if pair is None or not omega_au or omega_au <= 0 or not g_lower:
            return None
        S = self.line_strength(*pair)
        return None if S is None else 2.0 / 3.0 * omega_au * S / g_lower


def _sp_pair(a: str, b: str) -> tuple[str, str] | None:
    """(s or d label, p label) of an s <-> p or d <-> p line, else None."""
    ma, mb = _LABEL.match(a or ""), _LABEL.match(b or "")
    if not (ma and mb):
        return None
    if ma.group(2) in ("s", "d") and mb.group(2) == "p":
        return a, b
    if ma.group(2) == "p" and mb.group(2) in ("s", "d"):
        return b, a
    return None


@remember_reads
@cache
def sp_model(element: str) -> SpModel | None:
    """The packaged table of *element*, or None (other species, or a table built with other model settings)."""
    if element not in SP_SPECIES:
        return None
    try:
        with reference_path("extrapolation", "tables", f"sp_table_{element}.json").open(encoding="utf-8") as fh:
            table = json.load(fh)
    except (OSError, ValueError):
        return None
    if table.get("hash") != params_hash(element):
        return None
    return SpModel(element, table)
