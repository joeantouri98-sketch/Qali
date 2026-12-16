"""J-resolved s <-> p and p <-> d dipoles of the alkalis from the model calculation, for every pair of levels.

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
    7s rows with Roberts, Fairhall & Ginges' 7s-8p fix lam = 0.962; 8s-9p, 10p, 9s-10p and 10s-10p are 0.83-1.05.

Li, Na, K: Numerov is LS-coupled and its scale is one number per (l, l') type, so it drifts along a series and takes
the level of any NIST series it is anchored to (K 5s -> np above 14p, anchored to the E-rated NIST 12p-14p, is 1.2x
the model in |D|; the NIST extrapolation of K 5p3/2 -> ns falls to 0.84x by 27s). On the excited (Numerov-domain) lines
of the all-order tables (|D| / published, rms; model and calibrated Numerov):
  - Li, Safronova, Safronova & Clark, PRA 86, 042505 (2012), Table I: s-p 18 lines 0.6 % (Numerov 3.6 %, max 11 %),
    p-d 27 lines 0.1 % (0.6 %).
  - Na, Arora, Safronova & Clark, PRA 76, 052509 (2007), Table III and Safronova, Johnson & Derevianko,
    PRA 60, 4476 (1999): 4s-np, 6 lines, 0.2 % (0.6 %).
  - K, Safronova, Safronova & Clark, PRA 87, 052504 (2013), Table I: s-p 24 lines 0.5 % (5.3 %, max 14 %), p-d 36 lines
    1.4 % (7.4 %, max 22 %); 4p-4d, a near cancellation, is 0.85-0.89.
  Na p -> d is not taken: no all-order table covers its Numerov lines, and the model is 1.06-1.07x NIST (B, C) for
  3d -> 5p-8p.

p <-> d (Li, K, Rb, Cs, Fr): Numerov's radial function of the lowest d level misses its core penetration, so np -> that d
comes out 1.17-1.21x (Rb 4d) and 1.5-1.9x (Cs 5d, growing with n) the all-order |D|; it is the largest decay channel
of the np levels, which came out 8-9 % (Rb 8p) and 18-24 % (Cs 8p-10p) short. The same model gives (|D| / published):
  - Cs, Safronova, Safronova & Clark 2016, Table I: 5d, 6d, 7d - 8p, 9p, 10p (24 lines), 0.96-1.09.
  - Rb, Safronova & Safronova 2011, Table II: 4d - 7p, 8p and 5d - 8p (9 lines), 1.00-1.01.
  - Fr (d channel fitted per J to the NIST 6d-14d levels, exact.LJ_SETS; measured with the earlier joint d set):
    Roberts, Fairhall & Ginges, PRA 107, 052812 (2023), Table X: 7p - 6d, 6d - 8p (6 lines), 1.00-1.02;
    Lassègues et al., arXiv:2604.12467 (2026), Table 5: 6d, 7d, 8d - 9p, 10p (10 lines), 0.96-1.10, apart from
    7d5/2 - 10p3/2 (1.14) and 8d - 10p (1.23). With Cs's d parameters it was 0.03-0.68.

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

from scipy.optimize import brentq

from qali.physics.qdt_radial import level_defect, level_defects_from_rydberg, precision_defect, precision_n_min

from .exact import H_STEP, HA_EV, R_MIN, ExactModel, _numerov, polarization_term
from .params import model_params, params_hash, species_params

SP_SPECIES = ("Li", "Na", "K", "Rb", "Cs", "Fr")
PD_SPECIES = ("Li", "K", "Rb", "Cs", "Fr")
SP_SOURCE = "s-p model"
PD_SOURCE = "p-d model"
# relative 1-sigma of an f: Rb and Cs s-p lines are within 3 % in |D| of the all-order values, Fr within 17 % of
# Lassègues'; p-d lines within 9 % (Cs 5d-10p); Li and Na within 2 %, K within 3 % (15 % at 4p-4d)
SP_UNCERTAINTY = {"Li": 0.05, "Na": 0.05, "K": 0.10, "Rb": 0.10, "Cs": 0.10, "Fr": 0.25}
PD_UNCERTAINTY = {"Li": 0.05, "K": 0.10, "Rb": 0.10, "Cs": 0.15, "Fr": 0.25}
RYDBERG_EV = 13.605693122994
N_MAX = 50
_L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
_LABEL = re.compile(r"^(\d+)([spd])(1/2|3/2|5/2)?$")
_J2 = {"s": (1,), "p": (1, 3), "d": (3, 5)}


class QaliLevels:
    """Level energies (eV, from the ionisation limit) of a neutral alkali from Qali's Rydberg data.

    NIST levels where they exist; else the Ritz expansion delta(n) = d0 + d2/(n - d0)^2 fitted per (l, J) to the
    NIST levels from n_ground + 2 up. The slice of ARC's atom interface the model calculation uses."""

    def __init__(self, element: str, rydberg: dict | None = None, smooth: bool = False):
        if rydberg is None:
            with reference_path("data_json", f"{element}_rydberg.json").open(encoding="utf-8") as fh:
                rydberg = json.load(fh)
        self.smooth = smooth
        if smooth:
            self.qd = level_defects_from_rydberg(rydberg)
            self.ry = float(rydberg["rydberg_constant_eV"])
        gs = rydberg["ground_state"]
        self.levels: dict[tuple[int, int, float], float] = {
            (int(e["n"]), _L[e["l"]], _j(e["J"])): float(e["energy_eV"])
            for e in rydberg["excitations"]
            if e.get("source") == "NIST" and e.get("J") and "," not in str(e["J"]) and e["l"] in _L}  # Na: "7/2,9/2"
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
        if self.smooth:
            return self._smooth_energy(int(n), int(l), float(j))
        return self._data_energy(n, l, j)

    def _smooth_energy(self, n: int, l: int, j: float) -> float:
        """The calculation energy (qdt_radial.energy_shift_eV): the (n, l) centroid at the level's defect (its own,
        or the series' Ritz value), plus the J offset of the NIST levels; above them the offset of the highest
        complete NIST pair, scaled as n*^-3."""
        lc = "spdfg"[l]
        if lc not in self.qd:
            return self._data_energy(n, l, j)
        prec = self.qd.precision
        key = f"{lc}{int(2 * j)}/2"
        if prec and n >= precision_n_min(prec, lc) and key in prec[1]:
            return -self.ry / (n - precision_defect(prec[1][key], n)) ** 2
        ns = n - level_defect(self.qd, n, lc)
        cent = -self.ry / ns ** 2
        if l == 0:
            return cent
        return cent + self._j_offset(n, l, j, ns)

    def _pair_ns(self, l: int) -> list[int]:
        """n of the complete NIST J pairs of l whose level energy every calculation keeps (no shift)."""
        lc = "spdfg"[l]
        return sorted(n for (n, ll, jj) in self.levels if ll == l and jj == l - 0.5 and (n, l, l + 0.5) in self.levels
                      and abs(self.qd.shifts.get((n, lc), 0.0)) < 2e-6)      # 2e-6 eV: above the 1e-6 rounding

    def _j_offset(self, n: int, l: int, j: float, ns: float) -> float:
        def off(m: int) -> float:
            e1, e2 = self.levels[(m, l, l - 0.5)], self.levels[(m, l, l + 0.5)]
            c = (2 * l * e1 + (2 * l + 2) * e2) / (4 * l + 2)
            return self.levels[(m, l, j)] - c
        if n in self._pair_ns(l):
            return off(n)
        below = [m for m in self._pair_ns(l) if m < n]
        if not below:
            return 0.0
        m = below[-1]
        ns_m = m - level_defect(self.qd, m, "spdfg"[l])
        return off(m) * (ns_m / ns) ** 3

    def _data_energy(self, n: int, l: int, j: float) -> float:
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


def matched_state(model: ExactModel, n: int, l: int, j: float):
    """(E, r, P, x): the model's state with n-l-1 nodes AT the level's energy E = model.energy_ha(n, l, j).

    The model potential's own eigenvalue sits off the real level by up to a few 1e-4 in n* (Na 30s, Rb 14p) and
    1.7e-3 (Fr 8p1/2). A dipole then mixes a wavefunction at one energy with a transition energy at another, and
    the f-values of one level no longer sum to 1 (TRK): the near-degenerate Rydberg lines carry f ~ 13, so the
    remainder the blackbody shift takes as its continuum part moved by up to 0.03 from one n to the next.
    Each level is solved at its energy instead, as ARC integrates its model potential at the level energy
    (alkali_atom_functions.getRadialMatrixElement), here with the non-Coulomb part scaled, V_s = -1/r + s (V + 1/r),
    so the core region stays regular. s = 1 to 1e-5 for the low levels the model was fitted to; where scaling
    cannot reach the energy (a near-hydrogenic channel), a short-range term c exp(-r)/r is added instead."""
    key = (int(n), int(l), float(j))
    cache = model.__dict__.setdefault("_matched_states", {})
    if key in cache:
        return cache[key]
    E = model.energy_ha(n, l, j)
    rmax = 2.0 * n * n + 60.0 * n + 40
    x = np.arange(math.log(R_MIN), math.log(rmax), H_STEP)
    r = np.exp(x)
    v = model.potential(l, j, r)
    u0, u1 = math.exp((l + 0.5) * x[0]), math.exp((l + 0.5) * x[1])
    target = n - l - 1
    short = v + 1.0 / r
    extra = np.exp(-r) / r

    def sol(knob, s):
        w = (-1.0 / r + s * short) if knob == "scale" else (v + s * extra)
        return _numerov(2.0 * r * r * (w - E) + (l + 0.5) ** 2, H_STEP, u0, u1)

    def nodes(u):
        sg = np.sign(u)
        return int(np.sum(sg[1:] * sg[:-1] < 0))

    scans = (("scale", np.linspace(0.97, 1.03, 61)), ("scale", np.linspace(0.85, 1.15, 121)),
             ("add", np.linspace(-0.05, 0.05, 101)), ("add", np.linspace(-1.0, 1.0, 201)))
    for knob, grid in scans:
        prev = None
        for s_ in grid:
            nd = nodes(sol(knob, s_))
            if prev is not None and {prev[1], nd} == {target, target + 1}:
                sb = brentq(lambda t, k=knob: sol(k, t)[-1], prev[0], s_, xtol=1e-14)
                P = sol(knob, sb) * np.sqrt(r)
                rel = model._rel(l, j, E, r)
                if rel is not None and rel[1] is not None:
                    P = P * np.exp(-rel[1] / 2)
                k0 = int(np.searchsorted(r, 1.0 / abs(E)))
                cut = max(k0 + int(np.argmin(np.abs(P)[k0:])), k0 + 1)
                P, rr, xx = P[:cut], r[:cut], x[:cut]
                cache[key] = (E, rr, P / np.sqrt(np.trapezoid(P * P * rr, xx)), xx)
                return cache[key]
            prev = (s_, nd)
    raise RuntimeError(f"no state of {model.element} n={n} l={l} j={j} at its energy")


def calculation_model(element: str, params: dict | None = None) -> ExactModel:
    """The model the s-p / p-d tables are built with: Qali's levels at their calculation energies, every state
    solved at its level's energy (matched_state)."""
    model = ExactModel(element, params, cache_dir=None)
    model._atom = QaliLevels(element, smooth=True)    # type: ignore[assignment]
    model._matched = True                              # type: ignore[attr-defined]
    return model


def radial_sp(model: ExactModel, n_s: int, n_p: int, J: float, l_a: int = 0, j_a: float = 0.5) -> float:
    """Signed R = <n_p p_J| r (1 - lam s(w) g(r)) |n_s l_a j_a> (a.u.) of *model* (tuned); l_a = 0 (s) or 2 (d).
    A model from calculation_model() takes each state at its level's energy."""
    model._tune()
    if getattr(model, "_matched", False):
        bs, bp = matched_state(model, n_s, l_a, j_a), matched_state(model, n_p, 1, J)
    else:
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
    """R for every ns (n_ground..n_max) and n'p_J (n_ground..n_max), and (PD_SPECIES) every nd_j (lowest d..n_max)
    and n'p_J, with calculation_model(); writes ``sp_table_<El>.json``."""
    model = calculation_model(element)
    nl = model.nl
    pairs = [(ns, n_p, J) for ns in range(nl, n_max + 1) for n_p in range(nl, n_max + 1) for J in (0.5, 1.5)]
    rows = []
    for i, (ns, n_p, J) in enumerate(pairs):
        rows.append([ns, n_p, int(2 * J), round(radial_sp(model, ns, n_p, J), 7)])
        if progress and i % 200 == 0:
            progress(i, len(pairs), f"{element} {ns}s-{n_p}p")
    pd_rows = []
    if element in PD_SPECIES:
        for nd in range(max(3, nl - 1), n_max + 1):         # from the lowest d: Li, K 3d, Rb 4d, Cs 5d, Fr 6d
            for jd in (1.5, 2.5):
                for n_p in range(nl, n_max + 1):
                    for jp in (0.5, 1.5):
                        if jd - jp > 1:
                            continue
                        pd_rows.append([nd, n_p, int(2 * jd), int(2 * jp),
                                        round(radial_sp(model, nd, n_p, jp, 2, jd), 7)])
    levels = [[n, l, j2, round(model.energy_ha(n, l, j2 / 2) * HA_EV, 9)]
              for l, j2s in ((0, (1,)), (1, (1, 3)), (2, (3, 5))) for j2 in j2s
              for n in range(max(nl, l + 1, 3 if l == 2 else 0), n_max + 1)]
    sp = model.params
    table = {"el": element, "hash": params_hash(element), "lam": sp["lam"], "n_min": nl, "n_max": n_max,
             "note": "signed radial integrals of the model calculation (sp_model.py): rows [ns, n'p, 2J_p, R], "
                     "pd_rows [nd, n'p, 2j_d, 2J_p, R]; |D| = |R| x sp_model.angular; levels [n, l, 2J, E (eV)], "
                     "the calculation energies the states were solved at",
             "rows": rows, "pd_rows": pd_rows, "levels": levels}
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
        self._E = {(int(a), int(b), int(c)): float(d) / HA_EV for a, b, c, d in table.get("levels") or []}
        sp = species_params(element)
        self.gs = f"{sp['nl']}s"
        # NIST rows replaced by the model (Fr: one HFR calculation), per (lower label, upper l): the upper levels from
        # n_min up, or those listed in n (with J, only that upper J). An entry without upper_l is an s <-> p series
        # (lower s: upper p; lower p: upper s).
        self.over_nist: list[tuple[str, str, int | None, frozenset[int], str | None]] = [
            (d["lower"], d.get("upper_l") or _default_upper_l(d["lower"]),
             int(d["n_min"]) if d.get("n_min") is not None else None, frozenset(int(n) for n in d.get("n") or ()),
             d.get("J")) for d in sp.get("sp_model_over_nist") or []]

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
        """Whether a line from *source* gives way to the model: an s <-> p (or, PD_SPECIES, p <-> d) line of this
        table on a model value (Numerov, Coulomb, NIST-series extrapolation), or on a NIST series listed in
        ``sp_model_over_nist``. Ground-state lines stay with the ground model, apart from those listed."""
        pair = _sp_pair(lower, upper)
        if pair is None or (_LABEL.match(pair[0]).group(2) == "d" and not self._rd):      # type: ignore[union-attr]
            return False
        s_lab, _p_lab = pair
        listed = self._listed(lower, upper)
        if source == "NIST":
            return listed
        if s_lab == self.gs and not listed:
            return False
        return source in ("Numerov", "Coulomb", "Coulomb(approx)", "NIST-extrap", None)

    def _listed(self, lower: str, upper: str) -> bool:
        m = _LABEL.match(upper or "")
        if m is None:
            return False
        n, l_up, j_up = int(m.group(1)), m.group(2), m.group(3)
        for lo, lu, n_min, ns, J in self.over_nist:
            if lo != lower or lu != l_up or (J is not None and J != j_up):
                continue
            if (n_min is not None and n >= n_min) or n in ns:
                return True
        return False

    def j_offset_au(self, label: str) -> float | None:
        """E(J) - E(centroid) (a.u.) of a level labelled with its J ("26p1/2"), from the calculation energies of the
        table; None for a label without J or a level outside the table."""
        m = _LABEL.match(label or "")
        if m is None or not m.group(3):
            return None
        return self._j_offset_au(f"{m.group(1)}{m.group(2)}", int(m.group(3)[0]))

    def _j_offset_au(self, label: str, j2: int) -> float | None:
        """E(J) - E(centroid) of a level of the table (a.u.), or None."""
        m = _LABEL.match(label)
        if m is None:
            return None
        n, l = int(m.group(1)), _L[m.group(2)]
        js = _J2[m.group(2)]
        if any((n, l, j) not in self._E for j in (*js, j2)):
            return None
        c = sum((j + 1) * self._E[(n, l, j)] for j in js) / sum(j + 1 for j in js)
        return self._E[(n, l, j2)] - c

    def f_absorption(self, lower: str, upper: str, omega_au: float, g_lower: float) -> float | None:
        """Absorption f of lower -> upper at the line's own energy omega_au. A label without J sums its J levels,
        each J pair at its own energy (omega_au plus the J offsets of the calculation energies): with the
        centroid energy for every J the f-values of a state no longer sum to 1 once the J lines are far from
        statistical (Cs ns - (n-1)p: 0.009)."""
        pair = _sp_pair(lower, upper)
        if pair is None or not omega_au or omega_au <= 0 or not g_lower:
            return None
        ma, mp = _LABEL.match(pair[0]), _LABEL.match(pair[1])
        if ma is None or mp is None or (ma.group(3) and mp.group(3)) or not self._E:
            S = self.line_strength(*pair)
            return None if S is None else 2.0 / 3.0 * omega_au * S / g_lower
        la = ma.group(2)
        jas = (int(ma.group(3)[0]),) if ma.group(3) else _J2[la]
        jps = (int(mp.group(3)[0]),) if mp.group(3) else _J2["p"]
        up_is_p = _sp_pair(lower, upper) == (lower, upper)     # lower is the s/d label: the p label is upper
        total = 0.0
        for ja in jas:
            for jp in jps:
                if abs(ja - jp) > 2:
                    continue
                d = (self.dipole(int(ma.group(1)), int(mp.group(1)), jp) if la == "s"
                     else self.dipole_pd(int(ma.group(1)), int(mp.group(1)), ja, jp))
                if d is None:
                    return None
                oa = 0.0 if ma.group(3) else self._j_offset_au(pair[0], ja)
                op = 0.0 if mp.group(3) else self._j_offset_au(pair[1], jp)
                if oa is None or op is None:
                    S = self.line_strength(*pair)
                    return None if S is None else 2.0 / 3.0 * omega_au * S / g_lower
                w = omega_au + (op - oa if up_is_p else oa - op)
                total += max(w, 0.0) * d * d
        return 2.0 / 3.0 * total / g_lower


def _default_upper_l(lower: str) -> str:
    m = _LABEL.match(lower or "")
    return "s" if m is not None and m.group(2) == "p" else "p"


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
