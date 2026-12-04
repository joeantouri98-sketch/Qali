"""
Polarizability stage, two-electron mode (Mg, Ca, Sr, Ba): alpha(omega), C6, magic and tune-out wavelengths,
the AC Stark numbers and the tensor polarizability of the CI+MBPT levels.
-----------------------------------------------------------------------------
Reads ``<El>_cimbpt.json`` (the CI+MBPT stage, which saves each level's RPA-dressed reduced dipoles to every
CI state of J' = J, J +- 1 and the other parity: bound levels and the basis cavity's discretised continuum)
and turns each level's spectrum into the transition list the one-electron mode sums over,

    f = 2 |dE| |<a||D||n>|^2 / (3 (2J_a + 1)),   sign = sign(E_n - E_a),

so alpha(omega), C6 (Casimir-Polder), the magic wavelengths with their trap scattering, the alpha(lambda)
curves and the AC Stark numbers come from the same code (polarizability.analyse_states).  The core (M2+)
enters as one oscillator of strength Z - 2 that gives its RPA polarisability (from the CI+MBPT clock, else
the Preferences table of ion cores).  CI states above the neutral ionization limit are continuum pseudo-lines
(Re alpha is not given above the photoionization threshold).

Energies: every CI state is paired with the NIST level of the same order in its J and parity
(level_labels.match_by_order, over all the states the run's spectra hold); paired states take the NIST
energy, the others keep their CI energy above the ground level.  --ci-energies: CI throughout.

Tensor polarizability of a level with J >= 1 (light polarised along the quantisation axis,
alpha(M) = alpha0 + alpha2 (3M^2 - J(J+1)) / (J(2J-1))):

    alpha2 = 4 C sum_n (-1)^(J+J_n) {J 1 J_n; 1 J 2} dE |D|^2 / (dE^2 - omega^2),   dE = E_n - E_a,
    C = [5J(2J-1) / (6(J+1)(2J+1)(2J+3))]^(1/2).

Written to ``<El>_polarizability.json`` in the one-electron schema (LS labels), with ``mode: "two-electron"``,
the tensor block and the tune-out wavelengths of the ground state.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from qali.core import level_labels
from qali.core.constants import ALKALI_MASS_AMU, ALPHA0_EXPT, ATOMIC_MASS_AMU
from qali.core.errors import MissingDataError
from qali.core.paths import reference_path
from qali.physics.atomic_structure.angular import sixj2

HARTREE_CM = 219474.6313702
NM_AU = 1e7 / HARTREE_CM                  # lambda (nm) = NM_AU / omega (a.u.)


def _sym_name(J: float, parity: int, e_cm: float) -> str:
    return f"J={int(J)} {'even' if parity > 0 else 'odd'}, {e_cm:.0f} cm-1"


def _key(J, parity, e_cm) -> tuple[float, int, float]:
    """A CI state: (J, parity, energy to 0.1 cm-1); the spectra keep energies to 1e-3 cm-1 and the levels in
    full, so the same state is the same key (CI states of one symmetry are far more than 0.1 cm-1 apart)."""
    return float(J), int(parity), round(round(float(e_cm), 3), 1)


def energy_map(doc: dict, nist_cm: dict[str, float], ci_energies: bool = False) -> tuple[dict, dict]:
    """({(J, parity, E_CI): energy used, cm-1}, {(J, parity, E_CI): NIST label}) over every CI state the run
    holds: its levels and the states of all its spectra."""
    states: dict[tuple[float, int, float], str] = {}
    for lv in doc["levels"]:
        states[_key(lv["J"], lv["parity"], lv["energy_cm"])] = lv["label"]
    for sp in doc.get("spectra") or []:
        for J, par, e, _d, lab in sp["states"]:
            states.setdefault(_key(J, par, e), lab)
    used = {k: k[2] for k in states}
    names: dict = {}
    if not ci_energies and nist_cm:
        match = level_labels.match_by_order(((k, k[0], k[1], k[2]) for k in states), nist_cm)
        for k, (e, lab) in match.items():
            used[k] = e
            names[k] = lab
    return used, names


def level_index(doc: dict, label: str, names: dict | None = None) -> int:
    """Index of a computed level by its CI label, or by the NIST name of the level it is (the CI label of a
    higher level can name the next level of the series)."""
    for i, lv in enumerate(doc["levels"]):
        if lv["label"] == label:
            return i
    for i, lv in enumerate(doc["levels"]):
        if (names or {}).get(_key(lv["J"], lv["parity"], lv["energy_cm"])) == label:
            return i
    raise MissingDataError(f"no level {label!r} in the CI+MBPT run; levels: "
                           + ", ".join(lv["label"] for lv in doc["levels"]))


def _f_sigma(upper: str, lower: str) -> float:
    """Relative 1-sigma on a CI+MBPT f: twice the dipole floor of the Preferences table (intercombination
    lines where both labels say so)."""
    from qali.pipelines.lifetimes_ci import CI_DIPOLE_FLOOR

    a, b = level_labels.parse(upper or ""), level_labels.parse(lower or "")
    inter = bool(a and b and a.kind == b.kind == "two" and a.multiplicity != b.multiplicity)
    return 2.0 * CI_DIPOLE_FLOOR["intercombination" if inter else "spin-allowed"]


def transitions(doc: dict, i: int, used: dict, ie_cm: float | None, alpha_core: float, n_core: int) -> list[dict]:
    """The transition list (polarizability_core format) of level *i* from its CI spectrum, plus the core."""
    lv = doc["levels"][i]
    J = float(lv["J"])
    e_a = used[_key(lv["J"], lv["parity"], lv["energy_cm"])]
    spec = next((s for s in doc.get("spectra") or [] if s["level"] == i), None)
    if spec is None:
        raise MissingDataError(f"{lv['label']}: no dipole spectrum in the CI+MBPT run; rerun CI+MBPT "
                               "(the spectra are saved by default)")
    out = []
    for Jn, par, e_ci, d, lab in spec["states"]:
        e_n = used.get(_key(Jn, par, e_ci), e_ci)
        de_cm = e_n - e_a
        if abs(de_cm) < 1e-6 or d <= 0:
            continue
        de = abs(de_cm) / HARTREE_CM
        f = 2.0 * de * d * d / (3.0 * (2.0 * J + 1.0))
        cont = ie_cm is not None and e_n > ie_cm
        out.append(dict(delta_E_au=de, fosc=f, sign=1 if de_cm > 0 else -1,
                        other_label="continuum" if cont else (lab or _sym_name(Jn, par, e_n)),
                        source="continuum" if cont else "CI+MBPT", wl_nm=NM_AU / de,
                        sigma_f=_f_sigma(lab, lv["label"]) * f, _J=float(Jn), _d=float(d), _de_cm=de_cm))
    if alpha_core > 0 and n_core > 0:
        w = math.sqrt(n_core / alpha_core)
        out.append(dict(delta_E_au=w, fosc=float(n_core), sign=1, other_label="core", source="core",
                        wl_nm=NM_AU / w, sigma_f=0.0))
    return out


def alpha2(trans: list[dict], J: float, omega_au: np.ndarray | float = 0.0) -> np.ndarray:
    """Tensor polarizability (a.u.) of a level of angular momentum *J* at real frequencies *omega_au*."""
    om = np.atleast_1d(np.asarray(omega_au, dtype=float))
    if J < 1:
        return np.zeros_like(om)
    C = math.sqrt(5.0 * J * (2 * J - 1) / (6.0 * (J + 1) * (2 * J + 1) * (2 * J + 3)))
    tot = np.zeros_like(om)
    j2 = int(round(2 * J))
    for t in trans:
        if "_J" not in t:
            continue                                   # the core: no tensor part
        jn2 = int(round(2 * t["_J"]))
        w6 = sixj2(j2, 2, jn2, 2, j2, 4)
        if w6 == 0.0:
            continue
        phase = -1.0 if ((j2 + jn2) // 2) % 2 else 1.0
        de = t["_de_cm"] / HARTREE_CM                   # signed: E_n - E_a
        with np.errstate(divide="ignore", invalid="ignore"):
            tot += phase * w6 * de * t["_d"] ** 2 / (de * de - om * om)
    return 4.0 * C * tot


def _strip(trans: list[dict]) -> list[dict]:
    return [{k: v for k, v in t.items() if not k.startswith("_")} for t in trans]


def _line_n(label: str | None) -> int | None:
    """n of the outer electron of a two-electron label ('5s6p 3P1' -> 6); 99 for an unnamed CI state."""
    p = level_labels.parse(label or "")
    if p is None:
        return 99
    shells = [int(n) for n, _l, _sq in level_labels._SHELL.findall(p.config)] if p.kind == "two" else [p.n]
    return max(shells) if shells else None


@dataclass
class Networks:
    """The ground and excited states' transition lists from a CI+MBPT run, and what they were built from."""

    doc: dict
    path: str
    gs_label: str
    ex_label: str
    t_gs: list[dict]
    t_ex: list[dict]
    e_ex_cm: float                     # the excited level's energy used (NIST where paired), cm-1
    ie_cm: float | None                # the neutral ionization limit, cm-1
    n_paired: int
    n_states: int
    alpha_core: float
    n_core: int
    ci_only: bool


def networks(element: str, data_dir: str, cimbpt_file: str | None, excited: str | None,
             ci_energies: bool = False) -> Networks:
    """Ground (lowest level) and excited (*excited*: CI label or NIST name; default the lowest J = 0 odd
    level, the clock state) transition lists of a CI+MBPT run."""
    from qali.pipelines.cimbpt import neutral_levels, neutral_limit_eV
    from qali.pipelines.dhf import ION_CORE_ALPHA_AU
    from qali.pipelines.lifetimes_ci import load_cimbpt

    doc, path = load_cimbpt(element, data_dir, cimbpt_file, need_lines=False)
    if not doc.get("spectra"):
        raise MissingDataError(f"{os.path.basename(path)} has no dipole spectra; rerun CI+MBPT")
    nist_dir = str(reference_path("NIST Levels"))
    nist = neutral_levels(element, nist_dir)
    used, names = energy_map(doc, nist, ci_energies)
    ie_ev = neutral_limit_eV(element, nist_dir)
    ie_cm = ie_ev * 8065.543937 if ie_ev else None
    clock = doc.get("clock") or {}
    a_core = float(clock.get("alpha_core") or ION_CORE_ALPHA_AU.get(f"{element}_c1", 0.0))
    n_core = int(doc["Z"]) - 2
    gs = 0
    if excited:
        ex = level_index(doc, excited.strip(), names)
    else:                                          # the clock state: the lowest J = 0 level of odd parity
        clock_state = next((k for k, lv in enumerate(doc["levels"]) if lv["J"] == 0 and lv["parity"] == -1), None)
        if clock_state is None:
            raise MissingDataError("no J = 0 odd level in the CI+MBPT run; give --excited")
        ex = clock_state
    lv = doc["levels"][ex]
    return Networks(doc=doc, path=path, gs_label=doc["levels"][gs]["label"], ex_label=lv["label"],
                    t_gs=transitions(doc, gs, used, ie_cm, a_core, n_core),
                    t_ex=transitions(doc, ex, used, ie_cm, a_core, n_core),
                    e_ex_cm=used[_key(lv["J"], lv["parity"], lv["energy_cm"])], ie_cm=ie_cm,
                    n_paired=len(names), n_states=len(used), alpha_core=a_core, n_core=n_core, ci_only=ci_energies)


def run(sp: dict, args, data_dir: str) -> dict:
    """The two-electron Polarizability stage; returns the result dict for save_json."""
    from qali.pipelines.polarizability import analyse_states, tune_out_wavelengths

    element = sp["species_id"]
    ci_only = bool(getattr(args, "ci_energies", False))
    net = networks(element, data_dir, getattr(args, "cimbpt_file", None), args.excited, ci_only)
    doc, path, gs_label, ex_label, t_gs, t_ex = net.doc, net.path, net.gs_label, net.ex_label, net.t_gs, net.t_ex
    gs, ex = 0, level_index(doc, ex_label)
    ie_cm, e_ex, a_core, n_core = net.ie_cm, net.e_ex_cm, net.alpha_core, net.n_core
    clock = doc.get("clock") or {}

    print(f"\n{'=' * 65}\n  {element} (two-electron mode, {os.path.basename(path)})\n{'=' * 65}")
    print(f"  Energies: {'CI throughout' if ci_only else f'NIST for {net.n_paired} of {net.n_states} CI states'}; "
          f"core alpha {a_core:.3f} a.u. (Z - 2 = {n_core} electrons)")
    print(f"  Ground {gs_label}: {len(t_gs)} lines   excited {ex_label}: {len(t_ex)} lines")
    wl_magic_min = max(args.wl_min, NM_AU / ((ie_cm - e_ex) / HARTREE_CM)) if ie_cm and ie_cm > e_ex else args.wl_min
    mass = ALKALI_MASS_AMU.get(element) or ATOMIC_MASS_AMU.get(sp["symbol"])
    res = analyse_states(
        element, gs_label, t_gs, ex_label, t_ex, wl_magic_min,
        wl_min=args.wl_min, wl_max=args.wl_max, n_grid=args.n_grid, I_ref_kWcm2=args.intensity,
        waist_um=args.waist, wl_point=args.wl, data_dir=data_dir, magic_heating_min=args.magic_heating_min,
        magic_excite_max=args.magic_excite_max, magic_window_min=args.magic_window_min,
        magic_n_range=tuple(args.magic_n) if args.magic_n else None, mass_amu=mass, line_n_of=_line_n)

    tensor = {}
    grid_nm = np.asarray(res["wl_gs"], dtype=float)
    for which, i, tr in (("ground", gs, t_gs), ("excited", ex, t_ex)):
        J = float(doc["levels"][i]["J"])
        if J >= 1:
            a2 = alpha2(tr, J, NM_AU / grid_nm)
            tensor[which] = dict(state=doc["levels"][i]["label"], J=J, alpha2_static_au=float(alpha2(tr, J)[0]),
                                 alpha2_au=[float(x) if np.isfinite(x) else None for x in a2])
            print(f"  {doc['levels'][i]['label']}: tensor alpha2(0) = {tensor[which]['alpha2_static_au']:.3f} a.u.")
    tune = tune_out_wavelengths(t_gs, args.wl_min, args.wl_max) if t_gs else []
    if tune:
        print(f"  Tune-out wavelengths of {gs_label}: " + ", ".join(f"{lam:.2f} nm" for lam, _a, _b in tune[:6]))

    res["transitions_gs"], res["transitions_ex"] = _strip(t_gs), _strip(t_ex)
    res.update(
        mode="two-electron",
        method=f"CI+MBPT dipole spectra ({doc.get('terms') or 'CI+MBPT'}) + RPA core; "
               + ("CI energies" if ci_only else "NIST energies where paired"),
        inputs={"cimbpt": os.path.basename(path)},
        continuum_model="CI+MBPT basis cavity",
        extrapolation=None, nist_series_extrapolation=None,
        alpha0_expt_au=ALPHA0_EXPT.get(element),
        tensor=tensor or None,
        tune_out_nm=[dict(wl_nm=round(lam, 4), between=[a, b]) for lam, a, b in tune],
        clock_check=({"alpha0_ground_au": clock.get("alpha0_ground"), "alpha0_excited_au": clock.get("alpha0_excited")}
                     if clock else None),
    )
    return res
