"""
Lifetimes stage, two-electron mode (Mg, Ca, Sr, Ba): Einstein A, branching and radiative lifetimes of
the CI+MBPT levels.
-----------------------------------------------------------------------------
Reads ``<El>_cimbpt.json`` (the CI+MBPT stage): its E1 lines carry the RPA-dressed reduced dipoles
|<lower||D||upper>| between the computed levels.  Each line's A is rebuilt from that dipole and the
transition energy,

    A = 2.02613e18 |D|^2 / ((2J_u + 1) lambda^3)      (s-1, D in a.u., lambda in Angstrom),

with the NIST energies of both levels where the bundled tables have them (NIST Levels/two_valence),
else the CI energies (--ci-energies: CI energies throughout).  The measured energy removes the
omega^3 error of the computed one, which matters most for the weak, low-frequency lines
(3D -> 3P, 1D2 -> 3P).  f, tau = 1 / sum A, the branching ratios and the line parameters of the
dominant channel follow as in the one-electron mode (lifetimes_core.lifetime_of).

Written to ``<El>_lifetimes.json`` in the one-electron schema, with LS labels ('5s5p 1P1'), plus
``mode: "two-electron"``; each lifetime says whether all its lower levels were in the CI run
(``channels_complete``): a level above the highest computed root of an E1-connected symmetry, or
with lower levels of J above the run's J_max, may miss channels (checked against the levels NIST
lists below it), and its tau is then an upper bound.

f uncertainty (1 sigma, a working estimate, not a fit): twice the dipole's, which is half the RPA
correction |D - D_bare| / D with a floor of 3 % (spin-allowed) or 10 % (intercombination lines,
whose D comes from spin-orbit mixing and is sensitive to the singlet-triplet gaps); at most 50 %.
The floors are the Preferences table "CI+MBPT dipole uncertainty floor" (CI_DIPOLE_FLOOR).

Not included: E1-forbidden decays (M1, E2, M2), so 3P2 and the lowest 1D2 / 3D levels' other channels
are absent, and levels with no E1 channel get no lifetime.  The one exception is reported apart, as
``hyperfine_induced``: the 3P0 clock level of the odd isotope (87Sr, 43Ca, 25Mg) decays to 1S0 through
its hyperfine mixing with 3P1 and 1P1 (the Hyperfine stage's clock-state model, qali.physics.clock_hfs;
the value calibrated to the measured Zeeman shift where there is one).  It is kept out of the lifetimes
list, which is for the element's lab isotope: the even isotopes have no such decay.
"""

from __future__ import annotations

import json
import os

from qali.core import level_labels
from qali.core import user_tables as _user_tables
from qali.core.constants import ALKALI_MASS_AMU, ATOMIC_MASS_AMU, EINSTEIN_PREFACTOR
from qali.core.data_inputs import resolve_data_file
from qali.core.errors import MissingDataError
from qali.core.fileio import write_json
from qali.core.paths import reference_path
from qali.core.spectroscopy import spectral_region
from qali.physics.lifetimes_core import TransitionA, lifetime_of

A_COEF = 2.02613e18                 # A (s-1) = A_COEF * |D|^2 (a.u.) / ((2J_u + 1) lambda^3 (Angstrom))
HC_EV_CM = 1.0 / 8065.543937        # eV per cm-1
SOURCE = "CI+MBPT"

# Least relative 1-sigma on a CI+MBPT dipole (f gets twice it); a working estimate, not a fit.
CI_DIPOLE_FLOOR = {'spin-allowed': 0.03, 'intercombination': 0.10}
CI_DIPOLE_FLOOR = _user_tables.apply("uncertainty.ci_mbpt", CI_DIPOLE_FLOOR)


def load_cimbpt(element: str, data_dir: str, spec: str | None = None, need_lines: bool = True) -> tuple[dict, str]:
    """The CI+MBPT document and its path; MissingDataError without one (or without E1 lines, *need_lines*)."""
    path = resolve_data_file(spec, element, data_dir, "CI+MBPT") or os.path.join(data_dir, f"{element}_cimbpt.json")
    if not os.path.isfile(path):
        raise MissingDataError(f"{element}: no {os.path.basename(path)}; run the CI+MBPT stage first "
                               "(two valence electrons: the lifetimes come from its E1 lines)")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if need_lines and not doc.get("lines"):
        raise MissingDataError(f"{os.path.basename(path)} has no E1 lines; rerun CI+MBPT without --no-e1")
    return doc, path


def f_delta(d: float, d_bare: float | None, upper: str, lower: str) -> float:
    """Fractional 1-sigma on f (see the module notes)."""
    pu, pl = level_labels.parse(upper), level_labels.parse(lower)
    intercombination = bool(pu and pl and pu.multiplicity != pl.multiplicity)
    rel_d = max(CI_DIPOLE_FLOOR['intercombination' if intercombination else 'spin-allowed'],
                0.5 * abs(d - d_bare) / d if d_bare is not None and d > 0 else 0.0)
    return min(2.0 * rel_d, 0.5)


def matched_nist(doc: dict, nist_cm: dict[str, float]) -> dict[str, tuple[float, str]]:
    """{CI label: (NIST energy, NIST label)}, matched by order in each (J, parity): level_labels.match_by_order."""
    return level_labels.match_by_order(((lv["label"], lv["J"], lv["parity"], lv["energy_cm"]) for lv in doc["levels"]),
                                       nist_cm)


def transitions(doc: dict, nist_cm: dict[str, float], ci_energies: bool = False) -> tuple[list[TransitionA], dict]:
    """One TransitionA per CI line, and {(upper, lower): 'NIST' or 'CI'} (the energies used).

    *nist_cm*: measured energies by CI label (matched_nist)."""
    levels = {lv["label"]: lv for lv in doc["levels"]}
    out, used = [], {}
    for ln in doc["lines"]:
        up, lo = levels.get(ln["upper"]), levels.get(ln["lower"])
        d = float(ln.get("d_au") or 0.0)
        if up is None or lo is None or d <= 0:
            continue
        both = not ci_energies and ln["upper"] in nist_cm and ln["lower"] in nist_cm
        dE = (nist_cm[ln["upper"]] - nist_cm[ln["lower"]] if both
              else float(up["energy_cm"]) - float(lo["energy_cm"]))
        if dE <= 0:                       # measured order differs from the computed one: keep the CI pair
            both = False
            dE = float(up["energy_cm"]) - float(lo["energy_cm"])
            if dE <= 0:
                continue
        wl_nm = 1e7 / dE
        gu, gl = 2 * float(up["J"]) + 1, 2 * float(lo["J"]) + 1
        A = A_COEF * d * d / (gu * (10.0 * wl_nm) ** 3)
        f = A * wl_nm ** 2 / EINSTEIN_PREFACTOR * gu / gl
        delta = f_delta(d, ln.get("d_bare_au"), ln["upper"], ln["lower"])
        out.append(TransitionA(
            upper_label=ln["upper"], lower_label=ln["lower"], upper_n=None, lower_n=None,
            upper_l=None, lower_l=None, wavelength_nm=wl_nm, delta_E_eV=dE * HC_EV_CM,
            region=spectral_region(wl_nm), fosc=f, fosc_source=SOURCE, fosc_acc=None, fosc_delta=delta,
            g_upper=gu, g_lower=gl, A_s=A, sigma_A_s=A * delta))
        used[(ln["upper"], ln["lower"])] = "NIST" if both else "CI"
    return out, used


def channels_complete(doc: dict, nist_cm: dict[str, float] | None = None,
                      matched: dict[str, float] | None = None) -> dict[str, bool]:
    """{level: every lower level it can decay to by E1 is in the run}.

    Each (J, parity) symmetry holds its lowest roots only, so a level above the highest computed root of an
    E1-connected symmetry (J' = J, J +- 1, opposite parity, not 0-0), or with J + 1 above the run's J_max,
    may miss lower levels.  With the NIST table such a symmetry counts as covered when NIST lists no more
    levels of it below the level than the run has; without it, it does not.  *matched*: the levels' own
    NIST energies (matched_nist; default: *nist_cm* by label).
    """
    nist_cm = nist_cm or {}
    ci: dict[tuple[float, int], list[float]] = {}
    for lv in doc["levels"]:
        ci.setdefault((float(lv["J"]), int(lv["parity"])), []).append(float(lv["energy_cm"]))
    measured: dict[tuple[float, int], list[float]] = {}
    for lab, e in nist_cm.items():
        p = level_labels.parse(lab)
        if p is not None and p.kind == "two":
            measured.setdefault((p.J, p.parity), []).append(e)
    j_max = max(k[0] for k in ci) if ci else 0.0
    out = {}
    for lv in doc["levels"]:
        J, par, E = float(lv["J"]), int(lv["parity"]), float(lv["energy_cm"])
        E_ref = (nist_cm if matched is None else matched).get(lv["label"], E)
        ok = True
        for Jp in (J - 1, J, J + 1):
            if Jp < 0 or (J == 0 and Jp == 0):
                continue
            roots = ci.get((Jp, -par), [])
            if Jp <= j_max and roots and max(roots) >= E:
                continue                                     # every root of the symmetry below E is in the run
            if not nist_cm:
                ok = False
                continue
            below_run = sum(1 for e in roots if e < E)
            below_nist = sum(1 for e in measured.get((Jp, -par), []) if e < E_ref)
            ok = ok and below_nist <= below_run
        out[lv["label"]] = ok
    return out


def run(sp: dict, args, data_dir: str) -> int:
    """The two-electron Lifetimes stage: writes <El>_lifetimes.json."""
    from qali.pipelines.cimbpt import neutral_levels, neutral_limit_eV
    from qali.pipelines.lifetimes import LifetimesResult, output_json

    element = sp["species_id"]
    ignored = [f"--{k.replace('_', '-')}" for k in ("rydberg_file", "transitions_file", "orca_file", "n_max",
                                                     "orca_only", "nist_only", "extrapolation", "model_f")
               if getattr(args, k, None)]
    doc, path = load_cimbpt(element, data_dir, getattr(args, "cimbpt_file", None))
    nist_dir = str(reference_path("NIST Levels"))
    nist_all = neutral_levels(element, nist_dir)
    match = matched_nist(doc, nist_all)
    nist = {lab: e for lab, (e, _n) in match.items()}
    ci_only = bool(getattr(args, "ci_energies", False))
    rows, used = transitions(doc, nist, ci_only)
    complete = channels_complete(doc, {} if ci_only else nist_all, nist)
    mass = ALKALI_MASS_AMU.get(element) or ATOMIC_MASS_AMU[sp["symbol"]]      # the lab isotope where the table has it

    by_upper: dict[str, list[TransitionA]] = {}
    for t in rows:
        by_upper.setdefault(t.upper_label, []).append(t)
    energy = {lv["label"]: float(lv["energy_cm"]) for lv in doc["levels"]}
    lifetimes = []
    for state in sorted(by_upper, key=lambda s: energy.get(s, 0.0)):
        lt = lifetime_of(state, sorted(by_upper[state], key=lambda t: -t.A_s), mass)
        if lt is not None:
            lifetimes.append(lt)

    print(f"\n{'=' * 65}")
    print(f"  Einstein A Coefficients & Radiative Lifetimes — {element} (two-electron mode)")
    print(f"{'=' * 65}")
    print(f"  From {os.path.basename(path)}: {len(doc['levels'])} levels, {len(rows)} E1 lines")
    n_nist = sum(1 for v in used.values() if v == "NIST")
    print(f"  Energies: {'CI throughout' if ci_only else f'NIST for {n_nist} lines, CI for {len(rows) - n_nist}'}")
    if ignored:
        print(f"  Not used in two-electron mode: {', '.join(ignored)}")

    args.inputs = {"cimbpt": os.path.basename(path)}
    args.n_max = None
    ie = neutral_limit_eV(element, nist_dir)
    if ie is None:
        ie = float(doc.get("removal_cm") or 0.0) * HC_EV_CM or None
    result = LifetimesResult(numerov_calibration=None, transitions=rows, dropped=[], n_extrapolated=0,
                             n_extrap_replaced=0, extrap_vs_model={}, series_fits={}, nist_flag_pairs={},
                             n_nist_flagged_rows=0, series_caveats_applied=[], lifetimes=lifetimes)
    payload = output_json(sp, args, ie, None, result,           # the known lifetimes go by the NIST name
                          state_name=lambda row: match[row["state"]][1] if row["state"] in match else "")
    for key in ("nist_f_scale", "published_lines", "nist_series_caveats", "nist_series_outliers", "numerov_anchors",
                "nist_model_comparison",
                "nist_extrapolation", "ground_model"):           # one-electron (series, NIST f) bookkeeping
        payload.pop(key, None)
    payload["mode"] = "two-electron"
    payload["method"] = (f"E1 lines of {doc.get('terms') or 'CI+MBPT'} (RPA-dressed dipoles), "
                         + ("CI energies" if ci_only else "NIST energies where known"))
    payload["energies"] = "CI" if ci_only else "NIST where known, else CI"
    for row in payload["transitions"]:
        row["energies"] = used.get((row["upper_label"], row["lower_label"]), "CI")
    for row in payload["lifetimes"]:
        row["channels_complete"] = complete.get(row["state"], True)
        row["energy_cm"] = nist.get(row["state"]) if not ci_only and row["state"] in nist else energy.get(row["state"])
        if not ci_only and row["state"] in match and match[row["state"]][1] != row["state"]:
            row["nist_label"] = match[row["state"]][1]      # the CI label names another level of the series
    payload["metastable"] = [lv["label"] for lv in doc["levels"]
                             if float(lv["energy_cm"]) > 0 and lv["label"] not in by_upper]
    payload["hyperfine_induced"] = hyperfine_induced(element, data_dir, doc, match)
    out_file = os.path.join(data_dir, f"{element}_lifetimes.json")
    write_json(out_file, payload)
    print(f"\n  Saved: {out_file}")
    _print_table(payload)
    return 0


def hyperfine_induced(element: str, data_dir: str, doc: dict, match: dict) -> dict | None:
    """The odd isotope's hyperfine-induced 3P0 -> 1S0 decay (Hyperfine stage model), on the CI level it
    belongs to; None when the constants or lifetimes it needs are missing or no CI level is that 3P0."""
    from qali.pipelines.hyperfine import clock_decay, clock_for
    cr = clock_for(element, data_dir)
    if cr is None:
        return None
    names = {lv["label"]: match[lv["label"]][1] if lv["label"] in match else lv["label"] for lv in doc["levels"]}
    state = next((ci for ci, nm in names.items() if nm.endswith(" 3P0") and nm.count(" ") == 1), None)
    if state is None:
        return None
    return dict(state=state, nist_label=names[state], **clock_decay(cr))


def _print_table(payload: dict) -> None:
    print(f"\n  {'Level':<14} {'τ':>12}  {'dominant decay':<14} {'λ (nm)':>10} {'BR %':>7}")
    print(f"  {'─' * 64}")
    for lt in payload["lifetimes"]:
        tau = lt["lifetime_s"]
        txt = (f"{tau * 1e9:.4g} ns" if tau < 1e-6 else f"{tau * 1e6:.4g} µs" if tau < 1e-3 else f"{tau * 1e3:.4g} ms")
        mark = "" if lt["channels_complete"] else "  (upper bound: channels may be missing)"
        print(f"  {lt['state']:<14} {txt:>12}  {lt['dominant_decay']:<14} {lt['dominant_wl_nm']:>10.1f} "
              f"{lt['dominant_branching_pct']:>7.2f}{mark}")
    if not all(lt["channels_complete"] for lt in payload["lifetimes"]):
        print("\n  Upper bounds: lower levels of those symmetries lie above the run's roots; more roots per "
              "symmetry (CI+MBPT --nroots) or a higher --j-max bring them in.")
    if payload["metastable"]:
        print(f"\n  No E1 decay (metastable here): {', '.join(payload['metastable'])}")
    h = payload.get("hyperfine_induced")
    if h:
        print(f"  Hyperfine-induced decay, {h['isotope']} only: {h['state']} -> ground, τ = {h['lifetime_s']:.4g} s "
              f"({h['basis']})")
    if payload.get("user_lifetime_overrides"):
        print(f"  User lifetimes used: {', '.join(payload['user_lifetime_overrides'])}")
