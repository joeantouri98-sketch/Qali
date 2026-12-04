"""
The ``cimbpt`` pipeline: CI+MBPT levels, E1 lines and lifetimes of two-valence atoms (Mg, Ca, Sr, Ba).
-----------------------------------------------------------------------------
Full configuration interaction of the two valence electrons (relativistic jj states, so spin-orbit
and singlet-triplet mixing are exact within the space) over a Dirac-Hartree-Fock M2+ core, with the
core-valence correlation folded in at second order: the one-body core polarisation Sigma_1(E) and the
two-body screening of the valence-valence Coulomb interaction Sigma_2 (Dzuba, Flambaum & Kozlov 1996).
E1 dipoles between the CI states include the core's RPA response.  The physics is in
``qali.physics.atomic_structure.ci2``.

Ab initio by default.  --scale fits one factor per kappa on Sigma_1 to the lowest M+ level of that
kappa (s: the ion's ionization energy) from the bundled NIST tables of the ion (<El>_c1).

Sr, ab initio: two-electron binding +0.8 %, 5s5p 3P +2.4 %, 1P1 +0.7 %, 4d5s 3D +0.2 %; with --scale:
binding -0.2 %, 3P -0.1 %, 1P1 -1.2 %, 3D -0.6 %.  5s2 1S0 - 5s5p 1P1 |D| = 5.29 a.u. (expt 5.248),
3P1 lifetime 20 us (expt 21.3).

The first run builds Sigma_1 and Sigma_2 (about 10 minutes for Sr); they are kept in
data/<element>_cimbpt_cache.npz, so reruns take a minute or two.

NIST comparison: from NIST Levels/two_valence/<element>.csv (NIST ASD exports of the neutral atoms,
bundled for Mg, Ca, Sr, Ba; kept out of NIST Levels/ itself, where the one-valence stages would take
them for their own); each level is compared with the NIST level of the same order in its J and parity
(within 8 %), since the leading term in the basis can name the next level of a series.  The same energies go into the
clock polarisabilities unless --ci-energies.

Outputs:
    data/<element>_cimbpt.json      levels (label, J, parity, energy, composition, lifetime),
                                    E1 lines, scale factors, NIST comparison
    plots/<element>/<element>_cimbpt.html   level diagram with the E1 lines, level and line tables,
                                    comparison with NIST

Usage:
    qali --pipeline cimbpt Sr
    qali --pipeline cimbpt Ca --scale
    qali --pipeline cimbpt Sr --no-sigma2 --no-e1
"""

__version__ = '1.0'

import argparse
import csv
import json
import os
import re
from dataclasses import asdict

import numpy as np

from qali.core.errors import MissingDataError
from qali.core.level_labels import match_by_order
from qali.core.fileio import write_json
from qali.core.paths import reference_path
from qali.core.species import resolve_species
from qali.core.workspace import Workspace
from qali.physics.atomic_structure.ci2 import compute
from qali.physics.atomic_structure.dhf_cp import one_valence_configuration
from qali.pipelines.brueckner import scale_inputs
from qali.pipelines.dhf import ion_handbook, nist_inputs
from qali.pipelines.rydberg import find_nist_levels_file
from qali.report_templates import render, write_offline_report

EV_TO_CM = 8065.543937
SPECIES = ("Mg", "Ca", "Sr", "Ba")
_PART = re.compile(r"^(\d+)([spdfghik])(\d*)$")
_PART_N = re.compile(r"^(\d+|n)([spdfghik])(\d*)$")              # 'np': a level NIST gives no n
_UNNUMBERED = re.compile(r"([a-z]) ([13][SPDFGHIK])\*?")          # 'w 1P*': designation, term
SUP2 = "²"


def _cache_path(data_dir, element):
    return os.path.join(data_dir, f"{element}_cimbpt_cache.npz")


def _clean(cell):
    return cell.strip().removeprefix('=').strip('"')


def neutral_levels_path(element, nist_dir):
    """<nist_dir>/two_valence/<element>.csv (kept apart from the one-valence tables, which the other
    stages read as <element>.csv), else <element>.csv itself; None without either."""
    own = os.path.join(nist_dir, "two_valence", f"{element}.csv")
    if os.path.normpath(nist_dir) == os.path.normpath(str(reference_path("NIST Levels"))):
        own = str(reference_path("NIST Levels", "two_valence", f"{element}.csv"))   # an edited or imported copy wins
    if os.path.isfile(own):
        return own
    path = find_nist_levels_file(element, data_dir=nist_dir)
    return path if path and path.endswith('.csv') else None


def neutral_levels(element, nist_dir, unnumbered=False):
    """{'5s5p 3P1': cm-1} from a NIST ASD export of the neutral atom (lowest of each label), or {}.
    unnumbered: also the levels NIST gives with no n, by their designation ('3p6.4s.np', 'w 1P*', J 1 ->
    '4snp w 1P1': Ca's 1P1 level at 43933 cm-1, shared by 4snp and 3d4p)."""
    path = neutral_levels_path(element, nist_dir)
    if path is None:
        return {}
    out = {}
    with open(path, encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            conf, term, J = (_clean(row.get(k, '')) for k in ('Configuration', 'Term', 'J'))
            level = _clean(row.get('Level (eV)', '')).strip('[]()?')
            try:
                e_cm = float(level) * EV_TO_CM
            except ValueError:
                continue
            if unnumbered and J.isdigit():
                m = _UNNUMBERED.fullmatch(term)
                parts = [_PART_N.match(p) for p in conf.split('.')]
                if m and all(parts) and any(p.group(1) == 'n' for p in parts):
                    full = [p.group(1) != 'n' and "spdfghik".index(p.group(2)) > 0
                            and int(p.group(3) or 1) == 2 * (2 * "spdfghik".index(p.group(2)) + 1) for p in parts]
                    text = "".join(f"{p.group(1)}{p.group(2)}" for p, f in zip(parts, full) if not f)
                    label = f"{text} {m.group(1)} {m.group(2)}{J}"
                    out[label] = min(out.get(label, e_cm), e_cm)
                    continue
            parts = []
            for p in conf.split('.'):
                m = _PART.match(p)
                if not m:
                    parts = []
                    break
                n, l, occ = int(m.group(1)), "spdfghik".index(m.group(2)), int(m.group(3) or 1)
                if l > 0 and occ == 2 * (2 * l + 1):          # a closed p, d, ... shell of the core
                    continue
                parts.append((n, l, occ))
            valence = parts
            if sum(p[2] for p in valence) != 2 or not re.fullmatch(r"[13][SPDFGHIK]\*?", term) or not J.isdigit():
                continue
            valence.sort(key=lambda p: (p[0], p[1]))
            text = "".join(f"{n}{'spdfghik'[l]}" + (SUP2 if occ == 2 else "") for n, l, occ in valence)
            label = f"{text} {term.rstrip('*')}{J}"
            out[label] = min(out.get(label, e_cm), e_cm)
    return out


def neutral_limit_eV(element, nist_dir):
    """The neutral atom's ionization energy (eV): the lowest Limit row of its NIST table, or None."""
    path = neutral_levels_path(element, nist_dir)
    if path is None:
        return None
    limits = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            if _clean(row.get('Term', '')) == 'Limit':
                try:
                    limits.append(float(_clean(row.get('Level (eV)', '')).strip('[]()?')))
                except ValueError:
                    continue
    return min(limits) if limits else None


def ion_targets(element, nist_dir):
    """{kappa: lowest M+ level of that kappa, cm-1 below the M+ limit (negative)} for --scale."""
    ion = f"{element}_c1"
    ip, table = nist_inputs(ion, nist_dir)
    if ip is None:
        builtin = ion_handbook(ion)
        if builtin:
            ip, table = builtin[0], dict(builtin[1])
    if ip is None:
        raise MissingDataError(f"{element}: no NIST levels of {ion} with an ionization limit in {nist_dir}; "
                               "run without --scale (ab initio)")
    out = {-1: -ip}
    for (_n, kap), e in scale_inputs(table).items():
        out[kap] = e - ip
    return out


def run_element(element, nist_dir, data_dir, *, scale=False, sigma2=True, e1=True, lmax=3, per_kappa=12,
                sigma2_per_kappa=6, j_max=3, nroots=4, mbpt_lmax=5, output_dir=None, clock=True,
                clock_nm=(), nist_energies=True):
    print(f"\n{'='*65}")
    print(f"  {element}  —  CI+MBPT (two valence electrons, Sigma_1" + (" + Sigma_2)" if sigma2 else ")"))
    print(f"{'='*65}")
    sp = resolve_species(element)
    Z = sp['Z']
    try:
        if sp['charge'] != 0:
            raise ValueError("not a neutral atom")
        one_valence_configuration(Z, 1)
    except ValueError as exc:
        raise MissingDataError(f"{element}: the CI+MBPT model covers neutral atoms with two s electrons "
                               f"over a closed core ({', '.join(SPECIES)})") from exc
    ion_cm = ion_targets(element, nist_dir) if scale else None
    nist = neutral_levels(element, nist_dir)
    cache_path = _cache_path(data_dir, element)
    cache: dict = {}
    if os.path.isfile(cache_path):
        try:
            with np.load(cache_path) as npz:
                cache = {k: npz[k] for k in npz.files}
        except (OSError, ValueError):
            cache = {}
    before = {k: id(v) for k, v in cache.items()}
    print(f"  {'Sigma_1 scaled to the ' + element + '+ levels' if scale else 'Ab initio (no measured input)'}"
          + ("" if cache else "; the first run builds Sigma (minutes)"))
    res = compute(Z, lmax=lmax, per_kappa=per_kappa, mbpt_lmax=mbpt_lmax, sigma2_on=sigma2, sigma2_per_kappa=sigma2_per_kappa,
                  ion_cm=ion_cm, J_max=j_max, nroots=nroots, e1=e1, clock=clock, clock_nm=clock_nm,
                  measured_cm=nist if nist_energies else None, cache=cache,
                  progress=lambda msg: print(f"    {msg}", flush=True))
    if {k: id(v) for k, v in cache.items()} != before:
        np.savez(cache_path, **cache)

    comparison = []                     # each level against the NIST level of the same order in its J and parity
    match = match_by_order(((lv.label, lv.J, lv.parity, lv.energy_cm) for lv in res.levels), nist)
    for lv in res.levels:
        if lv.label not in match or lv.energy_cm == 0.0:
            continue
        ref, nist_label = match[lv.label]
        comparison.append(dict(state=lv.label, model_cm=lv.energy_cm, nist_cm=ref, diff_cm=lv.energy_cm - ref,
                               rel_percent=100 * (lv.energy_cm - ref) / ref,
                               **({"nist_label": nist_label} if nist_label != lv.label else {})))
    _print_summary(res, comparison, bool(nist))

    path = os.path.join(data_dir, f"{element}_cimbpt.json")
    payload = dict(
        element=element,
        label=sp['label'],
        method="CI+MBPT: two-electron configuration interaction (jj) over a DHF M2+ core, core-valence "
               "correlation at second order (Sigma_1" + (", Sigma_2" if sigma2 else "") + "); "
               "E1 dressed by the core's RPA response",
        inputs=dict(scaling=f"Σ1 fit to the {element}+ levels" if scale else "ab initio",
                    nist_dir=os.path.basename(nist_dir)),
        nist_comparison=comparison,
        **{**asdict(res), "model": "cimbpt", "terms": res.model},
    )
    write_json(path, payload, indent=None)            # compact: the dipole spectra are long
    print(f"\n  ✓ {path}")
    if output_dir:
        print(f"  ✓ {write_page(payload, output_dir)}")
    return res


def write_page(payload, output_dir, stem=None):
    """plots/<element>/<element>_cimbpt.html (or <stem>.html): level diagram, level and line tables, NIST
    comparison. The page is drawn from the saved data alone, so any saved run can be drawn again."""
    page = {k: v for k, v in payload.items() if k != "spectra"}      # the dipole spectra are for the other stages
    text = json.dumps(page, separators=(",", ":"), allow_nan=False)
    text = text.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    el = payload["element"]
    path = os.path.join(output_dir, el, f"{stem or el + '_cimbpt'}.html")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_offline_report(path, render("cimbpt_page.html", TITLE=f"{payload.get('label', el)} CI+MBPT levels",
                                      DATA_JS=text))
    return path


def _print_summary(res, comparison, have_nist):
    print(f"  Two-electron removal energy {res.removal_cm:.0f} cm-1   ({res.model})")
    if any(abs(v - 1.0) > 1e-12 for v in res.scale_factors.values()):
        print("  Scale factors: " + ", ".join(f"{k} {v:.3f}" for k, v in res.scale_factors.items()))
    nist = {row['state']: row for row in comparison}
    print(f"\n  {'level':16} {'J':>2} {'CI+MBPT (cm-1)':>15} {'NIST':>11} {'diff':>8}   lifetime")
    for lv in res.levels[:20]:
        row = nist.get(lv.label)
        ref = f"{row['nist_cm']:11.1f} {row['rel_percent']:+7.2f}%" if row else " " * 20
        tau = "—" if lv.lifetime_s is None else f"{lv.lifetime_s:.3e} s"
        print(f"  {lv.label:16} {lv.J:2.0f} {lv.energy_cm:15.1f} {ref}   {tau}")
    if not have_nist:
        print("  (no NIST levels of the neutral atom in the NIST folder: no comparison)")
    c = res.clock
    if c is not None:
        print(f"\n  alpha0 {c.ground} {c.alpha0_ground:.2f} au, {c.excited} {c.alpha0_excited:.2f} au "
              f"(core {c.alpha_core:.3f}; energies: {c.energies})")
        print(f"  Blackbody shift of the {c.ground} - {c.excited} line at 300 K (static): {c.bbr_shift_hz:.4f} Hz")
        if c.magic_nm:
            print("  Magic wavelengths (nm): " + ", ".join(f"{x:.1f}" for x in c.magic_nm))
        for lam, a, b in c.requested:
            print(f"  alpha at {lam:g} nm: {a:.2f} / {b:.2f} au")
    strong = sorted(res.lines, key=lambda ln: -ln.A_s)[:6]
    for ln in strong:
        print(f"  {ln.upper:14} -> {ln.lower:14} {ln.wavelength_nm:9.1f} nm  |D| = {ln.d_au:.4f}  A = {ln.A_s:.3e} s-1")


# ============================================================================
# CLI
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qali --pipeline cimbpt",
        description='CI+MBPT levels, E1 lines and lifetimes of two-valence atoms (Mg, Ca, Sr, Ba)')
    parser.add_argument('element', nargs='?', default=None)
    parser.add_argument('--scale', action='store_true',
                        help="Scale Sigma_1 per kappa to the lowest NIST levels of the ion (default: ab initio)")
    parser.add_argument('--no-sigma2', action='store_true',
                        help='Leave out the two-body screening Sigma_2 (faster, levels a few %% off)')
    parser.add_argument('--no-e1', action='store_true', help='Levels only: no E1 lines or lifetimes')
    parser.add_argument('--no-clock', action='store_true',
                        help='Skip the 1S0 and 3P0 polarisabilities, magic wavelengths and blackbody shift')
    parser.add_argument('--wavelengths', type=float, nargs='*', default=[],
                        help='Wavelengths (nm) for the 1S0 and 3P0 alpha(omega)')
    parser.add_argument('--ci-energies', action='store_true',
                        help='Polarisabilities with CI energies throughout (default: NIST energies where the '
                             'neutral NIST file has them)')
    parser.add_argument('--lmax', type=int, default=3, help='Highest l of the CI orbitals; default 3')
    parser.add_argument('--per-kappa', type=int, default=12, help='CI orbitals per kappa; default 12')
    parser.add_argument('--sigma2-per-kappa', type=int, default=6,
                        help='Orbitals per kappa that carry Sigma_2; default 6 (memory grows as its 4th power)')
    parser.add_argument('--j-max', type=int, default=3, help='Levels of J = 0..J_max; default 3')
    parser.add_argument('--nroots', type=int, default=4, help='Levels per J and parity; default 4')
    parser.add_argument('--mbpt-lmax', type=int, default=5,
                        help='Highest l of the virtual orbitals in the Sigma sums; default 5')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--nist-dir', default=None, help='Folder of NIST level exports; default: bundled')
    parser.add_argument('--data-dir', default=str(Workspace.current().data_json_dir))
    parser.add_argument('--output-dir', default=str(Workspace.current().plots_dir),
                        help='Plots folder; the page goes in <output-dir>/<element>/')
    from qali.pipelines.page_store import add_arguments
    add_arguments(parser)
    return parser


def pages_from_json(paths, output_dir, name=None) -> int:
    """Write the pages of saved CI+MBPT runs again from their JSON (no calculation)."""
    from qali.pipelines.page_store import page_stem

    failed = 0
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                payload = json.load(fh)
            if not isinstance(payload, dict) or "levels" not in payload or "element" not in payload:
                raise ValueError("not a CI+MBPT output")
            print(f"  ✓ {write_page(payload, output_dir, page_stem(path, name))}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"  ✗ {path}: {exc}")
            failed += 1
    return 1 if failed else 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.from_json:
        if args.name and len(args.from_json) > 1:
            parser.error("--name needs a single --from-json file")
        return pages_from_json(args.from_json, args.output_dir, args.name)
    if not args.all and not args.element:
        parser.error("give an element or --all")
    if not 1 <= args.lmax <= 4 or not args.lmax <= args.mbpt_lmax <= 7:
        parser.error("--lmax must be 1-4 and --mbpt-lmax between --lmax and 7")
    if not 2 <= args.per_kappa <= 30 or not 1 <= args.sigma2_per_kappa <= min(args.per_kappa, 10):
        parser.error("--per-kappa must be 2-30 and --sigma2-per-kappa 1-10 (and not above --per-kappa)")
    nist_dir = args.nist_dir or str(reference_path("NIST Levels"))
    os.makedirs(args.data_dir, exist_ok=True)
    if args.all:
        elements = list(SPECIES)
    else:
        try:
            elements = [resolve_species(args.element.strip())['species_id']]
        except ValueError as exc:
            parser.error(str(exc))
    for el in elements:
        run_element(el, nist_dir, args.data_dir, scale=args.scale, sigma2=not args.no_sigma2,
                    e1=not args.no_e1, lmax=args.lmax, per_kappa=args.per_kappa,
                    sigma2_per_kappa=args.sigma2_per_kappa, j_max=args.j_max, nroots=args.nroots,
                    mbpt_lmax=args.mbpt_lmax, output_dir=args.output_dir, clock=not args.no_clock,
                    clock_nm=tuple(args.wavelengths), nist_energies=not args.ci_energies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
