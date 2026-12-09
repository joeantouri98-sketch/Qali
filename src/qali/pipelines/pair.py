"""
The ``pair`` pipeline: interaction of two Rydberg atoms (alkali; Mg, Ca, Sr and Ba in an LS basis).
-----------------------------------------------------------------------------
Pair potentials from exact diagonalisation of E1 + E2 + V_dd(R) over pair states near the chosen
pair, with each eigenvalue coloured by its weight on the chosen pair; C6 (and C3 when the two
levels are dipole coupled) from perturbation theory in the pair's degenerate manifold; the
channels that make up C6 with their Förster defects; and the blockade radius for a given Rabi
frequency, from C6 and from the diagonalised potential.  The physics is in
``qali.physics.rydberg_stark.pair``; energies and radial integrals as in the Stark stage.

Sign convention: ΔE = C6/R⁶ (repulsive: C6 > 0).  ARC quotes -C6.

In a static field along the quantisation axis (--field, V/cm; ``qali.physics.rydberg_stark.forster``)
each atom's states are its Stark states (every l mixed, labelled by the level they continue): the
pair potentials, C3 and C6 then include the field.  The states have permanent dipoles (a first-order
C3 for the pair itself), the field mixes parity (about twice the pair states), and any pair within
hΩ of the chosen one counts as resonant (first order).  --forster-max adds a Förster map: the pair
energies from 0 to that field with their dipole coupling to the chosen pair, and the fields where a
coupled pair crosses it (as ARC's StarkMapResonances; Rb 37P3/2 + 37P3/2 -> 37S + 38S at 1.79 V/cm).
A magnetic field along the same axis (--b-field, gauss) adds each atom's Zeeman and diamagnetic terms
(``qali.physics.rydberg_stark.zeeman``) to the dressing, with or without the electric field; it
lifts the ±m_j degeneracy and shifts the Förster defects (the 1.79 V/cm resonance moves to 1.71 at
10 G).  --forster-b-max scans the magnetic field instead (0 to that many gauss, at --field).

Mg, Ca, Sr and Ba: the LS levels of ``stark_two`` (Sr, Ba: MQDT singlet-triplet mixing of the J = 2 and 1 states; Ca: 4snd J = 2 near n = 15;
--no-mixing for pure LS), with the same fields, dressing and Förster maps; states are labelled with
their integer M_J.  An odd isotope (--isotope) has the hyperfine states |n L S J, I; F M_F> of
``stark_hfs`` (labelled by M_F), with the same fields and maps: the magnetic field adds the nucleus's
Zeeman term and mixes F.  Its dressing basis keeps l <= --l-max unless --dress-l-max is given (each
level has up to 2I + 1 F states).  ⁸⁷Sr 5s64s F = 9/2 + 5s64s F = 9/2 is Hummel et al.'s intrinsic
Förster resonance (PRA 110, 042821 (2024)); with Robicheaux's quantum defects its (n-1)p + np 3P2
F = 11/2 + 9/2 channels lie within 2 MHz of the pair at zero field (tests/test_stark_hfs.py).

Defaults: n ± 4, l up to the pair's highest l + 3, pair states within the smallest of 25-400 GHz whose
C6 is within 2 % of the full basis's (in a field or when resonant: 1.7 manifold spacings), R from 0.3 to
2 blockade radii at Ω/2π = 1 MHz.  Rb 60S + 60S: 3 s; Rb 60D5/2: 16 s; Sr 40s 3S1 dressed at
0.5 V/cm (both spins): ~6500 pair states, about 4 min.

Outputs:
    data/<species>_pair.json
    plots/<species>/<species>_pair.html

Usage:
    qali --pipeline pair Rb --state 60s1/2
    qali --pipeline pair Rb --state 60d5/2 --mj 5/2 --theta 90
    qali --pipeline pair Cs --state 60s1/2 --state2 60p3/2 --mj2 3/2
    qali --pipeline pair Rb --state 37p3/2 --forster-max 3 --field 1.79
    qali --pipeline pair Sr --state "64s 3S1" --isotope 87 --F 9/2 --mj -9/2 --forster-b-max 200
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from qali.core.paths import reference_path
from qali.core.species import resolve_species
from qali.core.workspace import Workspace
from qali.physics.rydberg_stark.defects import L_LETTERS, RydbergEnergies, j_label
from qali.physics.rydberg_stark.forster import Atom, dressed_states, forster_map
from qali.physics.rydberg_stark.pair import (A0_UM, SingleStates, blockade_radius_um, dispersion, leroy_radius_um,
                                             pair_basis, pair_map, single_states)
from qali.physics.rydberg_stark.stark import HARTREE_GHZ, build_basis, manifold_spacing_ghz
from qali.pipelines.stark import SPECIES, TWO_R_IN, energies_for, parse_half, parse_state
from qali.pipelines.rydberg_runs import page_from_json, write_outputs

TEMPLATE = "pair_page.html"
C6_AU_PER_GHZ_UM6 = 1.0 / (HARTREE_GHZ * A0_UM ** 6)
C3_AU_PER_GHZ_UM3 = 1.0 / (HARTREE_GHZ * A0_UM ** 3)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qali --pipeline pair",
                                description="Pair potentials, C6 and blockade radius of two Rydberg atoms")
    p.add_argument("element", nargs="?", default=None, help="Li, Na, K, Rb, Cs, Fr, or the two-valence Mg, Ca, Sr, Ba")
    p.add_argument("--state", default=None,
                   help="State of atom 1, for example 60s1/2 or 60d5/2 (default 60s1/2); Mg-Ba: n, l and the LS "
                        "term, for example 60s 1S0 or 50s 3S1 (default 60s 1S0)")
    p.add_argument("--mj", default=None, help="m_j of atom 1 (default 1/2); Mg-Ba: M_J, an integer (default 0)")
    p.add_argument("--state2", default="", help="State of atom 2 (default: the same)")
    p.add_argument("--mj2", default="", help="m_j of atom 2 (default: the same)")
    p.add_argument("--isotope", type=int, default=None,
                   help="Mg-Ba: odd isotope A (25 Mg, 43 Ca, 87 Sr, 135 or 137 Ba): pairs of its hyperfine states; "
                        "--mj, --mj2 are then M_F (default 1/2)")
    p.add_argument("--F", dest="F", default=None, help="With --isotope: F of atom 1, for example 9/2 (default J + I)")
    p.add_argument("--F2", dest="F2", default=None, help="With --isotope: F of atom 2 (default: as atom 1's state)")
    p.add_argument("--theta", type=float, default=0.0, help="Angle of the axis to the quantisation axis, degrees")
    p.add_argument("--r-min", type=float, default=None, help="Smallest R, µm (default: 0.3 blockade radii)")
    p.add_argument("--r-max", type=float, default=None, help="Largest R, µm (default: 2 blockade radii)")
    p.add_argument("--points", type=int, default=200, help="Number of R values")
    p.add_argument("--workers", type=int, default=0,
                   help="Processes for the pair map's R values (default 0: every core but one, for large bases)")
    p.add_argument("--rabi", type=float, default=1.0, help="Rabi frequency Ω/2π for the blockade radius, MHz")
    p.add_argument("--n-range", type=int, default=4, help="Single-atom basis n from n - this to n + this")
    p.add_argument("--l-max", type=int, default=None, help="Highest l in the basis (default: pair's highest l + 3)")
    p.add_argument("--ecut", type=float, default=None,
                   help="Pair states within ± this many GHz (default: the smallest of 25-400 GHz whose C6 is within "
                        "2 %% of the full basis; resonant or in a field: 1.7 manifold spacings)")
    p.add_argument("--window", type=float, default=None,
                   help="Keep energies within ± this many GHz of the pair (default: 1.5 x the shift at r-min)")
    p.add_argument("--c6-cut", type=float, default=None,
                   help="C6: leave out pairs further than this many GHz (default: none; ARC uses 25)")
    p.add_argument("--field", type=float, default=0.0,
                   help="Static field along the quantisation axis, V/cm: pair potentials of the Stark-dressed states")
    p.add_argument("--no-mixing", action="store_true", help="Sr, Ba: leave out the MQDT (the singlet-triplet mixing and every series' perturber share); Ca: the 4snd 1D2/3D2 mixing near n = 15. Pure LS, as ARC")
    p.add_argument("--b-field", type=float, default=0.0,
                   help="Magnetic field along the quantisation axis, gauss (Zeeman and diamagnetic terms)")
    p.add_argument("--forster-max", type=float, default=None,
                   help="Also a Förster map: pair energies from 0 to this field (V/cm) with their coupling to the pair")
    p.add_argument("--forster-b-max", type=float, default=None,
                   help="Instead: a Förster map against the magnetic field, 0 to this many gauss (at --field)")
    p.add_argument("--forster-points", type=int, default=121, help="Fields on the Förster map")
    p.add_argument("--forster-window", type=float, default=1.0,
                   help="Förster map: pairs within ± this many GHz of the chosen pair")
    p.add_argument("--dress-l-max", type=int, default=None,
                   help="Highest l for the Stark dressing (default: n - 1, every l; odd isotope: --l-max)")
    p.add_argument("--from-json", nargs="+", default=None, metavar="JSON",
                   help="Only write the page of saved pair run(s) (no calculation); the page is named after the JSON")
    p.add_argument("--name", default=None, help="With one --from-json: the page's file name (default: the JSON's)")
    p.add_argument("--nist-dir", default=None, help="Folder of NIST level exports; default: bundled")
    p.add_argument("--data-dir", default=str(Workspace.current().data_json_dir))
    p.add_argument("--output-dir", default=str(Workspace.current().plots_dir),
                   help="Plots folder; the page goes in <output-dir>/<species>/")
    return p


def compute(element: str, s1: tuple[int, int, int], m2a: int, s2: tuple[int, int, int], m2b: int, *,
            energies: RydbergEnergies | None, theta_deg: float = 0.0, r_min: float | None = None,
            r_max: float | None = None, points: int = 200, rabi_mhz: float = 1.0, n_range: int = 4,
            l_max: int | None = None, ecut: float | None = None, window: float | None = None,
            c6_cut: float | None = None, field: float = 0.0, b_gauss: float = 0.0, forster_max: float | None = None,
            forster_points: int = 121, forster_window: float = 1.0, dress_l_max: int | None = None,
            two=None, progress=print, hfs: tuple[str, int, int] | None = None,
            forster_b_max: float | None = None, workers: int = 1) -> dict:
    """The stage's whole calculation, as the JSON payload (no files written).

    two = (series, S1, S2[, mixing]): a two-valence atom (Mg-Ba) in the LS basis of ``stark_two`` (with
    mixing, Sr, Ba, Ca: both spins and the singlet-triplet mixed states); then
    s1, s2 are (n, L, 2J), m2a, m2b are 2M_J and energies is unused.  Zero field only.

    hfs = (isotope, 2F1, 2F2) with ``two``: an odd isotope's hyperfine states (``stark_hfs.hfs_atom``);
    m2a, m2b are then 2M_F.

    forster_b_max: a Förster map against B (0 to that many gauss, at the electric field `field`) instead of
    forster_max's against E.  workers: processes for the pair map (0: every core but one, for blocks of
    1500+ states)."""
    _RUN["workers"] = int(workers)
    (n1, l1, j1), (n2, l2, j2) = s1, s2
    if hfs is None and (abs(m2a) > j1 or abs(m2b) > j2):
        raise ValueError("|m_j| is above j")
    if hfs is not None:
        if abs(m2a) > hfs[1] or abs(m2b) > hfs[2]:
            raise ValueError("|M_F| is above F")
        if l_max is None:
            l_max = max(l1, l2) + 2
            progress(f"  Hyperfine basis: l <= {l_max} by default (each level has up to 2I + 1 F states; "
                     "--l-max to change)")
    if rabi_mhz <= 0:
        raise ValueError("--rabi must be positive")
    lmax = max(l1, l2) + 3 if l_max is None else l_max
    if lmax < max(l1, l2) + 1:
        raise ValueError(f"--l-max must be at least {max(l1, l2) + 1} (the pair's l + 1)")
    n_lo, n_hi = max(1, min(n1, n2) - n_range), max(n1, n2) + n_range
    lmax = min(lmax, n_hi - 1)
    if field < 0 or (forster_max is not None and forster_max <= 0) or (forster_b_max is not None and forster_b_max <= 0):
        raise ValueError("--field must be ≥ 0, --forster-max and --forster-b-max > 0")
    if forster_max is not None and forster_b_max is not None:
        raise ValueError("one Förster map at a time: --forster-max (electric) or --forster-b-max (magnetic)")
    forster = None if forster_max is None and forster_b_max is None else (
        ("E", forster_max) if forster_max is not None else ("B", forster_b_max))
    if b_gauss < 0:
        raise ValueError("--b-field must be ≥ 0 (the sign of B is the choice of m_j)")
    dressed = bool(field) or bool(b_gauss)              # the pair states themselves change
    dressing = dressed or forster is not None
    if dress_l_max is None:
        l_dress = lmax if hfs is not None else n_hi - 1
    else:
        l_dress = min(max(dress_l_max, lmax), n_hi - 1)
    two_meta = None
    fmap = None
    char_chosen = None
    ss: SingleStates
    if two is not None:
        from qali.physics.rydberg_stark import stark_two
        series, S1, S2 = two[:3]
        want = bool(two[3]) if len(two) > 3 else False
        if hfs is not None:
            return _hfs_pair(element, series, want, hfs, s1, S1, m2a, s2, S2, m2b, theta_deg, r_min, r_max, points,
                             rabi_mhz, n_lo, n_hi, lmax, ecut, window, c6_cut, progress, field, b_gauss, forster,
                             forster_points, forster_window, dressed, dressing, l_dress)
        mixing = want and series.mixes(n_lo, n_hi)         # Ca: only where its localised mixing reaches the basis
        spins = [0, 1] if mixing else sorted({S1, S2})
        progress(f"  Single-atom LS basis n {n_lo}-{n_hi}, l <= {lmax}, S = {spins}"
                 + (f" (Stark dressing with l <= {l_dress})" if dressing else "")
                 + (" with singlet-triplet mixing" if mixing else "") + " ...")
        levels, missing = stark_two.ls_levels(series, spins, n_lo, n_hi, l_dress if dressing else lmax, mixing=want)
        idx2 = {(lv.n, lv.l, lv.j2, lv.S): i for i, lv in enumerate(levels)}
        for n, L, jj, S in ((n1, l1, j1, S1), (n2, l2, j2, S2)):
            if (n, L, jj, S) not in idx2:
                raise ValueError(f"{n}{stark_two.l_letter(L)} {2 * S + 1}{stark_two.term_letter(L)}{jj // 2} "
                                 "has no level (no fit or NIST value)")
        R, R2 = stark_two.radial_matrices(levels, TWO_R_IN, r2=bool(b_gauss) or (forster or ("",))[0] == "B")
        a, c, ss, b_levels, fmap, char_chosen = _states(
            levels, R, R2, series.r_cm, idx2[(n1, l1, j1, S1)], idx2[(n2, l2, j2, S2)], m2a, m2b, theta_deg, lmax,
            field, b_gauss, forster, forster_points, forster_window, dressed, dressing, progress,
            reduced=stark_two.reduced_ls)
        from qali.pipelines.stark import MIXING_TEXT_CA_NONE, mixing_text
        two_meta = dict(spins=spins, missing=missing, r_in_a0=TWO_R_IN, mixing=mixing,
                        mixing_text=(mixing_text(series.species) if mixing else
                                     MIXING_TEXT_CA_NONE if want and series.species == "Ca" else ""),
                        basis="LS: |n L S J M_J>, S a spectator; the dipole keeps S")
    else:
        a, c, ss, b_levels, dressed, dressing, fmap, char_chosen = _alkali_states(
            element, s1, m2a, s2, m2b, energies, theta_deg, n_lo, n_hi, lmax, l_dress, field, b_gauss,
            forster, forster_points, forster_window, dressed, dressing, progress)
    return _finish(element, ss, a, c, m2a, m2b, b_levels, theta_deg, r_min, r_max, points, rabi_mhz,
                   n_lo, n_hi, lmax, ecut, window, c6_cut, field, b_gauss, dressed, dressing, l_dress,
                   char_chosen, fmap, forster_window, two_meta, progress)


def _hfs_pair(element, series, mixing, hfs, s1, S1, m2a, s2, S2, m2b, theta_deg, r_min, r_max, points, rabi_mhz,
              n_lo, n_hi, lmax, ecut, window, c6_cut, progress, field=0.0, b_gauss=0.0, forster=None,
              forster_points=121, forster_window=1.0, dressed=False, dressing=False, l_dress=None) -> dict:
    """Pairs of an odd isotope's hyperfine states |k F M_F> (``stark_hfs.hfs_atom``): bare, or dressed by the
    fields, with the Förster map when asked."""
    from qali.physics.rydberg_hfs import ION_HFS
    from qali.physics.rydberg_stark import stark_hfs
    from qali.physics.rydberg_two import l_letter, term_letter
    iso, F2a, F2b = hfs
    (n1, l1, j1), (n2, l2, j2) = s1, s2
    l_basis = l_dress if dressing else lmax
    progress(f"  {iso}: single-atom basis n {n_lo}-{n_hi}, l <= {l_basis}, S = 0 and 1, every J and F"
             + (" (dressing basis)" if dressing else "") + " ...")
    ctx = stark_hfs.context(series, iso, n1, l1, S1, j1 // 2, F2a, n_lo, n_hi, l_basis, TWO_R_IN, mixing)
    atom, index = stark_hfs.hfs_atom(ctx, b_gauss, series.r_cm, TWO_R_IN,
                                     r2=bool(b_gauss) or (forster or ("",))[0] == "B")
    levels: list = atom.levels             # stark_hfs.HfsLevel
    keys = ((n1, l1, S1, j1 // 2, F2a), (n2, l2, S2, j2 // 2, F2b))
    for key in keys:
        if key not in index:
            raise ValueError(f"{key[0]}{l_letter(key[1])} {2 * key[2] + 1}{term_letter(key[1])}{key[3]} "
                             f"F = {stark_hfs.f_label(key[4])}: no such hyperfine state in the basis")
    I2 = ION_HFS[iso][1]
    comp = [[levels[index[k]].label, levels[index[k]].weight] for k in keys]
    a, c, ss, b_levels, fmap, char_chosen = _states(
        levels, atom.R_au, None, series.r_cm, index[keys[0]], index[keys[1]], m2a, m2b, theta_deg, lmax, field,
        b_gauss, forster, forster_points, forster_window, dressed, dressing, progress,
        reduced=lambda x, y: 1.0, atom=atom)
    two_meta = dict(spins=[0, 1], missing=ctx.missing, r_in_a0=TWO_R_IN, mixing=bool(mixing),
                    mixing_text="", basis="|n L S J, I; F M_F>: the hyperfine states of H0 + a_s I·s1 per (l, F); "
                                         "the dipole acts on the Rydberg electron",
                    hyperfine=dict(isotope=iso, I=I2 / 2, F1=F2a / 2, F2=F2b / 2, a_s_MHz=ctx.a_MHz,
                                   a_s_source=ctx.a_source, states=comp,
                                   mu_I=atom.mu_I if (b_gauss or (forster or ("",))[0] == "B") else None))
    # an odd isotope has ~2I + 1 times the pair states: a 10 GHz cut is tried first (the C6 rule decides), and
    # blocks up to 6000 states are diagonalised densely (3300: 3 s dense, 6-10 s by shift-invert Lanczos)
    return _finish(element, ss, a, c, m2a, m2b, b_levels, theta_deg, r_min, r_max, points, rabi_mhz, n_lo, n_hi, lmax,
                   ecut, window, c6_cut, field, b_gauss, dressed, dressing, l_dress if dressing else None,
                   char_chosen, fmap, forster_window, two_meta, progress,
                   cuts=(10.0, 25.0, 50.0, 100.0, 200.0, 400.0), dense_max=6000)


def _alkali_states(element, s1, m2a, s2, m2b, energies, theta_deg, n_lo, n_hi, lmax, l_dress, field, b_gauss,
                   forster, forster_points, forster_window, dressed, dressing, progress):
    """The alkali single-atom states: bare, or dressed by the fields."""
    (n1, l1, j1), (n2, l2, j2) = s1, s2
    progress(f"  Single-atom basis n {n_lo}-{n_hi}, l <= {lmax}"
             + (f" (Stark dressing with l <= {l_dress})" if dressing else "") + " ...")
    b = build_basis(energies, element, n1, l1, j1, 1, n_lo, n_hi, l_dress if dressing else lmax,
                    r2=bool(b_gauss) or (forster or ("",))[0] == "B")
    assert b.R_au is not None
    idx = {(lv.n, lv.l, lv.j2): i for i, lv in enumerate(b.levels)}
    if (n2, l2, j2) not in idx:
        raise ValueError(f"{n2}{L_LETTERS[l2]}{j2}/2 is not in the basis")
    a, c, ss, b_levels, fmap, char_chosen = _states(
        b.levels, b.R_au, b.R2_au, energies.rm_cm, idx[(n1, l1, j1)], idx[(n2, l2, j2)], m2a, m2b, theta_deg, lmax,
        field, b_gauss, forster, forster_points, forster_window, dressed, dressing, progress)
    return a, c, ss, b_levels, dressed, dressing, fmap, char_chosen


def _states(levels, R, R2, rydberg_cm, i1, i2, m2a, m2b, theta_deg, lmax, field, b_gauss, forster, forster_points,
            forster_window, dressed, dressing, progress, reduced=None, atom=None):
    """The single-atom states of the pair (levels i1, i2): bare, or dressed by the fields, with the Förster
    map when asked (forster = ("E", max V/cm) or ("B", max gauss)).  reduced: the dipole's angular factor of two
    levels (LS levels: ``stark_two.reduced_ls``).  atom: a ready ``forster.Atom`` (an odd isotope's ``HfsAtom``,
    whose R are the reduced dipoles)."""
    if atom is None and dressing:
        atom = Atom.from_levels(levels, R, b_gauss, R2, rydberg_cm)
    fmap = None
    if forster is not None:
        assert atom is not None
        axis, top = forster
        unit = "V/cm" if axis == "E" else "G"
        Ff = np.linspace(0.0, top, max(2, forster_points))
        progress(f"  Förster map: {len(Ff)} {'electric' if axis == 'E' else 'magnetic'} fields to {top:g} {unit}"
                 + (f" (at {field:g} V/cm)" if axis == "B" and field else "")
                 + f", pairs within ±{forster_window:g} GHz ...")
        fmap = forster_map(atom, i1, m2a, atom, i2, m2b, Ff, np.radians(theta_deg), forster_window, axis=axis,
                           fixed=field)
        key = "field_V_cm" if axis == "E" else "field_G"
        progress(f"  {len(fmap.resonances)} Förster resonances"
                 + (f"; strongest {fmap.resonances[0]['pair']} at {fmap.resonances[0][key]:.4g} {unit}"
                    if fmap.resonances else ""))
    char_chosen = None
    ss: SingleStates
    if dressed:
        assert atom is not None
        keep = [i for i, lv in enumerate(levels) if lv.l <= lmax]
        ss = dressed_states(atom, field, keep)
        pos = {g: r for r, g in enumerate(keep)}
        a, c = pos[i1], pos[i2]
        assert ss.character is not None
        char_chosen = [float(ss.character[ss.states.index((a, m2a))]), float(ss.character[ss.states.index((c, m2b))])]
        b_levels = ss.levels
        at = ", ".join(x for x in (f"{field:g} V/cm" if field else "", f"{b_gauss:g} G" if b_gauss else "") if x)
        progress(f"  Dressed at {at}: the chosen states keep "
                 f"{char_chosen[0]:.3f} and {char_chosen[1]:.3f} of their levels")
    else:
        if dressing:
            keep = [i for i, lv in enumerate(levels) if lv.l <= lmax]
            levels_small = [levels[i] for i in keep]
            ss = single_states(levels_small, R[np.ix_(keep, keep)], reduced=reduced)  # type: ignore[arg-type]
            pos = {g: r for r, g in enumerate(keep)}
            a, c = pos[i1], pos[i2]
            b_levels = levels_small
        else:
            a, c = i1, i2
            ss = single_states(levels, R, reduced=reduced)
            b_levels = levels
    return a, c, ss, b_levels, fmap, char_chosen


_RUN = {"workers": 1}       # compute(workers=...): processes for the pair map's R values (0: automatic)


def _default_workers(n_r: int, pb) -> int:
    """Processes for the pair map: none for small blocks (a few hundred states: milliseconds per R)."""
    from qali.physics.rydberg_stark.ionisation import default_workers
    big = max((b.shape[1] for b in pb.blocks), default=0)
    return default_workers(n_r) if big >= 1500 else 1


def _finish(element, ss, a, c, m2a, m2b, b_levels, theta_deg, r_min, r_max, points, rabi_mhz, n_lo, n_hi, lmax,
            ecut, window, c6_cut, field, b_gauss, dressed, dressing, l_dress, char_chosen, fmap, forster_window,
            two_meta, progress, cuts=(25.0, 50.0, 100.0, 200.0, 400.0), dense_max: int | None = None) -> dict:
    """C3, C6, the blockade radius and the pair map of the chosen single-atom states."""
    th = np.radians(theta_deg)
    progress(f"  {len(ss.states)} single-atom states; C3 and C6 ...")
    # in a field, pairs closer than hΩ to the chosen one count as resonant (C3) rather than as C6 channels
    disp = dispersion(ss, a, c, m2a, m2b, th, ecut_ghz=c6_cut,
                      deg_tol_ghz=max(1e-6, rabi_mhz * 1e-3) if dressed else 1e-6)
    c6 = disp.c6_chosen
    c3 = disp.c3_ghz_um3
    resonant = abs(disp.c3_chosen) > 1e-9
    la, lb = b_levels[a], b_levels[c]
    leroy = leroy_radius_um(la, lb)
    rb6 = blockade_radius_um(c6, rabi_mhz) if c6 else float("nan")
    c3max = abs(disp.c3_chosen)
    rb3 = (c3max * 1e3 / rabi_mhz) ** (1 / 3) if resonant else float("nan")
    rb = rb3 if resonant else rb6
    if dressed and resonant:
        # permanent dipoles and the van der Waals term together: the largest R where |C3/R³ + C6/R⁶| = Ω
        Rg = np.geomspace(0.05, 1e4, 20000)
        over = np.abs(disp.c3_chosen / Rg ** 3 + c6 / Rg ** 6) >= rabi_mhz * 1e-3
        rb = float(Rg[np.flatnonzero(over).max()]) if over.any() else float("nan")
    if not np.isfinite(rb):
        raise ValueError("no interaction at second order in this basis")
    R1 = 2.0 * rb if r_max is None else r_max
    R0 = max(0.3 * rb, 1.2 * leroy) if r_min is None else r_min
    if not 0 < R0 < R1:
        raise ValueError("need 0 < --r-min < --r-max")
    ns = min(la.n_star, lb.n_star)
    E_cut = 1.7 * manifold_spacing_ghz(ns) if ecut is None else ecut
    cut_rule = "given" if ecut is not None else "1.7 manifold spacings"
    if ecut is None and not dressed and not resonant and c6:
        # the smallest cut whose second-order C6 is within 2 % of the full basis's; the map near the pair
        # converges faster (Sr 30d 3D2, mixed: 100 GHz within 0.5 % of 545 GHz, 20 s against 21 min; Rb 60d5/2:
        # 25 GHz, curves within 0.2 %, 16 s against 128 s).  Resonant (C3) and field-dressed pairs keep
        # 1.7 manifold spacings.  C6 itself always uses the full basis.
        for cut in cuts:
            if cut >= E_cut:
                break
            c6c = dispersion(ss, a, c, m2a, m2b, th, ecut_ghz=cut, deg_tol_ghz=1e-6).c6_chosen
            if abs(c6c / c6 - 1) < 0.02:
                E_cut, cut_rule = cut, f"C6 within 2 % of the full basis at {cut:g} GHz"
                break
    shift0 = (c3max / R0 ** 3 if resonant else 0.0) + (abs(c6) / R0 ** 6 if (dressed or not resonant) else 0.0)
    W = min(max(1.5 * shift0, 2e-3 * rabi_mhz), E_cut) if window is None else window
    pb = pair_basis(ss, a, c, m2a, m2b, th, E_cut, lmax)
    sizes = [B.shape[1] for B in pb.blocks]
    R = np.linspace(R0, R1, max(2, points))
    progress(f"  {len(pb.pairs)} pair states ({sizes[0]} symmetric, {sizes[1]} antisymmetric) within "
             f"±{E_cut:.4g} GHz; {len(R)} R from {R0:.4g} to {R1:.4g} µm, window ±{W:.4g} GHz ...")
    nw = _RUN["workers"] or _default_workers(len(R), pb)
    if nw > 1:
        progress(f"  {nw} worker processes")
    pm = pair_map(pb, R, W, workers=nw, progress=progress) if dense_max is None else \
        pair_map(pb, R, W, dense_max=dense_max, workers=nw, progress=progress)
    k = np.argmax(pm.character, axis=1)
    fol = pm.energies_ghz[np.arange(len(R)), k]
    # blockade from the diagonalised potential: the largest R where the pair has moved by Ω
    om = rabi_mhz * 1e-3
    hit = np.flatnonzero(np.abs(fol) >= om)
    rb_diag = None
    if hit.size and hit.max() < len(R) - 1:
        i = int(hit.max())
        y0, y1 = abs(fol[i]), abs(fol[i + 1])
        rb_diag = float(R[i] + (R[i + 1] - R[i]) * (y0 - om) / (y0 - y1)) if y0 != y1 else float(R[i])
    cmax = pm.character.max(axis=1)
    mixed = np.flatnonzero(cmax < 0.5)
    rows_e, rows_c = [], []
    for i in range(len(R)):
        ok = ~np.isnan(pm.energies_ghz[i])
        rows_e.append([round(float(v), 7) for v in pm.energies_ghz[i][ok]])
        rows_c.append([round(float(v), 4) for v in pm.character[i][ok]])
    vdw = [float(v) for v in (c6 / R ** 6)]
    label1, label2 = la.label, lb.label
    return dict(
        element=element, state1=label1, state2=label2, mj1=m2a / 2, mj2=m2b / 2, theta_deg=theta_deg,
        n_star1=la.n_star, n_star2=lb.n_star, energy_source1=la.source, energy_source2=lb.source,
        basis=dict(n_lo=n_lo, n_hi=n_hi, l_max=lmax, single=len(ss.states), ecut_ghz=E_cut, ecut_rule=cut_rule,
                   size=len(pb.pairs),
                   symmetric=sizes[0], antisymmetric=sizes[1]),
        R_um=[float(r) for r in R], window_ghz=W, energies_ghz=rows_e, character=rows_c,
        followed_ghz=[float(v) for v in fol], vdw_ghz=vdw,
        c6=dict(chosen=c6, chosen_au=c6 * C6_AU_PER_GHZ_UM6, eigen=[float(v) for v in disp.c6_ghz_um6],
                manifold=list(disp.manifold), cut_ghz=c6_cut, unit="GHz µm^6", convention="dE = C6/R^6"),
        c3=dict(resonant=resonant, chosen=disp.c3_chosen, eigen=[float(v) for v in c3], unit="GHz µm^3",
                eigen_au=[float(v) * C3_AU_PER_GHZ_UM3 for v in c3]),
        channels=disp.channels,
        leroy_um=leroy,
        blockade=dict(rabi_MHz=rabi_mhz, R_perturbative_um=rb, R_diagonalised_um=rb_diag,
                      from_c3=resonant),
        mixed_below_um=float(R[mixed.max()]) if mixed.size else None,
        field_V_cm=float(field), b_gauss=float(b_gauss),
        dressing=dict(l_max=l_dress, character=char_chosen) if dressing else None,
        forster=None if fmap is None else dict(
            axis=fmap.axis, **({"fields_V_cm": [float(v) for v in fmap.fields_V_cm]} if fmap.axis == "E" else
                               {"fields_G": [float(v) for v in fmap.fields_V_cm], "at_field_V_cm": float(field)}),
            window_ghz=forster_window,
            target_ghz=[float(v) for v in fmap.target_ghz], target_character=[float(v) for v in fmap.target_character],
            energies_ghz=[[round(float(v), 7) for v in e] for e in fmap.energies_ghz],
            c3_ghz_um3=[[float(f"{v:.5g}") for v in cc] for cc in fmap.c3_ghz_um3],
            labels=fmap.labels, resonances=fmap.resonances[:60]),
        two_electron=two_meta,
    )


def _js(payload: dict) -> str:
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return text.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _clean(o):
    """JSON-safe: NaN -> None, numpy scalars -> float."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, float | np.floating):
        return float(o) if np.isfinite(o) else None
    return o


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.from_json:
        if args.name and len(args.from_json) > 1:
            parser.error("--name needs a single --from-json file")
        return pages_only(args.from_json, args.output_dir, args.name)
    if not args.element:
        parser.error("give an element, for example Rb")
    try:
        sp = resolve_species(args.element.strip())
    except ValueError as exc:
        parser.error(str(exc))
    element = sp["species_id"]
    from qali.core.species_data import TWO_ELECTRON_RYDBERG, structure_mode
    if structure_mode(element) == "two":
        if element not in TWO_ELECTRON_RYDBERG:
            parser.error(f"Two-electron pair potentials are for {', '.join(TWO_ELECTRON_RYDBERG)} "
                         f"({element}: no Rydberg series yet)")
        return _main_two(parser, args, sp)
    if element not in SPECIES:
        parser.error(f"Pair potentials are for the alkali atoms {', '.join(SPECIES)} and {', '.join(TWO_ELECTRON_RYDBERG)}")
    try:
        s1 = parse_state(args.state or "60s1/2")
        s2 = parse_state(args.state2) if args.state2.strip() else s1
        m2a = parse_half(args.mj) if args.mj else 1
        m2b = parse_half(args.mj2) if args.mj2.strip() else m2a
    except ValueError as exc:
        parser.error(str(exc))
    for (n, l, j2), m2 in ((s1, m2a), (s2, m2b)):
        if abs(m2) > j2:
            parser.error(f"|m_j| = {abs(m2)}/2 is above j = {j2}/2")
    _check_fields(parser, args)
    if args.points < 2 or args.n_range < 1:
        parser.error("--points must be at least 2 and --n-range at least 1")
    nist_dir = args.nist_dir or str(reference_path("NIST Levels"))
    en = energies_for(element, nist_dir)
    for n, l, _ in (s1, s2):
        if not en.exists(n, l):
            parser.error(f"{n}{L_LETTERS[l]} is not a level of {element}")
    name = f"{s1[0]}{j_label(s1[1], s1[2])} + {s2[0]}{j_label(s2[1], s2[2])}"
    at = (f" at {args.field:g} V/cm" if args.field else "") + (f", {args.b_field:g} G" if args.b_field else "")
    print(f"\n{'=' * 65}\n  {element} {name}: pair potential{at}\n{'=' * 65}")
    try:
        payload = compute(element, s1, m2a, s2, m2b, energies=en, theta_deg=args.theta, r_min=args.r_min,
                          r_max=args.r_max, points=args.points, rabi_mhz=args.rabi, n_range=args.n_range,
                          l_max=args.l_max, ecut=args.ecut, window=args.window, c6_cut=args.c6_cut,
                          field=args.field, b_gauss=args.b_field, forster_max=args.forster_max, forster_points=args.forster_points,
                          forster_window=args.forster_window, dress_l_max=args.dress_l_max,
                          forster_b_max=args.forster_b_max, workers=args.workers)
    except ValueError as exc:
        parser.error(str(exc))
    payload["label"] = sp["label"]
    payload = _clean(payload)
    _report(payload)
    write_outputs("pair", element, payload, args.data_dir, args.output_dir)
    return 0


def _check_fields(parser, args) -> None:
    if args.field < 0 or args.b_field < 0:
        parser.error("--field and --b-field must be ≥ 0")
    for opt, v in (("--forster-max", args.forster_max), ("--forster-b-max", args.forster_b_max)):
        if v is not None and v <= 0:
            parser.error(f"{opt} must be > 0")
    if args.forster_max is not None and args.forster_b_max is not None:
        parser.error("one Förster map at a time: --forster-max (electric) or --forster-b-max (magnetic)")


def _report(payload: dict) -> None:
    """C6, C3 and the blockade radius on the console."""
    print(f"  C6 = {payload['c6']['chosen']:.6g} GHz µm^6 (dE = C6/R^6; {payload['c6']['chosen_au']:.4g} a.u.)")
    if payload["c3"]["resonant"]:
        print(f"  resonant: C3 = {abs(payload['c3']['chosen']):.5g} GHz µm^3 for the chosen pair "
              f"(manifold: {min(payload['c3']['eigen']):.5g} to {max(payload['c3']['eigen']):.5g})")
    bl = payload["blockade"]
    print(f"  blockade radius at {bl['rabi_MHz']:g} MHz: {bl['R_perturbative_um']:.4g} µm"
          + (f" ({bl['R_diagonalised_um']:.4g} µm diagonalised)" if bl["R_diagonalised_um"] else ""))


def _main_two(parser, args, sp) -> int:
    """Mg-Ba: pair potentials in the LS basis of ``stark_two``."""
    from qali.physics.rydberg_stark import stark_two
    from qali.physics.rydberg_two import TwoElectronSeries
    from qali.pipelines.cimbpt import neutral_levels

    element = sp["species_id"]
    hfs = None
    try:
        st1 = stark_two.parse_state(args.state or "60s 1S0")
        st2 = stark_two.parse_state(args.state2) if args.state2.strip() else st1
        if args.isotope:
            from qali.physics.rydberg_hfs import ION_HFS
            from qali.pipelines.rydberg_two import isotope_name
            iso = isotope_name(element, args.isotope)
            assert iso is not None
            I2 = ION_HFS[iso][1]
            F2s = []
            for st, ftxt in ((st1, args.F), (st2, args.F2 if args.F2 else (args.F if not args.state2.strip() else None))):
                J = st[3]
                F2 = parse_half(ftxt) if ftxt else 2 * J + I2
                if not abs(2 * J - I2) <= F2 <= 2 * J + I2:
                    raise ValueError(f"F = {F2}/2 is not in |J - I| .. J + I = {abs(2 * J - I2)}/2 .. {2 * J + I2}/2")
                F2s.append(F2)
            M1 = parse_half(args.mj) if args.mj not in (None, "", "0") else 1
            M2 = parse_half(args.mj2) if args.mj2.strip() not in ("", "0") else M1
            for F2, m2 in zip(F2s, (M1, M2)):
                if abs(m2) > F2:
                    raise ValueError(f"|M_F| = {abs(m2)}/2 is above F = {F2}/2")
            hfs = (iso, F2s[0], F2s[1])
        else:
            if args.F or args.F2:
                raise ValueError("--F and --F2 are for an odd isotope (give --isotope)")
            M1 = int(args.mj) if args.mj not in (None, "") else 0
            M2 = int(args.mj2) if args.mj2.strip() else M1
    except ValueError as exc:
        parser.error(f"{exc} (M_J is an integer for {element})" if "invalid literal" in str(exc) else str(exc))
    if hfs is None:
        for (_n, _L, _S, J), M in ((st1, M1), (st2, M2)):
            if abs(M) > J:
                parser.error(f"|M_J| = {abs(M)} is above J = {J}")
    _check_fields(parser, args)
    if args.points < 2 or args.n_range < 1:
        parser.error("--points must be at least 2 and --n-range at least 1")
    nist_dir = args.nist_dir or str(reference_path("NIST Levels"))
    series = TwoElectronSeries(element, neutral_levels(element, nist_dir, unnumbered=True))
    name = (f"{args.state or '60s 1S0'}" + (f" + {args.state2}" if args.state2.strip() else ""))
    at = (f" at {args.field:g} V/cm" if args.field else "") + (f", {args.b_field:g} G" if args.b_field else "")
    mtxt = (f"{hfs[0]} F = {hfs[1]}/2, {hfs[2]}/2, M_F = {M1}/2, {M2}/2" if hfs else f"M_J = {M1}, {M2}")
    print(f"\n{'=' * 65}\n  {element} {name}, {mtxt}: pair potential{at} (two-electron, LS)\n{'=' * 65}")
    (n1, L1, S1, J1), (n2, L2, S2, J2) = st1, st2
    try:
        payload = compute(element, (n1, L1, 2 * J1), M1 if hfs else 2 * M1, (n2, L2, 2 * J2), M2 if hfs else 2 * M2,
                          energies=None, hfs=hfs,
                          theta_deg=args.theta, r_min=args.r_min, r_max=args.r_max, points=args.points,
                          rabi_mhz=args.rabi, n_range=args.n_range, l_max=args.l_max, ecut=args.ecut,
                          window=args.window, c6_cut=args.c6_cut, field=args.field, b_gauss=args.b_field,
                          forster_max=args.forster_max, forster_points=args.forster_points,
                          forster_window=args.forster_window, dress_l_max=args.dress_l_max,
                          two=(series, S1, S2, not args.no_mixing), forster_b_max=args.forster_b_max,
                          workers=args.workers)
    except ValueError as exc:
        parser.error(str(exc))
    payload["label"] = hfs[0] if hfs else sp["label"]
    payload = _clean(payload)
    _report(payload)
    miss = payload["two_electron"]["missing"]
    if miss:
        print("  not in the basis (no fit or NIST level): "
              + ", ".join(f"{t} ({k} states)" for t, k in miss.items()) + "; C6 leaves out their channels")
    write_outputs("pair", element, payload, args.data_dir, args.output_dir)
    return 0


def pages_only(paths: list[str], output_dir: str, name: str | None = None) -> int:
    """Write the pages of saved runs; no calculation."""
    failed = 0
    for path in paths:
        try:
            page = page_from_json("pair", path, output_dir, name)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"  ✗ {path}: {exc}")
            failed += 1
            continue
        print(f"  ✓ {page}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
