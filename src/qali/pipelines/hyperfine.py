"""
hyperfine.py  —  Hyperfine structure, Zeeman & Breit-Rabi for any atom
-----------------------------------------------------------------------
For each atomic state (n, l, J) of one isotope:
  - Hyperfine F-level energies (magnetic dipole + electric quadrupole + octupole)
  - g_F factors and the m_F sublevels (weak-field Zeeman)
  - Breit-Rabi levels from 0 to --B-max Gauss
  - the ground-state microwave clock interval

The physics is ``physics/hyperfine_core.py``; this module loads the inputs,
prints a summary and writes <El>_hyperfine.json and the tabbed page <El>_hyperfine.html
(levels, Breit-Rabi, microwave and Zeeman-resolved optical lines, constants;
``hyperfine_report.py``).

Data sources (no hardcoding):
  Nuclear data:  data_json/nuclear_data.json        (built from IAEA CSVs)
  HF constants:  data_json/<element>_hf_constants.json  (user provides; a template
                 is written when it is missing)

Usage:
  qali --pipeline hyperfine Na
  qali --pipeline hyperfine Na --isotope 23 --states 3s1/2 3p1/2 3p3/2
  qali --pipeline hyperfine Na --build-nuclear-data  (rebuild nuclear_data.json from CSVs)
  qali --pipeline hyperfine Na --B-max 1000          (Breit-Rabi up to 1000 Gauss)
  qali --pipeline hyperfine --all                    (run all elements with hf_constants)
"""

from __future__ import annotations

__version__ = '1.1'   # + octupole C term in hyperfine_energy (C_kHz field)
                      # + experimental gJ override (gJ_exp field in hf_constants)
                      # + works for non-alkali atoms with supplied gJ_exp

import argparse
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import asdict, replace

from qali.core.constants import MU_B_MHz_G, MU_N_MHz_G, default_isotope_A
from qali.core.errors import MissingDataError
from qali.core.fileio import write_json
from qali.core.paths import reference_path
from qali.core.workspace import Workspace
from qali.physics.hyperfine_core import (
    HfConstants,
    HyperfineResult,
    HyperfineState,
    MicrowaveClock,
    Nucleus,
    compute,
)

# ============================================================================
# ARGUMENT PARSING
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qali --pipeline hyperfine",
        description='Hyperfine structure and Zeeman diagram')
    parser.add_argument('element', nargs='?', default=None)
    parser.add_argument('--isotope',   type=int,   default=None,
                        help='Mass number A (default: the most abundant natural isotope; Fr: 210; Mg, Ca, Sr, Ba: the '
                             'odd isotope of the constants file, since the abundant one has I = 0)')
    parser.add_argument('--states',    nargs='+',  default=None,
                        help='States to include e.g. 3s1/2 3p1/2 3p3/2')
    parser.add_argument('--B-max',     type=float, default=500.0,
                        help='Max B field for Breit-Rabi diagram in Gauss (default: 500)')
    parser.add_argument('--B-points',  type=int,   default=500,
                        help='Number of B-field points (default: 500)')
    parser.add_argument('--data-dir',  default=str(Workspace.current().data_json_dir))
    parser.add_argument('--no-plot', action='store_true',
                        help='Write the data (JSON) only; skip the interactive plot.')
    parser.add_argument('--output-dir',default=None,
                        help='Output directory (default: .qali/plots/<element>)')
    parser.add_argument('--all',       action='store_true',
                        help='Run all elements with available hf_constants')
    parser.add_argument('--build-nuclear-data', action='store_true',
                        help='Rebuild nuclear_data.json from IAEA CSV files')
    parser.add_argument('--magn-csv',  default=str(reference_path('Moments', 'magn_mom_recomm.csv')))
    parser.add_argument('--elec-csv',  default=str(reference_path('Moments', 'elec_mom_recomm.csv')))
    from qali.pipelines.page_store import add_arguments
    add_arguments(parser)
    return parser

# ============================================================================
# STEP 1 — BUILD nuclear_data.json FROM IAEA CSVs  (if requested or missing)
# ============================================================================

# Half-life field of the IAEA tables: "22.5 ms", "3.8 m", "7x105 y",
# "2.3 x 105 y", "1.4x10*17 y", "5.0 1010y" (the exponent's superscript is
# flattened, so "105" means 10^5), with optional ">", "(", "est" decorations.
# Longest units first: "ms" must not match as minutes.
_HALFLIFE_RE = re.compile(
    r'([\d.]+)\s*(?:x\s*)?(?:10[\^*]?(\d+))?\s*(ms|us|ns|ps|fs|s|m|h|d|y)\b')
_HALFLIFE_UNIT_S = {'fs': 1e-15, 'ps': 1e-12, 'ns': 1e-9, 'us': 1e-6, 'ms': 1e-3,
                    's': 1, 'm': 60, 'h': 3600, 'd': 86400, 'y': 3.156e7}


def _parse_spin(s):
    """Nuclear spin I from an IAEA spin/parity field (``3/2-``, ``(3/2)+``, ``1(-)``).

    ``None`` for ambiguous ("4 or 5") or unparsable assignments.
    """
    text = s.strip()
    if ' or ' in text:
        return None
    m = re.fullmatch(r'(\d+)(?:/(\d+))?', re.sub(r'[()+\-\s]', '', text))
    if not m:
        return None
    return int(m.group(1)) / int(m.group(2) or 1)


def _parse_float(s):
    """A moment value without its sign decoration and uncertainty: ``+0.579(1)``."""
    s = str(s).strip()
    s = re.sub(r'^\([\+\-]\)', '', s)
    s = re.sub(r'\(\d+\)', '', s)
    s = re.sub(r'\s', '', s)
    try:
        return float(s)
    except ValueError:
        return None


def _halflife_s(s):
    """Half-life in seconds; ``inf`` for stable, 0.0 if blank or unparsable (unknown)."""
    s = s.strip().lower()
    if s == 'stable':
        return float('inf')
    m = _HALFLIFE_RE.search(s)
    if not m:
        return 0.0
    mantissa, exponent, unit = m.groups()
    try:
        value = float(mantissa)
    except ValueError:
        return 0.0
    if exponent is not None:
        value *= 10.0 ** int(exponent)
    return value * _HALFLIFE_UNIT_S[unit]


def build_nuclear_data(magn_csv, elec_csv, out_path):
    """Parse IAEA magnetic + quadrupole CSV files into nuclear_data.json."""
    import csv

    magn = {}
    with open(magn_csv, encoding='utf-8', errors='ignore') as f:
        for r in csv.DictReader(f):
            try:
                z  = int(r['z'])
                A  = int(r['n.n+n.z'].strip())
                if float(r['energy [keV]'].strip() or '0') != 0:
                    continue
                I  = _parse_spin(r['spin'])
                mu = _parse_float(r['magnetic dipole [nm]'])
                hl = _halflife_s(r['halflife'])
                if I is None or I == 0:
                    continue
                key = (z, A)
                if key not in magn:
                    magn[key] = {
                        'Z': z, 'A': A,
                        'symbol': r['symbol'].strip(),
                        'I': I, 'mu_I': mu,
                        'halflife_s': hl if math.isfinite(hl) else -1,
                        'halflife_str': r['halflife'].strip(),
                        'stable': r['halflife'].strip().lower() == 'stable',
                    }
            except (KeyError, ValueError):
                continue  # malformed row (blank Z/A/energy)

    quad = {}
    with open(elec_csv, encoding='utf-8', errors='ignore') as f:
        for r in csv.DictReader(f):
            try:
                z = int(r['z'])
                A = int(r['n.n+n.z'].strip())
                if float(r['energy [keV]'].strip() or '0') != 0:
                    continue
                Q = _parse_float(r['electric quadrupole [b]'])
                if Q is not None:
                    quad[(z, A)] = Q
            except (KeyError, ValueError):
                continue  # malformed row (blank Z/A/energy)

    isotopes = []
    for (z, A), d in sorted(magn.items()):
        d['Q_barn'] = quad.get((z, A), 0.0) or 0.0
        I  = d['I']
        mu = d['mu_I']
        d['g_I'] = round(mu / I, 7) if (mu is not None and I > 0) else None
        isotopes.append(d)

    out = {
        'source': 'IAEA Nuclear Moments — Stone (2025 update)',
        'files':  [magn_csv, elec_csv],
        'n_isotopes': len(isotopes),
        'isotopes': isotopes,
    }
    write_json(out_path, out)
    print(f"✓ Built {out_path}: {len(isotopes)} isotopes ({sum(d['stable'] for d in isotopes)} stable)")
    return out


def load_nuclear_index(path):
    """Load nuclear_data.json into a symbol -> [isotope, ...] lookup (sorted by A)."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)

    nuclear = defaultdict(list)
    for iso in data['isotopes']:
        nuclear[iso['symbol']].append(iso)
    for sym in nuclear:
        nuclear[sym].sort(key=lambda x: x['A'])
    return nuclear

# ============================================================================
# STEP 2 — LOAD  <element>_hf_constants.json (or write a template)
# ============================================================================

def write_hf_constants_template(out_path):
    """Write a ``<element>_hf_constants.json`` template for the user to fill in."""
    print(f"  Creating template file at {out_path}")
    template = {
        "_source": "Fill from Steck alkali data sheets (steck.us/alkalidata) or NIST ASD",
        "_format": {"A_MHz": "hyperfine A constant (MHz)", "B_MHz": "hyperfine B constant (MHz, 0 for J=1/2)"},
        "_example_Na23": {
            "3s1/2": {"A_MHz": 885.813064, "B_MHz": 0.0},
            "3p1/2": {"A_MHz":  94.44,     "B_MHz": 0.0},
            "3p3/2": {"A_MHz":  18.534,    "B_MHz": 2.724}
        }
    }
    write_json(out_path, template)
    print(f"  Template saved to {out_path}. Please fill in A_MHz and B_MHz values.")


def _parse_hf_block(block) -> dict[str, HfConstants]:
    """state_label -> HfConstants of one block (keys starting with '_' are metadata)."""
    return {key: HfConstants.from_json(val) for key, val in block.items()
            if not key.startswith('_') and isinstance(val, dict) and 'A_MHz' in val}


def _block_isotope_A(block, element):
    """Mass number named in a block's '_isotope' string ('Rb-87 (I=3/2)' -> 87), or None."""
    m = re.match(r'\s*' + re.escape(element) + r'-(\d+)', str(block.get('_isotope', '')))
    return int(m.group(1)) if m else None


def load_hf_constants(element, data_dir, isotope_A=None, nuclear=None):
    """
    Hyperfine constants of ONE isotope from data_json/<element>_hf_constants.json, as
    (state_label -> HfConstants in file order, provenance text); the constants are None if the
    file is missing (a template is written) or has no states.

    Isotope handling (A = isotope_A; None = whatever the main block is):
      1. main block's '_isotope' is element-A          -> use it
      2. an alt block ('_Rb87_D_line', ...) is element-A -> use that block
      3. otherwise rescale the main block from its reference isotope (nuclear moments from
         *nuclear*):  A_hf ∝ g_I  and  B_hf ∝ Q   (hyperfine anomaly neglected, ~0.1-1 %)
         with a printed warning; C (octupole) is dropped (no scaling law).
    """
    path = os.path.join(data_dir, f"{element}_hf_constants.json")
    if not os.path.exists(path):
        print(f"\n  No hf_constants file found for {element}.")
        write_hf_constants_template(path)
        return None, ''

    with open(path, encoding='utf-8') as f:
        raw = json.load(f)

    main_A = _block_isotope_A(raw, element)
    if isotope_A is None or main_A is None or isotope_A == main_A:
        return _parse_hf_block(raw) or None, f"main block ({raw.get('_isotope', 'isotope not stated')})"

    for key, val in raw.items():
        if key.startswith('_') and isinstance(val, dict) and _block_isotope_A(val, element) == isotope_A:
            return _parse_hf_block(val) or None, f"alt block {key} ({val.get('_isotope')})"

    # no block for this isotope: rescale from the reference isotope
    ref = get_isotope(nuclear or {}, element, main_A)
    tgt = get_isotope(nuclear or {}, element, isotope_A)
    base = _parse_hf_block(raw)
    if not base or ref is None or tgt is None or not ref.get('g_I'):
        print(f"  ERROR: no {element}-{isotope_A} hyperfine constants and cannot rescale "
              f"from {element}-{main_A}; add a block to {path}")
        return None, f"main block ({raw.get('_isotope', 'isotope not stated')})"
    fA = tgt['g_I'] / ref['g_I']
    fB = (tgt['Q_barn'] / ref['Q_barn']) if ref.get('Q_barn') else 0.0
    hf = {lbl: replace(c, A_MHz=c.A_MHz * fA, B_MHz=c.B_MHz * fB, C_kHz=0.0)
          for lbl, c in base.items()}
    print(f"  WARNING: no measured {element}-{isotope_A} hyperfine constants in {os.path.basename(path)}.\n"
          f"           Rescaled from {element}-{main_A}: A x {fA:.5f} (g_I), B x {fB:.5f} (Q); "
          f"hyperfine anomaly neglected (~0.1-1 %), octupole dropped.")
    return hf, (f"RESCALED from {element}-{main_A}: A x {fA:.5f} (g_I ratio), "
                f"B x {fB:.5f} (Q ratio)")

def constants_isotope_A(element, data_dir):
    """Mass number the main block of <element>_hf_constants.json is for, or None."""
    path = os.path.join(data_dir, f"{element}_hf_constants.json")
    try:
        with open(path, encoding='utf-8') as f:
            return _block_isotope_A(json.load(f), element)
    except (OSError, ValueError):
        return None


def load_atomic_gI(element, data_dir, isotope_A):
    """The measured atomic g_I′ (μ_B units, Steck sign) of the block that holds *isotope_A*, or None.
    It differs from the bare μ_I/I of the nuclear tables by the diamagnetic shielding of the electron
    cloud (0.4% for Rb, 0.6% for Cs), which sets the field-insensitive points of the microwave lines."""
    path = os.path.join(data_dir, f"{element}_hf_constants.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        raw = json.load(f)
    blocks = [raw] + [v for k, v in raw.items() if k.startswith('_') and isinstance(v, dict)]
    for blk in blocks:
        A = _block_isotope_A(blk, element)
        if A == isotope_A and blk.get('_gI_prime') is not None:
            return float(blk['_gI_prime'])
    return None


def result_gI_source(element, data_dir, A):
    """'atomic' when the constants file gives the measured atomic g_I′ of this isotope, else 'bare'."""
    return 'atomic' if load_atomic_gI(element, data_dir, A) is not None else 'bare'


# ============================================================================
# STEP 3 — NUCLEAR DATA HELPERS
# ============================================================================

def get_isotope(nuclear, element, A=None):
    """
    Return the isotope dict for (element, A) from the `nuclear` lookup.
    If A is None the default is the most abundant NATURAL isotope
    (constants.default_isotope_A: Li-7, Na-23, K-39, Rb-85, Cs-133; Fr-210, the isotope the
    shipped constants file covers). An explicit A always overrides the default.
    Elements outside that table fall back to the highest-A stable isotope, else the longest-lived.
    """
    isos = nuclear.get(element, [])
    if not isos:
        return None

    if A is None:
        A = default_isotope_A(element)

    if A is not None:
        for iso in isos:
            if iso['A'] == A:
                return iso
        print(f"  Warning: {element}-{A} not found in nuclear_data.json")
        return None

    stable = [i for i in isos if i['stable']]
    if stable:
        return stable[-1]

    # No stable: return longest-lived
    return max(isos, key=lambda i: i['halflife_s'])


# ============================================================================
# STEP 4 — RUN ONE ELEMENT
# ============================================================================

def run_element(element, nuclear, isotope_A=None, state_labels=None,
                B_max=500.0, B_points=500, data_dir=None) -> HyperfineResult | None:
    if data_dir is None:
        data_dir = str(Workspace.current().data_json_dir)

    print(f"\n{'='*65}")
    print(f"  {element}  — Hyperfine Structure")
    print(f"{'='*65}")

    # ── Nuclear data ─────────────────────────────────────────────────────────
    if isotope_A is None:                     # Mg, Ca, Sr, Ba: the most abundant isotope has I = 0; take the
        iso0 = get_isotope(nuclear, element)   # odd isotope the constants file is for
        if iso0 is not None and iso0['I'] == 0:
            isotope_A = constants_isotope_A(element, data_dir)
    iso = get_isotope(nuclear, element, isotope_A)
    if iso is None:
        print(f"  ERROR: No nuclear data found for {element}")
        return None

    nucleus = Nucleus.from_json(iso)
    gI_prime = load_atomic_gI(element, data_dir, nucleus.A)
    if gI_prime is not None:
        # g_I in nuclear magnetons with Qali's sign (H_Z = ... − g_I μ_N m_I B): −g_I′ μ_B/μ_N
        nucleus = replace(nucleus, gI=-gI_prime / (MU_N_MHz_G / MU_B_MHz_G))
    print(f"  Isotope: {element}-{nucleus.A}")
    print(f"  I = {nucleus.I}  μ_I = {nucleus.mu_I:.5f} nm  Q = {nucleus.Q_barn:.5f} b"
          f"  g_I = {nucleus.gI:.5f}" + ("  (atomic, shielded)" if gI_prime is not None else "  (bare nucleus)"))

    if nucleus.I == 0:
        print("  I=0: no hyperfine structure. Exiting.")
        return None

    # ── HF constants ─────────────────────────────────────────────────────────
    hf_consts, hf_source = load_hf_constants(element, data_dir, nucleus.A, nuclear)
    print(f"  HF constants: {hf_source}")
    if hf_consts is None:
        print(f"  No hf_constants available. Fill in {data_dir}/{element}_hf_constants.json")
        return None

    # ── Quantum defects, to scale A to states without constants ─────────────
    ryd_file = os.path.join(data_dir, f"{element}_rydberg.json")
    ryd_data = {}
    if os.path.exists(ryd_file):
        with open(ryd_file, encoding='utf-8') as f:
            ryd_data = json.load(f)

    # If no states specified, use all states in hf_constants
    if state_labels is None:
        state_labels = list(hf_consts)

    print(f"  States: {', '.join(state_labels)}")

    energies = None
    from qali.core.species_data import structure_mode
    if structure_mode(element) == "two":     # two-electron levels: the ground state by energy
        from qali.pipelines.cimbpt import neutral_levels
        energies = neutral_levels(element, str(reference_path("NIST Levels"))) or None
    result = compute(nucleus, hf_consts, state_labels, ryd_data.get('quantum_defects', {}),
                     B_max=B_max, B_points=B_points, lines=True, energies=energies)
    for label in result.skipped:
        print(f"  Warning: could not parse state '{label}' — skipping")
    for st in result.states:
        _print_state(st)
    if not result.states:
        print("  No states processed.")
        return None
    if result.cycling is not None:
        cl = result.cycling
        print(f"\n  Cycling transition: {cl.lower} F={_ftxt(cl.F_lower)} -> {cl.upper} F'={_ftxt(cl.F_upper)}")
    if result.clock is not None:
        _print_clock(result.clock)
    if energies and hf_source.startswith('main block'):
        cr = clock_3p0(element, nucleus, hf_consts, energies, data_dir)
        if cr is not None:
            refs = tuple(r for r in _clock_meta(element, data_dir).get('references', []) if isinstance(r, dict))
            cr = replace(cr, references=refs)
            result = replace(result, clock_3P0=cr)
            _print_clock_3p0(cr)
    return result


def clock_for(element, data_dir):
    """The 3P0 clock state of the element's odd isotope from the files in *data_dir* (nuclear_data.json,
    <element>_hf_constants.json), with its references, without printing; None when anything is missing.
    For the Lifetimes and Blackbody stages, which report the hyperfine-induced decay."""
    import contextlib
    import io
    from qali.core.species_data import structure_mode
    path = os.path.join(data_dir, 'nuclear_data.json')
    if structure_mode(element) != "two" or not os.path.exists(path):
        return None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            nuclear = load_nuclear_index(path)
            iso0 = get_isotope(nuclear, element)
            A = constants_isotope_A(element, data_dir) if iso0 is not None and iso0['I'] == 0 else None
            iso = get_isotope(nuclear, element, A)
            if iso is None:
                return None
            nucleus = Nucleus.from_json(iso)
            hf_consts, hf_source = load_hf_constants(element, data_dir, nucleus.A, nuclear)
            if hf_consts is None or not hf_source.startswith('main block') or nucleus.I == 0:
                return None
            from qali.pipelines.cimbpt import neutral_levels
            energies = neutral_levels(element, str(reference_path("NIST Levels"))) or None
            cr = clock_3p0(element, nucleus, hf_consts, energies, data_dir) if energies else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if cr is None:
        return None
    refs = tuple(r for r in _clock_meta(element, data_dir).get('references', []) if isinstance(r, dict))
    return replace(cr, references=refs)


def clock_decay(cr) -> dict:
    """The hyperfine-induced 3P0 decay as the Lifetimes and Blackbody outputs write it."""
    cal = cr.calibrated
    return dict(isotope=cr.isotope, lifetime_s=float(cal['lifetime_s'] if cal else cr.lifetime_s),
                A_s=float(1.0 / (cal['lifetime_s'] if cal else cr.lifetime_s)),
                basis="calibrated to the measured 3P0 Zeeman shift" if cal else "model",
                model_lifetime_s=float(cr.lifetime_s), alpha_3P1=float(cr.alpha),
                references=[dict(r) for r in cr.references])


def _clock_meta(element, data_dir) -> dict:
    """The '_clock_3P0' block of <element>_hf_constants.json (measured Zeeman shift, shielding, references)."""
    try:
        with open(os.path.join(data_dir, f"{element}_hf_constants.json"), encoding='utf-8') as f:
            meta = json.load(f).get('_clock_3P0', {})
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def clock_3p0(element, nucleus, hf_consts, energies, data_dir):
    """The hyperfine-mixed 3P0 clock state of an odd two-valence isotope (clock_hfs), or None when the
    ns np levels, the 3P1 and 3P2 A constants or the 1P1 and 3P1 lifetimes are not all known."""
    from qali.core.elements import atomic_number
    from qali.physics.clock_hfs import clock_state
    from qali.pipelines.lifetimes import KNOWN_LIFETIMES
    cfg = next((lbl.split()[0] for lbl in hf_consts if lbl.endswith(' 3P1') and lbl.count(' ') == 1), None)
    if cfg is None:
        return None
    lab = {t: f"{cfg} {t}" for t in ("3P0", "3P1", "3P2", "1P1")}
    taus = KNOWN_LIFETIMES.get(element, {})
    if not all(lab[t] in energies for t in lab) or not all(lab[t] in hf_consts for t in ("3P1", "3P2")) \
            or lab["1P1"] not in taus or lab["3P1"] not in taus:
        return None
    A = {t: hf_consts[lab[t]].A_MHz for t in ("3P1", "3P2")}
    if any(a == 0 for a in A.values()) or nucleus.I < 1:
        return None
    E = {t: energies[lab[t]] for t in lab}
    E["1S0"] = min(energies.values())
    meta = _clock_meta(element, data_dir)
    z = meta.get('zeeman_Hz_per_G')
    return clock_state(E, A, int(round(2 * nucleus.I)), nucleus.mu_I, taus[lab["1P1"]] * 1e-9,
                       taus[lab["3P1"]] * 1e-9, f"{element}-{nucleus.A}", float(meta.get('sigma_d', 0.0)),
                       float(z) if z is not None else None, Z=atomic_number(element) or 0)


def _print_clock_3p0(cr) -> None:
    print(f"\n  3P0 clock state ({cr.isotope}), hyperfine mixing with 3P1 and 1P1:")
    print(f"    3P1 = {cr.alpha:.6f} 3P1° {cr.beta:+.6f} 1P1° (from the 3P1 and 1P1 lifetimes)")
    print(f"    fitted K: a_s = {cr.a_s_MHz:.1f}, a_p = {cr.a_l_MHz:.2f} MHz (from A of 3P1, 3P2; "
          f"A(1P1) predicted {cr.check_A['1P1']:.1f} MHz)")
    print("    relativistic p factors (Z_i = Z - 4): F(p1/2) = {:.4f}, F(p3/2) = {:.4f}, G = {:.4f}".format(*cr.rel_factors))
    print(f"    model:      α0 = {cr.alpha0:.4e}  β0 = {cr.beta0:.3e}  Zeeman = {cr.zeeman_hz_per_g:.2f} Hz/G per m_F"
          f"  τ = {cr.lifetime_s:.1f} s")
    c = cr.calibrated
    if c:
        print(f"    calibrated: α0 = {c['alpha0']:.4e}  β0 = {c['beta0']:.3e}  Zeeman = {c['zeeman_hz_per_g']:.2f}"
              f" Hz/G (measured)  τ = {c['lifetime_s']:.1f} s")
    for ref in cr.references:
        print(f"    {ref.get('what', '')}: {ref.get('value', '')}  [{ref.get('source', '')}]")


def _ftxt(F: float) -> str:
    """F as printed: 2, or 7/2 for a half-integer (an odd-A two-electron atom has half-integer F)."""
    return f"{round(2 * F)}/2" if round(2 * F) % 2 else f"{round(F)}"


def _print_state(st: HyperfineState) -> None:
    if st.extrapolated_from:
        print(f"    {st.label}: A_hf extrapolated from {st.extrapolated_from} "
              f"× (n*/n*)³ = {st.A_MHz:.3f} MHz")
    if st.constants_missing:
        print(f"    {st.label}: A_hf = 0 (not in hf_constants) — F levels degenerate")

    print(f"\n  State {st.label}:  J={st.J}  g_J={st.gJ:.4f}"
          f"{'  [experimental]' if st.gJ_source == 'experimental' else '  [Landé]'}"
          f"  A={st.A_MHz:.4f} MHz  B={st.B_MHz:.4f} MHz"
          f"{f'  C={st.C_kHz:.3f} kHz' if st.C_kHz != 0 else ''}")
    print(f"    F levels: {[lv.F for lv in st.levels]}")
    for lv in st.levels:
        print(f"    F={_ftxt(lv.F)}:  E={lv.E_MHz:+.3f} MHz  g_F={lv.gF:+.5f}  "
              f"m_F={[int(2*m) for m in lv.mF]} (in units of 1/2)")


def _wavelength_text(mc: MicrowaveClock) -> str:
    if mc.wavelength_cm is None:
        return 'λ: none, the F levels are degenerate'
    return f'λ ≈ {mc.wavelength_cm:.3f} cm'


def _print_clock(mc: MicrowaveClock) -> None:
    print(f"\n  Ground-state microwave / clock transition ({mc.state}):")
    print(f"    F={_ftxt(mc.F_upper)} ↔ F={_ftxt(mc.F_lower)}: "
          f"{mc.frequency_MHz:.6f} MHz "
          f"({mc.frequency_GHz:.9f} GHz)  "
          f"({_wavelength_text(mc)})")


# ============================================================================
# STEP 5 — PLOTS
# ============================================================================


# ============================================================================
# STEP 6 — SAVE JSON
# ============================================================================

def _special_json(result: HyperfineResult) -> dict:
    """The cycling (F, F') pair, the ground-state clock and the cycling line."""
    special: dict[str, object] = {}
    if result.cycling is not None:
        special['cycling'] = [result.cycling.F_lower, result.cycling.F_upper]
    if result.clock is not None:
        special['microwave_clock'] = asdict(result.clock)
    if result.cycling is not None:
        special['cycling_line'] = asdict(result.cycling)
    if result.clock_3P0 is not None:
        special['clock_3P0'] = asdict(result.clock_3P0)
    return special


def save_json(element: str, result: HyperfineResult, data_dir, page: dict | None = None) -> None:
    nucleus = result.nucleus
    out = {
        'element':    element,
        'isotope_A':  nucleus.A,
        'I':          nucleus.I,
        'mu_I':       nucleus.mu_I,
        'Q_barn':     nucleus.Q_barn,
        'gI':         nucleus.gI,
        'special':    _special_json(result),
        'states': [
            {
                'label':      st.label,
                'n': st.n, 'l': st.l, 'J': st.J,
                'gJ':         st.gJ,
                'gJ_source':  st.gJ_source,
                'A_MHz':      st.A_MHz,
                'B_MHz':      st.B_MHz,
                'C_kHz':      st.C_kHz,
                'F_levels':   [asdict(lv) for lv in st.levels],
            }
            for st in result.states
        ],
    }
    if page:                                   # what the page was made from, for Generate plot from...
        out['page'] = page
    path = os.path.join(data_dir, f"{element}_hyperfine.json")
    write_json(path, out)
    print(f"  ✓ {path}")


# ============================================================================
# MAIN
# ============================================================================

def get_available_elements(data_dir):
    from qali.core.species import is_ion_id
    avail = []
    if os.path.isdir(data_dir):
        for fname in os.listdir(data_dir):
            m = re.match(r'^(\w+)_hf_constants\.json$', fname)
            if m:
                el = m.group(1)
                if not is_ion_id(el):
                    avail.append(el)
    return sorted(avail)


def main(argv: list[str] | None = None) -> int:
    from qali.core.species import require_neutral_species

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.from_json:
        if args.name and len(args.from_json) > 1:
            parser.error("--name needs a single --from-json file")
        from qali.pipelines.page_store import pages_only
        return pages_only("hyperfine", args.from_json, args.output_dir or str(Workspace.current().plots_dir),
                          args.name, flat=bool(args.output_dir))

    data_dir = args.data_dir
    os.makedirs(data_dir, exist_ok=True)
    nuclear_path = os.path.join(data_dir, 'nuclear_data.json')

    if args.build_nuclear_data:
        build_nuclear_data(args.magn_csv, args.elec_csv, nuclear_path)
        if args.element is None:
            return 0

    if not os.path.exists(nuclear_path):
        raise MissingDataError(
            f"nuclear_data.json not found at {nuclear_path}; run: qali --pipeline "
            f"hyperfine --build-nuclear-data")

    nuclear = load_nuclear_index(nuclear_path)

    if args.all:
        elements = get_available_elements(data_dir)
        if not elements:
            raise MissingDataError(f"No _hf_constants.json files found in {data_dir}.")
    else:
        if args.element is None:
            avail = get_available_elements(data_dir)
            parser.error("missing ELEMENT (or pass --all); available: "
                         + (', '.join(avail) if avail else 'none'))
        elements = [require_neutral_species(args.element, "hyperfine.py")["species_id"]]

    failed = []
    for el in elements:
        out_dir = args.output_dir or os.path.join(Workspace.current().plots_dir, el)
        os.makedirs(out_dir, exist_ok=True)

        result = run_element(
            el,
            nuclear,
            isotope_A    = args.isotope,
            state_labels = args.states,
            B_max        = args.B_max,
            B_points     = args.B_points,
            data_dir     = data_dir,
        )
        if result is None:
            failed.append(el)
            continue

        rec: dict = {}
        try:
            if not args.no_plot:
                from qali.pipelines.hyperfine_report import write_page
                write_page(el, result, out_dir, gI_source=result_gI_source(el, data_dir, result.nucleus.A), store=rec)
        finally:
            save_json(el, result, data_dir, page=rec or None)

    if failed:
        print(f"\n  Failed: {', '.join(failed)}")
        return 1
    print("\n✓ Done.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
