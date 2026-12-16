"""
polarizability_core — shared polarizability / oscillator-strength core
----------------------------------------------------------------
Pure functions for building transition networks and evaluating α(ω).
Imported by polarizability.py, blackbody.py, and future downstream
scripts (e.g. tweezer.py).  No argparse or plotting — safe to import.
"""

__version__ = '1.0'

from qali.core import user_tables as _user_tables
import csv
import functools
import io
import json
import math
import os
import re

import numpy as np

from qali.core.paths import bundled_file, reference_path, resource_root
from qali.core.stamps import quiet as _quiet, remember_reads
from qali.physics.rydberg import unwrap_asd_field
from qali.physics.qdt_radial import (
    at_level_energies,
    energy_shift_eV,
    level_defect,
    level_defects_from_rydberg,
    parse_J2_set,
)

from qali.core.constants import (
    EV_TO_HARTREE,
    NIST_PREF,
    CM1_TO_EV,
    NM_TO_AU_OMEGA,
    A0_SI,
    C_SI,
    H_SI,
    KB_SI,
    AMU_KG,
    HBAR_SI,
    AU_TIME_S,
    ALPHA_FS_INV,
)


# ELEMENT / SPECTROSCOPY TABLES 

L_CHAR = {'s': 0, 'p': 1, 'd': 2, 'f': 3, 'g': 4, 'h': 5}

CORE_CONFIG = {
    'Li': '1s2', 'Na': '2p6', 'K': '3p6',
    'Rb': '4p6', 'Cs': '5p6',
}

ACC_UNCERTAINTY = {
    'AAA': 0.003, 'AA': 0.01, 'A+': 0.02, 'A':  0.03,
    'B+':  0.07,  'B':  0.10, 'C+': 0.18, 'C':  0.25,
    'D+':  0.35,  'D':  0.50, 'E':  0.70,
}
ACC_UNCERTAINTY = _user_tables.apply("uncertainty.accuracy_grade", ACC_UNCERTAINTY)

# Precision D-line oscillator strengths (J-resolved, absorption)
# Only Fr is active: NIST ASD D1 gA sits ~5% off the MOT lifetime
# measurement (Simsarian et al., PRA 57, 2448 (1998); τ(7p1/2)=29.45 ns,
# τ(7p3/2)=21.02 ns). Li–Cs use J-resolved NIST ASD from the lines files.
#
# Optional lifetime-derived overrides (uncomment to restore):
#   Li/Na/Rb: Volz & Schmoranzer (1996);  K: Falke et al. (2006);
#   Cs: Rafac et al. / Steck data.
#   'Li': {('2s', '2p'): {'1/2': 0.2490, '3/2': 0.4980}},
#   'Na': {('3s', '3p'): {'1/2': 0.3199, '3/2': 0.6405}},
#   'K':  {('4s', '4p'): {'1/2': 0.3336, '3/2': 0.6708}},
#   'Rb': {('5s', '5p'): {'1/2': 0.3421, '3/2': 0.6957}},
#   'Cs': {('6s', '6p'): {'1/2': 0.3438, '3/2': 0.7164}},
PRECISION_FOSC_J = {
    'Fr': {('7s', '7p'): {'1/2': 0.3400, '3/2': 0.7357}},
}
PRECISION_FOSC_J = _user_tables.apply("polarizability.precision_fosc", PRECISION_FOSC_J)

# Factor on every NIST gA / f of the lines that END in a level (its decays), per element and fine-structure
# level. A row applies only while its Override box is ticked (Tables and variables).
# Fr 7d: the NIST 7p-7d lines (source T6898) give 53.0 ns and 77.0 ns; the measured lifetimes are 73.6(3) ns
# and 67.7(29) ns (Grossman et al., PRA 62, 062502 (2000)). One factor per level puts the total decay rate on the
# measurement: s = (1/tau - A_other) / A_NIST, A_other being the model's small 8p channels. The split between the
# 7p1/2 and 7p3/2 channels stays NIST's (it follows the angular ratios already).
NIST_F_SCALE = {
    'Fr': {'7d3/2': 0.7165, '7d5/2': 1.1375},
}
NIST_F_SCALE = _user_tables.apply("nist.fscale", NIST_F_SCALE)

# Ionic core polarizabilities (au)
# RRPA / relativistic coupled-cluster + experiment (Mitroy, Safronova & Clark
# review 2010; Lim, Laerdahl & Schwerdtfeger 2002). A pure valence
# sum-over-states misses this entirely; it is 0.1% (Li) to 6.4% (Fr) of α(0).
# Its frequency dependence comes from ``core_oscillators``: the RPA pseudo-spectrum of
# resources/core/core_polarizability.json scaled to these static values.
ALPHA_CORE_AU = {
    'Li': 0.1894, 'Na': 0.9947, 'K': 5.354,
    'Rb': 9.076,  'Cs': 15.644, 'Fr': 20.38,
}
ALPHA_CORE_AU = _user_tables.apply("polarizability.alpha_core", ALPHA_CORE_AU)
CORE_ELECTRONS = {'Li': 2, 'Na': 10, 'K': 18, 'Rb': 36, 'Cs': 54, 'Fr': 86}
CORE_ELECTRONS = _user_tables.apply("polarizability.core_electrons", CORE_ELECTRONS)


@remember_reads
@functools.lru_cache(maxsize=1)
def _core_table() -> dict:
    """The bundled RPA core pseudo-spectra ({} if the file is missing)."""
    try:
        from qali.core.paths import reference_path
        with open(reference_path('core', 'core_polarizability.json'), encoding='utf-8') as f:
            return json.load(f).get('elements', {})
    except (OSError, ValueError):
        return {}


def core_oscillators(element, alpha_core=None, n_core=None):
    """The ion core as lines (ω_k, f_k), α_c(ω) = Σ f_k/(ω_k² − ω²), in atomic units.

    From the bundled table: the core's dipole response in Dirac–Hartree–Fock + RPA at imaginary
    frequency, written as a positive pseudo-spectrum (tools/make_core_polarizability.py), with the
    f_k scaled so α_c(0) equals *alpha_core* (default ALPHA_CORE_AU, editable in Preferences).
    The RPA shape matters for C₆ and the far-UV α(λ): the one-line model it replaces, f = N_core
    at ω_c = √(N_core/α_c) (all the Thomas–Reiche–Kuhn strength at ~2 a.u.), let α_c(iξ) fall off
    too slowly and put C₆ 2–8 % high for Rb, Cs and Fr. It is kept as the fallback for an element
    the table does not have (a species you add), with *n_core* electrons.
    """
    a_c = ALPHA_CORE_AU.get(element, 0.0) if alpha_core is None else float(alpha_core)
    if a_c <= 0:
        return []
    rec = _core_table().get(element)
    if rec and rec.get('omega_au') and rec.get('f'):
        w = [float(x) for x in rec['omega_au']]
        f = [float(x) for x in rec['f']]
        a_rpa = sum(fk / (wk * wk) for wk, fk in zip(w, f))
        s = a_c / a_rpa
        return [(wk, fk * s) for wk, fk in zip(w, f)]
    n = CORE_ELECTRONS.get(element, 0) if n_core is None else int(n_core)
    if n <= 0:
        return []
    return [(math.sqrt(n / a_c), float(n))]

# CONVERSIONS & HELPERS

def omega_au_from_nm(wl_nm):
    """Convert wavelength in nm to angular frequency in atomic units."""
    return NM_TO_AU_OMEGA / wl_nm


def nm_from_omega_au(omega_au):
    """Convert angular frequency in atomic units to wavelength in nm."""
    if omega_au <= 0:
        return float('inf')
    return NM_TO_AU_OMEGA / omega_au


def eV_to_au(e_eV):
    return e_eV * EV_TO_HARTREE


def parse_state_nl(label):
    """Extract plain nl string from a state label ('3p1/2' → '3p')."""
    m = re.match(r'^(\d+[spdfgh])', label)
    return m.group(1) if m else label


def parse_term_from_label(label):
    """
    Extract normalized term from a multiplet ASCII key (ions).
      '3s_3Po_2' → '3Po'   '3d_2_1h2o_1' → '2_1h2o'   '3p1/2' → None
    """
    if not label:
        return None
    m = re.match(r'^\d+[spdfgh]_(.+)_(\d+h\d+|\d+)$', str(label))
    return m.group(1) if m else None


def _normalize_asd_term(term):
    """ASD term → key form ('3P*' → '3Po', '2[3/2]*' → '2_3h2o')."""
    if not term:
        return ''
    t = str(term).strip()
    t = t.replace('°', 'o').replace('*', 'o')
    t = re.sub(r'\[(\d+)/(\d+)\]', r'_\1h\2', t)
    t = re.sub(r'[^0-9A-Za-z_]', '', t)
    return t


# Coulomb-approximation oscillator strengths (last-resort tier and the blackbody QDT tail).
# The previous closed form (n*_u n*_l)^3/(n*_u^2-n*_l^2)^3 failed the hydrogen limit
# (1s-2p 0.593 vs 0.4162, 2p-3d 0.237 vs 0.6958, 3d-4f 0.183 vs 1.0175) and was 10-17x too large for
# alkali s->p lines. It is replaced by the Bates-Damgaard radial integral evaluated numerically:
#   n*_u <= COULOMB_WHITTAKER_NMAX : exact Whittaker functions W_{n*,l+1/2} (scipy hyperu), integrated
#       from the inner classical turning point (from r = 0 when both defects vanish, which is then the
#       exact hydrogen result). Agrees with the exact hydrogenic f to 1e-4 and with the Numerov integral
#       to 0.1-0.4 % for alkali defects.
#   above that : the Numerov radial integral in qdt_radial (log-space start, no overflow), which
#       reproduces the exact hydrogenic f to <= 2 % up to n = 200.
COULOMB_WHITTAKER_NMAX = 12.0


def _coulomb_R(ns, l, r):
    """Normalised Coulomb-approximation radial function R(r) = N W_{ns,l+1/2}(2r/ns) / r."""
    from scipy.special import hyperu, gamma
    z = 2.0 * r / ns
    with np.errstate(all='ignore'):
        W = np.exp(-z / 2.0) * z ** (l + 1) * hyperu(l + 1 - ns, 2 * l + 2, z)
    N = 1.0 / math.sqrt(ns * ns * abs(gamma(ns + l + 1) * gamma(ns - l)))
    return N * W / r


def _coulomb_turning_point(ns, l):
    x = 1.0 - l * (l + 1) / (ns * ns)
    return ns * ns * (1.0 - math.sqrt(x)) if x > 0 else ns * ns


def _whittaker_fosc(ns_u, l_u, ns_l, l_l, hydrogenic):
    r_lo = 1e-5 if hydrogenic else max(1e-5, _coulomb_turning_point(ns_u, l_u),
                                      _coulomb_turning_point(ns_l, l_l))
    r = np.geomspace(r_lo, 40.0 * max(ns_u, ns_l) ** 2 + 200.0, 12000)
    prod = _coulomb_R(ns_u, l_u, r) * _coulomb_R(ns_l, l_l, r) * r ** 4
    prod = np.where(np.isfinite(prod), prod, 0.0)
    I = float(np.trapezoid(prod, np.log(r))) if hasattr(np, 'trapezoid') else float(np.trapz(prod, np.log(r)))
    dE = 0.5 / ns_l ** 2 - 0.5 / ns_u ** 2
    return (2.0 / 3.0) * dE * max(l_u, l_l) / (2 * l_l + 1) * I * I


@functools.lru_cache(maxsize=200000)
def _coulomb_fosc_cached(n_upper, l_upper, n_lower, l_lower, delta_upper, delta_lower):
    ns_u, ns_l = n_upper - delta_upper, n_lower - delta_lower
    if ns_u <= ns_l or ns_l <= 0.5 or abs(l_upper - l_lower) != 1:
        return 0.0
    if ns_u <= l_upper + 0.51 or ns_l <= l_lower + 0.51:
        return 0.0
    if ns_u <= COULOMB_WHITTAKER_NMAX:
        hydrogenic = abs(delta_upper) < 1e-3 and abs(delta_lower) < 1e-3
        f = _whittaker_fosc(ns_u, l_upper, ns_l, l_lower, hydrogenic)
    else:
        from qali.physics.qdt_radial import numerov_fosc
        f = numerov_fosc(n_upper, l_upper, n_lower, l_lower, delta_upper, delta_lower)
    return f if (math.isfinite(f) and f > 0.0) else 0.0


def coulomb_fosc(n_upper, l_upper, n_lower, l_lower, delta_upper, delta_lower):
    """Coulomb-approximation absorption oscillator strength (multiplet-averaged nl -> n'l')."""
    return _coulomb_fosc_cached(int(n_upper), int(l_upper), int(n_lower), int(l_lower),
                                round(float(delta_upper), 6), round(float(delta_lower), 6))



# NIST F-VALUE LOADER  (shared by polarizability, blackbody, lifetimes)

def _default_data_dir() -> str:
    """Default JSON data directory, resolved at call time.

    The module must not freeze the data directory at import: the active
    workspace / configured root may differ from the import-time environment
    (e.g. the GUI passes one explicitly), and pure engines stay lazy.
    """
    from qali.core.workspace import Workspace

    return str(Workspace.current().data_json_dir)


def find_nist_lines_file(element, f_values_dir=None):
    """Prefer <element>_lines.csv, fall back to .txt."""
    if f_values_dir is None:
        f_values_dir = reference_path("f_values")
    for ext in ('.csv', '.txt'):
        path = bundled_file("f_values", f_values_dir, f"{element}_lines{ext}")
        if os.path.exists(path):
            return path
    return None


def _j_degeneracy(J_str):
    """g = 2J+1 from a J string ('1/2', '3', …)."""
    if not J_str:
        return None
    s = str(J_str).strip()
    try:
        if '/' in s:
            Jn, Jd = (int(x) for x in s.split('/'))
            return 2 * Jn // Jd + 1
        return 2 * int(float(s)) + 1
    except (ValueError, ZeroDivisionError):
        return None


def is_transition_metal_species(element):
    """True for species that use the NIST line-list path (no QDT model): 3d TM neutrals (Fe, …),
    and any species whose data_json/<El>_rydberg.json was built with `rydberg.py --nist-only`
    (method 'NIST ASD levels (no QDT)'), so the later stages see the same level scheme."""
    try:
        _rf = os.path.join(_default_data_dir(), f"{str(element).strip()}_rydberg.json")
        if os.path.exists(_rf):
            with open(_rf, encoding="utf-8") as _f:
                if 'no QDT' in str(json.load(_f).get('method', '')):
                    return True
    except (OSError, ValueError):
        pass
    try:
        from qali.integrations.orca_templates import TRANSITION_METAL_3D
        from qali.core.species import resolve_species
        sp = resolve_species(str(element).strip())
        return sp["symbol"] in TRANSITION_METAL_3D and sp.get("charge", 0) == 0
    except Exception:
        try:
            from qali.integrations.orca_templates import TRANSITION_METAL_3D
            return str(element).strip() in TRANSITION_METAL_3D
        except Exception:
            return False


def _empty_nist_fvalues():
    return dict(
        fosc={}, acc={}, sigma={},
        fosc_j={}, acc_j={}, sigma_j={},
        fosc_jt={}, acc_jt={},
        fosc_line={}, acc_line={}, sigma_line={}, gA_line={},
        lines=[],
    )


def load_nist_metal_lines(element, f_values_dir=None, verbose=True,
                          max_ek_eV=None, nist_file=None):
    """
    Load ASD lines for transition metals keyed by config+term+J labels.

    Returns the same envelope as load_nist_fvalues, with alkali nl tables
    empty and metal fields filled:
      fosc_line  (label_lo, label_up) -> absorption f
      acc_line / sigma_line / gA_line parallel maps
      lines      list of per-row dicts for transitions.py
    """
    from qali.physics.rydberg import metal_state_label

    out = _empty_nist_fvalues()
    if nist_file is None:
        nist_file = find_nist_lines_file(element, f_values_dir)
    if not nist_file or not os.path.exists(nist_file):
        if verbose:
            print(f"  NIST lines file not found for {element}")
        return out

    if max_ek_eV is None:
        _ryd_file = os.path.join(_default_data_dir(), f"{element}_rydberg.json")
        try:
            with open(_ryd_file, encoding='utf-8') as _rf:
                max_ek_eV = float(json.load(_rf)['ionization_energy_eV'])
        except (OSError, KeyError, ValueError):
            max_ek_eV = 20.0

    with open(nist_file, 'r', encoding='utf-8', errors='ignore') as _f:
        _raw = _f.read()
    _first = next((ln for ln in _raw.splitlines() if ln.strip()), '')
    _delim = ',' if _first.count(',') > _first.count('\t') else '\t'
    _lines = _raw.splitlines(keepends=True)
    if not _lines:
        return out
    _is_header = lambda ln: unwrap_asd_field(ln.split(_delim)[0]) in (
        'obs_wl_vac(nm)', 'obs_wl_air(nm)')
    _cleaned = [_lines[0]] + [l for l in _lines[1:] if not _is_header(l)]
    _reader = csv.DictReader(io.StringIO(''.join(_cleaned)), delimiter=_delim)

    def _cell(row, *keys):
        for k in keys:
            if k in row and row[k] is not None:
                return unwrap_asd_field(row[k])
        return ''

    def _energy_eV(row, which):
        ev = _cell(row, f'{which}(eV)')
        if ev:
            return float(ev.strip('[]'))
        cm = _cell(row, f'{which}(cm-1)', f'{which}(cm^-1)')
        if cm:
            return float(cm.strip('[]')) * CM1_TO_EV
        raise ValueError(f'no {which} energy')

    fosc_line, acc_line, sigma_line, gA_line = {}, {}, {}, {}
    lines = []
    n_fik = 0
    n_rows = 0
    n_skip = 0
    n_dup = 0
    max_dup_spread = 0.0

    for _row in _reader:
        try:
            _ci = _cell(_row, 'conf_i')
            _ck = _cell(_row, 'conf_k')
            if _ci == 'conf_i':
                continue
            _ei = _energy_eV(_row, 'Ei')
            _ek = _energy_eV(_row, 'Ek')
            _gA_s = _cell(_row, 'gA(s^-1)')
            _fik_s = _cell(_row, 'fik')
            if not _gA_s and not _fik_s:
                n_skip += 1
                continue
            _gA = float(_gA_s) if _gA_s else 0.0
            _fik = float(_fik_s) if _fik_s else None
            _Ji = _cell(_row, 'J_i')
            _Jk = _cell(_row, 'J_k')
            _ti = _cell(_row, 'term_i')
            _tk = _cell(_row, 'term_k')
            # Unclassified ASD placeholder terms
            if (_ti or '').strip() in ('*', '°') or (_tk or '').strip() in ('*', '°'):
                n_skip += 1
                continue
            _acc = _cell(_row, 'Acc').strip("'")
            _wl_a = _cell(_row, 'obs_wl_air(nm)')
            _wl_v = _cell(_row, 'obs_wl_vac(nm)')
            _wl_ra = _cell(_row, 'ritz_wl_air(nm)').strip('[]')
            _wl_rv = _cell(_row, 'ritz_wl_vac(nm)').strip('[]')
            _wl_o = _wl_a or _wl_v
            _wl_r = _wl_ra or _wl_rv
            _wl = float(_wl_o) if _wl_o else float(_wl_r)
            if _ek > max_ek_eV and _ei > max_ek_eV:
                n_skip += 1
                continue
            if max(_ei, _ek) > max_ek_eV + 0.5:
                # keep valence lines below IE; drop continuum-ish
                if min(_ei, _ek) > max_ek_eV:
                    n_skip += 1
                    continue

            # Empty conf → label None; transitions.py resolves via term+J
            lab_i = metal_state_label(_ci, _ti, _Ji) if _ci else None
            lab_k = metal_state_label(_ck, _tk, _Jk) if _ck else None
            if _ei <= _ek:
                lab_lo, lab_up = lab_i, lab_k
                J_lo, J_up = _Ji, _Jk
                E_lo, E_up = _ei, _ek
                conf_lo, conf_up = _ci or None, _ck or None
                term_lo, term_up = _ti, _tk
            else:
                lab_lo, lab_up = lab_k, lab_i
                J_lo, J_up = _Jk, _Ji
                E_lo, E_up = _ek, _ei
                conf_lo, conf_up = _ck or None, _ci or None
                term_lo, term_up = _tk, _ti
            if not term_lo and not term_up:
                n_skip += 1
                continue

            g_up = _j_degeneracy(J_up) or 1
            g_lo = _j_degeneracy(J_lo) or 1
            delta = ACC_UNCERTAINTY.get(_acc, 0.50) if _acc else 0.50
            A_ul = (_gA / g_up) if _gA > 0 else None
            f_gA = None
            if A_ul is not None and _wl > 0:
                f_gA = A_ul * (_wl ** 2) / NIST_PREF / (g_lo / g_up)
            if _fik is not None and _fik > 0:
                f_abs = _fik
                n_fik += 1
            elif f_gA is not None and f_gA > 0:
                f_abs = f_gA
            else:
                n_skip += 1
                continue

            if lab_lo and lab_up:
                key = (lab_lo, lab_up)
                # Prefer published fik; if duplicate keys, keep first fik or average
                if key not in fosc_line:
                    fosc_line[key] = f_abs
                    acc_line[key] = _acc or 'unknown'
                    sigma_line[key] = f_abs * delta
                    gA_line[key] = _gA if _gA > 0 else None
                else:
                    n_dup += 1
                    if _fik is not None and _fik > 0:
                        max_dup_spread = max(max_dup_spread,
                                             abs(_fik - fosc_line[key]) / max(fosc_line[key], 1e-30))
                        fosc_line[key] = 0.5 * (fosc_line[key] + _fik)
                    if _gA > 0:
                        prev = gA_line.get(key) or 0.0
                        gA_line[key] = prev + _gA

            lines.append({
                'lower_label': lab_lo,
                'upper_label': lab_up,
                'lower_J': J_lo or None,
                'upper_J': J_up or None,
                'lower_term': term_lo or None,
                'upper_term': term_up or None,
                'lower_config': conf_lo or None,
                'upper_config': conf_up or None,
                'Ei_eV': float(E_lo),
                'Ek_eV': float(E_up),
                'delta_E_eV': float(E_up - E_lo),
                'wavelength_nm': float(_wl),
                'fik': _fik,
                'gA': _gA if _gA > 0 else None,
                'fosc': float(f_abs),
                'Acc': _acc or 'unknown',
            })
            n_rows += 1
        except (ValueError, KeyError, TypeError):
            n_skip += 1

    out.update(
        fosc_line=fosc_line, acc_line=acc_line, sigma_line=sigma_line,
        gA_line=gA_line, lines=lines,
    )
    if verbose:
        print(f"  NIST metal lines loaded: {n_rows} rows, "
              f"{len(fosc_line)} unique (lo,up) from {nist_file}  "
              f"({n_fik} published fik; skipped {n_skip})")
        if n_dup:
            print(f"    note: {n_dup} duplicate (lo,up) label pairs merged in fosc_line "
                  f"(published fik averaged; max spread {max_dup_spread:.0%}). The line-level "
                  f"tables (lines / fosc_jl) keep every line separately.")
    return out


def load_nist_fvalues(element, f_values_dir=None, verbose=True,
                      max_ek_eV=None, apply_precision=True, nist_file=None):
    """
    Load NIST experimental f-values from f_values/<element>_lines.{csv,txt}.

    Returns a dict:
      fosc      (lower_nl, upper_nl) -> multiplet-averaged absorption f
      acc       (lower_nl, upper_nl) -> Acc rating
      sigma     (lower_nl, upper_nl) -> 1-sigma on fosc
      fosc_j    (lower_nl, upper_nl, J_upper) -> J-resolved absorption f
      acc_j     (lower_nl, upper_nl, J_upper) -> Acc rating (or 'precision')
      sigma_j   (lower_nl, upper_nl, J_upper) -> 1-sigma on fosc_j
      fosc_jt   (lower_nl, upper_nl, term_lo, term_up, J_upper) -> f [ions only]
      acc_jt    Acc for fosc_jt                                      [ions only]
      fosc_line / acc_line / sigma_line / gA_line / lines
                metal (config+term+J) path; empty for alkalis

    Accepts both legacy tab/.txt exports (Ei/Ek in eV) and Excel ASD .csv
    exports (comma, '=""…""' cells, Ei/Ek in cm⁻¹). Rows without gA are skipped.

    J-resolved values use each line's own wavelength and gA — this is the
    correct path for fine-structure doublets (Na D1/D2, Fr 7p, …). The
    multiplet average is kept only as a fallback for labels without J.

    For ions, term+J keys are also filled so ¹P₁ / ³P₁ do not share one f.
    Neutral fosc / fosc_j construction is unchanged.

    Transition metals use load_nist_metal_lines (no nl collapse / Numerov).

    If apply_precision is True, PRECISION_FOSC_J overrides the principal
    ns→np D-line channels with lifetime-derived values (best available).
    """
    empty = _empty_nist_fvalues()

    if nist_file is None:
        nist_file = find_nist_lines_file(element, f_values_dir)

    # 3d metals: config+term+J line list (do not use alkali nl collapse).
    if is_transition_metal_species(element):
        return load_nist_metal_lines(
            element, f_values_dir=f_values_dir, verbose=verbose,
            max_ek_eV=max_ek_eV, nist_file=nist_file)

    _core = CORE_CONFIG.get(element, '')
    try:
        from qali.core.species import is_ion_id as _is_ion_id
        _is_ion = _is_ion_id(element)
    except Exception:
        _is_ion = False

    if max_ek_eV is None:
        _ryd_file = os.path.join(_default_data_dir(), f"{element}_rydberg.json")
        try:
            with open(_ryd_file, encoding='utf-8') as _rf:
                max_ek_eV = float(json.load(_rf)['ionization_energy_eV'])
        except (OSError, KeyError, ValueError):
            max_ek_eV = 6.0

    if not nist_file or not os.path.exists(nist_file):
        if verbose:
            print(f"  NIST lines file not found for {element} — using Coulomb approx only")
        return empty

    _nist_Ju_gA   = {}
    _nist_Ju_var  = {}
    _nist_Ju_wl   = {}
    _nist_Ju_accs = {}
    _nist_Ju_fik  = {}
    _nist_wl2     = {}
    _nist_accs    = {}
    _nist_line_jl = {}   # (lo_nl, up_nl, J_up, J_lo) -> [(gA, fik, wl, acc)]
    _nist_jt_gA   = {}
    _nist_jt_var  = {}
    _nist_jt_wl   = {}
    _nist_jt_accs = {}
    _nist_jt_fik  = {}
    _L_LOCAL      = {'s': 0, 'p': 1, 'd': 2, 'f': 3, 'g': 4}
    _f_scale = _user_tables.ticked_values("nist.fscale", NIST_F_SCALE, element)

    with open(nist_file, 'r', encoding='utf-8', errors='ignore') as _f:
        _raw = _f.read()
    _first = next((ln for ln in _raw.splitlines() if ln.strip()), '')
    _delim = ',' if _first.count(',') > _first.count('\t') else '\t'
    # Drop repeated header rows that ASD sometimes inserts mid-file
    _lines = _raw.splitlines(keepends=True)
    if not _lines:
        return empty
    _hdr0 = unwrap_asd_field(_lines[0].split(_delim)[0])
    _is_header = lambda ln: unwrap_asd_field(ln.split(_delim)[0]) in (
        'obs_wl_vac(nm)', 'obs_wl_air(nm)')
    _cleaned = [_lines[0]] + [l for l in _lines[1:] if not _is_header(l)]
    _reader = csv.DictReader(io.StringIO(''.join(_cleaned)), delimiter=_delim)

    def _cell(row, *keys):
        for k in keys:
            if k in row and row[k] is not None:
                return unwrap_asd_field(row[k])
        return ''

    def _energy_eV(row, which):
        """Read Ei/Ek from eV or cm⁻¹ columns."""
        ev = _cell(row, f'{which}(eV)')
        if ev:
            return float(ev.strip('[]'))
        cm = _cell(row, f'{which}(cm-1)', f'{which}(cm^-1)')
        if cm:
            return float(cm.strip('[]')) * CM1_TO_EV
        raise ValueError(f'no {which} energy')

    for _row in _reader:
        try:
            _ei  = _energy_eV(_row, 'Ei')
            _ek  = _energy_eV(_row, 'Ek')
            _gA_s = _cell(_row, 'gA(s^-1)')
            _fik_s = _cell(_row, 'fik')
            if not _gA_s and not _fik_s:
                continue
            _gA  = float(_gA_s) if _gA_s else 0.0
            _fik = float(_fik_s) if _fik_s else None
            _ci  = _cell(_row, 'conf_i')
            _ck  = _cell(_row, 'conf_k')
            _Ji  = _cell(_row, 'J_i')
            _Jk  = _cell(_row, 'J_k')
            _acc = _cell(_row, 'Acc').strip("'")
            _wl_a  = _cell(_row, 'obs_wl_air(nm)')
            _wl_v  = _cell(_row, 'obs_wl_vac(nm)')
            _wl_ra = _cell(_row, 'ritz_wl_air(nm)').strip('[]')
            _wl_rv = _cell(_row, 'ritz_wl_vac(nm)').strip('[]')
            _wl_o  = _wl_a or _wl_v
            _wl_r  = _wl_ra or _wl_rv
            _wl    = float(_wl_o) if _wl_o else float(_wl_r)
            # Neutrals: skip deep autoionizing / core-excited rows (Ei > 30 eV).
            # Ions (e.g. Na+) have valence excitations with Ei/Ek well above 30 eV.
            if max_ek_eV <= 20.0 and _ei > 30:
                continue
            if _ek > max_ek_eV:
                continue
            if _core and (_core not in _ci or _core not in _ck):
                continue
            _mi = re.search(r'(\d+)([spdfg])\d*\s*$', _ci.split('.')[-1])
            _mk = re.search(r'(\d+)([spdfg])\d*\s*$', _ck.split('.')[-1])
            if not _mi or not _mk:
                continue
            _nl_i = f"{_mi.group(1)}{_mi.group(2)}"
            _nl_k = f"{_mk.group(1)}{_mk.group(2)}"
            if _nl_i == _nl_k:
                continue
            _delta = ACC_UNCERTAINTY.get(_acc, 0.50) if _acc else 0.50
            if _ei <= _ek:
                _key  = (_nl_i, _nl_k)
                _J_up = _Jk
            else:
                _key  = (_nl_k, _nl_i)
                _J_up = _Ji
            _s = _f_scale.get(f"{_key[1]}{_J_up}")
            if _s:                                   # a ticked row of NIST_F_SCALE: this level's decays
                _gA *= _s
                _fik = _fik * _s if _fik is not None else None
            if _key not in _nist_Ju_gA:
                _nist_Ju_gA[_key]   = {}
                _nist_Ju_var[_key]  = {}
                _nist_Ju_wl[_key]   = {}
                _nist_Ju_accs[_key] = {}
                _nist_Ju_fik[_key]  = {}
                _nist_wl2[_key]     = _wl**2
                _nist_accs[_key]    = []
            if _gA > 0:
                _nist_Ju_gA[_key][_J_up]  = _nist_Ju_gA[_key].get(_J_up, 0.0) + _gA
                _nist_Ju_var[_key][_J_up] = (_nist_Ju_var[_key].get(_J_up, 0.0)
                                             + (_gA * _delta)**2)
            if _fik is not None and _fik > 0:
                # Average if multiple fik entries share the same J
                _prev = _nist_Ju_fik[_key].get(_J_up)
                if _prev is None:
                    _nist_Ju_fik[_key][_J_up] = _fik
                else:
                    _nist_Ju_fik[_key][_J_up] = 0.5 * (_prev + _fik)
            _nist_Ju_wl[_key][_J_up]  = _wl
            _J_lo_line = _Ji if _ei <= _ek else _Jk
            _nist_line_jl.setdefault((_key[0], _key[1], _J_up, _J_lo_line), []).append(
                (_gA, _fik, _wl, _acc or 'unknown'))
            _nist_Ju_accs[_key].setdefault(_J_up, []).append((_acc or 'unknown', _delta))
            _nist_accs[_key].append((_acc or 'unknown', _delta))

            # Ions only: index by lower+upper term so ¹P₁ ≠ ³P₁ (gs and ee).
            if _is_ion:
                _term_i = _normalize_asd_term(_cell(_row, 'term_i'))
                _term_k = _normalize_asd_term(_cell(_row, 'term_k'))
                if _ei <= _ek:
                    _term_lo, _term_up = _term_i, _term_k
                else:
                    _term_lo, _term_up = _term_k, _term_i
                if _term_up and _J_up:
                    _jt = (_key[0], _key[1], _term_lo or '', _term_up, _J_up)
                    if _gA > 0:
                        _nist_jt_gA[_jt]  = _nist_jt_gA.get(_jt, 0.0) + _gA
                        _nist_jt_var[_jt] = (_nist_jt_var.get(_jt, 0.0)
                                             + (_gA * _delta)**2)
                    if _fik is not None and _fik > 0:
                        _prev = _nist_jt_fik.get(_jt)
                        _nist_jt_fik[_jt] = (_fik if _prev is None
                                             else 0.5 * (_prev + _fik))
                    _nist_jt_wl[_jt] = _wl
                    _nist_jt_accs.setdefault(_jt, []).append(
                        (_acc or 'unknown', _delta))
        except (ValueError, KeyError, TypeError):
            pass

    nist_fosc = {}
    nist_acc  = {}
    nist_sigma = {}
    nist_fosc_j = {}
    nist_acc_j  = {}
    nist_sigma_j = {}
    nist_fosc_jt = {}
    nist_acc_jt  = {}

    for _key in set(list(_nist_Ju_gA) + list(_nist_Ju_fik)):
        _Ju_dict = _nist_Ju_gA.get(_key, {})
        _l_upper   = _L_LOCAL.get(_key[1][-1], 0)
        _l_lower   = _L_LOCAL.get(_key[0][-1], 0)
        _g_upper_l = 2 * _l_upper + 1
        _g_lower_l = 2 * _l_lower + 1
        if _key not in _nist_wl2:
            continue
        _wl2       = _nist_wl2[_key]
        _g_J_total = 0
        for _Jstr in set(list(_Ju_dict) + list(_nist_Ju_fik.get(_key, {}))):
            try:
                if '/' in _Jstr:
                    _Jn, _Jd = (int(x) for x in _Jstr.split('/'))
                    _g_J_total += 2 * _Jn // _Jd + 1
                else:
                    _g_J_total += 2 * int(_Jstr) + 1
            except Exception:
                _g_J_total += 1
        _gA_total  = sum(_Ju_dict.values())
        _var_total = sum(_nist_Ju_var.get(_key, {}).values())
        _A_avg     = _gA_total / max(_g_J_total, 1) if _gA_total > 0 else 0.0
        _sigma_A   = _var_total**0.5 / max(_g_J_total, 1) if _gA_total > 0 else 0.0
        _fik_map = _nist_Ju_fik.get(_key, {})
        if _fik_map:
            nist_fosc[_key] = float(sum(_fik_map.values()))
            nist_sigma[_key] = _sigma_A * (_wl2 / NIST_PREF / (_g_lower_l / _g_upper_l)) if _A_avg > 0 else 0.0
        elif _A_avg > 0:
            _scale = _wl2 / NIST_PREF / (_g_lower_l / _g_upper_l)
            nist_fosc[_key]  = _A_avg * _scale
            nist_sigma[_key] = _sigma_A * _scale
        else:
            continue
        _accs = _nist_accs.get(_key, [])
        nist_acc[_key] = min(_accs, key=lambda x: x[1])[0] if _accs else 'unknown'

    n_fik_pref = 0
    n_fik_disagree = 0
    for _key in set(list(_nist_Ju_gA) + list(_nist_Ju_fik)):
        _Ju_dict = _nist_Ju_gA.get(_key, {})
        _fik_map = _nist_Ju_fik.get(_key, {})
        _l_lower = _L_LOCAL.get(_key[0][-1], 0)
        _g_lower_default = 2 if _key[0][-1] == 's' else (2 * _l_lower + 1)
        _J_all = set(_Ju_dict) | set(_fik_map)
        for _Jstr in _J_all:
            try:
                if '/' in _Jstr:
                    _Jn, _Jd = (int(x) for x in _Jstr.split('/'))
                    _g_J = 2 * _Jn // _Jd + 1
                else:
                    _g_J = 2 * int(_Jstr) + 1
            except (ValueError, ZeroDivisionError):
                continue
            _wl = _nist_Ju_wl.get(_key, {}).get(_Jstr)
            if not _wl:
                continue
            _gA = _Ju_dict.get(_Jstr, 0.0)
            _f_gA = None
            if _gA > 0:
                _A_J = _gA / _g_J
                _scale = _wl**2 / NIST_PREF / (_g_lower_default / _g_J)
                _f_gA = _A_J * _scale
            _f_fik = _fik_map.get(_Jstr)
            if _f_fik is not None and _f_fik > 0:
                _f = _f_fik
                n_fik_pref += 1
                if _f_gA and _f_gA > 0 and abs(_f_fik - _f_gA) / _f_gA > 0.05:
                    n_fik_disagree += 1
                _sigma = 0.0
                if _gA > 0:
                    _sigma = math.sqrt(_nist_Ju_var[_key][_Jstr]) / _g_J * (_wl**2 / NIST_PREF / (_g_lower_default / _g_J))
            elif _f_gA is not None:
                _f = _f_gA
                _sigma = math.sqrt(_nist_Ju_var[_key][_Jstr]) / _g_J * (_wl**2 / NIST_PREF / (_g_lower_default / _g_J))
            else:
                continue
            jkey = (_key[0], _key[1], _Jstr)
            nist_fosc_j[jkey]  = _f
            nist_sigma_j[jkey] = _sigma
            _jaccs = _nist_Ju_accs.get(_key, {}).get(_Jstr, [])
            nist_acc_j[jkey] = (min(_jaccs, key=lambda x: x[1])[0]
                                if _jaccs else 'unknown')

    # Line-level f (additive): one value per (lower J, upper J) line
    nist_fosc_jl = {}
    for _k, _lst in _nist_line_jl.items():
        _lo_nl, _up_nl, _Jup, _Jlo = _k
        try:
            if '/' in _Jlo:
                _a, _b = (int(x) for x in _Jlo.split('/'))
                _g_lo = 2 * _a // _b + 1
            else:
                _g_lo = 2 * int(_Jlo) + 1
        except (ValueError, ZeroDivisionError):
            continue
        _fiks = [x[1] for x in _lst if x[1] is not None and x[1] > 0]
        _gAs = sum(x[0] for x in _lst if x[0] and x[0] > 0)
        if _fiks:
            _f = sum(_fiks) / len(_fiks)
        elif _gAs > 0:
            _f = _gAs * _lst[-1][2]**2 / (NIST_PREF * _g_lo)
        else:
            continue
        _best = min(_lst, key=lambda x: ACC_UNCERTAINTY.get(x[3], 0.50))[3]
        nist_fosc_jl[_k] = (_f, _best)

    # Ion-only term+J table (neutral callers never see/use these keys)
    if _is_ion:
        for _jt in set(list(_nist_jt_gA) + list(_nist_jt_fik)):
            _nl_lo, _nl_up, _term_lo, _term_up, _Jstr = _jt
            try:
                if '/' in _Jstr:
                    _Jn, _Jd = (int(x) for x in _Jstr.split('/'))
                    _g_J = 2 * _Jn // _Jd + 1
                else:
                    _g_J = 2 * int(_Jstr) + 1
            except (ValueError, ZeroDivisionError):
                continue
            _wl = _nist_jt_wl.get(_jt)
            if not _wl:
                continue
            _l_lower = _L_LOCAL.get(_nl_lo[-1], 0)
            _g_lower_default = 2 if _nl_lo[-1] == 's' else (2 * _l_lower + 1)
            _gA = _nist_jt_gA.get(_jt, 0.0)
            _f_gA = None
            if _gA > 0:
                _A_J = _gA / _g_J
                _scale = _wl**2 / NIST_PREF / (_g_lower_default / _g_J)
                _f_gA = _A_J * _scale
            _f_fik = _nist_jt_fik.get(_jt)
            if _f_fik is not None and _f_fik > 0:
                _f = _f_fik
            elif _f_gA is not None:
                _f = _f_gA
            else:
                continue
            nist_fosc_jt[_jt] = _f
            _jaccs = _nist_jt_accs.get(_jt, [])
            nist_acc_jt[_jt] = (min(_jaccs, key=lambda x: x[1])[0]
                                if _jaccs else 'unknown')

    fosc_legacy = dict(nist_fosc)
    n_mult_fixed = n_mult_dropped = 0
    if not _is_ion and nist_fosc_jl:
        from qali.physics.qdt_radial import allowed_J2, build_true_multiplet_f
        _true = build_true_multiplet_f(nist_fosc_jl)

        def _misses_upper_J(key) -> bool:
            """An s -> p pair whose lines name single upper J values but not every allowed one:
            the sum over its lines is part of the multiplet, not the multiplet (Cs 6s-22p..25p list only
            p3/2, Rb 5s-20p only p1/2). Lines without a single J are left to the multiplet as before."""
            lo_l, up_l = _L_LOCAL.get(key[0][-1]), _L_LOCAL.get(key[1][-1])
            if lo_l != 0 or up_l != 1:          # the E1 pairs from an s level
                return False
            listed = set(_nist_Ju_gA.get(key, {})) | set(_nist_Ju_fik.get(key, {}))
            j2 = [parse_J2_set(j, up_l) for j in listed]
            if not listed or any(len(s) != 1 for s in j2):
                return False
            return {s[0] for s in j2} != set(allowed_J2(up_l))
        for _key in list(nist_fosc):
            _ml = re.match(r'^\d+([spdfg])$', _key[0])
            _mu = re.match(r'^\d+([spdfg])$', _key[1])
            if not _ml or not _mu:
                continue
            if _key in _true:
                if abs(_true[_key] / nist_fosc[_key] - 1.0) > 1e-9:
                    n_mult_fixed += 1
                nist_fosc[_key] = _true[_key]
            elif (_ml.group(1) != 's' and _mu.group(1) != 's') or _misses_upper_J(_key):
                del nist_fosc[_key]
                nist_acc.pop(_key, None)
                nist_sigma.pop(_key, None)
                n_mult_dropped += 1

    n_prec = 0
    if apply_precision:
        for _key, _jmap in PRECISION_FOSC_J.get(element, {}).items():
            for _Jstr, _f in _jmap.items():
                jkey = (_key[0], _key[1], _Jstr)
                nist_fosc_j[jkey]  = _f
                nist_acc_j[jkey]  = 'precision'
                nist_sigma_j[jkey] = 0.01
                n_prec += 1
            nist_fosc[_key] = sum(_jmap.values())
            nist_acc[_key]  = 'precision'

    if verbose:
        msg = (f"  NIST f-values loaded: {len(nist_fosc)} pairs, "
               f"{len(nist_fosc_j)} J-resolved from {nist_file}")
        if n_fik_pref:
            msg += f"  ({n_fik_pref} used published fik"
            if n_fik_disagree:
                msg += f", {n_fik_disagree} >5% vs gA->f"
            msg += ")"
        if n_mult_fixed or n_mult_dropped:
            msg += (f"  (multiplet f rebuilt from lines: {n_mult_fixed} corrected, "
                    f"{n_mult_dropped} removed)")
        if n_prec:
            msg += f"  (+{n_prec} precision D-line overrides)"
        if nist_fosc_jt:
            msg += f"  (+{len(nist_fosc_jt)} term+J ion keys)"
        print(msg)

    return dict(
        fosc=nist_fosc, acc=nist_acc, sigma=nist_sigma,
        fosc_j=nist_fosc_j, acc_j=nist_acc_j, sigma_j=nist_sigma_j,
        fosc_jt=nist_fosc_jt, acc_jt=nist_acc_jt,
        fosc_jl=nist_fosc_jl, fosc_legacy=fosc_legacy,
        fosc_line={}, acc_line={}, sigma_line={}, gA_line={},
        lines=[],
    )



# LITERATURE OVERLAY (curated f above Coulomb / Numerov)

def load_literature_fvalues(element, f_values_dir=None, verbose=True):
    """
    Load f_values/<element>_literature.json if present.

    Returns dicts:
      fosc    (lower_nl, upper_nl) -> absorption f (multiplet / no-J)
      fosc_j  (lower_nl, upper_nl, J_upper) -> J-resolved absorption f
      acc_j   parallel Acc / note strings
      fosc_jl (lower_nl, upper_nl, J_upper, J_lower) -> (f, acc) of one line, for rows giving both J
    """
    if f_values_dir is None:
        f_values_dir = reference_path("f_values")
    path = bundled_file("f_values", f_values_dir, f"{element}_literature.json")
    empty = dict(fosc={}, fosc_j={}, acc_j={}, fosc_jl={}, model_j=set(), model=set(), n_rows=0,
                 path=None)
    if not os.path.exists(path):
        if verbose:
            print(f"  {element}: no literature overlay at {path}")
        return empty

    with open(path, encoding='utf-8') as f:
        raw = json.load(f)

    fosc = {}
    fosc_j = {}
    acc_j = {}
    fosc_jl = {}
    model_j = set()   # rows that are model-potential values (ARC), not measurements or published tables
    model = set()
    for row in raw.get('transitions', []):
        lo = row.get('lower')
        up = row.get('upper')
        f = row.get('f_abs')
        ref = str(row.get('ref') or '')
        # Only accept rows that explicitly cite NIST ASD, a published table ('PUBLISHED ...') or a named
        # independent calculation (ARC model-potential tables; used only where NIST lists no f).
        if 'NIST ASD' not in ref and not ref.startswith(('ARC ', 'PUBLISHED')):
            continue
        if not lo or not up or f is None:
            continue
        try:
            f = float(f)
        except (TypeError, ValueError):
            continue
        if f <= 0:
            continue
        key = (lo, up)
        Ju = row.get('upper_J')
        acc = row.get('acc') or 'literature'
        if Ju and row.get('lower_J'):
            fosc_jl[(lo, up, str(Ju), str(row['lower_J']))] = (f, acc)
        elif Ju:
            jkey = (lo, up, str(Ju))
            fosc_j[jkey] = f
            acc_j[jkey] = acc
            if ref.startswith('ARC '):
                model_j.add(jkey)
        else:
            fosc[key] = fosc.get(key, 0.0) + f
            if ref.startswith('ARC '):
                model.add(key)

    if verbose:
        print(f"  {element}: literature overlay {len(raw.get('transitions', []))} rows "
              f"({len(fosc_j)} J-resolved, {len(fosc)} multiplet) from {path}")
    return dict(fosc=fosc, fosc_j=fosc_j, acc_j=acc_j, fosc_jl=fosc_jl, model_j=model_j, model=model,
                n_rows=len(raw.get('transitions', [])), path=path)



def _published_rows(element, f_values_dir=None):
    """[(lower, upper, |D| a.u., σ_D, ref)] of f_values/<El>_published_anchors.json (the user's copy if edited)."""
    if f_values_dir is None:
        f_values_dir = reference_path("f_values")
    path = bundled_file("f_values", f_values_dir, f"{element}_published_anchors.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding='utf-8') as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    for row in raw.get('transitions', []) if isinstance(raw, dict) else []:
        try:
            D, sD = float(row['D']), float(row.get('D_unc') or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        a, b = str(row.get('lower', '')), str(row.get('upper', ''))
        if a and b and D > 0:
            out.append((a, b, D, sD, str(row.get('ref', ''))))
    return out


# σ_D of a line the user adds without an uncertainty: 10 % of |D|.
ADDED_LINE_REL_SIGMA = 0.10


def _added_published_rows(element):
    """[(lower, upper, |D|, σ_D, source)] of the lines the user added to "Published matrix elements"."""
    out = []
    for key, rec in _user_tables.load_additions().get("published.lines", {}).items():
        el, _sep, line = key.partition(" / ")
        a, _dash, b = line.partition("-")
        try:
            D = float(rec["value"])
            sD = float(rec.get("sigma") or ADDED_LINE_REL_SIGMA * D)
        except (KeyError, TypeError, ValueError):
            continue
        if el == element and a and b and D > 0:
            out.append((a, b, D, sD, str(rec.get("source") or "added by the user")))
    return out


def published_line_sources(element):
    """{'6p1/2-5d3/2': (reference, σ_D)} of the packaged and added lines of *element*."""
    return {published_line_key(a, b): (ref, sD)
            for a, b, _D, sD, ref in _published_rows(element) + _added_published_rows(element)}


def published_line_alternatives(element, lines=()):
    """{'6p1/2-5d3/2': (|D| a.u. or None, source)}: what each line of *element* takes when its row is unticked.

    The polarizability network is built without any published line, and each line's f there is turned back into
    |D| = sqrt(3 g |f| / (2 ΔE)), g = 2J+1 of the level the network is built on. ``source`` is that f's source
    ('NIST', 'literature' for the multiplet-averaged overlay, a model name) or None when the network has no such line.
    *lines* adds lines not (yet) in the table, such as a row the user is adding.
    """
    keys = sorted(set(PUBLISHED_LINES.get(element, {})) | set(lines))
    return dict(_alternatives(element, tuple(keys)))


@remember_reads
@functools.lru_cache(maxsize=16)
def _alternatives(element, keys):
    try:
        data = load_element(element, str(reference_path('data_json')), verbose=False)
    except Exception:
        return tuple((k, (None, None)) for k in keys)
    data['published_lines'] = {}
    nets = {}
    out = []
    for key in keys:
        lower, _dash, upper = key.partition('-')
        if lower not in nets:
            try:
                nets[lower] = {t['other_label']: t for t in build_transitions_for_state(lower, data, data['transitions'])}
            except Exception:
                nets[lower] = {}
        t = nets[lower].get(upper)
        J = re.sub(r'^\d+[a-z]', '', lower) or '1/2'
        g = _j_degeneracy(J) or 2
        if t is None or not t.get('fosc') or not t.get('delta_E_au'):
            out.append((key, (None, None)))
            continue
        D = math.sqrt(3.0 * g * abs(t['fosc']) / (2.0 * abs(t['delta_E_au'])))
        out.append((key, (D, t.get('source'))))
    return tuple(out)


def published_line_key(lower, upper):
    """Row name of a line in PUBLISHED_LINES: ``'6p1/2-5d3/2'``."""
    return f"{lower}-{upper}"


def _published_table():
    """{element: {'6p1/2-5d3/2': |D| a.u.}} from every packaged f_values/<El>_published_anchors.json."""
    out = {}
    try:
        names = sorted(p.name for p in (resource_root() / 'f_values').glob('*_published_anchors.json'))
    except OSError:
        names = []
    for name in names:
        element = name[:-len('_published_anchors.json')]
        rows = {published_line_key(a, b): D for a, b, D, _s, _r in _published_rows(element)}
        if rows:
            out[element] = rows
    return out


# Published J-resolved |D| (a.u.) per line, from f_values/<El>_published_anchors.json. A ticked row (Override,
# Tables and variables) makes Polarizability and Lifetimes both use this value for the line in place of NIST's;
# an unticked row leaves the line to NIST. Every row starts ticked (user_tables.DEFAULT_ALL_FLAGGED): for Cs
# np-(n-1)d the NIST f comes from 5d lifetimes that disagree with the measured 6p Stark shifts (Safronova &
# Clark, PRA 69, 040501 (2004)), while the published values reproduce them.
with _quiet():                      # the rows a run looks up are its inputs, not every file read here
    PUBLISHED_LINES = _published_table()
PUBLISHED_LINES = _user_tables.apply("published.lines", PUBLISHED_LINES)


def published_lines_in_use(element):
    """``(ticked, unticked)`` row names of *element* in PUBLISHED_LINES."""
    rows = PUBLISHED_LINES.get(element, {})
    on = _user_tables.ticked_values("published.lines", PUBLISHED_LINES, element)
    return sorted(k for k in rows if k in on), sorted(k for k in rows if k not in on)


def load_published_lines(element, f_values_dir=None, ticked_only=True):
    """{(lower_label, upper_label): (|D| a.u., σ_D)} of the published lines in use, both orders as keys
    ('6p1/2', '5d3/2' and '5d3/2', '6p1/2'). With *ticked_only*, only the lines whose Override box is ticked
    in "Published matrix elements"; |D| is the value in that table (the user may have changed it).

    These are J-resolved all-order matrix elements (Safronova et al.; Roberts et al. for Fr). The literature
    overlay carries them averaged over the multiplet, which is wrong per line when the fine-structure partners
    differ (Cs 6p1/2-6d3/2: 8 %), and NIST's f for some np-(n-1)d lines comes from 5d lifetimes that disagree with
    the measured 6p Stark shifts (Safronova & Clark, PRA 69, 040501 (2004)).
    """
    on = _user_tables.ticked_values("published.lines", PUBLISHED_LINES, element) if ticked_only else None
    out = {}
    for a, b, D, sD, _ref in _published_rows(element, f_values_dir) + _added_published_rows(element):
        key = published_line_key(a, b)
        if on is not None:
            if key not in on:
                continue
            if D > 0 and on[key] != D:
                sD *= on[key] / D                      # keep the relative uncertainty of an edited value
            D = on[key]
        out[(a, b)] = out[(b, a)] = (D, sD)
    return out


def _published_f(D, sD, dE_au, lower_J):
    """Absorption f = (2/3) ΔE D²/(2J_lower + 1) of one line and its 1σ from σ_D."""
    g = _j_degeneracy(lower_J) or 2
    f = 2.0 / 3.0 * abs(dE_au) * D * D / g
    return f, (2.0 * f * sD / D if D else 0.0)


# ELEMENT DATA LOADER

def load_lifetimes_extrapolation(element, data_dir, lifetimes_file=None, ground_label=None):
    """{(lower label, upper label): (f, relative 1σ, source)} of the lines the Lifetimes stage took from its
    NIST-series extrapolation (``fosc_source == 'NIST-extrap'``) and, for the ground state *ground_label*, from
    the literature; and the file read. ({}, None) without that output.

    Lifetimes replaces Numerov/Coulomb model values beyond the last NIST point of a series by a fit to that series
    (``lifetimes_core.extrapolate_nist_series``), and fills ground ns->np lines beyond NIST from published,
    model-scaled tables (K, Li). Reading its values here keeps both stages on the same f-values where this
    stage would otherwise fall back to a model. Near threshold the measured series can fall far below the
    model (Rb 5s->np: Cooper minimum)."""
    path = lifetimes_file or os.path.join(data_dir, f"{element}_lifetimes.json")
    try:
        with open(path, encoding='utf-8') as f:
            lt = json.load(f)
    except (OSError, ValueError):
        return {}, None
    out = {}
    for t in lt.get('transitions') or []:
        src = t.get('fosc_source')
        if (t.get('fosc') or 0) <= 0:
            continue
        if src == 'NIST-extrap' or (src == 'literature' and ground_label and t.get('lower_label') == ground_label):
            out[(t['lower_label'], t['upper_label'])] = (float(t['fosc']), float(t.get('fosc_delta') or 0.2), src)
    return out, path


def load_element(element, data_dir=None, f_values_dir=None, verbose=True, extrapolation=None,
                 rydberg_file=None, transitions_file=None):
    """
    Load rydberg + transitions JSON for one element (``rydberg_file`` / ``transitions_file`` pick other files).
    Returns a dict with everything needed for polarizability calculations.
    """
    if data_dir is None:
        data_dir = _default_data_dir()
    ryd_file   = rydberg_file or os.path.join(data_dir, f"{element}_rydberg.json")
    trans_file = transitions_file or os.path.join(data_dir, f"{element}_transitions.json")

    if not os.path.exists(ryd_file):
        if verbose:
            print(f"  {element}: {ryd_file} not found — skipping")
        return None
    if not os.path.exists(trans_file):
        if verbose:
            print(f"  {element}: {trans_file} not found — run qali --pipeline transitions first")
        return None

    with open(ryd_file, encoding='utf-8') as f:
        ryd = json.load(f)
    with open(trans_file, encoding='utf-8') as f:
        trans = json.load(f)

    IE = ryd['ionization_energy_eV']
    qd = level_defects_from_rydberg(ryd)

    _gs_meta = ryd.get('ground_state')
    if _gs_meta:
        gs_label = _gs_meta.get('label') or f"{_gs_meta['n']}{_gs_meta['l']}"
        gs_n     = _gs_meta['n']
        gs_l     = _gs_meta['l']
    else:
        gs_n     = ryd.get('n_start', 1)
        gs_l     = 's'
        gs_label = f"{gs_n}s"

    gs_energy_au = -eV_to_au(IE)

    state_energy_au = {gs_label: gs_energy_au}
    state_nl        = {gs_label: (gs_n, gs_l)}
    for ex in ryd.get('excitations', []):
        lbl = ex.get('label')
        E   = ex.get('energy_eV')
        n   = ex.get('n')
        l   = ex.get('l')
        if lbl and E is not None:
            # at the level's calculation energy (qdt_radial.energy_shift_eV); the data energy is kept in ryd
            state_energy_au[lbl] = eV_to_au(E + (energy_shift_eV(qd, n, l, ex.get('J')) if n and l else 0.0))
            if n and l:
                state_nl[lbl] = (n, l)

    # IE from the rydberg file loaded above (the --data-dir one), not the
    # workspace's copy.
    nist = load_nist_fvalues(element, f_values_dir=f_values_dir, verbose=verbose,
                             max_ek_eV=float(IE))
    lit  = load_literature_fvalues(element, f_values_dir=f_values_dir, verbose=verbose)

    # Optional extrapolated ns->np f-values ('use' fills gaps, tagged 'extrapolated'; 'show' only records them)
    from qali.physics.extrapolation.stage import apply_to_stage, output_block
    extrap_result, extrap_entries, lit = apply_to_stage(
        element, extrapolation, nist, lit, ryd, log=print if verbose else (lambda *_: None))
    extrap_block = output_block(extrap_result, extrap_entries) if extrap_result is not None else None
    if extrap_entries:
        # this stage looks levels up as parsed (n, l) tuples, the overlay carries label strings
        lit = dict(lit)
        lit['fosc_j'], lit['acc_j'] = dict(lit['fosc_j']), dict(lit['acc_j'])
        for e in extrap_entries:
            lo, up, jstr = e['key']
            jkey = (parse_state_nl(lo), parse_state_nl(up), jstr)
            lit['fosc_j'][jkey] = e['f']
            lit['acc_j'][jkey] = 'extrapolated'

    from qali.physics.qdt_radial import fit_numerov_scale_from_nist, fit_numerov_scales_by_type
    numerov_cal = fit_numerov_scale_from_nist(qd, nist['fosc'])
    nist_fosc_jl_ = nist.get('fosc_jl') or {}
    ls_mode = bool(nist_fosc_jl_) and not nist.get('fosc_jt')
    numerov_cal_types = fit_numerov_scales_by_type(qd, nist['fosc']) if ls_mode else None
    if verbose:
        print(f"  {element}: Numerov NIST-overlap scale = {numerov_cal['scale']:.4f} "
              f"(n_pairs={numerov_cal['n_pairs']}, applied={numerov_cal['applied']}, "
              f"reason={numerov_cal['reason']})")

    lt_extrap, lt_file = load_lifetimes_extrapolation(element, data_dir, ground_label=gs_label)
    if verbose and lt_extrap:
        n_lit = sum(1 for v in lt_extrap.values() if v[2] == 'literature')
        print(f"  {element}: {len(lt_extrap) - n_lit} NIST-series extrapolated lines"
              + (f" and {n_lit} ground-state literature lines" if n_lit else "")
              + f" from {os.path.basename(lt_file)} replace model values")
    from qali.physics.extrapolation.stage import ground_model as _ground_model
    from qali.core.species import is_ion_id as _is_ion
    gmodel = None if _is_ion(element) else _ground_model(element, ryd, nist, extrapolation)
    if verbose and gmodel is not None:
        print(f"  {element}: ground ns->np beyond the measured values from the calibrated model"
              + (" (your model parameters)" if gmodel.custom else "")
              + (f"; {gmodel.note}" if gmodel.note else ""))

    from qali.physics.extrapolation.sp_model import sp_model as _sp_model
    spm = None if _is_ion(element) else _sp_model(element)
    if verbose and spm is not None:
        print(f"  {element}: s <-> p lines with no measured or published value from the J-resolved s-p model")

    return dict(
        sp_model        = spm,
        lifetimes_extrap = lt_extrap,
        lifetimes_extrap_file = lt_file,
        ground_model    = gmodel,
        element         = element,
        IE_eV           = IE,
        IE_au           = eV_to_au(IE),
        qd              = qd,
        gs_label        = gs_label,
        gs_n            = gs_n,
        gs_l            = gs_l,
        gs_energy_au    = gs_energy_au,
        state_energy_au = state_energy_au,
        state_nl        = state_nl,
        transitions     = at_level_energies(trans.get('transitions', []), qd),
        nist_fosc       = nist['fosc'],
        nist_acc        = nist['acc'],
        nist_fosc_j     = nist['fosc_j'],
        nist_acc_j      = nist['acc_j'],
        literature_fosc = lit['fosc'],
        literature_fosc_j = lit['fosc_j'],
        literature_acc_j  = lit['acc_j'],
        literature_fosc_jl = lit['fosc_jl'],
        numerov_scale   = float(numerov_cal['scale']),
        numerov_cal     = numerov_cal,
        nist_fosc_jl    = nist_fosc_jl_,
        ls_mode         = ls_mode,
        numerov_cal_types = numerov_cal_types,
        precision_fosc_j = PRECISION_FOSC_J.get(element, {}),
        alpha_core_au   = ALPHA_CORE_AU.get(element, 0.0),
        core_electrons  = CORE_ELECTRONS.get(element, 0),
        core_oscillators = core_oscillators(element),
        published_lines = load_published_lines(element, f_values_dir),
        ryd             = ryd,
        extrapolation   = extrap_block,
    )


def get_available_elements(data_dir=None):
    """Find neutrals with rydberg + transitions JSON (ions excluded for Tier C)."""
    if data_dir is None:
        data_dir = _default_data_dir()
    from qali.core.species import is_ion_id
    available = []
    if not os.path.isdir(data_dir):
        return available
    for fname in os.listdir(data_dir):
        m = re.match(r'^(\w+)_rydberg\.json$', fname)
        if m:
            el = m.group(1)
            if is_ion_id(el) or is_transition_metal_species(el):
                continue
            if os.path.exists(os.path.join(data_dir, f"{el}_transitions.json")):
                available.append(el)
    return sorted(available)


def require_alpha_species(raw, context="this script"):
    """Like species.require_neutral_species, but also rejects 3d transition metals and any species
    built with `rydberg.py --nist-only` (no QDT scheme): the polarizability machinery would invent
    two configuration-based channels for them and ignore their NIST line lists (Fe alpha0 = 23 au
    from two f = 0.64 channels, a meaningless number). Returns the resolved species dict."""
    from qali.core.errors import InvalidSpeciesError
    from qali.core.species import require_neutral_species
    sp = require_neutral_species(raw, context)
    if is_transition_metal_species(sp["species_id"]):
        raise InvalidSpeciesError(
            f"{context}: {sp['species_id']} has no quantum-defect (alkali-like) level scheme, so a "
            f"sum-over-states polarizability would be meaningless. Not supported.")
    return sp


def load_cached_transitions(element, data_dir=None, path=None):
    """
    Load precomputed transitions_gs / transitions_ex from
    data_json/<element>_polarizability.json (or the file given as *path*) if present.
    Returns None if the file is missing or has no transition networks.
    """
    if data_dir is None:
        data_dir = _default_data_dir()
    if path is None:
        path = os.path.join(data_dir, f"{element}_polarizability.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    trans_gs = data.get('transitions_gs')
    if not trans_gs:
        return None
    return dict(
        gs_label        = data.get('gs_label'),
        excited_label   = data.get('excited_label'),
        alpha0_gs_au    = data.get('alpha0_au'),
        transitions_gs  = trans_gs,
        transitions_ex  = data.get('transitions_ex') or [],
    )


# Bug-compatible ordering marker (PHYSICS_BUGS P14, deliberately unfixed):
# a candidate with *no known level energy* is sorted with a key of −999 au,
# i.e. it lands before every real level and is then picked as the "lowest"
# excited state. The value must match the historical inline sentinel
# exactly; changing it (or sorting unknown energies last) is a physics
# change and must be scoped as one.

UNKNOWN_ENERGY_AU = -999.0


def unknown_energy_sort_key(state_energy_au: dict[str, float],
                            lbl: str) -> float:
    """Sort key for a state label by its level energy (atomic units).

    ``state_energy_au`` maps state label → level energy in a₀; a label
    absent from the map carries the historical −999 au key so the candidate
    ordering — and the state the pipeline then treats as the lowest
    excited state — is reproduced exactly.
    """
    energy = state_energy_au.get(lbl)
    if energy is None:
        return UNKNOWN_ENERGY_AU
    return energy


def default_excited_label(data, all_transitions=None):
    """Lowest dipole-allowed excited state from ground — same as polarizability.py."""
    if all_transitions is None:
        all_transitions = data.get('transitions', [])
    gs_label = data['gs_label']
    candidates = [t['upper_label'] for t in all_transitions
                  if t.get('lower_label') == gs_label]
    if not candidates:
        return None
    candidates.sort(
        key=lambda lbl: unknown_energy_sort_key(data['state_energy_au'], lbl))
    return candidates[0]



# OSCILLATOR STRENGTH LOOKUP

def get_fosc(lower_label, upper_label, lower_n, upper_n,
             lower_l, upper_l, nist_fosc, qd, upper_J_str=None,
             precision_j=None, nist_fosc_j=None, nist_acc_j=None,
             literature_fosc=None, literature_fosc_j=None,
             prefer_numerov=True, numerov_scale=1.0):
    """
    Return (fosc, source) for a transition.

    Priority:
      1. PRECISION_FOSC_J (lifetime-derived D-lines) when provided
      2. J-resolved NIST (per-component gA and λ; may already include
         precision overlays from load_nist_fvalues)
      3. Multiplet-averaged NIST, optionally split by g_J
      4. Curated literature overlay (f_values/<el>_literature.json)
      5. QD Numerov radial dipole, optionally NIST-overlap scaled
      6. Coulomb approximation (Bates & Damgaard closed form)
    """
    _ll_nl = parse_state_nl(lower_label)
    _ul_nl = parse_state_nl(upper_label)
    nist_acc_j = nist_acc_j or {}

    if precision_j and upper_J_str:
        for key in [(_ll_nl, _ul_nl), (_ul_nl, _ll_nl)]:
            jmap = precision_j.get(key)
            if jmap and upper_J_str in jmap:
                return jmap[upper_J_str], 'precision'

    if nist_fosc_j and upper_J_str:
        for key in [(_ll_nl, _ul_nl), (_ul_nl, _ll_nl)]:
            jkey = (key[0], key[1], upper_J_str)
            f = nist_fosc_j.get(jkey)
            if f and f > 0:
                src = 'precision' if nist_acc_j.get(jkey) == 'precision' else 'NIST'
                return f, src

    for key in [(_ll_nl, _ul_nl), (_ul_nl, _ll_nl)]:
        f_total = nist_fosc.get(key)
        if f_total and f_total > 0:
            ul_int = L_CHAR.get(upper_l, 0)
            if upper_J_str and ul_int >= 1:
                try:
                    if '/' in upper_J_str:
                        jn, jd = (int(x) for x in upper_J_str.split('/'))
                        J = jn / jd
                    else:
                        J = float(upper_J_str)
                    g_J       = 2 * J + 1
                    g_J_total = 2 * (2 * ul_int + 1)
                    f = f_total * g_J / g_J_total
                except (ValueError, ZeroDivisionError):
                    f = f_total
            else:
                f = f_total
            return f, 'NIST'

    # Literature overlay
    if literature_fosc_j and upper_J_str:
        for key in [(_ll_nl, _ul_nl), (_ul_nl, _ll_nl)]:
            jkey = (key[0], key[1], upper_J_str)
            f = literature_fosc_j.get(jkey)
            if f and f > 0:
                return f, 'literature'
    if literature_fosc:
        for key in [(_ll_nl, _ul_nl), (_ul_nl, _ll_nl)]:
            f = literature_fosc.get(key)
            if f and f > 0:
                ul_int = L_CHAR.get(upper_l, 0)
                if upper_J_str and ul_int >= 1:
                    try:
                        if '/' in upper_J_str:
                            jn, jd = (int(x) for x in upper_J_str.split('/'))
                            J = jn / jd
                        else:
                            J = float(upper_J_str)
                        g_J = 2 * J + 1
                        g_J_total = 2 * (2 * ul_int + 1)
                        f = f * g_J / g_J_total
                    except (ValueError, ZeroDivisionError):
                        pass
                return f, 'literature'

    dl = level_defect(qd, lower_n, lower_l)
    du = level_defect(qd, upper_n, upper_l)
    ll_int = L_CHAR.get(lower_l, 0)
    ul_int = L_CHAR.get(upper_l, 0)

    # Numerov QD radial (optional NIST-overlap scale)
    if prefer_numerov:
        try:
            from qali.physics.qdt_radial import numerov_fosc_scaled as _numerov_fosc
            f = _numerov_fosc(upper_n, ul_int, lower_n, ll_int, du, dl,
                              scale=numerov_scale)
        except Exception:
            f = 0.0
        if f > 0:
            if upper_J_str and ul_int >= 1:
                try:
                    if '/' in upper_J_str:
                        jn, jd = (int(x) for x in upper_J_str.split('/'))
                        J = jn / jd
                    else:
                        J = float(upper_J_str)
                    g_J = 2 * J + 1
                    g_J_total = 2 * (2 * ul_int + 1)
                    f = f * g_J / g_J_total
                except (ValueError, ZeroDivisionError):
                    pass
            return f, 'Numerov'

    f = coulomb_fosc(upper_n, ul_int, lower_n, ll_int, du, dl)
    if upper_J_str and ul_int >= 1 and f > 0:
        try:
            if '/' in upper_J_str:
                jn, jd = (int(x) for x in upper_J_str.split('/'))
                J = jn / jd
            else:
                J = float(upper_J_str)
            g_J       = 2 * J + 1
            g_J_total = 2 * (2 * ul_int + 1)
            f = f * g_J / g_J_total
        except (ValueError, ZeroDivisionError):
            pass

    if f > 0:
        return f, 'Coulomb'

    return 0.0, 'unknown'



# TRANSITION NETWORK FOR ONE STATE


def _ls_state_term(t, state_label, data):
    """
    (f_ik, source, sign) for the transition record `t` seen from `state_label`, resolved into
    fine-structure lines. f_ik > 0; sign = +1 upward (state is the lower level), -1 downward
    (the g_lower/g_upper emission factor is included in f_ik).
    """
    from qali.physics.qdt_radial import (
        parse_J2_set, nist_line_f, ls_line_f, numerov_scale_for,
    )
    ul, ll = t['upper_label'], t['lower_label']
    Lu, Ll = L_CHAR.get(t['upper_l'], -1), L_CHAR.get(t['lower_l'], -1)
    if Lu < 0 or Ll < 0 or abs(Lu - Ll) != 1:
        return 0.0, 'unknown', 1
    JU = parse_J2_set(t.get('upper_J'), Lu)
    JL = parse_J2_set(t.get('lower_J'), Ll)
    lo_nl, up_nl = parse_state_nl(ll), parse_state_nl(ul)
    jl_data = data['nist_fosc_jl']
    f_mult = None
    src_mult = 'unknown'
    lines = {}
    src_line = None
    dhf_used = False
    gm_used = False
    # Priority 1 (same as get_fosc): lifetime-derived precision D-line f, per J_upper, s -> p only.
    prec = (data.get('precision_fosc_j') or {}).get((lo_nl, up_nl)) if Ll == 0 else None
    pub_lines = data.get('published_lines') or {}
    ext = (data.get('lifetimes_extrap') or {}).get((ll, ul))     # Lifetimes' NIST-series extrapolation
    _spm = data.get('sp_model')                                  # J-resolved s <-> p (alkalis), p <-> d (not Na)
    for jl in JL:
        for ju in JU:
            if prec:
                _jf = prec.get(f"{ju}/2" if ju % 2 else str(ju // 2))
                if _jf is not None:
                    lines[(jl, ju)] = float(_jf)
                    src_line = 'precision'
                    continue
            # Priority 2: a published J-resolved matrix element for this line (load_published_lines)
            _lo_lab = lo_nl + (f"{jl}/2" if Ll else '')
            _up_lab = up_nl + (f"{ju}/2" if Lu else '')
            _pub = pub_lines.get((_lo_lab, _up_lab))
            if _pub:
                _e = data['state_energy_au']
                _dE = (_e[_up_lab] - _e[_lo_lab]) if (_lo_lab in _e and _up_lab in _e) \
                    else omega_au_from_nm(t['wavelength_nm'])
                lines[(jl, ju)] = _published_f(_pub[0], _pub[1], _dE, f"{jl}/2")[0]
                src_line = 'literature'
                continue
            if _spm is not None and _spm.covers(_lo_lab, _up_lab, 'NIST'):
                # a NIST series the s-p model is listed ahead of (Fr: one HFR calculation, J split wrong)
                _fs = _sp_line_f(_spm, data, t, _lo_lab, _up_lab, jl)
                if _fs:
                    lines[(jl, ju)] = _fs
                    src_line = _spm.source_of(_lo_lab, _up_lab)
                    continue
            _gmo = data.get('ground_model')
            if (_gmo is not None and ll == data.get('gs_label') and Lu == 1
                    and getattr(_gmo, 'over_nist', None) and _gmo.over_nist(ul)
                    and (data.get('literature_acc_j') or {}).get(
                        (lo_nl, up_nl, f"{ju}/2" if ju % 2 else str(ju // 2))) != 'extrapolated'):
                # (the Extrapolator's own gap fills, tagged 'extrapolated', stay ahead of it)
                # a ground NIST series the calibrated model is listed ahead of (Na 3s -> np from 11p)
                _fg = _gmo.f_j(ul, ju / 2)
                if _fg:
                    lines[(jl, ju)] = _fg
                    gm_used = True
                    continue
            hit = nist_line_f(jl_data, lo_nl, up_nl, Lu, ju, Ll, jl)
            if hit is not None:
                lines[(jl, ju)] = hit[0]
                src_line = 'NIST'
                continue
            _ju, _jl = f"{ju}/2", f"{jl}/2"
            _lit_line = (data.get('literature_fosc_jl') or {}).get((lo_nl, up_nl, _ju, _jl))
            if _lit_line and not (data['nist_fosc'].get((lo_nl, up_nl))
                                  or data['nist_fosc'].get((up_nl, lo_nl))):
                lines[(jl, ju)] = _lit_line[0]
                src_line = 'literature'
                continue
            if Ll == 0 and not (data['nist_fosc'].get((lo_nl, up_nl)) or data['nist_fosc'].get((up_nl, lo_nl))):
                # (never ahead of a NIST multiplet value, same order as the lifetimes stage)
                # extrapolated ns -> np_J value (the only J-resolved literature rows this path takes)
                _jk = (lo_nl, up_nl, f"{ju}/2" if ju % 2 else str(ju // 2))
                _lit = data.get('literature_fosc_j') or {}
                if (data.get('literature_acc_j') or {}).get(_jk) == 'extrapolated' and _lit.get(_jk, 0) > 0:
                    lines[(jl, ju)] = float(_lit[_jk])
                    src_line = 'extrapolated'
                    continue
            if (_spm is not None and _spm.covers(_lo_lab, _up_lab, None)
                    and not any(_m.get(_k) for _m in (data['nist_fosc'], data.get('literature_fosc') or {})
                                for _k in ((lo_nl, up_nl), (up_nl, lo_nl)))):
                # s <-> p of an alkali with no measured or published value: the J-resolved s-p model (as Lifetimes,
                # ahead of its NIST-series extrapolation; an opted-in DHF/Brueckner line still comes first)
                _dhf = data.get('dhf_lines')
                _fd = _dhf.f_absorption(lo_nl, up_nl, [jl], [ju], omega_au_from_nm(t['wavelength_nm'])) \
                    if _dhf is not None else None
                if _fd:
                    lines[(jl, ju)] = _fd
                    dhf_used = True
                    continue
                _fs = _sp_line_f(_spm, data, t, _lo_lab, _up_lab, jl)
                if _fs:
                    lines[(jl, ju)] = _fs
                    src_line = _spm.source_of(_lo_lab, _up_lab)
                    continue
            if ext is not None:
                # the f Lifetimes used for this record: one line, or the record's multiplet split in LS
                # (from each J_lower the lines sum to the multiplet f, so the split is exact)
                lines[(jl, ju)] = ext[0] if (len(JL) == 1 and len(JU) == 1) else ls_line_f(ext[0], Lu, ju, Ll, jl)
                src_line = ext[2]
                continue
            _dhf = data.get('dhf_lines')
            if _dhf is not None:
                # structure model (DHF or Brueckner, opt-in): this line's dipole at its energy
                _fd = _dhf.f_absorption(lo_nl, up_nl, [jl], [ju], omega_au_from_nm(t['wavelength_nm']))
                if _fd:
                    lines[(jl, ju)] = _fd
                    dhf_used = True
                    continue
            if f_mult is None:
                _qd = data['qd']
                _nsu = t['upper_n'] - level_defect(_qd, t['upper_n'], t['upper_l'])
                _nsl = t['lower_n'] - level_defect(_qd, t['lower_n'], t['lower_l'])
                _gap = abs(_nsu - _nsl)
                scale = numerov_scale_for(data.get('numerov_cal_types'), t['lower_l'], t['upper_l'], gap=_gap,
                                          n_star_upper=max(_nsu, _nsl))
                f_mult, src_mult = get_fosc(
                    ll, ul, t['lower_n'], t['upper_n'], t['lower_l'], t['upper_l'],
                    data['nist_fosc'], data['qd'], upper_J_str=None,
                    literature_fosc=data.get('literature_fosc') or None,
                    numerov_scale=scale)
            _gm = data.get('ground_model')
            if src_mult in ('Numerov', 'Coulomb') and _gm is not None and ll == data.get('gs_label') and Lu == 1:
                # ground ns -> np with nothing measured (no NIST multiplet either): the calibrated model
                _fg = _gm.f_j(ul, ju / 2)
                if _fg:
                    lines[(jl, ju)] = _fg
                    gm_used = True
                    continue
            lines[(jl, ju)] = ls_line_f(f_mult, Lu, ju, Ll, jl) if f_mult else 0.0
    gL = sum(j + 1 for j in JL)
    gU = sum(j + 1 for j in JU)
    # a DHF line labels the term DHF: nist_line_f answers a forbidden |dJ| = 2 component with
    # a zero "NIST" hit, which must not pass an ab initio value off as measured
    src = GROUND_MODEL_SOURCE if gm_used else src_mult if (f_mult is not None) else (
        data['dhf_lines'].source if dhf_used else (src_line or 'NIST'))
    if ul == state_label:
        f = sum((jl + 1) / gU * f_line for (jl, ju), f_line in lines.items())
        return f, src, -1
    f = sum((jl + 1) / gL * f_line for (jl, ju), f_line in lines.items())
    return f, src, +1



def _sp_line_f(spm, data, t, lo_lab, up_lab, jl2):
    """Absorption f of one s <-> p line from the s-p model, at the line's energy: the state energies (a level the
    data has without J at its centroid plus the model's J offset), else the line's wavelength."""
    _e = data['state_energy_au']

    def energy(lab):
        if lab in _e:
            return _e[lab]
        base = re.sub(r'(1|3|5)/2$', '', lab)
        off = spm.j_offset_au(lab) if base != lab and base in _e else None
        return None if off is None else _e[base] + off

    a, b = energy(lo_lab), energy(up_lab)
    dE = (b - a) if (a is not None and b is not None) else omega_au_from_nm(t['wavelength_nm'])
    return spm.f_absorption(lo_lab, up_lab, abs(dE), jl2 + 1)


# f-value uncertainty 
# Relative 1σ on each oscillator strength: the NIST/literature accuracy grade when known,
# otherwise a per-source estimate. These are estimates, not measurements: NIST grades are
# NIST's own; the Numerov / Coulomb numbers are the typical spread of those models against
# NIST-graded A–B lines. The ionic-core term carries no uncertainty (α_core's own error is
# NOT included in the propagated α and C₆ errors).
GROUND_MODEL_SOURCE = 'calibrated model'      # = extrapolation.stage.GROUND_MODEL_SOURCE
# sources a ground series listed in the model's ``ground_model_over_nist`` gives way from (never a user or
# published value; Na 3s -> np from 11p)
GROUND_OVER_NIST_SOURCES = ('NIST', 'NIST-extrap', 'Numerov', 'Coulomb', 'literature')
SP_SOURCE = 's-p model'                       # = extrapolation.sp_model.SP_SOURCE
PD_SOURCE = 'p-d model'                       # = extrapolation.sp_model.PD_SOURCE
SP_UNCERTAINTY = {'Li': 0.05, 'Na': 0.05, 'K': 0.10, 'Rb': 0.10, 'Cs': 0.10, 'Fr': 0.25}   # = extrapolation.sp_model.SP_UNCERTAINTY
PD_UNCERTAINTY = {'Li': 0.05, 'K': 0.10, 'Rb': 0.10, 'Cs': 0.15, 'Fr': 0.25}   # = extrapolation.sp_model.PD_UNCERTAINTY

SOURCE_REL_UNCERTAINTY = {
    'precision': 0.01, 'NIST': 0.10, 'literature': 0.10, 'extrapolated': 0.20, 'ORCA': 0.25,
    'Numerov': 0.20, 'Coulomb': 0.40, 'core': 0.0, 'continuum': 0.10, 'unknown': 0.50,
    'DHF': 0.05,     # default as atomic_structure.dhf_lines.DHF_REL_UNCERTAINTY; Lifetimes reads this table too
    'Brueckner': 0.05,
}
SOURCE_REL_UNCERTAINTY = _user_tables.apply("uncertainty.source", SOURCE_REL_UNCERTAINTY)


def fosc_rel_uncertainty(src, acc=None):
    """Relative 1σ of one f-value from its accuracy grade (if any) or its source."""
    if acc in ACC_UNCERTAINTY:
        return ACC_UNCERTAINTY[acc]
    return SOURCE_REL_UNCERTAINTY.get(src, SOURCE_REL_UNCERTAINTY['unknown'])


def _transition_acc(src, data, lower_label, upper_label, upper_J):
    """NIST / literature accuracy grade of the row actually used, or None."""
    try:
        ll, ul = parse_state_nl(lower_label), parse_state_nl(upper_label)
    except Exception:
        return None
    for key in ((ll, ul), (ul, ll)):
        if src == 'NIST':
            if upper_J:
                g = (data.get('nist_acc_j') or {}).get((key[0], key[1], upper_J))
                if g:
                    return g
            g = (data.get('nist_acc') or {}).get(key)
            if g:
                return g
        elif src in ('literature', 'extrapolated'):
            if upper_J:
                g = (data.get('literature_acc_j') or {}).get((key[0], key[1], upper_J))
                if g:
                    return g
    return None


def build_transitions_for_state(state_label, data, all_transitions):
    """
    Build signed transition list for polarizability sums.

    Each entry: delta_E_au, fosc, sign, other_label, source, wl_nm, sigma_f (1σ on fosc)
    sign = +1 upward from state, -1 downward from state.
    """
    result = []
    E_state_au = data['state_energy_au'].get(state_label)
    if E_state_au is None:
        return result

    nist_fosc   = data['nist_fosc']
    nist_fosc_j = data.get('nist_fosc_j') or None
    nist_acc_j  = data.get('nist_acc_j') or None
    qd          = data['qd']
    precision_j = data.get('precision_fosc_j') or None
    lit_fosc    = data.get('literature_fosc') or None
    lit_fosc_j  = data.get('literature_fosc_j') or None
    numerov_scale = float(data.get('numerov_scale') or 1.0)

    for t in all_transitions:
        ul = t['upper_label']
        ll = t['lower_label']

        if ul != state_label and ll != state_label:
            continue

        other_label = ll if ul == state_label else ul
        E_other_au  = data['state_energy_au'].get(other_label)
        if E_other_au is None:
            continue

        dE_au   = E_other_au - E_state_au
        nu      = t['upper_n']
        nl      = t['lower_n']
        lu      = t['upper_l']
        ll_char = t['lower_l']
        upper_J = t.get('upper_J')

        if data.get('ls_mode'):
            f, src, sign = _ls_state_term(t, state_label, data)
            if f <= 0:
                continue
            ext = (data.get('lifetimes_extrap') or {}).get((ll, ul)) if src in ('NIST-extrap', 'literature') else None
            rel = ext[1] if ext and ext[2] == src else (data['ground_model'].sigma(ul)
                                                         if src == GROUND_MODEL_SOURCE else None)
            if src in (SP_SOURCE, PD_SOURCE):
                rel = (SP_UNCERTAINTY if src == SP_SOURCE else PD_UNCERTAINTY).get(data.get('element'), 0.25)
            result.append(dict(
                delta_E_au  = dE_au,
                fosc        = f,
                sign        = sign,
                other_label = other_label,
                source      = src,
                wl_nm       = t['wavelength_nm'],
                sigma_f     = f * (rel if rel is not None else fosc_rel_uncertainty(
                    src, _transition_acc(src, data, ll, ul, upper_J))),
            ))
            continue

        if ul == state_label:
            f, src = get_fosc(other_label, state_label, nl, nu,
                              ll_char, lu, nist_fosc, qd,
                              upper_J_str=upper_J, precision_j=precision_j,
                              nist_fosc_j=nist_fosc_j, nist_acc_j=nist_acc_j,
                              literature_fosc=lit_fosc,
                              literature_fosc_j=lit_fosc_j,
                              numerov_scale=numerov_scale)
            sign = -1
        else:
            f, src = get_fosc(state_label, other_label, nl, nu,
                              ll_char, lu, nist_fosc, qd,
                              upper_J_str=upper_J, precision_j=precision_j,
                              nist_fosc_j=nist_fosc_j, nist_acc_j=nist_acc_j,
                              literature_fosc=lit_fosc,
                              literature_fosc_j=lit_fosc_j,
                              numerov_scale=numerov_scale)
            sign = +1

        # A published J-resolved matrix element for this exact line replaces NIST, literature and model values
        # (not the lifetime-derived precision D-line f): see load_published_lines.
        pub = (data.get('published_lines') or {}).get((ll, ul))
        pub_sigma = None
        if pub and src != 'precision':
            f, pub_sigma = _published_f(pub[0], pub[1], dE_au, t.get('lower_J'))
            src = 'literature'

        # A line Lifetimes took from its NIST-series extrapolation: the same f here (absorption f, as get_fosc)
        ext_rel = None
        if src in ('Numerov', 'Coulomb'):
            ext = (data.get('lifetimes_extrap') or {}).get((ll, ul))
            if ext:
                f, ext_rel, src = ext

        dhf_f = None
        if src in ('Numerov', 'Coulomb') and data.get('dhf_lines') is not None:
            # a structure model (DHF or Brueckner, opt-in) replaces the model sources, never a measured value
            _JL2 = parse_J2_set(t.get('lower_J'), L_CHAR.get(ll_char, 0))
            _JU2 = parse_J2_set(upper_J, L_CHAR.get(lu, 0))
            dhf_f = data['dhf_lines'].f_absorption(parse_state_nl(ll), parse_state_nl(ul), _JL2, _JU2,
                                                   omega_au_from_nm(t['wavelength_nm']))
            if dhf_f:
                f, src = dhf_f, data['dhf_lines'].source
                if sign == -1:   # emission: -(g_L/g_U) f with the group degeneracies used above
                    f = f * sum(j + 1 for j in _JL2) / sum(j + 1 for j in _JU2)

        _gm = data.get('ground_model')
        if _gm is not None and ll == data.get('gs_label') and lu == 'p' and (
                src in ('Numerov', 'Coulomb')
                or (not dhf_f and src in GROUND_OVER_NIST_SOURCES and getattr(_gm, 'over_nist', None)
                    and _gm.over_nist(ul)
                    and not (src == 'literature'
                             and _transition_acc(src, data, ll, ul, upper_J) == 'extrapolated'))):
            # ground ns -> np beyond the measured values: the calibrated model, not Numerov; and a ground
            # NIST series the model is listed ahead of (Na 3s -> np from 11p)
            _fg = _gm.f(ul)
            if _fg:
                f, src, ext_rel = _fg, GROUND_MODEL_SOURCE, _gm.sigma(ul)

        if f <= 0:
            continue
        if src == 'literature' and _transition_acc(src, data, ll, ul, upper_J) == 'extrapolated':
            src = 'extrapolated'

        if sign == -1 and not dhf_f:
            # The state is the UPPER level: its emission strength is f_nk = -(g_k/g_n) f_kn, with f_kn
            # the tabulated absorption value (Mitroy, Safronova & Clark 2010). The LS path already
            # includes this factor; without it a 3p3/2 -> 3s channel is 2x too large (g_k/g_n = 2/4).
            _g_lo, _g_up = _j_degeneracy(t.get('lower_J')), _j_degeneracy(upper_J)
            if not (_g_lo and _g_up):   # nl-collapsed levels: use the full nl degeneracies for both
                _g_lo = 2 * (2 * L_CHAR.get(ll_char, 0) + 1)
                _g_up = 2 * (2 * L_CHAR.get(lu, 0) + 1)
            f = f * _g_lo / _g_up
            if pub_sigma is not None:
                pub_sigma = pub_sigma * _g_lo / _g_up

        result.append(dict(
            delta_E_au  = dE_au,
            fosc        = f,
            sign        = sign,
            other_label = other_label,
            source      = src,
            wl_nm       = t['wavelength_nm'],
            sigma_f     = pub_sigma if pub_sigma is not None else f * (ext_rel if ext_rel is not None else
                                                                        fosc_rel_uncertainty(
                src, _transition_acc(src, data, ll, ul, upper_J))),
        ))

    # Photoionization continuum of the valence electron (model potential, neutral Li–Fr), when the
    # caller asked for it: the bound sums stop at n = 50 and miss the continuum's oscillator strength
    # (0.24 for Li 2s, 0.01–0.05 for the heavier alkalis). Pseudo-lines from valence_continuum.
    if data.get('valence_continuum'):
        from qali.physics.valence_continuum import REL_SIGMA, lines_for_state
        charge = int((data.get('ryd') or {}).get('charge') or 0)
        symbol = str(data.get('element', '')).split('_')[0]
        # with DHF or Brueckner f-values, the ground level's continuum from the same model (its basis
        # cavity's positive-energy states); otherwise, and for other levels, the calibrated model potential
        _model = data.get('dhf_lines')
        own = _model.continuum_lines(parse_state_nl(state_label)) if _model is not None else ()
        for w_c, f_c in (own or lines_for_state(symbol, charge, state_label, -E_state_au)):
            result.append(dict(
                delta_E_au  = w_c,
                fosc        = f_c,
                sign        = +1,
                other_label = 'continuum',
                source      = 'continuum',
                wl_nm       = 45.56335 / w_c,
                sigma_f     = REL_SIGMA * f_c,
            ))

    # Ionic-core contribution
    # The core is common to every valence state, so it is appended to each state's network
    # identically (it cancels exactly in Δα, as it should): the RPA pseudo-spectrum of
    # ``core_oscillators``, or one line f = N_core at √(N_core/α_c) for data built without it.
    osc = data.get('core_oscillators')
    if osc is None:
        a_core = data.get('alpha_core_au', 0.0)
        n_core = data.get('core_electrons', 0)
        osc = [(math.sqrt(n_core / a_core), float(n_core))] if a_core > 0 and n_core > 0 else []
    for omega_c, f_c in osc:
        result.append(dict(
            delta_E_au  = float(omega_c),
            fosc        = float(f_c),
            sign        = +1,
            other_label = 'core',
            source      = 'core',
            wl_nm       = 45.56335 / float(omega_c),
            sigma_f     = 0.0,
        ))

    return result



# DYNAMIC POLARIZABILITY

def alpha_real(omega_au, transitions_list):
    """
    Real dynamic polarizability at real frequency omega (atomic units).

    At omega = 0 (static): always evaluate Sigma sign*f / dE^2, skipping only
    exact zero gaps. Near-degenerate Rydberg partners make alpha(0) large;
    returning NaN for the whole sum when any |dE| < GUARD was incorrect for
    high-n states.

    At omega != 0: return NaN if any term sits inside a resonance guard band, and at or above the
    photoionization threshold when the list carries continuum pseudo-lines: there Re α needs the
    principal value over the continuum, which a sum over lines cannot give.
    """
    result = 0.0
    GUARD = 1e-4
    omega_au = float(omega_au)
    static = abs(omega_au) < 1e-15
    if not static and omega_au >= continuum_threshold_au(transitions_list):
        return float('nan')
    for tr in transitions_list:
        dE = tr['delta_E_au']
        f = tr['fosc']
        sgn = tr['sign']
        if static:
            if abs(dE) < 1e-15:
                continue
            result += sgn * f / (dE * dE)
            continue
        denom = dE**2 - omega_au**2
        if abs(denom) < GUARD * abs(dE):
            return float('nan')
        result += sgn * f / denom
    return result


def continuum_threshold_au(transitions_list):
    """Photon energy of the first continuum pseudo-line (≈ the photoionization threshold), else ∞."""
    return min((t['delta_E_au'] for t in transitions_list if t.get('source') == 'continuum'),
               default=math.inf)


def alpha0_static(transitions_list):
    """Static polarizability alpha(0) in atomic units."""
    return alpha_real(0.0, transitions_list)


def alpha_imag_freq(xi_au, transitions_list):
    """
    Polarizability at imaginary frequency iξ (atomic units):  α(iξ) = Σ_k s_k f_k / (ΔE_k² + ξ²),
    with s_k = +1 for transitions upward from the state and −1 downward (same signs as
    alpha_real). For a ground state every s_k = +1, so α(iξ) > 0; for an excited state the
    downward terms are negative and α(iξ) can change sign.
    """
    result = 0.0
    for tr in transitions_list:
        dE    = abs(tr['delta_E_au'])
        f     = tr['fosc']
        denom = dE**2 + xi_au**2
        result += tr.get('sign', 1.0) * f / denom
    return result


def alpha_sigma(omega_au, transitions_list, guard=1e-4):
    """
    1σ on α(ω) from the f-value uncertainties, assuming independent errors (quadrature):
        σ_α² = Σ_k [σ_f,k / (ΔE_k² − ω²)]²
    Transitions without 'sigma_f' contribute 0. ω = 0 gives the static-α error.
    """
    var = 0.0
    for tr in transitions_list:
        s = tr.get('sigma_f') or 0.0
        if s == 0.0:
            continue
        dE = abs(tr['delta_E_au'])
        denom = dE**2 - omega_au**2
        if abs(denom) < guard * dE:
            continue
        var += (s / denom) ** 2
    return math.sqrt(var)


def c6_sigma(transitions_A, transitions_B=None, n_x=4000):
    """
    1σ on C₆ = (3/π)∫ α_A(iξ) α_B(iξ) dξ (B = A for the homonuclear case) from independent
    f-value errors, by first-order propagation: σ_C6² = Σ_k (∂C₆/∂f_k · σ_k)², where
        ∂C₆/∂f_k = (3/π) ∫ s_k/(ΔE_k² + ξ²) · [α_other(iξ)(+ α_same for A=B)] dξ.
    Integrated on the same log-mapped grid as compute_C6 (trapezoid, n_x points).
    """
    homo = transitions_B is None
    B = transitions_A if homo else transitions_B
    def _grid(tr):
        dEs = [abs(t['delta_E_au']) for t in tr if t['delta_E_au'] != 0]
        return min(dEs), max(dEs)
    lo = min(_grid(transitions_A)[0], _grid(B)[0])
    hi = max(_grid(transitions_A)[1], _grid(B)[1])
    xi0 = 0.1 * lo
    x = np.linspace(0.0, math.log(1.0 + 10.0 * hi / xi0), n_x)
    xi = xi0 * (np.exp(x) - 1.0)
    w = xi0 * np.exp(x)                       # dξ/dx

    def _alpha_and_kernel(tr):
        dE = np.array([abs(t['delta_E_au']) for t in tr])
        s = np.array([t.get('sign', 1.0) for t in tr])
        f = np.array([t['fosc'] for t in tr])
        kern = s[None, :] / (dE[None, :] ** 2 + xi[:, None] ** 2)    # (n_x, M)
        return kern @ f, kern
    aA, kA = _alpha_and_kernel(transitions_A)
    aB, kB = (aA, kA) if homo else _alpha_and_kernel(B)

    var = 0.0
    sA = np.array([t.get('sigma_f') or 0.0 for t in transitions_A])
    gA = (3.0 / math.pi) * np.trapezoid((kA * (2 * aA if homo else aB)[:, None]) * w[:, None], x, axis=0)
    var += float(np.sum((gA * sA) ** 2))
    if not homo:
        sB = np.array([t.get('sigma_f') or 0.0 for t in B])
        gB = (3.0 / math.pi) * np.trapezoid((kB * aA[:, None]) * w[:, None], x, axis=0)
        var += float(np.sum((gB * sB) ** 2))
    return math.sqrt(var)


def alpha_real_vectorized(omega_au_arr, transitions_list, guard=1e-4):
    """
    Vectorized α(ω) for arrays of frequencies.
    Resonance guard bands drop individual terms instead of NaN-ing the sum
    (appropriate for integrals where Planck weight is negligible at optical ω).
    """
    if not transitions_list:
        return np.zeros_like(omega_au_arr, dtype=float)
    dE  = np.array([tr['delta_E_au'] for tr in transitions_list])
    f   = np.array([tr['fosc'] for tr in transitions_list])
    sgn = np.array([tr['sign'] for tr in transitions_list])
    denom = dE[None, :] ** 2 - omega_au_arr[:, None] ** 2
    bad = np.abs(denom) < guard * np.abs(dE)[None, :]
    contrib = sgn[None, :] * f[None, :] / np.where(bad, np.inf, denom)
    return contrib.sum(axis=1)


# ============================================================================
# PHOTON SCATTERING IN A TRAP (which magic wavelengths are usable)
# ============================================================================
# A far-detuned trap of depth U scatters photons at R = (2 Im α / |Re α|) · U/ħ (Grimm, Weidemüller &
# Ovchinnikov, Adv. At. Mol. Opt. Phys. 42, 95 (2000); two-level limit R = (Γ/Δ) U/ħ). Im α needs each
# line's width: the decay rates of its two states, from the Lifetimes stage.

MK_OVER_HBAR_S = KB_SI * 1e-3 / HBAR_SI          # U/ħ for a 1 mK deep trap (s⁻¹)
MAGIC_HEATING_MIN_S = 1.0        # practical: photon recoil takes at least this long to heat atoms out of the trap
MAGIC_N_ABOVE = 5                # default: list magic wavelengths next to excited-state lines up to n_ground + 5


def default_magic_n_range(gs_label: str) -> tuple[int, int]:
    """Lines n = 1 to n_ground + MAGIC_N_ABOVE (Li 7, Na 8, K 9, Rb 10, Cs 11, Fr 12): every magic wavelength
    in the published tables, none of the pile-up by the Rydberg lines."""
    m = re.match(r"^(\d+)", gs_label or "")
    return 1, (int(m.group(1)) if m else 3) + MAGIC_N_ABOVE
MAGIC_WINDOW_TOL = 0.01          # the magic window: where |α_ground − α_excited| stays below 1 % of α


def magic_window_ghz(wl_nm: float, alpha_au: float, slope_au_per_nm: float) -> float:
    """Width (GHz of laser frequency) over which |Δα| ≤ MAGIC_WINDOW_TOL·|α| around a magic wavelength."""
    if not slope_au_per_nm:
        return float("inf")
    dl_nm = 2.0 * MAGIC_WINDOW_TOL * abs(alpha_au) / abs(slope_au_per_nm)
    return C_SI * dl_nm * 1e-9 / (wl_nm * 1e-9) ** 2 * 1e-9


def state_decay_rates(lifetimes: dict | None) -> dict[str, float]:
    """Total decay rate (s⁻¹) of each state in a Lifetimes stage output."""
    return {r["state"]: float(r["A_total_s"]) for r in (lifetimes or {}).get("lifetimes", [])
            if r.get("state") and r.get("A_total_s")}


def _decay_rate(label: str, rates: dict[str, float]) -> float | None:
    """Rate of *label*; a label without J (``11d``) takes the mean over its J levels."""
    if label in rates:
        return rates[label]
    js = [v for k, v in rates.items() if k.startswith(label) and "/" in k[len(label):]]
    return sum(js) / len(js) if js else None


def _degeneracy(label: str) -> float:
    m = re.match(r"^\d+([a-z])(\d+)/2$", label or "")
    if m:
        return float(int(m.group(2)) + 1)
    m = re.match(r"^\d+([a-z])$", label or "")
    return 2.0 * (2 * L_CHAR.get(m.group(1), 0) + 1) if m else 2.0


def _line_A(t: dict, own_label: str) -> float:
    """A (s⁻¹) of one line from its f: the upper of the two states decays to the lower."""
    om = abs(t["delta_E_au"])
    g_own, g_other = _degeneracy(own_label), _degeneracy(t.get("other_label", ""))
    g_lower_over_upper = g_own / g_other if t.get("sign", 1) > 0 else g_other / g_own
    return 2.0 * om ** 2 * abs(t["fosc"]) * g_lower_over_upper / ALPHA_FS_INV ** 3 / AU_TIME_S


def state_rate(label: str, trans: list, rates: dict[str, float]) -> float:
    """Decay rate (s⁻¹) of *label*: the Lifetimes value, else the sum of A over its lines to lower states."""
    r = _decay_rate(label, rates)
    if r is not None:
        return r
    return sum(_line_A(t, label) for t in trans
               if t.get("sign", 1) < 0 and t.get("source") not in ("core", "continuum"))


def line_widths_au(trans: list, own_label: str, rates: dict[str, float]) -> np.ndarray:
    """FWHM (a.u. of angular frequency) of each line of *own_label*: Γ_own + Γ_other.

    A state missing from *rates* that lies above contributes at least the line's own A (from f);
    one that lies below contributes nothing (as for the ground state)."""
    own = state_rate(own_label, trans, rates)
    out = np.empty(len(trans))
    for i, t in enumerate(trans):
        other = _decay_rate(t.get("other_label", ""), rates)
        if other is None and t.get("sign", 1) > 0 and t.get("source") not in ("core", "continuum"):
            other = _line_A(t, own_label)
        out[i] = (own + (other or 0.0)) * AU_TIME_S
    return out


def alpha_imag(omega_au_arr, trans: list, widths_au: np.ndarray) -> np.ndarray:
    """Im α(ω) (a.u.) from the bound lines with their widths; core and continuum terms carry none."""
    om = np.atleast_1d(np.asarray(omega_au_arr, dtype=float))
    keep = np.array([t.get("source") not in ("core", "continuum") for t in trans], dtype=bool)
    if not keep.any():
        return np.zeros_like(om)
    dE = np.abs(np.array([t["delta_E_au"] for t in trans]))[keep]
    f = np.abs(np.array([t["fosc"] for t in trans]))[keep]
    g = np.asarray(widths_au)[keep]
    w = om[:, None]
    return (f * w * g / ((dE ** 2 - w ** 2) ** 2 + (w * g) ** 2)).sum(axis=1)


def scatter_per_mK(omega_au_arr, trans: list, widths_au: np.ndarray, re_alpha) -> np.ndarray:
    """Photons scattered per second by an atom in this state, in a 1 mK deep trap at ω."""
    im = alpha_imag(omega_au_arr, trans, widths_au)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2.0 * im / np.abs(np.asarray(re_alpha, dtype=float)) * MK_OVER_HBAR_S


class TrapScattering:
    """Photon scattering by the trap light at a magic wavelength.

    ground: the ground state's photons/s in a 1 mK deep trap. heating_time: how long photon recoil takes to heat
    atoms out of the trap, t = U / (k_B dT/dt) with dT/dt = (2/3) (E_rec/k_B) Γ_sc in a 3D harmonic trap (Grimm
    et al. 2000, Eq. 24); Γ_sc ∝ U, so t = 3ħ |Re α| / (4 E_rec Im α) is the same at any depth. excited_per_decay:
    trap photons the excited state absorbs per natural decay (the trap light pumping it to higher levels)."""

    def __init__(self, trans_g: list, label_g: str, trans_e: list, label_e: str, rates: dict[str, float],
                 mass_amu: float | None = None):
        self.tg, self.te = trans_g, trans_e
        self.wg = line_widths_au(trans_g, label_g, rates)
        self.we = line_widths_au(trans_e, label_e, rates)
        self.gamma_e = state_rate(label_e, trans_e, rates)
        self.mass_kg = (mass_amu or 0.0) * AMU_KG

    def ground(self, omega_au, re_alpha) -> np.ndarray:
        return scatter_per_mK(omega_au, self.tg, self.wg, re_alpha)

    def heating_time(self, omega_au, re_alpha) -> np.ndarray:
        """Seconds for photon recoil to heat ground-state atoms out of the trap (any depth); NaN without a mass."""
        om = np.atleast_1d(np.asarray(omega_au, dtype=float))
        if self.mass_kg <= 0:
            return np.full_like(om, np.nan)
        k = om / AU_TIME_S / C_SI                                  # photon wavenumber (1/m)
        e_rec = (HBAR_SI * k) ** 2 / (2.0 * self.mass_kg)
        r = self.ground(om, re_alpha)                              # photons/s at U = 1 mK
        with np.errstate(divide="ignore", invalid="ignore"):
            return 3.0 * (KB_SI * 1e-3) / (2.0 * e_rec * r)

    def excited_per_decay(self, omega_au, re_alpha) -> np.ndarray:
        r = scatter_per_mK(omega_au, self.te, self.we, re_alpha)
        return r / self.gamma_e if self.gamma_e > 0 else np.full_like(r, np.nan)


# ============================================================================
# AC STARK / TRAP (derived)
# ============================================================================
# U = -(2*pi*a0^3/c) * alpha_au * I   [J], I in W/m^2
# (Grimm et al., Adv. At. Mol. Opt. Phys. 42, 95 (2000))

NM_TO_HARTREE = NM_TO_AU_OMEGA  # alias used in older plot code
U_PREFACTOR = 2.0 * math.pi * A0_SI**3 / C_SI


def U_joules(alpha_au, I_Wm2):
    """AC Stark shift / trap depth in Joules. Positive alpha -> negative U
    (attractive trap, red-detuned); negative alpha -> positive U (repulsive,
    blue-detuned)."""
    return -U_PREFACTOR * alpha_au * I_Wm2

def U_to_uK(U_J):
    return U_J / KB_SI * 1e6

def U_to_kHz_h(U_J):
    """U/h in kHz — the shift expressed as a frequency."""
    return U_J / H_SI / 1e3

def alpha_to_uK_factor(I_kWcm2):
    """uK per unit alpha_au, at the given intensity. U_uK = alpha_au * this."""
    I_Wm2 = I_kWcm2 * 1e3 / 1e-4
    return -U_PREFACTOR * I_Wm2 / KB_SI * 1e6

def kWcm2_to_Wm2(I_kWcm2):
    return I_kWcm2 * 1e3 / 1e-4

def trap_frequencies_Hz(U0_J, waist_um, wl_nm, mass_amu):
    """
    Radial and axial trap frequencies for a single-beam Gaussian tweezer,
    harmonic approximation near the focus. U0_J must be the (possibly signed)
    trap depth; only its magnitude is used.
    """
    w0 = waist_um * 1e-6           # m
    wl = wl_nm * 1e-9              # m
    m  = mass_amu * AMU_KG
    zR = math.pi * w0**2 / wl      # Rayleigh range, m
    U0 = abs(U0_J)
    omega_r = math.sqrt(4.0 * U0 / (m * w0**2))
    omega_z = math.sqrt(2.0 * U0 / (m * zR**2))
    return omega_r / (2 * math.pi), omega_z / (2 * math.pi), zR
