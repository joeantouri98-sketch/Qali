"""Rydberg series of two-valence atoms (Mg, Ca, Sr, Ba): the singly excited core-ns + nl levels in LS coupling.

Each series (2S+1)L_J of the configuration <core> nl (Mg 3s, Ca 4s, Sr 5s, Ba 6s nl) has the modified Ritz
quantum defect

    δ(n) = δ0 + δ2/(n - δ0)² + δ4/(n - δ0)⁴ + δ6/(n - δ0)⁶   [+ α / ((n - δ0)⁻² - ε_p)],

(the bracket: a bound perturber at ε_p = (E_I - E_p)/R, Gentile et al.'s eq. 6, Ca 3D1 and 3D2 only)
fitted over n_min..n_max, and E(n) = E_I - R / (n - δ)² with the ionization energy E_I and the scaled
Rydberg constant R the fit was made with (they belong together). Where each level comes from:

  1. n below the series' fitted range: the NIST level, or no level when NIST does not list it (the low
     members are perturbed by doubly excited configurations, which a smooth δ(n) cannot follow; Sr
     5snd 3D at n = 12-16 is 20-300 cm-1 from its fit);
  2. otherwise the Ritz formula; above n_max it is an extrapolation and marked so;
  3. a series with no fit: NIST levels only;
  4. l >= 4: δ = 0 (as ARC; the core-polarisation shift is below the precision of the fits).
  Sr levels below their fits with no NIST level come from the MQDT models of ``qali.physics.mqdt``
  (source "MQDT"; 3D2 and 3D1 n = 21-27, 3D3 n = 9-11), inside each model's fitted range only; the
  models also give each state's channel composition.  Ba: the same, but up to the fit (source "MQDT,
  extrapolated" above the model's data), as the Ba fits come from those models.

The levels are pure LS states: the fits already reproduce the measured (perturbed, singlet-triplet
mixed) energies; the mixing itself matters for dipole matrix elements, not for these energies.

Sources (the values of ARC 3.0, Robertson et al., CPC 261, 107814 (2021), for Strontium88 and Calcium40):
  Sr: E_I, R and the triplet series: Couturier et al., PRA 99, 022503 (2019); singlet S, P, D, F: Brienza
      et al., PRA 108, 022815 (2023) (microwave intervals at n = 50-73 to ~5 kHz, fitted together with the
      earlier term values; ARC's fits before them were 0.007 off in the 1P1 defect at n = 50, 0.4 GHz).  Their
      fits run from where they meet NIST: 1S0 from n = 13 (within 0.003 cm-1 of NIST n = 13-20), 1P1 from
      17 (0.03 cm-1; below it the 4d5p perturber), 1D2 from 20, 1F3 from 10 (NIST's 1F3 at n = 15-20 lies
      0.04-0.065 cm-1 below both Brienza's fit and Vaillant's 2024 MQDT model, which agree within 0.015);
      3P0: Esherick, Wynne & Armstrong, Opt. Lett. 1, 19 (1977); 3D1,3: Beigang & Schmidt,
      Phys. Scr. 27, 172 (1983); triplet F: Sansonetti & Nave, JPCRD 39, 033103 (2010) levels.
      No triplet 5snp data above n ~ 22 is known (Robicheaux 2019's "biggest need"); 3P2 is ARC's fit over
      n = 19-41, extrapolated above.
  Ca: E_I: Zelener et al., JETP Lett. 110, 761 (2019); R: Miyabe et al., JPSJ 75, 034302 (2006);
      series: Gentile, Hughey, Kleppner & Ducas, PRA 42, 440 (1990), tables II (1S0, 3S1, 1P1, 3P1,
      3D1, 3D2; measured n = 22-55, "agree with optical data for n >= 12"); Armstrong, Wynne & Esherick
      (1979) (3P2); Beigang et al., Phys. Scr. 26, 183 (1982).  Taken from the paper itself: ARC has
      1P1 δ2 = -0.324 for Gentile's -3.240869 (0.3 cm-1 at n = 21, 2.5 at n = 14) and leaves out the
      3d5s perturber term of 3D1 and 3D2 (Gentile's eq. 6, ``alpha`` and ``eps_p`` here; 0.5 cm-1 rms
      for 3D2 over n = 22-55, several cm-1 below); Vaillant et al., J. Phys. B 45, 135004 (2012), table
      II, has the perturber terms but 1P1 δ2 = -0.114 and 1S0 δ2 = -3.96.  With the paper's
      constants 1P1 and 3D2 are within 0.08 cm-1 rms of NIST over n = 22-55, and 1P1, 3D1 and 3D2
      within 0.2 down to n = 13-14; 3D1 starts at n = 21 (NIST ends at 20), 3D2 and 1P1 at 22 (the
      measured range), and 3P1 at n = 15 (NIST ends at 14; within 0.17 cm-1 of it at n = 10-14).
      3P0: no measured levels above n = 8 (Armstrong, Wynne & Esherick resolve J = 0 only there; their
      table VIII has no Ca 3P0 model), so it is built from 3P1 and 3P2 with the fine-structure interval
      ratio (3P2 - 3P1)/(3P1 - 3P0) = 2.07 they measured (NIST n = 6-8: 2.04-2.18): the Ritz fit to
      E(3P1) - [E(3P2) - E(3P1)]/2.07 over n = 12-60, both from the fits above (within 5e-4 cm-1).
      δ0 = 1.9694 agrees with the 1.97 of Esherick, Wynne & Armstrong (1977); a ratio of 2.0 or 2.17
      moves the levels by under 0.005 cm-1 at n = 15. n = 9-11 (below the fit, no NIST level): the same
      ratio applied to the NIST 3P1 and 3P2 levels (``interval_ratio``; ±0.05 cm-1 at n = 9).
      1D2: strongly perturbed (3d², 3d5s, 4p²), no Ritz form (Gentile, Vaillant), so NIST only, to
      n = 62; Gentile's table III defects (n = 25-55) are within 0.15 cm-1 of those levels.  Above
      n = 62 a further perturbation near n = 63 (3d² 1G4; Bhatia, Connerade & Makdisi, J. Phys. B 23,
      3475 (1990)) rules out extrapolating.
      4snd 1D2/3D2 singlet-triplet mixing and the 3d5s/3d²/4p² perturbers: the six-channel MQDT model
      ``qali.physics.mqdt.CA_J2_EVEN`` (Armstrong, Esherick & Wynne 1977, joined by one singlet-triplet
      coupling fitted to the 22(4) % triplet of 4s15d 1D2 of Weber, Lawrenz & Niemax 1986).  The mixing is
      localised at the n = 15 crossing (1.7 / 24 / 1.5 % at n = 14 / 15 / 16; Weber: 1-2 % at 14 and 16) and
      gives compositions only: the energies stay NIST's.
      3D3: Beigang et al. (1982) resolve 3D1,2,3 to n = 20 (the NIST levels, ±0.15 cm-1) and give one
      line per n above.  Fitted here (``tools/fit_ca_3d3_3f.py``) in Gentile's form with the 3d5s 3D3
      perturber, to NIST n = 10-20 and the high-n limit from Gentile's 3D1/3D2 with the Landé interval
      rule; Beigang's n = 21-60 lines agree within ±0.15.  From n = 21.
      1F3: the fit (Vaillant et al. 2012) from n = 15: within 0.005 cm-1 of Müller et al.'s levels (below) for
      n = 15-40, where NIST's n = 15-19 are 0.02-0.04 off (it matters for the 43Ca hyperfine mixing).
      3F2, 3F3, 3F4: Müller, Bushaw, Nörtershäuser & Wendt, EPJ D 12, 33 (2000), table 3 (1F3 levels to
      n = 40, 3F - 1F3 splittings for n = 13-30) with NIST n = 6-11; within 0.007 cm-1 of their levels.
      From n = 12 (NIST's n = 12-13 3F3/3F4 are 0.24-0.30 cm-1 low).  Their c1 = 0.665(3) against 0.655
      for pure LS: singlet-triplet admixture ~2e-4, so the F series stay pure LS (40Ca).
  Mg: E_I, R and the singlet series: Rafiq, Kalyar & Baig, J. Phys. B 40, 3181 (2007) (1S0 their Ritz
      fit, n = 8-24, used from n = 11: their n = 8-10 lie 0.2-0.5 cm-1 below NIST, kept below; 1P1, 1D2,
      1F3 their constant defects, 0.1-0.3 cm-1 rms against NIST); triplets: fitted here to the NIST levels
      (3S1, 3D n = 5-14, 3P n = 5-9, 3F n = 5-15; rms 0.005-0.13 cm-1), extrapolated above.
  Ba: E_I (42034.90) and R of NIST and 138Ba; every S, P, D and F series (1S0, 3S1, 1P1, 3P0,1,2, 1D2,
      3D1,2,3, 3F2, 1F3, 3F3, 3F4): modified Ritz defects fitted here to the bound states of the MQDT
      models of ``qali.physics.mqdt`` (Aymar et al. 1978, Aymar & Robaux 1979, Armstrong, Wynne &
      Esherick 1979, Aymar & Camus 1983, Post et al. 1985) from above the last perturber (n = 26-45) to
      n = 110, within 0.007 cm-1; n_max is the top of the measured data, so n_max < n_min means the fit
      lies wholly above it.  Below the fit: NIST to n = 25, then the MQDT states.  1G4: Armstrong et al.'s
      one-channel defect 0.058; 3G: the median NIST defect.  1F3 and 3F3 at n = 8-9 (below Post's model)
      have no level.
  Ca 3P2 differs from ARC's range, checked against the NIST levels: ARC lists it for n = 8-18, but
  the formula is 66 cm-1 from NIST at n = 8 and within 0.1 cm-1 only from n = 12 (to n = 60), so
  n_min = 12, n_max = 60. Every other series is within 0.3 cm-1 of NIST over its range.
Editable in Preferences > Tables and variables.

Engine contract: inputs as arguments; no files read here (the caller passes the NIST levels).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from qali.core import user_tables as _user_tables

L_LETTERS = "spdfghiklmnoqrtuvwxyz"            # spectroscopic letters (no j, p after s, ...)
TERM_LETTERS = L_LETTERS.upper()


def l_letter(l: int) -> str:
    """'s', 'p', ... ; past the alphabet (l > 20, high-l manifold states only) '[l=25]'."""
    return L_LETTERS[l] if l < len(L_LETTERS) else f"[l={l}]"


def term_letter(L: int) -> str:
    return TERM_LETTERS[L] if L < len(TERM_LETTERS) else f"[L={L}]"

# ARC 3.0's Sr singlet fits, which Brienza et al. (2023) replaced in the table below: kept to compare with ARC.
ARC_SR_SINGLETS: dict[str, dict] = {
    "1S0": {"d0": 3.269123, "d2": -0.177769, "d4": 3.4619, "n_min": 14, "n_max": 34},
    "1P1": {"d0": 2.72415, "d2": -3.390, "d4": -220.0, "n_min": 10, "n_max": 29},
    "1D2": {"d0": 2.384667, "d2": -42.03053, "d4": -619.0, "n_min": 20, "n_max": 50},
    "1F3": {"d0": 0.090886, "d2": -2.4425, "d4": 61.896, "n_min": 10, "n_max": 28}}
# The singly ionized core's valence shell: the Rydberg levels are <core> nl.
CORE = {"Sr": "5s", "Ca": "4s", "Mg": "3s", "Ba": "6s"}
CA_MIN_SHARE = 1e-3                 # Ca: a 4snd 1D2 level with less triplet than this counts as pure LS
# {species: {mass_amu, ionization_cm, rydberg_cm, "<2S+1><L><J>": {d0, d2, d4, d6, n_min, n_max}}}
TWO_ELECTRON_DEFECTS: dict[str, dict] = {
    "Sr": {"mass_amu": 87.905612, "ionization_cm": 45932.2002, "rydberg_cm": 109736.631,
           "1S0": {"d0": 3.2688559, "d2": -0.0879, "d4": -3.36, "n_min": 13, "n_max": 62},
           "1P1": {"d0": 2.7314851, "d2": -5.1501, "d4": -140.0, "n_min": 17, "n_max": 65},
           "1D2": {"d0": 2.3821857, "d2": -40.5009, "d4": -878.6, "n_min": 20, "n_max": 63},
           "1F3": {"d0": 0.0873868, "d2": -1.5446, "d4": 7.56, "n_min": 10, "n_max": 73},
           "3S1": {"d0": 3.3707725, "d2": 0.41979, "d4": -0.421377, "n_min": 15, "n_max": 50},
           "3P0": {"d0": 2.88673, "d2": 0.433745, "d4": -1.800, "n_min": 8, "n_max": 15},
           "3P1": {"d0": 2.88265, "d2": 0.39398, "d4": -1.1199, "n_min": 8, "n_max": 21},
           "3P2": {"d0": 2.88163, "d2": -2.462, "d4": 145.18, "n_min": 19, "n_max": 41},
           "3D1": {"d0": 2.675236, "d2": -13.23217, "d4": -4418.0, "n_min": 28, "n_max": 50},
           "3D2": {"d0": 2.661488, "d2": -16.8524, "d4": -6629.26, "n_min": 28, "n_max": 50},
           "3D3": {"d0": 2.655, "d2": -65.317, "d4": -13576.7, "n_min": 20, "n_max": 37},
           "3F2": {"d0": 0.120588, "d2": -2.1847, "d4": 102.98, "n_min": 10, "n_max": 24},
           "3F3": {"d0": 0.11899, "d2": -2.0446, "d4": 103.26, "n_min": 10, "n_max": 24},
           "3F4": {"d0": 0.12000, "d2": -2.37716, "d4": 118.97, "n_min": 10, "n_max": 28}},
    "Ca": {"mass_amu": 39.962591, "ionization_cm": 49305.91966, "rydberg_cm": 109735.81037,
           "1S0": {"d0": 2.33793, "d2": -0.1142, "n_min": 22, "n_max": 55},
           "1P1": {"d0": 1.88558437, "d2": -3.240869, "d4": -23.75, "n_min": 22, "n_max": 55},
           "1F3": {"d0": 0.09864, "d2": -1.29, "d4": 36.0, "n_min": 15, "n_max": 150},
           "3S1": {"d0": 2.440956, "d2": 0.35, "n_min": 22, "n_max": 55},
           "3P0": {"d0": 1.969445, "d2": -0.8672, "d4": 76.92, "n_min": 12, "n_max": 55, "interval_ratio": 2.07},
           "3P1": {"d0": 1.96470945, "d2": 0.227641, "n_min": 15, "n_max": 55},
           "3P2": {"d0": 1.9549, "d2": 2.5, "d4": -160.0, "n_min": 12, "n_max": 60},
           "3D1": {"d0": 0.88334394, "d2": -0.024534, "alpha": 8.5118398e-4, "eps_p": 0.01685410,
                   "n_min": 21, "n_max": 55},
           "3D2": {"d0": 0.88585026, "d2": 0.126493, "alpha": 9.0754531e-4, "eps_p": 0.01676700,
                   "n_min": 22, "n_max": 55},
           "3D3": {"d0": 0.8733017, "d2": -1.391767, "alpha": 7.1604953e-4, "eps_p": 0.0166765,
                   "n_min": 21, "n_max": 60},
           "3F2": {"d0": 0.1016949, "d2": -0.525356, "d4": 3.57182, "n_min": 12, "n_max": 30},
           "3F3": {"d0": 0.1014397, "d2": -0.518698, "d4": 3.49209, "n_min": 12, "n_max": 30},
           "3F4": {"d0": 0.1011263, "d2": -0.507934, "d4": 3.28341, "n_min": 12, "n_max": 30}},
    "Mg": {"mass_amu": 23.985042, "ionization_cm": 61671.04, "rydberg_cm": 109734.838,
           "1S0": {"d0": 1.527, "d2": -0.042, "n_min": 11, "n_max": 24},
           "1P1": {"d0": 1.046, "n_min": 20, "n_max": 61},
           "1D2": {"d0": 0.602, "n_min": 19, "n_max": 62},
           "1F3": {"d0": 0.049, "n_min": 14, "n_max": 66},
           "3S1": {"d0": 1.62811, "d2": 0.254976, "d4": 0.381698, "n_min": 5, "n_max": 14},
           "3P0": {"d0": 1.12668, "d2": 0.405438, "d4": 0.273028, "n_min": 5, "n_max": 9},
           "3P1": {"d0": 1.12708, "d2": 0.3757, "d4": 0.553397, "n_min": 5, "n_max": 9},
           "3P2": {"d0": 1.1278, "d2": 0.319066, "d4": 1.08508, "n_min": 5, "n_max": 9},
           "3D1": {"d0": 0.170807, "d2": -0.0581122, "d4": 0.624881, "n_min": 5, "n_max": 14},
           "3D2": {"d0": 0.170801, "d2": -0.0559411, "d4": 0.583941, "n_min": 5, "n_max": 14},
           "3D3": {"d0": 0.170813, "d2": -0.0560457, "d4": 0.588129, "n_min": 5, "n_max": 14},
           "3F2": {"d0": 0.0523715, "d2": -0.240976, "d4": 0.594534, "n_min": 5, "n_max": 15},
           "3F3": {"d0": 0.0523546, "d2": -0.238949, "d4": 0.542201, "n_min": 5, "n_max": 15},
           "3F4": {"d0": 0.0523381, "d2": -0.236966, "d4": 0.491, "n_min": 5, "n_max": 15}},
    "Ba": {"mass_amu": 137.905247, "ionization_cm": 42034.90, "rydberg_cm": 109736.87,
           "1S0": {"d0": 4.22208, "d2": -15.3254, "d4": 4182.44, "n_min": 35, "n_max": 61},
           "1P1": {"d0": 4.36138, "d2": -416.261, "n_min": 45, "n_max": 55},
           "1D2": {"d0": 2.71984, "d2": -40.18, "n_min": 35, "n_max": 81},
           "3S1": {"d0": 4.28105, "d2": -9.97085, "n_min": 45, "n_max": 37},
           "3P1": {"d0": 3.80368, "d2": 0.159185, "d4": -227.923, "n_min": 30, "n_max": 43},
           "3P0": {"d0": 3.8164, "d2": 0.108481, "n_min": 26, "n_max": 48},
           "3P2": {"d0": 3.783, "d2": -0.608196, "n_min": 35, "n_max": 48},
           "3D1": {"d0": 2.80225, "d2": -17.8565, "n_min": 45, "n_max": 38},
           "3D2": {"d0": 2.79473, "d2": -20.2194, "d4": 5845.18, "n_min": 35, "n_max": 30},
           "3D3": {"d0": 2.76753, "d2": -1.34896, "n_min": 35, "n_max": 22},
           "3F2": {"d0": 0.180605, "d2": -2.14541, "n_min": 30, "n_max": 55},
           "1F3": {"d0": 0.0646357, "d2": -30.8815, "d4": -18132.0, "n_min": 35, "n_max": 45},
           "3F3": {"d0": 0.175259, "d2": -4.86116, "n_min": 30, "n_max": 45},
           "3F4": {"d0": 0.154309, "d2": -12.0449, "n_min": 40, "n_max": 45},
           "1G4": {"d0": 0.058, "n_min": 26, "n_max": 49},
           "3G3": {"d0": 0.0518, "n_min": 26, "n_max": 25},
           "3G4": {"d0": 0.0516, "n_min": 26, "n_max": 25},
           "3G5": {"d0": 0.0493, "n_min": 26, "n_max": 25}},
}
TWO_ELECTRON_DEFECTS = _user_tables.apply("rydberg.defects_two", TWO_ELECTRON_DEFECTS)

_TERM = re.compile(r"^([13])([SPDFGHIKLMNOQRTUVWXYZ])(\d+)$")
_SHELL = re.compile(r"(\d+)([spdfghiklmnoqrtuvwxyz])(²?)")


def species_with_series() -> tuple[str, ...]:
    return tuple(TWO_ELECTRON_DEFECTS)


def parse_term(term: str) -> tuple[int, int, int]:
    """'3P1' -> (S=1, L=1, J=1)."""
    m = _TERM.match(term)
    if not m:
        raise ValueError(f"not an LS term: {term!r}")
    return (int(m.group(1)) - 1) // 2, TERM_LETTERS.index(m.group(2)), int(m.group(3))


def ritz(coef: Mapping[str, float], n: int) -> float:
    """δ(n) = d0 + d2 x + d4 x² + d6 x³, x = (n - d0)⁻², plus Gentile et al.'s perturber term
    alpha / (x - eps_p) when the series has one (PRA 42, 440 (1990), eq. 6; eps_p = (E_I - E_p)/R of the
    perturber)."""
    d0 = float(coef.get("d0", 0.0))
    x = 1.0 / (n - d0) ** 2
    d = d0 + sum(float(coef.get(f"d{2 * k}", 0.0)) * x ** k for k in range(1, 4))
    if coef.get("alpha"):
        d += float(coef["alpha"]) / (x - float(coef.get("eps_p", 0.0)))
    return d


@dataclass(frozen=True)
class Level:
    n: int
    l: int
    term: str                  # '3P1'
    label: str                 # '5s30p 3P1' (NIST's own configuration text where NIST has the level)
    energy_cm: float           # above the ground state
    binding_cm: float          # E_I - E
    n_star: float              # on the series' R
    defect: float              # n - n*
    source: str                # 'NIST' | 'quantum defect' | 'quantum defect, extrapolated' | 'interval rule' | 'hydrogenic'

    @property
    def S(self) -> int:
        return parse_term(self.term)[0]

    @property
    def J(self) -> int:
        return parse_term(self.term)[2]


def _parity(label: str) -> int:
    """0 (even) or 1 (odd): the summed l of a NIST label's electrons ('5d7d 3F3' -> 0, '4snp w 1P1' -> 1)."""
    conf = label.partition(" ")[0]
    return sum(L_LETTERS.index(l) * (2 if sq else 1) for _n, l, sq in re.findall(r"(\d+|n)([a-z])(²?)", conf)) % 2


def _shells(config: str) -> list[tuple[int, int, int]]:
    """'5s30p' -> [(5, 0, 1), (30, 1, 1)]; '5s²' -> [(5, 0, 2)] (n, l, occupation)."""
    return [(int(n), L_LETTERS.index(l), 2 if sq else 1) for n, l, sq in _SHELL.findall(config)]


class TwoElectronSeries:
    """The <core> nl Rydberg levels of one two-valence atom.

    nist   {'5s20s 1S0': excitation energy, cm-1} (the bundled NIST two-valence export, lowest of each label)
    """

    def __init__(self, species: str, nist: Mapping[str, float]):
        tab = TWO_ELECTRON_DEFECTS.get(species)
        if not tab:
            raise ValueError(f"No two-electron Rydberg series for {species} (have: {', '.join(TWO_ELECTRON_DEFECTS)}).")
        self.species = species
        self.table = tab
        self._cache: dict = {}
        self.ip_cm = float(tab["ionization_cm"])
        self.r_cm = float(tab["rydberg_cm"])
        core = _shells(CORE[species])[0]
        self.core = (core[0], core[1])
        # NIST levels of <core> + one electron: {(n, l, term): (label, energy)}
        self.nist: dict[tuple[int, int, str], tuple[str, float]] = {}
        # NIST levels of other configurations (perturbers: Ca 3d5s 1D2): {term: [(label, energy)]}
        self.perturbers: dict[str, list[tuple[str, float]]] = {}
        for label, e in nist.items():
            conf, _, term = label.partition(" ")
            if not _TERM.match(term):
                desig, _, t = term.partition(" ")      # a level NIST gives no n ('4snp w 1P1'): a perturber state
                if len(desig) == 1 and _TERM.match(t):
                    self.perturbers.setdefault(t, []).append((label, float(e)))
                continue
            sh = _shells(conf)
            if len(sh) == 1 and sh[0][2] == 2 and (sh[0][0], sh[0][1]) == self.core:
                key = (self.core[0], self.core[1], term)                # ns²: the ground state
            elif len(sh) == 2 and all(o == 1 for *_x, o in sh) and self.core in [(a, b) for a, b, _o in sh]:
                other = [(a, b) for a, b, _o in sh if (a, b) != self.core] or [self.core]
                key = (other[0][0], other[0][1], term)
            else:
                self.perturbers.setdefault(term, []).append((label, float(e)))
                continue
            if key not in self.nist or e < self.nist[key][1]:
                self.nist[key] = (label, float(e))

    def terms(self, l: int) -> list[str]:
        """The LS terms of <core> + one l electron: 1L_l and 3L_{l-1,l,l+1}."""
        L = term_letter(l)
        out = [f"1{L}{l}"] + [f"3{L}{J}" for J in (l - 1, l, l + 1) if J >= 0]
        return out

    def n_lowest(self, l: int, term: str) -> int:
        """The lowest member of the series: the NIST one, else l + 1 (above the core's own shell)."""
        ns = [n for (n, ll, t) in self.nist if ll == l and t == term and (n, ll) != self.core]
        return min(ns) if ns else max(l + 1, self.core[0] + (1 if l <= self.core[1] else 0))

    def _label(self, n: int, l: int, term: str) -> str:
        hit = self.nist.get((n, l, term))
        if hit:
            return hit[0]
        cn, cl = self.core
        return f"{cn}{L_LETTERS[cl]}{n}{l_letter(l)} {term}"

    def mqdt_model(self, term: str):
        """The MQDT model of the series of this term (``qali.physics.mqdt``; Sr and Ba), or None."""
        from qali.physics.mqdt import MODELS_BY_TERM
        return MODELS_BY_TERM.get((self.species, term))

    def _nist_names(self, states: list, model, names: dict[int, tuple[int, str]]) -> None:
        """Name each state that is a NIST member of the model's series (the nearest state of that main term,
        within a tenth of the local spacing) by that level; the walk's names stay for the rest.  (Ca 4s61d and
        62d 1D2 are 0.3-0.4 cm-1 off the model, perturbed by 3d² 1G4 near n = 63: they keep the walk's names.)"""
        l = TERM_LETTERS.index(model.terms[0][1])
        for term in model.terms:
            for n in range(1, 200):
                hit = self.nist.get((n, l, term))
                if hit is None or hit[1] >= self.ip_cm:
                    continue
                e = hit[1]
                i = min((k for k in range(len(states)) if states[k].main == term),
                        key=lambda k: abs(states[k].energy_cm - e), default=None)
                nu = math.sqrt(self.r_cm / (self.ip_cm - e))
                if i is None or abs(states[i].energy_cm - e) > 0.1 * 2 * self.r_cm / nu ** 3:
                    continue
                for k in [k for k, v in names.items() if v == (n, term) and k != i]:
                    del names[k]
                names[i] = (n, term)

    def _perturber_states(self, states: list, term: str) -> set[int]:
        """Indices of the MQDT states that are NIST levels of a perturber configuration of this term: the
        state nearest to such a level (within a tenth of the local spacing, and nearer to it than to any NIST
        member of the series).  They get no n, however much of the Rydberg channel they have (Ca 3d5s 1D2 at
        47449 cm-1 is 87 % 4snd, as in Armstrong et al.)."""
        out: set[int] = set()
        members = [e for (_n, _l, t), (_lab, e) in self.nist.items() if t == term]
        parity = (self.core[1] + TERM_LETTERS.index(term[1])) % 2
        for lab, e in self.perturbers.get(term, []):
            if not states or e >= self.ip_cm or _parity(lab) != parity:   # Ba 5d7d 3F3 is even, 6snf odd
                continue
            i = min(range(len(states)), key=lambda k: abs(states[k].energy_cm - e))
            d = abs(states[i].energy_cm - e)
            nu = math.sqrt(self.r_cm / (self.ip_cm - e))
            if d <= 0.1 * 2 * self.r_cm / nu ** 3 and all(abs(states[i].energy_cm - m) > d for m in members):
                out.add(i)
        return out

    def perturber_levels(self, term: str) -> list[tuple[str, float, tuple[tuple[int, float], ...], float]]:
        """The NIST perturber levels of a term that are states of its MQDT model (``_perturber_states``), as
        (NIST label, energy, spin components, g_J): the components are the state's Rydberg-channel amplitudes
        ((S, amplitude), as ``mqdt_comps``), so the level couples by its share of the Rydberg series (Ca
        43933 cm-1 1P1, 73 % 4snp; 3d5s 1D2 at 47449, 87 % 4snd; 4p² 1S0, 36 % 4sns).  [] without a model."""
        model = self.mqdt_model(term)
        if model is None or not self.perturbers.get(term):
            return []
        rows = self.model_states(model)
        states = [x[2] for x in rows]
        out = []
        for i in sorted(self._perturber_states(states, term)):
            st = states[i]
            if rows[i][0] is not None:
                continue
            lab = min(self.perturbers[term], key=lambda le: abs(le[1] - st.energy_cm))
            comps = tuple(((int(t[0]) - 1) // 2, float(st.ls[c])) for c, t in zip(model.main, model.terms))
            out.append((lab[0], lab[1], comps, float(st.g_J)))
        return out

    def _nist_d0(self, term: str) -> float:
        """Median δ of the NIST levels (n >= 20 where there are any) of a term with no quantum-defect fit
        (Ca 1D2), for naming MQDT states; the top levels can be perturbed (Ca 1D2 near n = 63)."""
        hits = [(n, e) for (n, _l, t), (_lab, e) in self.nist.items() if t == term and e < self.ip_cm]
        if not hits:
            return 0.0
        hi = [h for h in hits if h[0] >= 20] or hits
        return float(np.median([n - math.sqrt(self.r_cm / (self.ip_cm - e)) for n, e in hi]))

    def model_states(self, model, n_top: int = 30) -> list:
        """The bound states of one MQDT model up to n_top, as (n, term, state).  The term is the main LS
        channel with most weight; n comes from walking down each series from its top state, where
        round(ν + δ0) is safe (near the Sr n = 15/16 swap the defects move by up to 0.4, the Ba 6snp 1P1
        defect by 0.7): each next member is the state one unit of ν lower with most of the series' channel,
        so a perturber sharing that window (Ba 5d7d 1D2 at 41841 cm-1) is passed over.  States with less than
        0.3 of the Rydberg channels, and the passed-over ones, get none."""
        from qali.physics.mqdt import assign_n
        top_key = ("_top", model.name)
        n_top = max(n_top, self._cache.get(top_key, 0))
        key = ("_states", model.name, n_top)
        if key not in self._cache:
            d0 = {t: float(self.table[t]["d0"]) if t in self.table else self._nist_d0(t) for t in model.terms}
            e_lo = (model.e_min_cm or (43000.0 if model.J == 2 and len(model.main) == 2
                                       else model.ionization_cm - model.rydberg_cm / 2.5 ** 2))
            states = [model.state(e) for e in model.levels(e_lo, model.ionization_cm - model.rydberg_cm / (n_top - 1.5) ** 2)]
            names: dict[int, tuple[int, str]] = {}
            for term in model.terms:
                c = model.main[list(model.terms).index(term)]
                taken = self._perturber_states(states, term)
                idx = [i for i, st in enumerate(states) if st.rydberg_weight >= 0.3 and st.main == term
                       and i not in taken]
                if not idx:
                    continue
                n, nu = assign_n(states[idx[-1]], d0), states[idx[-1]].nu_rydberg
                names[idx[-1]] = (n, term)
                rest = idx[:-1]
                while rest:
                    # the next member lies one unit of ν lower; of the states there (a perturber may share the
                    # window) the one with most of this series' channel is the member
                    win = [i for i in rest if nu - 1.5 <= states[i].nu_rydberg < nu - 0.5]
                    n -= 1
                    if win:
                        i = max(win, key=lambda j: states[j].ls[c] ** 2)
                        names[i] = (n, term)
                        nu = states[i].nu_rydberg
                        rest = [j for j in rest if states[j].nu_rydberg < nu - 0.5]
                    else:
                        nu -= 1.0
                        rest = [j for j in rest if states[j].nu_rydberg < nu + 0.5]
            if model.names_from_nist:
                self._nist_names(states, model, names)
            self._cache[key] = [(*names.get(i, (None, None)), st) for i, st in enumerate(states)]
            self._cache[top_key] = n_top
        return self._cache[key]

    def mqdt_states(self, n_top: int = 30) -> list:
        """The J = 2 (5snd 1D2/3D2) MQDT states, as (n, term, state)."""
        model = self.mqdt_model("1D2")
        return self.model_states(model, n_top) if model is not None else []

    @property
    def has_mqdt(self) -> bool:
        return self.mqdt_model("1D2") is not None

    def mixes(self, n_lo: int, n_hi: int) -> bool:
        """Whether a basis of n_lo <= n <= n_hi holds a singlet-triplet mixed level: always for Sr and Ba; for
        Ca, whose 1D2/3D2 mixing is localised at the n = 15 series crossing, only when a 4snd 1D2 level in
        the range has CA_MIN_SHARE or more triplet."""
        if not self.has_mqdt:
            return False
        if self.species != "Ca":
            return True
        model = self.mqdt_model("1D2")
        for n in range(max(n_lo, model.fit_n[0]), min(n_hi, model.fit_n[1]) + 1):
            m = self.mqdt_mix(n, "1D2")
            if m is not None and m[1] ** 2 >= CA_MIN_SHARE * (m[0] ** 2 + m[1] ** 2):
                return True
        return False

    def mqdt_comps(self, n: int, term: str, energy_cm: float | None = None
                   ) -> tuple[tuple[tuple[int, float], ...], float] | None:
        """The spin components ((S, amplitude of the 5snl channel of that S), ...) and the Landé g_J (all
        channels) of the MQDT state of level (n, term), or None (no model).  With the level's energy the
        state is the one nearest to it (within a fifth of the local spacing), so a NIST or fitted level
        takes the composition of the state it is; the amplitudes miss the perturbers' share."""
        model = self.mqdt_model(term)
        if model is None:
            return None
        states = self.model_states(model, max(30, n + 2))
        hit = None
        if energy_cm is not None:
            nu = math.sqrt(self.r_cm / max(self.ip_cm - energy_cm, 1e-9))
            pool = [x for x in states if x[2].main == term] if model.names_from_nist else states
            near = min(pool, key=lambda x: abs(x[2].energy_cm - energy_cm), default=None)
            if near is not None and abs(near[2].energy_cm - energy_cm) <= 0.2 * 2 * self.r_cm / nu ** 3:
                hit = near[2]
        else:
            hit = next((st for nn, t, st in states if nn == n and t == term), None)
        if hit is None:
            return None
        comps = tuple(((int(t[0]) - 1) // 2, float(hit.ls[c])) for c, t in zip(model.main, model.terms))
        return comps, float(hit.g_J)

    def mqdt_mix(self, n: int, term: str, energy_cm: float | None = None) -> tuple[float, float, float] | None:
        """(a1, a3, g_J) of a 5snd (Ca: 4snd) J = 2 level: its 1D2 and 3D2 amplitudes and Landé factor, or None."""
        if term not in ("1D2", "3D2"):
            return None
        c = self.mqdt_comps(n, term, energy_cm)
        if c is None:
            return None
        amp = dict(c[0])
        return amp.get(0, 0.0), amp.get(1, 0.0), c[1]

    def _mqdt_level(self, n: int, term: str) -> Level | None:
        """The MQDT energy of level (n, term), inside the model's fitted n range (Ba: also above it, up to its
        quantum-defect fit, which comes from the same model; source 'MQDT, extrapolated')."""
        model = self.mqdt_model(term)
        if model is None or n < model.fit_n[0] or (n > model.fit_n[1] and not model.extrapolate):
            return None
        l = TERM_LETTERS.index(term[1])
        for nn, t, st in self.model_states(model, max(30, n + 2)):
            if nn == n and t == term:
                b = self.ip_cm - st.energy_cm
                ns = math.sqrt(self.r_cm / b)
                src = "MQDT" if n <= model.fit_n[1] else "MQDT, extrapolated"
                return Level(n, l, term, self._label(n, l, term), st.energy_cm, b, ns, n - ns, src)
        return None

    def level(self, n: int, l: int, term: str) -> Level | None:
        """One level, or None when it has neither a fit nor a NIST value (l <= 3)."""
        coef = self.table.get(term)
        hit = self.nist.get((n, l, term))
        if coef is not None:
            n_min, n_max = int(coef.get("n_min", 0)), int(coef.get("n_max", 10 ** 6))
            if n < n_min:                   # below the fit the low members are perturbed: measured or nothing
                if hit is not None:
                    return self._nist_level(n, l, term, hit)
                return self._mqdt_level(n, term) or self._interval_level(n, l, term, coef)
            d = ritz(coef, n)
            src = "quantum defect" if n <= n_max else "quantum defect, extrapolated"
        elif hit is not None:
            return self._nist_level(n, l, term, hit)
        elif l >= 4:
            d, src = 0.0, "hydrogenic"
        else:
            return None
        ns = n - d
        if ns <= 0:
            return None
        b = self.r_cm / ns ** 2
        return Level(n, l, term, self._label(n, l, term), self.ip_cm - b, b, ns, d, src)

    def _interval_level(self, n: int, l: int, term: str, coef: Mapping[str, float]) -> Level | None:
        """3L_(l-1) below its fit with no NIST level, from 3L_l and 3L_(l+1) at the same n by the fine-structure
        interval ratio r = (E(J+1) - E(J)) / (E(J) - E(J-1)) of the row's ``interval_ratio`` (Ca 3P0 at
        n = 9-11: 2.07, Armstrong, Wynne & Esherick 1979; NIST n = 6-8 give 2.04-2.18, i.e. ±0.05 cm-1 at
        n = 9).  None without that key or either partner level."""
        ratio = coef.get("interval_ratio")
        S, L, J = parse_term(term)
        if not ratio or S != 1 or J != L - 1:
            return None
        mid = self.level(n, l, f"3{term[1]}{J + 1}")
        top = self.level(n, l, f"3{term[1]}{J + 2}")
        if mid is None or top is None:
            return None
        e = mid.energy_cm - (top.energy_cm - mid.energy_cm) / float(ratio)
        b = self.ip_cm - e
        ns = math.sqrt(self.r_cm / b)
        return Level(n, l, term, self._label(n, l, term), e, b, ns, n - ns, "interval rule")

    def _nist_level(self, n: int, l: int, term: str, hit: tuple[str, float]) -> Level:
        b = self.ip_cm - hit[1]
        ns = math.sqrt(self.r_cm / b) if b > 0 else float("nan")
        return Level(n, l, term, hit[0], hit[1], b, ns, n - ns, "NIST")

    def series(self, term: str, n_max: int) -> list[Level]:
        l = parse_term(term)[1]
        out = []
        for n in range(self.n_lowest(l, term), n_max + 1):
            lv = self.level(n, l, term)
            if lv is not None and lv.binding_cm > 0:
                out.append(lv)
        return out

    def all_levels(self, n_max: int, l_max: int = 3) -> list[Level]:
        """Every series with data (fit or NIST) for l <= l_max, lowest first."""
        out: list[Level] = []
        for l in range(l_max + 1):
            for term in self.terms(l):
                if term in self.table or any(t == term and ll == l for (_n, ll, t) in self.nist):
                    out += self.series(term, n_max)
        return sorted(out, key=lambda lv: lv.energy_cm)

    def check_against_nist(self) -> dict[str, tuple[int, float]]:
        """Per fitted series: (levels compared, rms of formula - NIST in cm-1) over the fit range."""
        out = {}
        for term, coef in self.table.items():
            if not isinstance(coef, dict) or not _TERM.match(term):
                continue
            l = parse_term(term)[1]
            diffs = []
            for (n, ll, t), (_lab, e) in self.nist.items():
                if t != term or ll != l or not (coef.get("n_min", 0) <= n <= coef.get("n_max", 10 ** 6)):
                    continue
                ns = n - ritz(coef, n)
                diffs.append(self.ip_cm - self.r_cm / ns ** 2 - e)
            if diffs:
                out[term] = (len(diffs), math.sqrt(sum(x * x for x in diffs) / len(diffs)))
        return out
