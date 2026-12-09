"""Hyperfine structure of the Rydberg states of the odd isotopes of the two-valence atoms (25Mg, 43Ca, 87Sr,
135Ba, 137Ba).

In an <core> ns n l Rydberg state the hyperfine interaction is that of the inner s electron with the nucleus,
V = a_s I·s1, with a_s the ion's ground-state constant; the Rydberg electron's own share falls as n*⁻³ and is
left out (a few MHz at n ~ 10).  V does not keep S or J: it mixes the singlet and triplet levels of the same l
(1L_l, 3L_(l-1,l,l+1)), and, through the overlap of their radial functions, those of neighbouring n.  Once the
fine-structure splitting falls to the size of a_s (Ca 4snf from n ~ 15, Sr 5sns near n ~ 100) the levels
regroup by the ion's hyperfine level F_c = I ± 1/2, and the singlet takes triplet character.  Model and
notation as in Müller, Bushaw, Nörtershäuser & Wendt, EPJ D 12, 33 (2000) (43Ca 4snp, 4snf) and Ding et al.,
PRA 98, 042505 (2018) (87Sr 5sns, 5snd):

    H = H0 + a_s I·s1,   <a; F| I·s1 |b; F> = Σ_SS' c_aS c_bS' <(s1 s2)S l J_a, I; F| I·s1 |(s1 s2)S' l J_b, I; F> O_ab

H0: the levels of the even isotope (Qali's NIST / quantum-defect / MQDT energies); c_aS: the amplitude of the
<core>ns n l channel of spin S in level a (MQDT where Qali has a model: Sr, Ca and Ba singlet-triplet mixing;
otherwise 1 for its own S; the perturber channels' share is left out, their core is not an s electron);
O_ab: the overlap of the Rydberg radial functions (Coulomb, at n*_a and n*_b), 1 for a = b.  Each F is a
separate block (no field).  Isotope shifts are left out: energies are relative to the even isotope's levels.

Ion ground-state constants a_s (A of the ion's ns 2S1/2), MHz:
  25Mg+  -596.254250981  Brewer et al., PRA 100, 013409 (2019) (ΔW = 3|A|)
  43Ca+  -806.40207160   Arbes et al., Z. Phys. D 31, 27 (1994)
  87Sr+  -1000.473673    Sunaoshi et al., Hyperfine Interact. 78, 241 (1993)
  135Ba+ 3591.670117     Blatt & Werth, J. Phys. Colloq. 42, C8-339 (1981) (Δν/2)
  137Ba+ 4018.870834     the same
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from qali.physics.atomic_structure.angular import sixj2
from qali.physics.rydberg_two import TwoElectronSeries, term_letter

CM_MHZ = 29979.2458                      # MHz per cm-1
DN_MAX = 2                               # levels further apart in n are not coupled (overlap ~0.03, shift < 1 MHz)

# isotope: (element, 2I, a_s in MHz, source)
ION_HFS: dict[str, tuple[str, int, float, str]] = {
    "25Mg": ("Mg", 5, -596.254250981, "Brewer et al., PRA 100, 013409 (2019)"),
    "43Ca": ("Ca", 7, -806.40207160, "Arbes et al., Z. Phys. D 31, 27 (1994)"),
    "87Sr": ("Sr", 9, -1000.473673, "Sunaoshi et al., Hyperfine Interact. 78, 241 (1993)"),
    "135Ba": ("Ba", 3, 3591.670117175, "Blatt & Werth, J. Phys. Colloq. 42, C8-339 (1981)"),
    "137Ba": ("Ba", 3, 4018.870833845, "Blatt & Werth, J. Phys. Colloq. 42, C8-339 (1981)"),
}


# Singlet-triplet angle β of the J = l levels where Qali's model treats the spins apart (rad): the singlet is
# cos β |1L_l> + sin β |3L_l>, the triplet -sin β |1L_l> + cos β |3L_l>.  Constant in n (spin-orbit and exchange
# both scale as n*^-3).  {(element, l): (β, source)}
ST_ANGLE: dict[tuple[str, int], tuple[float, str]] = {
    ("Ca", 1): (0.0219, "fitted to A(43Ca 4snp 1P1) = 11.3-13.6 MHz, n = 15-25 (Müller et al. 2000, table 1): "
                        "pure LS gives 0; within ±1 MHz"),
    ("Ca", 3): (-0.0138, "Müller et al. 2000: c1 = 0.665(3) for 4snf (pure LS 0.655), i.e. A(1F3) = -3.2 MHz; "
                         "±0.004"),
}


def isotopes_of(element: str) -> list[str]:
    return [k for k, v in ION_HFS.items() if v[0] == element]


def _phase(x2: int) -> int:
    """(-1)^(x2/2) for an even doubled exponent."""
    return -1 if (x2 // 2) % 2 else 1


def reduced_s1(S: int, Sp: int) -> float:
    """<(s1 s2) S || s1 || (s1 s2) S'> (s1 = s2 = 1/2)."""
    return (_phase(1 + 1 + 2 * Sp + 2) * math.sqrt((2 * S + 1) * (2 * Sp + 1))
            * sixj2(1, 2 * S, 1, 2 * Sp, 1, 2) * math.sqrt(1.5))


def reduced_s1_J(S: int, l: int, J: int, Sp: int, Jp: int) -> float:
    """<(S l) J || s1 || (S' l) J'>: s1 acts on the spin part (Edmonds 7.1.7)."""
    return (_phase(2 * S + 2 * l + 2 * Jp + 2) * math.sqrt((2 * J + 1) * (2 * Jp + 1))
            * sixj2(2 * S, 2 * J, 2 * l, 2 * Jp, 2 * Sp, 2) * reduced_s1(S, Sp))


@cache
def angular(S: int, l: int, J: int, Sp: int, Jp: int, I2: int, F2: int) -> float:
    """<(s1 s2)S l J, I; F | I·s1 | (s1 s2)S' l J', I; F> (Edmonds 7.1.6), I and F doubled."""
    if not (abs(2 * J - I2) <= F2 <= 2 * J + I2 and abs(2 * Jp - I2) <= F2 <= 2 * Jp + I2):
        return 0.0
    i = I2 / 2.0
    red_I = math.sqrt(i * (i + 1) * (2 * i + 1))
    return (_phase(2 * Jp + I2 + F2) * sixj2(F2, I2, 2 * Jp, 2, 2 * J, I2)
            * reduced_s1_J(S, l, J, Sp, Jp) * red_I)


def overlap(nu_a: float, nu_b: float) -> float:
    """<n*_a l | n*_b l> of two Coulomb functions of the same l (energy-normalised to the outer region; the
    usual closed form, e.g. Ding et al. eq. 12): 2 √(ν_a ν_b) / (ν_a + ν_b) · sin π(ν_a - ν_b) / π(ν_a - ν_b),
    with the sign convention that makes it 1 at ν_a = ν_b and positive for |ν_a - ν_b| < 1."""
    d = nu_a - nu_b
    s = 1.0 if abs(d) < 1e-12 else math.sin(math.pi * d) / (math.pi * d)
    return 2.0 * math.sqrt(nu_a * nu_b) / (nu_a + nu_b) * s


@dataclass(frozen=True)
class BasisLevel:
    n: int
    term: str
    S: int
    J: int
    label: str
    energy_cm: float
    n_star: float
    comps: tuple[tuple[int, float], ...]      # (S, amplitude of the <core>ns n l channel of that spin)


@dataclass(frozen=True)
class HfsState:
    F2: int                                   # 2F
    energy_cm: float
    parent: int                               # index into the basis of the largest weight
    shift_MHz: float                          # energy - parent's energy (even isotope)
    weights: np.ndarray                       # squared amplitudes over the basis


def basis(series: TwoElectronSeries, l: int, n_lo: int, n_hi: int) -> list[BasisLevel]:
    """Every LS level of this l (both spins, all J) with n_lo <= n <= n_hi that Qali has, with its spin
    components (MQDT where there is a model, else its own S with amplitude 1)."""
    out: list[BasisLevel] = []
    L = term_letter(l)
    for term in [f"{2 * S + 1}{L}{J}" for S in (0, 1) for J in range(abs(l - S), l + S + 1)]:
        model = series.mqdt_model(term)
        if model is not None:                     # solve each model once for the whole range
            series.model_states(model, max(30, n_hi + 2))
    for S in (0, 1):
        for J in range(abs(l - S), l + S + 1):
            term = f"{2 * S + 1}{L}{J}"
            for n in range(max(n_lo, series.n_lowest(l, term)), n_hi + 1):
                lv = series.level(n, l, term)
                if lv is None or lv.binding_cm <= 0:
                    continue
                c = series.mqdt_comps(n, term, lv.energy_cm)
                comps = spin_comps(series.species, l, S, J, tuple(c[0]) if c is not None else ((S, 1.0),))
                out.append(BasisLevel(n, term, S, J, lv.label, lv.energy_cm, lv.n_star, comps))
    return out


def spin_comps(species: str, l: int, S: int, J: int, comps: tuple[tuple[int, float], ...]
               ) -> tuple[tuple[int, float], ...]:
    """A level's spin components with the singlet-triplet angle of ``ST_ANGLE`` applied, where Qali's model
    keeps the J = l level to one spin."""
    beta = ST_ANGLE.get((species, l))
    if beta is None or J != l or len({sp for sp, _a in comps}) != 1 or S not in dict(comps):
        return comps
    amp = dict(comps)[S]
    cb, sb = math.cos(beta[0]), math.sin(beta[0])
    return ((0, amp * cb), (1, amp * sb)) if S == 0 else ((0, -amp * sb), (1, amp * cb))


def hamiltonian(levels: list[BasisLevel], l: int, I2: int, a_MHz: float, F2: int,
                ref_cm: float) -> tuple[list[int], np.ndarray]:
    """The block of total angular momentum F (doubled): the indices of the levels it holds and H in MHz,
    relative to ref_cm."""
    idx = [i for i, b in enumerate(levels) if abs(2 * b.J - I2) <= F2 <= 2 * b.J + I2]
    N = len(idx)
    H = np.zeros((N, N))
    for p, i in enumerate(idx):
        a = levels[i]
        H[p, p] = (a.energy_cm - ref_cm) * CM_MHZ
        for q in range(p, N):
            b = levels[idx[q]]
            if abs(a.n - b.n) > DN_MAX:
                continue
            v = 0.0
            for S, ca in a.comps:
                for Sp, cb in b.comps:
                    v += ca * cb * angular(S, l, a.J, Sp, b.J, I2, F2)
            if v == 0.0:
                continue
            v *= a_MHz * overlap(a.n_star, b.n_star)
            H[p, q] += v
            if q != p:
                H[q, p] += v
    return idx, H


def hfs_states(series: TwoElectronSeries, l: int, n_lo: int, n_hi: int, isotope: str
               ) -> tuple[list[BasisLevel], list[HfsState]]:
    """The hyperfine states of the l levels with n_lo <= n <= n_hi of an odd isotope (all F), lowest first.
    Levels near the edges of the range miss their neighbours outside it: take a margin of a few n."""
    el, I2, a_MHz, _src = ION_HFS[isotope]
    if el != series.species:
        raise ValueError(f"{isotope} is not an isotope of {series.species}")
    levels = basis(series, l, n_lo, n_hi)
    if not levels:
        return levels, []
    ref = min(b.energy_cm for b in levels)
    states: list[HfsState] = []
    Fs = sorted({F2 for b in levels for F2 in range(abs(2 * b.J - I2), 2 * b.J + I2 + 1, 2)})
    for F2 in Fs:
        idx, H = hamiltonian(levels, l, I2, a_MHz, F2, ref)
        if not idx:
            continue
        w, v = np.linalg.eigh(H)
        for k in range(len(idx)):
            wt = np.zeros(len(levels))
            wt[idx] = v[:, k] ** 2
            par = int(np.argmax(wt))
            e = ref + w[k] / CM_MHZ
            states.append(HfsState(F2, e, par, (e - levels[par].energy_cm) * CM_MHZ, wt))
    states.sort(key=lambda s: s.energy_cm)
    return levels, states
