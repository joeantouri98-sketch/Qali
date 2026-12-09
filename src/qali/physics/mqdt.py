"""Multichannel quantum defect theory (MQDT), reactance-matrix form, for two-valence Rydberg series.

A model has N channels i (an ionic core state + a Rydberg electron, with limit I_i), a real symmetric
reactance matrix K whose diagonal varies linearly with energy,

    K_ii(E) = K_ii(0) + K_ii(1) (I_s - E) / I_s                                (Vaillant et al. eq. 15)

and effective quantum numbers ν_i(E) = sqrt(R / (I_i - E)) in each channel (eq. 10).  Bound states are the
energies where

    det[ K_iα + δ_iα tan(πν_i) ] = 0                                          (eq. 14)

found here as the zeros of the pole-free det[ K cos(πν) + sin(πν) ] (each column i multiplied by
cos πν_i).  Its null vector gives the channel coefficients A_i, and the channel fractions are
Ā_i² with Ā_i = ν_i^(3/2) A_i, Σ Ā_i² = 1 (eqs. 20-22).  Channels given in jj coupling (5s1/2 nd5/2,
...) are recoupled to LS with the 9j coefficients of eq. 23 (here the fixed 2 x 2 rotations of J = 2).

The Sr J = 2 even model (5snd 1D2 and 3D2 fitted together, with the 4dns, 5pnp and 4dnd perturber
channels) has the six-channel form of C. L. Vaillant, M. P. A. Jones and R. M. Potvliege, J. Phys. B 47,
155001 (2014), addendum J. Phys. B 57, 199401 (2024) (arXiv:2403.08742, table III; I_s and the mass-corrected
R of Couturier et al. 2019), with its K(0) and K(1) refitted here (SR_J2_EVEN; the addendum's values are kept
as SR_J2_EVEN_VJP).  Why: the two 5snd channels share the 5s limit, so a rotation of one into the other
leaves the energies unchanged except through the jj-diagonal K(1) and the perturbers; fitted to energies
alone the model fixes the singlet-triplet mixing poorly.  The addendum's model gives 0.13 for the 3D2
amplitude z2 of the 5s20d 1D2 state, 0.07 at n = 25 and 0.03 above n = 50, where the 87Sr hyperfine
structure gives 0.24 and 0.18 (Güdde, Klinkmüller, West & Matthias, PRA 47, 4725 (1993), table III(b),
n = 11-25; Esherick's five-channel model, PRA 15, 1920 (1977), gives 0.22 and 0.15) and θ -> -0.14 at
n = 30-100 (Ding et al., PRA 98, 042505 (2018), their estimate; their two-electron calculation -0.16); it is
also 0.1 too large at n = 11-14 (-0.23 against -0.07 at n = 11).  The refit (block comment at SR_J2_EVEN)
gives z2 within 0.01-0.06 of Güdde et al.'s values at n = 11-25 and |z2| = 0.13 above n = 40, with the
NIST levels at n = 11-20 within 0.09 cm-1 (median 0.02; the addendum's: 0.23, median 0.008), the 4d² 3P2
perturber within 0.01 cm-1 (addendum: 0.9), and the measured quantum-defect fits within 50-140 MHz (1D2)
and 15-65 MHz (3D2) at n = 30-70 (addendum: 70-230 and 5-20).  The same singlet-triplet swap between
n = 15 and 16.  Below n = 11 the refit is not used (e_min_cm; its n = 8-9 levels are 1-4 cm-1 off): the
levels there are NIST's, without mixing (Esherick: z2 = -0.09 at n = 11).

The other Sr series are the addendum's models too (table III; channels and limits of its table I):
5sns 1S0 (with 4d5/2 nd5/2, 4d3/2 nd3/2), 5sns 3S1 (with 5pnp 3P1; set (b), fitted to Couturier et al.
2019), 5snp 1P1 and 3P0,1,2 (with 4dnp), 5snd 3D1 (with 4dns), 5snd 3D3 (with 4dns, 4dnd) and 5snf 1F3
(with 4dnp); there is no triplet F model.  Checked against NIST inside each fitted range: medians
0.001-0.1 cm-1 (5s10p 1P1: 1.8 cm-1; 5s16d 3D1: 2.4, which the authors left out).  Above their ranges
1S0, 3S1, 3P0, 3P1 and 3D1 stay within 0.2 GHz of the measured quantum-defect fits to n = 60; 1P1, 3P2
and 3D3 drift by 1.5-3 GHz at n = 30-40 (their models were fitted to n <= 15 or 29), so measured energies
are kept wherever there are any.  The perturbers' share of a Rydberg state is below 0.1 % from ν ≈ 28 in
the S, P and F series (3 % at most, 5s8p 1P1), but up to 12 % in 3D1 and 8 % in 3D3 around ν = 12-18.

Barium (Lu-Fano form, ``LuFanoModel``; see the block comment above BA_J2_EVEN), every 6snl series with
l <= 3: 6sns 1S0 (four channels; Aymar, Camus, Dieulin & Morillon, PRA 18, 2173 (1978), table III),
6snd 1D2, 3D2 (nine channels; Aymar & Robaux, J. Phys. B 12, 531 (1979), table 1(b)), 6snp 3P1, 1P1
(eight channels, energy-dependent angle; Armstrong, Wynne & Esherick, JOSA 69, 211 (1979), table XIV),
6sns 3S1 and 6snd 3D1 (seven channels; Aymar & Camus, PRA 28, 850 (1983), table I), 6snd 3D3 (seven
channels, table II), and from Post, Vassen, Hogervorst, Aymar & Robaux, J. Phys. B 18, 187 (1985):
6snp 3P0 (two channels, table 6), 6snp 3P2 with 6snf 3F2 (five channels, table 7), 6snf 1F3, 3F3 (six
channels, table 8) and 6snf 3F4 (two channels, energy-dependent angle, table 9).  Checked: with the
papers' own limits the models give their calculated energies: 1S0 within 0.01 cm-1, 1D2/3D2 0.026 (0.001
above n = 20), J = 1 odd 0.04 (5d4f perturbers 0.12), 3P0 and 3P2 0.01 for the Rydberg levels (0.15 at
the 5d8p perturbers, where three-figure parameters are the limit), 6snf 0.01-0.1; and the 1S0 channel
admixtures of Aymar et al.'s table IV within 0.002 (this checks the amplitudes and the LS projection).
Against NIST (limits moved to 42034.90) the states from n = 15 to 25 are within 0.05-0.5 cm-1, the
papers' own accuracy (Ba 6s15p 1P1: 1.2 cm-1, as in their table IV).  NIST's 6s11f and 6s12f 3F2
(Armstrong et al.) are 3 and 0.7 cm-1 from Post et al.'s remeasured values, which the model follows.

Calcium, 4snd 1D2 and 3D2 only (``CA_J2_EVEN``, Lu-Fano form with one extra K-matrix coupling): Armstrong,
Esherick & Wynne, PRA 15, 180 (1977), 1D2 with 4snd, 3dns, 3dnd, 4pnp (table IV(b)) and 3D2 with 4snd, 3dns
(table V), joined by a singlet-triplet coupling κ = K_15 and refitted (``tools/fit_ca_j2_mqdt.py``) to NIST and
the 22(4) % triplet of 4s15d 1D2 (Weber, Lawrenz & Niemax, Phys. Scr. 34, 14 (1986)).  Checked: with their
I_s and the Ca+ 3d5/2 limit (not the 62987 cm-1 of their text) their 1D2 model gives their table II to
0.01 cm-1 from n = 10.  The mixing is localised at the n = 15 crossing (1.7 / 24 / 1.5 % at n = 14 / 15 / 16;
Weber: 1-2 % at 14 and 16, not fitted).  4sns 1S0 (``CA_1S0``): Armstrong et al.'s two-channel 4sns + 4pnp
model (table III(b); it gives their table I to 0.006 cm-1 from 4s7s), refitted lightly to NIST for 4s6s and 4p²
(2.5 cm-1 off as printed).  4snd 3D1 (``CA_3D1``): their two-channel 4snd + 3dns parameters, refitted to
NIST (3-6 cm-1 off below n = 12 as printed; fitted to Camus's unpublished levels).  4snp 1P1, 3P1, 3P2
(``CA_1P1``, ``CA_3P1``, ``CA_3P2``): Armstrong, Wynne & Esherick's two-channel 4snp + 3dnp models (JOSA 69, 211
(1979), table VIII), refitted lightly to NIST; singlets and triplets separate (their 1P1-3P1 α² ~ 1e-4).  Ca's
other series (3P0, 3D3, F) have no model (pure LS).

Engine contract: inputs as arguments; no files read here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

_R35, _R25 = math.sqrt(0.6), math.sqrt(0.4)


@dataclass(frozen=True)
class MQDTModel:
    """One MQDT model: channels (jj or LS labels, limits), K(0), K(1) and the LS recoupling."""
    name: str
    J: int
    ionization_cm: float                  # I_s, the limit of the Rydberg series (reference of K(1))
    rydberg_cm: float                     # mass-corrected R
    channels: tuple[str, ...]             # as fitted (jj for the 5s nd and 4d ns pairs)
    limits_cm: tuple[float, ...]
    K0: np.ndarray                        # [N, N] symmetric
    K1: np.ndarray                        # [N] energy dependence of the diagonal
    ls_labels: tuple[str, ...]            # the LS channels after recoupling
    ls_from_jj: np.ndarray                # [N, N]: Ā(LS) = ls_from_jj @ Ā(as fitted)
    fit_n: tuple[int, int]                # n range of the Rydberg levels in the fit
    source: str = ""
    lande: tuple[float, ...] = field(default=())   # g_J of each LS channel
    main: tuple[int, ...] = (0, 1)        # LS channels of the 5snl Rydberg series (their weight names a state)
    terms: tuple[str, ...] = ("1D2", "3D2")    # the terms of those channels
    extrapolate: bool = False             # may fill levels above fit_n (Ba: its fits come from the models)
    e_min_cm: float = 0.0                 # lowest energy the model is meant for (0: the series' n = 2.5)
    names_from_nist: bool = False         # name states by their NIST level (Ca: its 1D2 defect jumps by 0.75 at 3d5s)

    def K(self, E: float) -> np.ndarray:
        return self.K0 + np.diag(self.K1 * (self.ionization_cm - E) / self.ionization_cm)

    def nu(self, E: float) -> np.ndarray:
        return np.sqrt(self.rydberg_cm / (np.asarray(self.limits_cm) - E))

    def _matrix(self, E: float) -> np.ndarray:
        v = self.nu(E)
        return self.K(E) * np.cos(np.pi * v)[None, :] + np.diag(np.sin(np.pi * v))

    def det(self, E: float) -> float:
        return float(np.linalg.det(self._matrix(E)))

    def levels(self, e_min: float, e_max: float, per_spacing: int = 400) -> list[float]:
        """Bound-state energies (cm-1 above the ground state) in [e_min, e_max], below I_s.  The step is
        a 1/per_spacing of the local Rydberg spacing 2R/ν³ of the main channel, so no pair of roots is
        missed (the closest pairs in the Sr model are 5 % of a spacing apart)."""
        e_max = min(e_max, self.ionization_cm - 1e-9)
        out: list[float] = []
        E, f0 = e_min, self.det(e_min)
        while E < e_max:
            v = math.sqrt(self.rydberg_cm / (self.ionization_cm - E))
            h = min(1.0, 2.0 * self.rydberg_cm / v ** 3 / per_spacing, e_max - E)
            if h <= 0:
                break
            f1 = self.det(E + h)
            if f0 == 0.0:
                out.append(E)
            elif f0 * f1 < 0:
                out.append(brentq(self.det, E, E + h, xtol=1e-10, rtol=1e-14))
            E, f0 = E + h, f1
        return out

    def state(self, E: float) -> MQDTState:
        """Channel composition of the bound state at E (E should be a root of det)."""
        v = self.nu(E)
        _u, s, vt = np.linalg.svd(self._matrix(E))
        A = vt[-1]
        Ab = v ** 1.5 * A
        Ab = Ab / np.linalg.norm(Ab)
        ls = self.ls_from_jj @ Ab
        mains = list(self.main)
        big = mains[int(np.argmax(np.abs(ls[mains])))]  # the 5snl LS channel with most weight fixes the sign
        if ls[big] < 0:
            Ab, ls = -Ab, -ls
        g = float(np.dot(ls ** 2, self.lande)) if self.lande else float("nan")
        return MQDTState(float(E), v, Ab, ls, g, float(s[-1] / s[0]), self)


@dataclass(frozen=True)
class MQDTState:
    energy_cm: float
    nu: np.ndarray              # ν_i in every channel
    amplitudes: np.ndarray      # Ā_i of the channels as fitted (normalised, sign: main 5snd LS part > 0)
    ls: np.ndarray              # Ā in the LS channels (model.ls_labels)
    g_J: float
    residual: float             # smallest / largest singular value (0 at an exact root)
    model: MQDTModel

    @property
    def fractions(self) -> dict[str, float]:
        return {lab: float(a * a) for lab, a in zip(self.model.ls_labels, self.ls)}

    @property
    def main(self) -> str:
        """The term of the 5snl LS channel with most weight ('1D2', '3D2', '1S0', ...)."""
        mains = list(self.model.main)
        return self.model.terms[int(np.argmax(np.abs(self.ls[mains])))]

    @property
    def rydberg_weight(self) -> float:
        """Σ Ā² over the 5snl channels: below 1 by the perturbers' share."""
        return float(np.sum(self.ls[list(self.model.main)] ** 2))

    @property
    def nu_rydberg(self) -> float:
        return float(self.nu[0])


G_S = 2.00231930436                     # the free electron's g (CODATA); g_L = 1


def lande_ls(L: int, S: int, J: int) -> float:
    """g_J of an LS channel with g_L = 1 and g_S = 2.0023 (as the Zeeman term of ``rydberg_stark.zeeman``)."""
    if J == 0:
        return 0.0
    a, b = J * (J + 1), S * (S + 1) - L * (L + 1)
    return ((a - b) + G_S * (a + b)) / (2.0 * a)


def _sym(n: int, entries) -> np.ndarray:
    K = np.zeros((n, n))
    for i, j, v in entries:
        K[i - 1, j - 1] = K[j - 1, i - 1] = v
    return K


# Sr, J = 2 even: addendum table III (K(0) and K(1) to seven figures as printed).
# jj -> LS (eq. 23, 9j coefficients for l1 = 0 or l2 = 0, J = 2):
#   5s1/2 nd5/2 = √(3/5) 1D2 - √(2/5) 3D2,   5s1/2 nd3/2 = √(2/5) 1D2 + √(3/5) 3D2
#   4d5/2 ns1/2 = √(3/5) 1D2 + √(2/5) 3D2,   4d3/2 ns1/2 = -√(2/5) 1D2 + √(3/5) 3D2
_SR_J2_RECOUPLE = np.array([
    [_R35, _R25, 0, 0, 0, 0],          # 5snd 1D2
    [-_R25, _R35, 0, 0, 0, 0],         # 5snd 3D2
    [0, 0, _R35, -_R25, 0, 0],         # 4dns 1D2
    [0, 0, _R25, _R35, 0, 0],          # 4dns 3D2
    [0, 0, 0, 0, 1, 0],                # 5pnp 1D2
    [0, 0, 0, 0, 0, 1],                # 4dnd 3P2
])

SR_J2_EVEN_VJP = MQDTModel(
    name="Sr 5snd 1,3D2 (J = 2 even), Vaillant et al.", J=2,
    ionization_cm=45932.2002, rydberg_cm=109736.631,
    channels=("5s1/2 nd5/2", "5s1/2 nd3/2", "4d5/2 ns1/2", "4d3/2 ns1/2", "5pnp 1D2", "4dnd 3P2"),
    limits_cm=(45932.2002, 45932.2002, 60768.43, 60488.09, 70048.11, 60628.26),
    K0=_sym(6, [(1, 1, -3.853883e-1), (1, 2, 2.308103e-1), (1, 3, -2.996898e-1), (1, 4, 6.248391e-1),
                (1, 5, -2.381621e-1), (1, 6, -8.944624e-2), (2, 2, -4.881877e-1), (2, 3, -6.411698e-1),
                (2, 4, 8.101262e-6), (2, 5, -4.849582e-1), (2, 6, 2.427350e-3), (3, 3, 1.136225e0),
                (3, 4, 2.078805e-1), (4, 4, 1.123831e0), (5, 5, 6.117878e-1), (6, 6, 2.205400e0)]),
    K1=np.array([-1.775326, 2.052554, 4.733804, 3.989162, 5.292869, 6.079562]),
    ls_labels=("5snd 1D2", "5snd 3D2", "4dns 1D2", "4dns 3D2", "5pnp 1D2", "4dnd 3P2"),
    ls_from_jj=_SR_J2_RECOUPLE, fit_n=(7, 30),
    source="Vaillant, Jones & Potvliege, J. Phys. B 47, 155001 (2014); addendum J. Phys. B 57, 199401 (2024)",
    lande=(lande_ls(2, 0, 2), lande_ls(2, 1, 2), lande_ls(2, 0, 2), lande_ls(2, 1, 2), lande_ls(2, 0, 2),
           lande_ls(1, 1, 2)),
)

# Sr J = 2 even as used: the addendum's six-channel form refitted (2026-12) so that it also gives the measured
# singlet-triplet mixing (see the module notes).  Fitted: the 16 K(0) and 6 K(1) entries, from the addendum's
# values, to the 5snd 1D2/3D2 levels of NIST (n = 11-20, σ 0.05 cm-1), the measured quantum-defect fits
# (1D2 n = 21-50, 3D2 n = 28-50, σ 0.01), the 3D2 levels of Güdde et al.'s table II (n = 21-25) and Esherick's
# table IV (n = 26, 27; σ 0.1), NIST's 4d² 3P2, the 3D2 amplitudes z2 of the 1D2 states that Güdde et al. fitted
# to the 87Sr hyperfine structure (table III(b), n = 11-25; σ 0.02, 0.05 at n = 15-17) and |z2| = 0.14(3) at
# n = 45 (Ding et al.'s θ), with a weak pull (0.05) towards the addendum's values.
SR_J2_EVEN = MQDTModel(
    name="Sr 5snd 1,3D2 (J = 2 even)", J=2,
    ionization_cm=45932.2002, rydberg_cm=109736.631,
    channels=("5s1/2 nd5/2", "5s1/2 nd3/2", "4d5/2 ns1/2", "4d3/2 ns1/2", "5pnp 1D2", "4dnd 3P2"),
    limits_cm=(45932.2002, 45932.2002, 60768.43, 60488.09, 70048.11, 60628.26),
    K0=_sym(6, [(1, 1, -4.1615244e-1), (1, 2, 2.5134211e-1), (1, 3, -2.7672765e-1), (1, 4, 6.0930222e-1),
                (1, 5, -2.4636850e-1), (1, 6, -8.7630250e-2), (2, 2, -4.7278644e-1), (2, 3, -6.6703548e-1),
                (2, 4, 2.3034360e-2), (2, 5, -4.6749830e-1), (2, 6, -8.8475200e-3), (3, 3, 1.1106194e0),
                (3, 4, 1.9404246e-1), (4, 4, 1.1477079e0), (5, 5, 6.1406089e-1), (6, 6, 2.2069869e0)]),
    K1=np.array([-1.7795723, 2.0531650, 4.7332796, 3.9885865, 5.2920593, 6.0795879]),
    ls_labels=("5snd 1D2", "5snd 3D2", "4dns 1D2", "4dns 3D2", "5pnp 1D2", "4dnd 3P2"),
    ls_from_jj=_SR_J2_RECOUPLE, fit_n=(11, 50), e_min_cm=44420.0,
    source="Vaillant, Jones & Potvliege's six-channel model (J. Phys. B 47, 155001 (2014); addendum 57, 199401 "
           "(2024)) refitted to the levels and to the 87Sr hyperfine mixing of Güdde et al., PRA 47, 4725 (1993) "
           "and Ding et al., PRA 98, 042505 (2018)",
    lande=(lande_ls(2, 0, 2), lande_ls(2, 1, 2), lande_ls(2, 0, 2), lande_ls(2, 1, 2), lande_ls(2, 0, 2),
           lande_ls(1, 1, 2)),
)

_SRC = "Vaillant, Jones & Potvliege, J. Phys. B 57, 199401 (2024) (addendum to J. Phys. B 47, 155001 (2014))"
_IS = 45932.2002
_SR_R = 109736.631


def _ls_model(name: str, term: str, perturbers: tuple[tuple[str, float, float], ...], K: list, K1: tuple,
              fit_n: tuple[int, int]) -> MQDTModel:
    """A model whose channels are all LS: the 5snl channel of term, then the perturbers (label, limit, g_J)."""
    from qali.physics.rydberg_two import TERM_LETTERS
    S, L, J = (int(term[0]) - 1) // 2, TERM_LETTERS.index(term[1]), int(term[2:])
    N = 1 + len(perturbers)
    l5 = "spdf"[L]
    return MQDTModel(
        name=name, J=J, ionization_cm=_IS, rydberg_cm=_SR_R,
        channels=(f"5sn{l5} {term}",) + tuple(p[0] for p in perturbers),
        limits_cm=(_IS,) + tuple(p[1] for p in perturbers),
        K0=_sym(N, K), K1=np.array(K1), ls_labels=(f"5sn{l5} {term}",) + tuple(p[0] for p in perturbers),
        ls_from_jj=np.eye(N), fit_n=fit_n, source=_SRC,
        lande=(lande_ls(L, S, J),) + tuple(p[2] for p in perturbers), main=(0,), terms=(term,))


_LIM_4D = 60628.26                       # the fine-structure averaged Sr+ 4d limit
_LIM_5P = 70048.11

SR_1S0 = MQDTModel(
    name="Sr 5sns 1S0", J=0, ionization_cm=_IS, rydberg_cm=_SR_R,
    channels=("5s1/2 ns1/2", "4d5/2 nd5/2", "4d3/2 nd3/2"), limits_cm=(_IS, 60768.43, 60488.09),
    K0=_sym(3, [(1, 1, 1.051261), (1, 2, 3.759864e-1), (1, 3, -2.365485e-2), (2, 2, -6.400925e-1),
                (2, 3, -2.063825e-4), (3, 3, 3.009087)]),
    K1=np.array([8.763911e-1, 4.042584e-1, -1.722631e1]),
    ls_labels=("5sns 1S0", "4d5/2 nd5/2", "4d3/2 nd3/2"), ls_from_jj=np.eye(3), fit_n=(7, 30), source=_SRC,
    lande=(0.0, 0.0, 0.0), main=(0,), terms=("1S0",))
# 3S1: set (b) of the addendum, fitted to Couturier et al. (2019) for n = 13-23
SR_3S1 = _ls_model("Sr 5sns 3S1", "3S1", (("5pnp 3P1", _LIM_5P, 1.5),),
                   [(1, 1, -1.039244e2), (1, 2, -1.334517e2), (2, 2, -1.680452e2)], (-2.766912e1, 5.517184e1), (7, 23))
SR_1P1 = _ls_model("Sr 5snp 1P1", "1P1", (("4dnp 1P1", _LIM_4D, 1.0),),
                   [(1, 1, 1.116809e1), (1, 2, 1.616933e1), (2, 2, 2.239617e1)], (-9.097862e-1, 4.272626), (6, 29))
SR_3P0 = _ls_model("Sr 5snp 3P0", "3P0", (("4dnp 3P0", _LIM_4D, 0.0),),
                   [(1, 1, -4.009565e-1), (1, 2, -2.220569e-1), (2, 2, -4.025180e-1)], (1.039923, -1.021696), (6, 15))
SR_3P1 = _ls_model("Sr 5snp 3P1", "3P1", (("4dnp 3P1", _LIM_4D, 1.5),),
                   [(1, 1, -4.199067e-1), (1, 2, -2.292304e-1), (2, 2, -3.526179e-1)], (1.082615, -1.304779), (6, 15))
SR_3P2 = _ls_model("Sr 5snp 3P2", "3P2", (("4dnp 3P2", _LIM_4D, 1.5),),
                   [(1, 1, -4.531133e-1), (1, 2, -2.179619e-1), (2, 2, -5.285102e-1)], (1.050866, -4.051199e-1), (6, 15))
SR_3D1 = _ls_model("Sr 5snd 3D1", "3D1", (("4dns 3D1", _LIM_4D, 0.5),),
                   [(1, 1, -7.403359e-1), (1, 2, 5.504572e-1), (2, 2, 1.461400)], (9.684681e-1, 2.777353e-1), (12, 50))
SR_3D3 = _ls_model("Sr 5snd 3D3", "3D3", (("4dns 3D3", _LIM_4D, 4 / 3), ("4dnd 3D3", _LIM_4D, 4 / 3)),
                   [(1, 1, -7.793857e-1), (1, 2, 4.360198e-1), (1, 3, 2.229788e-1), (2, 2, 1.212314),
                    (2, 3, -1.683225e-4), (3, 3, -2.238265e-1)], (1.071997, 8.514161, 5.544426), (6, 29))
SR_1F3 = _ls_model("Sr 5snf 1F3", "1F3", (("4dnp 1F3", _LIM_4D, 1.0),),
                   [(1, 1, 1.711631e-1), (1, 2, 4.505951e-1), (2, 2, -6.978294e-1)], (-3.530368e-1, -1.318505), (4, 29))

# ---------------------------------------------------------------------------------------------------------
# Lu-Fano form (barium).  The models of Aymar & Robaux (1979), Aymar & Camus (1983) and Armstrong, Wynne &
# Esherick (1979) are given as eigenquantum defects μ_α and an orthogonal U_iα (collision channel i, close-
# coupling channel α); bound states are the zeros of det[U_iα sin π(ν_i + μ_α)], which equals the K-matrix
# condition with K = U tan(πμ) Uᵀ but has no poles.  The channel amplitudes are
# Z_i ∝ ν_i^(3/2) Σ_α U_iα cos π(ν_i + μ_α) A_α (A the null vector), normalised to Σ Z_i² = 1, and the LS
# amplitudes Z_ā = Σ_i Ū_iā Z_i with the jj-LS matrix Ū (Lee & Lu, PRA 8, 1241 (1973)).
# μ_α = μ⁰_α + μ¹_α (I_s - E)/scale, where scale is R (Aymar: ε = 1/ν_6s²) or I_s (Armstrong); Armstrong's
# U = Ū V(θ) with V the product of plane rotations in the order of their indices (θ_jk in the (j, k) plane,
# some θ energy dependent the same way).  That order reproduces his table IV within 0.04 cm-1 (0.12 for a
# 5d4f perturber); the reverse order is 17 cm-1 off.  All limits are moved together so that the 6s limit is
# the NIST one, 42034.90 cm-1 (the papers' own differ by up to 0.14 cm-1, a calibration offset; the
# quantum defects, which fix the physics, are unchanged by a common shift).
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LuFanoModel(MQDTModel):
    """An MQDT model in Lu-Fano form: μ⁰, μ¹, U (or Ū and rotation angles); see the block comment above."""
    mu0: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mu1: np.ndarray = field(default_factory=lambda: np.zeros(0))
    U0: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))     # U, or Ū when rotations are given
    rotations: tuple = ()                 # ((j, k, θ, dθ), ...), 1-based, applied in this order
    mu_scale: float = 0.0                 # R (Aymar) or I_s (Armstrong)
    k_couple: tuple = ()                  # ((i, j, κ), ...), 1-based: K_ij += κ (a coupling the Lu-Fano form lacks)

    def eps(self, E: float) -> float:
        return (self.ionization_cm - E) / self.mu_scale

    def mu(self, E: float) -> np.ndarray:
        return self.mu0 + self.mu1 * self.eps(E)

    def U(self, E: float) -> np.ndarray:
        if not self.rotations:
            return self.U0
        n = self.U0.shape[0]
        V = np.eye(n)
        x = self.eps(E)
        for j, k, t0, dt in self.rotations:
            t = t0 + dt * x
            r = np.eye(n)
            c, sn = math.cos(t), math.sin(t)
            r[j - 1, j - 1] = r[k - 1, k - 1] = c
            r[j - 1, k - 1], r[k - 1, j - 1] = -sn, sn
            V = V @ r
        return self.U0 @ V

    def K(self, E: float) -> np.ndarray:
        U = self.U(E)
        K = U @ np.diag(np.tan(np.pi * self.mu(E))) @ U.T
        for i, j, kappa in self.k_couple:
            K[i - 1, j - 1] += kappa
            if i != j:
                K[j - 1, i - 1] += kappa
        return K

    def _matrix(self, E: float) -> np.ndarray:
        if self.k_couple:                 # K form: the coupling is not a rotation of the eigenchannels
            return MQDTModel._matrix(self, E)
        return self.U(E) * np.sin(np.pi * (self.nu(E)[:, None] + self.mu(E)[None, :]))

    def state(self, E: float) -> MQDTState:
        if self.k_couple:
            return MQDTModel.state(self, E)
        v = self.nu(E)
        U = self.U(E)
        M = U * np.sin(np.pi * (v[:, None] + self.mu(E)[None, :]))
        _u, s, vt = np.linalg.svd(M)
        Z = v ** 1.5 * ((U * np.cos(np.pi * (v[:, None] + self.mu(E)[None, :]))) @ vt[-1])
        Z = Z / np.linalg.norm(Z)
        ls = self.ls_from_jj @ Z
        mains = list(self.main)
        big = mains[int(np.argmax(np.abs(ls[mains])))]
        if ls[big] < 0:
            Z, ls = -Z, -ls
        g = float(np.dot(ls ** 2, self.lande)) if self.lande else float("nan")
        return MQDTState(float(E), v, Z, ls, g, float(s[-1] / s[0]), self)


def lande_jj(lc: int, jc: float, le: int, je: float, J: int) -> float:
    """g_J of a jj-coupled channel: core (l_c, j_c) + electron (l_e, j_e), g_S = 2.0023."""
    def gj(l: int, j: float) -> float:
        a, b = j * (j + 1), 0.75 - l * (l + 1)
        return ((a - b) + G_S * (a + b)) / (2 * a)
    a = J * (J + 1)
    return (gj(lc, jc) * (a + jc * (jc + 1) - je * (je + 1)) + gj(le, je) * (a + je * (je + 1) - jc * (jc + 1))) / (2 * a)


BA_IS = 42034.90                         # NIST (Ba II 6s limit)
BA_R = 109736.87                         # mass-corrected for 138Ba
_BA_SRC_AR = "Aymar & Robaux, J. Phys. B 12, 531 (1979), table 1(b) (μ¹ of table 1(a))"
_BA_SRC_AC = "Aymar & Camus, PRA 28, 850 (1983)"
_BA_SRC_AWE = "Armstrong, Wynne & Esherick, JOSA 69, 211 (1979)"
_BA_SRC_A78 = "Aymar, Camus, Dieulin & Morillon, PRA 18, 2173 (1978)"
_BA_SRC_P85 = "Post, Vassen, Hogervorst, Aymar & Robaux, J. Phys. B 18, 187 (1985)"


def _ba(name: str, J: int, is_paper: float, limits: tuple, channels: tuple, ls_labels: tuple, ls_from_jj,
        mu0, mu1, U0, lande: tuple, main: tuple, terms: tuple, fit_n: tuple, source: str, scale: str,
        rotations: tuple = (), e_min: float = 0.0) -> LuFanoModel:
    shift = BA_IS - is_paper
    n = len(limits)
    return LuFanoModel(
        name=name, J=J, ionization_cm=BA_IS, rydberg_cm=BA_R, channels=channels,
        limits_cm=tuple(x + shift for x in limits), K0=np.zeros((n, n)), K1=np.zeros(n),
        ls_labels=ls_labels, ls_from_jj=np.asarray(ls_from_jj, float), fit_n=fit_n, source=source,
        lande=lande, main=main, terms=terms, mu0=np.array(mu0, float), mu1=np.array(mu1, float),
        U0=np.array(U0, float), rotations=rotations, mu_scale=BA_R if scale == "R" else BA_IS,
        e_min_cm=e_min + shift, extrapolate=True)


_D3, _D5 = 46908.87, 47709.84            # Ba+ 5d3/2, 5d5/2 limits of table 1(b)
_r = math.sqrt
# J = 2 even: 6snd 1D2, 3D2 with 5dns, 5dnd and 6p² (nine channels, four limits)
_BA_J2_R = np.array([                    # Ū_iā (table 1(a)): rows i, columns the LS channels ā
    [_r(3 / 5), _r(2 / 5), 0, 0, 0, 0, 0, 0, 0],
    [-_r(2 / 5), _r(3 / 5), 0, 0, 0, 0, 0, 0, 0],
    [0, 0, _r(3 / 5), _r(2 / 5), 0, 0, 0, 0, 0],
    [0, 0, -_r(2 / 5), _r(3 / 5), 0, 0, 0, 0, 0],
    [0, 0, 0, 0, -_r(3) / 5, 1 / _r(2), 4 / (5 * _r(5)), 3 * _r(7) / (5 * _r(10)), 0],
    [0, 0, 0, 0, _r(7) / 5, 0, 2 * _r(42) / (5 * _r(10)), -2 * _r(3) / (5 * _r(10)), 0],
    [0, 0, 0, 0, _r(3) / 5, 1 / _r(2), -4 / (5 * _r(5)), -3 * _r(7) / (5 * _r(10)), 0],
    [0, 0, 0, 0, 2 * _r(3) / 5, 0, -3 / (5 * _r(5)), 4 * _r(7) / (5 * _r(10)), 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1]])
BA_J2_EVEN = _ba(
    "Ba 6snd 1,3D2 (J = 2 even)", 2, 42035.02,
    (42035.02, 42035.02, _D5, _D3, _D5, _D3, _D3, _D5, 63987.44),
    ("6s1/2 nd5/2", "6s1/2 nd3/2", "5d5/2 ns1/2", "5d3/2 ns1/2", "5d5/2 nd3/2", "5d3/2 nd3/2", "5d3/2 nd5/2",
     "5d5/2 nd5/2", "6p3/2 np"),
    ("6snd 1D2", "6snd 3D2", "5dns 1D2", "5dns 3D2", "5dnd 1D2", "5dnd 3D2", "5dnd 3F2", "5dnd 3P2", "6pnp 1D2"),
    _BA_J2_R.T,
    (0.7317, 0.7643, 0.1557, 0.1818, 0.5841, 0.8015, 0.6168, 0.5448, -0.00185),
    (2.014, 1.034, 0.475, 0.366, 0.75, 0.8, 1.0, 0.8, 0.0),
    [[0.5436, 0.5739, -0.1849, -0.1079, -0.3538, 0, 0.0091, 0, -0.4518],
     [-0.4438, 0.7872, 0.1510, -0.1322, 0.1080, 0, 0.0822, 0, 0.3530],
     [0.1336, 0.0964, 0.7522, 0.6232, -0.0805, 0, -0.0009, 0, -0.1105],
     [-0.1091, 0.1388, -0.6142, 0.7632, 0.0344, 0, 0.0163, 0, 0.0875],
     [-0.0906, -0.0709, 0, 0, -0.3195, 0.7071, 0.3595, 0.5020, 0.0583],
     [0.2181, 0.0113, 0, 0, 0.4881, 0, 0.8113, -0.2191, -0.0891],
     [0.0906, 0.0709, 0, 0, 0.3195, 0.7071, -0.3595, -0.5020, -0.0583],     # -0.3595: -0.3195 as printed
     [0.2073, 0.1101, 0, 0, 0.6390, 0, -0.2738, 0.6693, -0.1166],          # is not orthogonal
     [0.6090, 0.0025, 0, 0, -0.0691, 0, -0.0355, 0, 0.7894]],
    (lande_ls(2, 0, 2), lande_ls(2, 1, 2), lande_ls(2, 0, 2), lande_ls(2, 1, 2), lande_ls(2, 0, 2),
     lande_ls(2, 1, 2), lande_ls(3, 1, 2), lande_ls(1, 1, 2), lande_ls(2, 0, 2)),
    (0, 1), ("1D2", "3D2"), (13, 81), _BA_SRC_AR, "R", e_min=40900.0)

# J = 1 odd: 6snp 3P1, 1P1 with 5dnp and 5dnf (eight channels, three limits); Ū (table XII), V(θ)
_BA_J1O_UB = np.array([
    [_r(2 / 3), -_r(1 / 3), 0, 0, 0, 0, 0, 0],
    [_r(1 / 3), _r(2 / 3), 0, 0, 0, 0, 0, 0],
    [0, 0, _r(1 / 2), -_r(1 / 6), _r(1 / 3), 0, 0, 0],
    [0, 0, 2 * _r(1 / 10), 4 * _r(1 / 30), -_r(1 / 15), 0, 0, 0],
    [0, 0, 0, 0, 0, _r(2 / 5), -_r(1 / 5), _r(2 / 5)],
    [0, 0, -_r(1 / 10), 3 * _r(1 / 30), 3 * _r(1 / 15), 0, 0, 0],
    [0, 0, 0, 0, 0, 4 * _r(1 / 35), 3 * _r(2 / 35), -_r(1 / 35)],
    [0, 0, 0, 0, 0, -_r(1 / 7), _r(2 / 7), 2 * _r(1 / 7)]])
BA_J1_ODD = _ba(
    "Ba 6snp 3P1, 1P1 (J = 1 odd)", 1, 42034.90,
    (42034.90, 42034.90, 46908.99, 46908.99, 46908.99, 47709.96, 47709.96, 47709.96),
    ("6s1/2 np1/2", "6s1/2 np3/2", "5d3/2 np1/2", "5d3/2 np3/2", "5d3/2 nf5/2", "5d5/2 np3/2", "5d5/2 nf5/2",
     "5d5/2 nf7/2"),
    ("6snp 3P1", "6snp 1P1", "5dnp 3D1", "5dnp 3P1", "5dnp 1P1", "5dnf 3D1", "5dnf 3P1", "5dnf 1P1"),
    _BA_J1O_UB.T,
    (0.8088, 0.7850, 0.7054, 0.7034, 0.5037, 0.0153, 0.0484, 0.0593),
    (0.2715, 0.2749, 0.2601, 0.0517, -0.3056, 0.0, 0.0, 0.0),
    _BA_J1O_UB,
    (lande_ls(1, 1, 1), lande_ls(1, 0, 1), lande_ls(2, 1, 1), lande_ls(1, 1, 1), lande_ls(1, 0, 1),
     lande_ls(2, 1, 1), lande_ls(1, 1, 1), lande_ls(1, 0, 1)),
    (0, 1), ("3P1", "1P1"), (7, 50), _BA_SRC_AWE + ", table XIV", "I",
    rotations=((1, 4, 0.2218, 0.0), (1, 7, -0.0101, 0.0), (1, 8, 0.0588, 0.0), (2, 3, 0.3824, 0.0),
               (2, 4, 0.2013, 0.0), (2, 5, 0.5766, 0.7656), (2, 8, 0.1347, 0.0)),
    e_min=37000.0)

# J = 1 even: 6sns 3S1 and 6snd 3D1 with 5dnd and 5dns (seven channels; table I).  The 6s channels are pure
# LS; the others keep their jj labels (their g_J from jj coupling).
_L6, _L3, _L5 = 42035.04, 46908.89, 47709.86
_BA_J1E_U = [[0.997, -0.004, 0.030, -0.077, 0, 0, 0],
             [0, 0.884, -0.392, -0.197, -0.045, 0, -0.155],
             [-0.037, 0.292, 0.721, -0.219, 0.586, 0, -0.051],
             [-0.037, -0.225, -0.256, -0.580, 0.212, 0.707, 0.040],
             [0.050, -0.046, -0.441, 0.485, 0.752, 0, 0.008],
             [0.037, 0.225, 0.256, 0.580, -0.212, 0.707, -0.040],
             [0, 0.173, 0, 0, 0, 0, 0.985]]
_BA_J1E = dict(
    J=1, is_paper=_L6, limits=(_L6, _L6, _L3, _L3, _L5, _L5, _L3),
    channels=("6s1/2 ns1/2", "6s1/2 nd3/2", "5d3/2 nd3/2", "5d3/2 nd5/2", "5d5/2 nd5/2", "5d5/2 nd3/2", "5d3/2 ns1/2"),
    ls_labels=("6sns 3S1", "6snd 3D1", "5d3/2 nd3/2", "5d3/2 nd5/2", "5d5/2 nd5/2", "5d5/2 nd3/2", "5d3/2 ns1/2"),
    ls_from_jj=np.eye(7), mu0=(0.285, 0.7715, 0.805, 0.713, 0.779, 0.573, 0.1812),
    mu1=(0.4, 1.0, 0.85, 1.65, 0.67, 0.22, 0.44), U0=_BA_J1E_U,
    lande=(lande_ls(0, 1, 1), lande_ls(2, 1, 1), lande_jj(2, 1.5, 2, 1.5, 1), lande_jj(2, 1.5, 2, 2.5, 1),
           lande_jj(2, 2.5, 2, 2.5, 1), lande_jj(2, 2.5, 2, 1.5, 1), lande_jj(2, 1.5, 0, 0.5, 1)),
    fit_n=(7, 38), source=_BA_SRC_AC + ", table I", scale="R", e_min=39000.0)
BA_3S1 = _ba("Ba 6sns 3S1 (J = 1 even)", main=(0,), terms=("3S1",), **_BA_J1E)
BA_3D1 = _ba("Ba 6snd 3D1 (J = 1 even)", main=(1,), terms=("3D1",), **_BA_J1E)

# J = 3 even: 6snd 3D3 with 5dns, 5dnd and 6sng 3G3 (seven channels; table II)
BA_3D3 = _ba(
    "Ba 6snd 3D3 (J = 3 even)", 3, _L6, (_L6, _L5, _L3, _L5, _L3, _L5, _L6),
    ("6s1/2 nd5/2", "5d5/2 ns1/2", "5d3/2 nd3/2", "5d5/2 nd3/2", "5d3/2 nd5/2", "5d5/2 nd5/2", "6s1/2 ng7/2"),
    ("6snd 3D3", "5d5/2 ns1/2", "5d3/2 nd3/2", "5d5/2 nd3/2", "5d3/2 nd5/2", "5d5/2 nd5/2", "6sng 3G3"),
    np.eye(7), (0.76, 0.1868, 0.763, 0.6576, 0.785, 0.826, 0.0585), (0.66, 0.46, 1.18, 0.4, 1.36, 0.86, -0.8),
    [[0.918, -0.149, -0.102, 0.089, -0.117, -0.321, -0.005],
     [0.139, 0.989, -0.015, 0.013, -0.018, -0.048, -0.001],
     [0.025, 0, 0.866, 0.002, 0.366, -0.337, 0.043],
     [0.040, 0, 0.349, 0.705, -0.488, 0.376, 0.017],
     [-0.158, 0, -0.339, 0.704, 0.503, -0.334, -0.017],
     [0.333, 0, 0.019, 0, 0.600, 0.727, 0.001],
     [0, 0, -0.050, 0, 0, 0, 0.999]],
    (lande_ls(2, 1, 3), lande_jj(2, 2.5, 0, 0.5, 3), lande_jj(2, 1.5, 2, 1.5, 3), lande_jj(2, 2.5, 2, 1.5, 3),
     lande_jj(2, 1.5, 2, 2.5, 3), lande_jj(2, 2.5, 2, 2.5, 3), lande_jj(0, 0.5, 4, 3.5, 3)),
    (0,), ("3D3",), (7, 22), _BA_SRC_AC + ", table II", "R", e_min=39000.0)

# J = 0 even: 6sns 1S0 with 5dnd 1S0, 5dnd 3P0 and 6pnp 3P0 (four channels; Aymar, Camus, Dieulin &
# Morillon, PRA 18, 2173 (1978), table III: U_iα as printed; ε = 1/ν_6s²)
_r35, _r25 = math.sqrt(3 / 5), math.sqrt(2 / 5)
BA_1S0 = _ba(
    "Ba 6sns 1S0 (J = 0 even)", 0, 42035.04, (42035.04, 47709.86, 46908.89, 63423.84),
    ("6s1/2 ns1/2", "5d5/2 nd5/2", "5d3/2 nd3/2", "6p np"), ("6sns 1S0", "5dnd 1S0", "5dnd 3P0", "6pnp 3P0"),
    np.array([[1, 0, 0, 0], [0, _r35, -_r25, 0], [0, _r25, _r35, 0], [0, 0, 0, 1]]).T,
    (0.1817, 0.4224, 0.6185, 0.0524), (0.3981, 0.0, 0.0, 0.0),
    [[0.9628, -0.2677, 0.0372, 0.0003],
     [0.1945, 0.5910, -0.7828, 0.0088],
     [0.1876, 0.7610, 0.6210, -0.0107],
     [0.0, 0.0030, 0.0135, 0.9999]],
    (0.0, 0.0, 0.0, 0.0), (0,), ("1S0",), (8, 61), _BA_SRC_A78 + ", table III", "R", e_min=34000.0)

# Odd parity, Post, Vassen, Hogervorst, Aymar & Robaux, J. Phys. B 18, 187 (1985): I_6s = 42034.90, the
# 5d limits 46908.75 and 47709.73; ε = 1/ν_6s²; U from the rotations in the order printed.
_P3, _P5 = 46908.75, 47709.73
BA_3P0 = _ba(                                          # J = 0 (table 6)
    "Ba 6snp 3P0 (J = 0 odd)", 0, BA_IS, (BA_IS, _P3), ("6s1/2 np1/2", "5d3/2 np3/2"),
    ("6snp 3P0", "5dnp 3P0"), np.eye(2), (0.819, 0.657), (0.36, 0.0), np.eye(2),
    (0.0, 0.0), (0,), ("3P0",), (14, 48), _BA_SRC_P85 + ", table 6", "R",
    rotations=((1, 2, 0.128, 0.0),), e_min=40500.0)
_BA_J2O = dict(                                        # J = 2 (table 7): 6snf 3F2 and 6snp 3P2 together
    J=2, is_paper=BA_IS, limits=(BA_IS, BA_IS, _P5, _P5, _P3),
    channels=("6s1/2 nf5/2", "6s1/2 np3/2", "5d5/2 np1/2", "5d5/2 np3/2", "5d3/2 np3/2"),
    ls_labels=("6snf 3F2", "6snp 3P2", "5dnp 3P2", "5dnp 1D2", "5dnp 3D2"), ls_from_jj=np.eye(5),
    mu0=(0.184, 0.785, 0.704, 0.767, 0.726), mu1=(0.0, 0.0, 0.0, 0.0, 0.0), U0=np.eye(5),
    lande=(lande_ls(3, 1, 2), lande_ls(1, 1, 2), lande_ls(1, 1, 2), lande_ls(2, 0, 2), lande_ls(2, 1, 2)),
    fit_n=(11, 48), source=_BA_SRC_P85 + ", table 7", scale="R",
    rotations=((1, 3, 0.012, 0.0), (2, 3, 0.122, 0.0), (1, 4, 0.042, 0.0), (1, 5, 0.176, 0.0)), e_min=40500.0)
BA_3F2 = _ba("Ba 6snf 3F2 (J = 2 odd)", main=(0,), terms=("3F2",), **_BA_J2O)
BA_3P2 = _ba("Ba 6snp 3P2 (J = 2 odd)", main=(1,), terms=("3P2",), **_BA_J2O)
# J = 3 (table 8): 6snf 1F3, 3F3 with three 5dnp and one 5dnf perturber; U as printed (Ū in the paper's
# phase: 1F3 = √(3/7) nf7/2 + √(4/7) nf5/2, 3F3 = √(4/7) nf7/2 - √(3/7) nf5/2, as its columns show)
_r37, _r47 = math.sqrt(3 / 7), math.sqrt(4 / 7)
BA_J3_ODD = _ba(
    "Ba 6snf 1F3, 3F3 (J = 3 odd)", 3, BA_IS, (BA_IS, BA_IS, _P5, _P5, _P3, _P5),
    ("6s1/2 nf7/2", "6s1/2 nf5/2", "5d5/2 np1/2", "5d5/2 np3/2", "5d3/2 np3/2", "5d5/2 nf"),
    ("6snf 1F3", "6snf 3F3", "5d5/2 np1/2", "5d5/2 np3/2", "5d3/2 np3/2", "5d5/2 nf"),
    np.array([[_r37, _r47, 0, 0, 0, 0], [_r47, -_r37, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0],
              [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]).T,
    (0.144, 0.185, 0.758, 0.673, 0.716, 0.066), (-1.0, -1.0, 0.0, 0.0, 0.0, 0.0),
    [[0.622, 0.742, -0.009, -0.226, -0.100, -0.030],
     [0.718, -0.636, 0.128, -0.192, 0.161, 0.025],
     [-0.121, 0.083, -0.467, -0.386, 0.781, -0.003],
     [-0.226, 0.104, 0.836, -0.423, 0.245, -0.004],
     [0.178, 0.159, 0.256, 0.764, 0.542, -0.006],
     [0.0, 0.040, 0.0, 0.0, 0.0, 0.999]],
    (lande_ls(3, 0, 3), lande_ls(3, 1, 3), lande_jj(2, 2.5, 1, 0.5, 3), lande_jj(2, 2.5, 1, 1.5, 3),
     lande_jj(2, 1.5, 1, 1.5, 3), lande_jj(2, 2.5, 3, 3.5, 3)),    # 5dnf: its j not given; f7/2 taken
    (0, 1), ("1F3", "3F3"), (10, 45), _BA_SRC_P85 + ", table 8", "R", e_min=40500.0)
BA_3F4 = _ba(                                          # J = 4 (table 9): energy-dependent angle
    "Ba 6snf 3F4 (J = 4 odd)", 4, BA_IS, (BA_IS, _P5), ("6s1/2 nf7/2", "5d5/2 np3/2"), ("6snf 3F4", "5dnp 3F4"),
    np.eye(2), (0.179, 0.719), (-0.45, 0.69), np.eye(2), (lande_ls(3, 1, 4), lande_ls(3, 1, 4)), (0,), ("3F4",),
    (6, 45), _BA_SRC_P85 + ", table 9", "R", rotations=((1, 2, 0.170, 0.225),), e_min=36000.0)

BA_MODELS = (BA_J2_EVEN, BA_J1_ODD, BA_3S1, BA_3D1, BA_3D3, BA_1S0, BA_3P0, BA_3P2, BA_3F2, BA_J3_ODD, BA_3F4)

# Ca, J = 2 even: Armstrong, Esherick & Wynne, PRA 15, 180 (1977), the 4snd 1D2 model (table IV(b); channels
# 4snd, 3dns, 3dnd, 4pnp) and the 4snd 3D2 model (table V; 4snd, 3dns) in one six-channel Lu-Fano model, joined
# by a singlet-triplet coupling κ = K_15 (``tools/fit_ca_j2_mqdt.py``).  Limits relative to I_s as in the paper:
# their table II comes out only with the Ca+ 3d5/2 limit (13710.94 above I_s), not the 62987 cm-1 of their text;
# 4p: 25303.01.  U(1D2) = R12(θ1) R13(θ2) R14(θ3), U(3D2) = R(θ4).  μ = μ⁰ + μ¹ (I_s - E)/I_s.
CA_IS, CA_R = 49305.91966, 109735.81037            # as rydberg_two.SPECIES["Ca"]
_CA_D, _CA_P = 13710.94, 25303.01
_CA_J2_LS = ("4snd 1D2", "3dns 1D2", "3dnd 1D2", "4pnp 1D2", "4snd 3D2", "3dns 3D2")


def ca_j2_model(p: dict, name: str = "Ca 4snd 1,3D2 (J = 2 even)", source: str = "") -> LuFanoModel:
    """The Ca J = 2 even model from parameters {mu0 [6], mu1_s, mu1_t, theta [4], kappa}."""
    def rot(n: int, j: int, k: int, t: float) -> np.ndarray:
        r = np.eye(n)
        c, sn = math.cos(t), math.sin(t)
        r[j, j] = r[k, k] = c
        r[j, k], r[k, j] = -sn, sn
        return r
    t = p["theta"]
    U = np.zeros((6, 6))
    U[:4, :4] = rot(4, 0, 1, t[0]) @ rot(4, 0, 2, t[1]) @ rot(4, 0, 3, t[2])
    U[4:, 4:] = rot(2, 0, 1, t[3])
    g1, g3 = lande_ls(2, 0, 2), lande_ls(2, 1, 2)
    return LuFanoModel(
        name=name, J=2, ionization_cm=CA_IS, rydberg_cm=CA_R, channels=_CA_J2_LS,
        limits_cm=(CA_IS, CA_IS + _CA_D, CA_IS + _CA_D, CA_IS + _CA_P, CA_IS, CA_IS + _CA_D),
        K0=np.zeros((6, 6)), K1=np.zeros(6), ls_labels=_CA_J2_LS, ls_from_jj=np.eye(6), fit_n=(7, 62),
        source=source, lande=(g1, g1, g1, g1, g3, g3), main=(0, 4), terms=("1D2", "3D2"),
        mu0=np.array(p["mu0"], float), mu1=np.array([p["mu1_s"], 0, 0, 0, p["mu1_t"], 0], float), U0=U,
        mu_scale=CA_IS, e_min_cm=46000.0, k_couple=((1, 5, float(p["kappa"])),), names_from_nist=True)


# Fitted (tools/fit_ca_j2_mqdt.py) from Armstrong et al.'s values to the NIST 4snd 1D2 (n = 7-62) and 3D2
# (n = 7-55) levels, the 3d5s 1D2 and 3D2 levels and the 22(4) % triplet share of 4s15d 1D2 (Weber, Lawrenz &
# Niemax, Phys. Scr. 34, 14 (1986); van Leeuwen & Hogervorst, J. Phys. B 16, 3873 (1983)), with prior pulls
# to Armstrong's values.  4snd n >= 10: median 0.03 (1D2), 0.07 (3D2) cm-1 from NIST; 1.7 % and 1.5 % triplet at
# n = 14, 16 (not fitted; Weber: 1-2 %).
CA_J2_EVEN = ca_j2_model(
    {"mu0": [0.8103188, 0.3372945, 0.1848512, 0.2101206, 0.8713147, 0.3388355], "mu1_s": 0.3577855,
     "mu1_t": 0.1575456, "theta": [0.4771596, 0.3441271, 0.2602742, 0.2698137], "kappa": 0.0241505},
    source="Armstrong, Esherick & Wynne, PRA 15, 180 (1977) (1D2 table IV(b), 3D2 table V; 3d5/2 limit) joined "
           "by a singlet-triplet coupling and refitted to NIST and the 4s15d mixing of Weber, Lawrenz & Niemax, "
           "Phys. Scr. 34, 14 (1986)")




def ca_1s0_model(p: dict, source: str = "") -> LuFanoModel:
    """The Ca J = 0 even model (4sns 1S0 with 4pnp 1S0; Armstrong et al. table III(b)) from {mu0 [2], mu1, theta}."""
    c, sn = math.cos(p["theta"]), math.sin(p["theta"])
    return LuFanoModel(
        name="Ca 4sns 1S0 (J = 0 even)", J=0, ionization_cm=CA_IS, rydberg_cm=CA_R,
        channels=("4sns 1S0", "4pnp 1S0"), limits_cm=(CA_IS, CA_IS + _CA_P), K0=np.zeros((2, 2)), K1=np.zeros(2),
        ls_labels=("4sns 1S0", "4pnp 1S0"), ls_from_jj=np.eye(2), fit_n=(6, 32), source=source, lande=(0.0, 0.0),
        main=(0,), terms=("1S0",), mu0=np.array(p["mu0"], float), mu1=np.array([p["mu1"], 0.0]),
        U0=np.array([[c, -sn], [sn, c]]), mu_scale=CA_IS, e_min_cm=40000.0, names_from_nist=True)


# Ca J = 0 even: Armstrong et al.'s two-channel 4sns + 4pnp model (table III(b); the 4p limit is the average,
# 25303.01 above I_s), refitted to the NIST 4sns 1S0 levels (n = 6-32) and 4p² 1S0 with prior pulls to their
# values (tools/fit_ca_j2_mqdt.py): their parameters put 4p² 2.5 cm-1 and 4s6s 0.7 cm-1 off; the refit moves
# none by more than 0.01 (0.03 in χ² of the prior).  4s6s is 32 % 4p², the 4p² level 64 %; 0.4 % at 4s8s.
CA_1S0 = ca_1s0_model(
    {"mu0": [0.3493362, 0.1720059], "mu1": 0.0657313, "theta": 0.2356335},
    source="Armstrong, Esherick & Wynne, PRA 15, 180 (1977), table III(b), refitted to NIST")


def ca_3d1_model(p: dict, source: str = "") -> LuFanoModel:
    """The Ca 4snd 3D1 model (with 3dns 3D1; Armstrong et al., end of sec. III D) from {mu0 [2], mu1, theta}."""
    c, sn = math.cos(p["theta"]), math.sin(p["theta"])
    g = lande_ls(2, 1, 1)
    return LuFanoModel(
        name="Ca 4snd 3D1 (J = 1 even)", J=1, ionization_cm=CA_IS, rydberg_cm=CA_R,
        channels=("4snd 3D1", "3dns 3D1"), limits_cm=(CA_IS, CA_IS + _CA_D), K0=np.zeros((2, 2)), K1=np.zeros(2),
        ls_labels=("4snd 3D1", "3dns 3D1"), ls_from_jj=np.eye(2), fit_n=(5, 55), source=source, lande=(g, g),
        main=(0,), terms=("3D1",), mu0=np.array(p["mu0"], float), mu1=np.array([p["mu1"], 0.0]),
        U0=np.array([[c, -sn], [sn, c]]), mu_scale=CA_IS, e_min_cm=42000.0, names_from_nist=True)


# Ca 4snd 3D1: Armstrong et al.'s two-channel parameters (fitted to Camus's unpublished levels: μ 0.8691, 0.34102,
# dμ 0.183, U12 -0.2765; 3d5/2 limit) are 3-6 cm-1 off NIST below n = 12; refitted (tools/fit_ca_j2_mqdt.py) to
# NIST 4snd 3D1 n = 5-20, 3d5s 3D1 and Gentile's quantum-defect fit (n = 21-55) with prior pulls to their values:
# no parameter moves by more than 0.013; n >= 9 within 0.16 cm-1 of NIST, the fit within 0.013.  3dns share:
# 4s8d 15 %, 4s9d 21 %, 3d5s 34 %, 4s12d 1.6 %.
CA_3D1 = ca_3d1_model(
    {"mu0": [0.8707361, 0.3408644], "mu1": 0.1698001, "theta": 0.2693816},
    source="Armstrong, Esherick & Wynne, PRA 15, 180 (1977), sec. III D (3D1), refitted to NIST and Gentile et al.")


def ca_4snp_model(term: str, p: dict, source: str = "") -> LuFanoModel:
    """A Ca 4snp model (term 1P1, 3P1 or 3P2) with its 3dnp channel (Armstrong, Wynne & Esherick 1979, table
    VIII) from {mu0 [2], mu1, theta}; U21 = sin(theta)."""
    c, sn = math.cos(p["theta"]), math.sin(p["theta"])
    S, J = (int(term[0]) - 1) // 2, int(term[2])
    g = lande_ls(1, S, J)
    return LuFanoModel(
        name=f"Ca 4snp {term} (J = {J} odd)", J=J, ionization_cm=CA_IS, rydberg_cm=CA_R,
        channels=(f"4snp {term}", f"3dnp {term}"), limits_cm=(CA_IS, CA_IS + _CA_D), K0=np.zeros((2, 2)),
        K1=np.zeros(2), ls_labels=(f"4snp {term}", f"3dnp {term}"), ls_from_jj=np.eye(2), fit_n=(6, 62),
        source=source, lande=(g, g), main=(0,), terms=(term,), mu0=np.array(p["mu0"], float),
        mu1=np.array([p["mu1"], 0.0]), U0=np.array([[c, -sn], [sn, c]]), mu_scale=CA_IS, e_min_cm=40000.0,
        names_from_nist=True)


# Ca 4snp 1P1, 3P1, 3P2: Armstrong, Wynne & Esherick, JOSA 69, 211 (1979), table VIII (4snp + 3dnp; their limits
# I_s 49305.99, I_D 63016.93 = the 3d5/2 limit, as in their 1977 Ca paper).  They treat singlets and triplets
# separately: their estimate of the 1P1-3P1 mixing is α² ~ 1e-4 for Ca.  Refitted (tools/fit_ca_j2_mqdt.py) to
# NIST 4snp from n = 6 (σ 0.05; 4s4p, 4s5p left out, as by them; for 1P1 also NIST's unnumbered "4s.np w" level
# at 43933.48, which Qali's level parser leaves out) and Qali's quantum-defect fits above NIST's range, with prior
# pulls: no parameter moves by more than 0.008.  From n = 6 every level is within 0.23 cm-1 of NIST (medians from
# n = 10: 0.09, 0.01, 0.06 cm-1).  The 3d4p perturber is shared by 4s6p 1P1 (41679, 24 % 3dnp) and the 43933
# level (27 %; the model state there has no n).  3dnp share: 1P1 7p 13 %, 8p 5.7 %, 10p 1.8 %, 20p 0.1 %;
# 3P1/3P2 4s6p 1.7-1.8 %, under 0.3 % from 4s7p.
_A79 = "Armstrong, Wynne & Esherick, JOSA 69, 211 (1979), table VIII, refitted to NIST"
CA_1P1 = ca_4snp_model("1P1", {"mu0": [0.9653973, 0.5661318], "mu1": 0.2162763, "theta": 0.5914876}, _A79)
CA_3P1 = ca_4snp_model("3P1", {"mu0": [0.9724587, 0.8390385], "mu1": 0.2413145, "theta": 0.31673}, _A79)
CA_3P2 = ca_4snp_model("3P2", {"mu0": [0.9696869, 0.8357601], "mu1": 0.2476767, "theta": 0.3159043}, _A79)


# Models by species and term ("1D2" and "3D2" share the J = 2 model)
MODELS_BY_TERM: dict[tuple[str, str], MQDTModel] = {
    ("Sr", "1S0"): SR_1S0, ("Sr", "3S1"): SR_3S1, ("Sr", "1P1"): SR_1P1, ("Sr", "3P0"): SR_3P0,
    ("Sr", "3P1"): SR_3P1, ("Sr", "3P2"): SR_3P2, ("Sr", "1D2"): SR_J2_EVEN, ("Sr", "3D2"): SR_J2_EVEN,
    ("Sr", "3D1"): SR_3D1, ("Sr", "3D3"): SR_3D3, ("Sr", "1F3"): SR_1F3,
    ("Ba", "1D2"): BA_J2_EVEN, ("Ba", "3D2"): BA_J2_EVEN, ("Ba", "1P1"): BA_J1_ODD, ("Ba", "3P1"): BA_J1_ODD,
    ("Ba", "3P2"): BA_3P2, ("Ba", "3S1"): BA_3S1, ("Ba", "3D1"): BA_3D1, ("Ba", "3D3"): BA_3D3,
    ("Ba", "1S0"): BA_1S0, ("Ba", "3P0"): BA_3P0, ("Ba", "3F2"): BA_3F2, ("Ba", "1F3"): BA_J3_ODD,
    ("Ba", "3F3"): BA_J3_ODD, ("Ba", "3F4"): BA_3F4,
    ("Ca", "1D2"): CA_J2_EVEN, ("Ca", "3D2"): CA_J2_EVEN, ("Ca", "1S0"): CA_1S0,
    ("Ca", "3D1"): CA_3D1, ("Ca", "1P1"): CA_1P1, ("Ca", "3P1"): CA_3P1, ("Ca", "3P2"): CA_3P2}
MODELS: dict[tuple[str, int], MQDTModel] = {("Sr", 2): SR_J2_EVEN}       # kept: the J = 2 singlet-triplet model


def assign_n(state: MQDTState, defects: dict[str, float]) -> int:
    """Principal quantum number of a Rydberg state: round(ν + δ0) of its main LS series."""
    return int(round(state.nu_rydberg + defects.get(state.main, 0.0)))
