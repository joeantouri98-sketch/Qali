"""Configuration interaction for two valence electrons over a closed M2+ core (Ca, Sr, Ba).

Phase 1 of CI+MBPT (plan: claude/ci-mbpt-plan.md): frozen-core CI.

Orbitals: the Dirac-Hartree-Fock V^(N-2) spectrum of the M+ ion, i.e. one electron in the field of
the M2+ core (``dhf_sigma.MBPT``: B-spline basis in a cavity, every kappa with l <= lmax).  The CI
space is every pair of non-core orbitals (a, b) of chosen kappas up to a number per kappa, coupled
in jj to total J and parity (-1)^(la+lb):

    |ab; J M> = eta_ab sum_{ma mb} <ja ma jb mb | J M> a+_a a+_b |core>,   eta_aa = 1/sqrt(2), else 1

so spin-orbit and singlet-triplet mixing are exact within the space.  The Hamiltonian is

    H = e_a + e_b + V_ab,cd(J)

with e the V^(N-2) orbital energies and V the valence-valence Coulomb interaction (W. R. Johnson,
Atomic Structure Theory (2007), two-particle states):

    V_ab,cd(J) = eta_ab eta_cd sum_k [ (-1)^(jb + jc + J + k) {ja jb J; jd jc k} X_k(abcd)
                                     + (-1)^(jb + jc + k)     {ja jb J; jc jd k} X_k(abdc) ]
    X_k(abcd) = (-1)^k <ka||C^k||kc> <kb||C^k||kd> R_k(abcd)

(checked against an m-scheme sum over Slater determinants, ``mscheme_check``).  Energies are
relative to the M2+ core: the two-electron removal energy is -E.

Engine contract: inputs as arguments, results as dataclasses; no files, prints or plots.
"""
from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh

from qali.core.level_labels import match_by_order
from qali.core.level_labels import unique as unique_labels
from qali.physics.atomic_structure.angular import kappa_label, kappa_lj, reduced_c, sixj2, threej2
from qali.physics.atomic_structure.dhf_cp import HARTREE_TO_CM1, _Model, one_valence_configuration
from qali.physics.atomic_structure.dhf_sigma import MBPT, Orb, _nodes, _rho, sigma2_matrices
from qali.physics.atomic_structure.dirac_basis import psi_k

L_LETTERS = "spdfghik"


def _l(kap: int) -> int:
    return kappa_lj(kap)[0]


def _j2(kap: int) -> int:
    return kappa_lj(kap)[1]


def _sgn(n: int) -> float:
    return -1.0 if n % 2 else 1.0


# ---------------------------------------------------------------- orbitals and radial integrals

def _first_lobe_positive(o: Orb, r: np.ndarray, l: int, Z: float) -> Orb:
    """o with the sign that makes int P r^(l+1) exp(-2 Z r / (l+1)) dr positive: a weight that peaks
    at r = (l+1)^2 / (2Z), inside the innermost lobe of every n but outside the relativistic tail."""
    if _lobe_sign(o, r, l, Z) > 0:
        return o
    return Orb(o.kappa, o.eps, -o.P, -o.Q, o.core, -o.coef)


def _lobe_sign(o: Orb, r: np.ndarray, l: int, Z: float) -> float:
    return 1.0 if np.sum(o.P * r ** (l + 1) * np.exp(-2.0 * Z * r / (l + 1))) >= 0 else -1.0


class Orbitals:
    """The CI orbitals (non-core V^(N-2) states) and their Coulomb integrals."""

    def __init__(self, mb: MBPT, per_kappa: dict[int, int]):
        self.mb = mb
        self.orbs: list[Orb] = []
        self.label: list[str] = []
        self.sign: list[float] = []          # CI orbital = sign * mb.excited(kappa)[i]
        self.per_kappa = dict(per_kappa)
        for kap, nk in per_kappa.items():
            ex = mb.excited(kap)[:nk]
            n0 = mb.m.ncore(kap) + _l(kap) + 1
            for i, o in enumerate(ex):
                self.sign.append(_lobe_sign(o, mb.b.r, _l(kap), mb.m.Z))
                # eigh's signs are arbitrary: make the first lobe of every large component positive
                # (P ~ +r^(l+1) as in the nonrelativistic limit), so the j = l -+ 1/2 partners agree
                # in sign and the jj -> LS projection of the labels is right.  Not the very first
                # grid points: for j = l - 1/2 the relativistic r^gamma tail inside ~Z alpha^2 can
                # start with the opposite sign (Ca, Sr 4p1/2: R1(s p1/2; p3/2 s) came out negative).
                o = _first_lobe_positive(o, mb.b.r, _l(kap), mb.m.Z)
                self.orbs.append(o)
                j2 = _j2(kap)
                self.label.append(f"{n0 + i}{L_LETTERS[_l(kap)]}{j2}/2")
        self.w = mb.w
        self._y: dict = {}
        self._rk: dict = {}
        self._ints: Integrals | None = None

    def __len__(self) -> int:
        return len(self.orbs)

    def kappa(self, i: int) -> int:
        return self.orbs[i].kappa

    def eps(self, i: int) -> float:
        return self.orbs[i].eps

    def _Y(self, b: int, d: int, k: int) -> np.ndarray:
        key = (min(b, d), max(b, d), k)
        y = self._y.get(key)
        if y is None:
            y = psi_k(self.mb.b, _rho(self.orbs[b], self.orbs[d])[None, :], k)[0]
            self._y[key] = y
        return y

    def R(self, k: int, a: int, b: int, c: int, d: int) -> float:
        """Slater integral R_k(abcd) = int int rho_ac(r1) r<^k / r>^(k+1) rho_bd(r2), from inward
        integrals in both orderings (stable at high k)."""
        key = (k, a, b, c, d)
        v = self._rk.get(key)
        if v is None:
            r = self.mb.b.r
            f, g = _rho(self.orbs[a], self.orbs[c]), _rho(self.orbs[b], self.orbs[d])
            cum = self.mb.b.cumint
            v = float(np.sum(self.w * f / r ** (k + 1) * cum(g * r ** k))
                      + np.sum(self.w * g / r ** (k + 1) * cum(f * r ** k)))
            self._rk[key] = v
            # the symmetries of R_k: (ac)(bd) swaps, and the two pairs exchanged
            for kk in ((k, c, b, a, d), (k, a, d, c, b), (k, c, d, a, b), (k, b, a, d, c), (k, d, a, b, c),
                       (k, b, c, d, a), (k, d, c, b, a)):
                self._rk[kk] = v
        return v

    def X(self, k: int, a: int, b: int, c: int, d: int) -> float:
        ka, kb, kc, kd = (self.kappa(i) for i in (a, b, c, d))
        ca = reduced_c(ka, kc, k)
        if ca == 0.0:
            return 0.0
        cb = reduced_c(kb, kd, k)
        if cb == 0.0:
            return 0.0
        return _sgn(k) * ca * cb * self.R(k, a, b, c, d)


class Integrals:
    """All Slater integrals R_k(abcd) of the CI orbitals, one matrix per multipole k:

        R_k[(a c), (b d)] = int rho_ac(r) Y_k[rho_bd](r) dr      over pairs a <= c allowed for k

    (parity l_a + l_c + k even, triangle |j_a - j_c| <= k <= j_a + j_c), from one matrix product of
    the pair densities and their potentials.  ``row[k][a, c]`` gives a pair's row (-1: not allowed)."""

    def __init__(self, orb: Orbitals):
        self.orb = orb
        n = len(orb)
        kap = [orb.kappa(i) for i in range(n)]
        ls = np.array([_l(k) for k in kap])
        js = np.array([_j2(k) for k in kap])
        kmax = int(js.max())
        rho = np.array([[_rho(orb.orbs[a], orb.orbs[c]) for c in range(n)] for a in range(n)])
        self.R: dict[int, np.ndarray] = {}
        self.row: dict[int, np.ndarray] = {}
        for k in range(kmax + 1):
            ok = (((ls[:, None] + ls[None, :] + k) % 2) == 0) & (np.abs(js[:, None] - js[None, :]) <= 2 * k) \
                & (2 * k <= js[:, None] + js[None, :])
            aa, cc = np.nonzero(np.triu(ok))
            if aa.size == 0:
                continue
            row = -np.ones((n, n), int)
            row[aa, cc] = np.arange(aa.size)
            row[cc, aa] = np.arange(aa.size)
            dens = rho[aa, cc]                                     # [npair, grid]
            r = orb.mb.b.r
            # both orderings r2 < r1 and r1 < r2 from inward (cumulative) integrals only: symmetric by
            # construction and stable at high k, where the outward integral of f / r^(k+1) cancels badly
            inner = orb.mb.b.cumint(dens * r[None, :] ** k)        # int_0^r f r'^k dr'
            half = (dens * (orb.w / r ** (k + 1))[None, :]) @ inner.T
            self.R[k] = half + half.T
            self.row[k] = row

    def Rk(self, k: int, a, b, c, d) -> np.ndarray:
        """R_k(abcd) for index arrays (broadcast), 0 where not allowed."""
        if k not in self.R:
            return np.zeros(np.broadcast(np.asarray(a), np.asarray(b)).shape)
        r1 = self.row[k][a, c]
        r2 = self.row[k][b, d]
        out = self.R[k][np.maximum(r1, 0), np.maximum(r2, 0)]
        return np.where((r1 >= 0) & (r2 >= 0), out, 0.0)


def one_body_matrix(h: np.ndarray, basis: Sequence[tuple[int, int]], J2: int, kappas: Sequence[int]) -> np.ndarray:
    """<ab; J| sum_i h(i) |cd; J> for a scalar one-body operator h[p, q] (zero unless kappa_p = kappa_q):

        eta_ab eta_cd [h_ac d_bd + h_bd d_ac - (-1)^(ja + jb - J) (h_bc d_ad + h_ad d_bc)]

    from |ab; J> = eta_ab sum <ja ma jb mb|J M> a+_a a+_b |0> and the swap phase of the coupling."""
    A = np.array([a for a, _ in basis])
    B = np.array([b for _, b in basis])
    eta = np.where(A == B, 1 / math.sqrt(2), 1.0)
    j2 = np.array([_j2(k) for k in kappas])
    ph = np.where(((j2[A] + j2[B] - J2) // 2) % 2 == 1, -1.0, 1.0)
    a, b, c, d = A[:, None], B[:, None], A[None, :], B[None, :]
    M = h[a, c] * (b == d) + h[b, d] * (a == c) - ph[:, None] * (h[b, c] * (a == d) + h[a, d] * (b == c))
    return eta[:, None] * eta[None, :] * M


def ci_matrix_fast(orb: Orbitals, ints: Integrals, basis: Sequence[tuple[int, int]], J2: int,
                   sigma1: np.ndarray | None = None) -> np.ndarray:
    """The CI matrix built block by block over the kappa channels (vectorised over n).  sigma1: an
    extra one-body operator (the core polarisation Sigma_1) over the CI orbitals, [n, n]."""
    N = len(basis)
    A = np.array([a for a, _ in basis])
    B = np.array([b for _, b in basis])
    eta = np.where(A == B, 1 / math.sqrt(2), 1.0)
    kap = np.array([orb.kappa(i) for i in range(len(orb))])
    chan: dict[tuple[int, int], np.ndarray] = {}
    for p in range(N):
        chan.setdefault((int(kap[A[p]]), int(kap[B[p]])), []).append(p)   # type: ignore[arg-type]
    chan = {key: np.array(v) for key, v in chan.items()}
    H = np.zeros((N, N))
    keys = list(chan)
    for i1, (ka, kb) in enumerate(keys):
        P = chan[(ka, kb)]
        ja, jb, la, lb = _j2(ka), _j2(kb), _l(ka), _l(kb)
        for (kc, kd) in keys[i1:]:
            Q = chan[(kc, kd)]
            jc, jd, lc, ld = _j2(kc), _j2(kd), _l(kc), _l(kd)
            blk = np.zeros((P.size, Q.size))
            a, b = A[P][:, None], B[P][:, None]
            c, d = A[Q][None, :], B[Q][None, :]
            for k in range(max(abs(ja - jc), abs(jb - jd)) // 2, min(ja + jc, jb + jd) // 2 + 1):
                if (la + lc + k) % 2 or (lb + ld + k) % 2:
                    continue
                ang = _sgn((jb + jc + J2) // 2 + k) * sixj2(ja, jb, J2, jd, jc, 2 * k) \
                    * _sgn(k) * reduced_c(ka, kc, k) * reduced_c(kb, kd, k)
                if ang:
                    blk += ang * ints.Rk(k, a, b, c, d)
            for k in range(max(abs(ja - jd), abs(jb - jc)) // 2, min(ja + jd, jb + jc) // 2 + 1):
                if (la + ld + k) % 2 or (lb + lc + k) % 2:
                    continue
                ang = _sgn((jb + jc) // 2 + k) * sixj2(ja, jb, J2, jc, jd, 2 * k) \
                    * _sgn(k) * reduced_c(ka, kd, k) * reduced_c(kb, kc, k)
                if ang:
                    blk += ang * ints.Rk(k, a, b, d, c)
            blk *= eta[P][:, None] * eta[Q][None, :]
            H[np.ix_(P, Q)] = blk
            H[np.ix_(Q, P)] = blk.T
    H[np.arange(N), np.arange(N)] += np.array([orb.eps(int(x)) for x in A]) + np.array([orb.eps(int(x)) for x in B])
    if sigma1 is not None:
        H += one_body_matrix(sigma1, basis, J2, [orb.kappa(i) for i in range(len(orb))])
    return H


def coulomb_J(orb: Orbitals, a: int, b: int, c: int, d: int, J2: int) -> float:
    """<ab; J|V|cd; J> without the eta normalisation factors (J2 = 2J)."""
    ja, jb, jc, jd = (_j2(orb.kappa(i)) for i in (a, b, c, d))
    la, lb, lc, ld = (_l(orb.kappa(i)) for i in (a, b, c, d))
    tot = 0.0
    kmin = max(abs(ja - jc), abs(jb - jd)) // 2
    kmax = min(ja + jc, jb + jd) // 2
    for k in range(kmin, kmax + 1):
        if (la + lc + k) % 2 or (lb + ld + k) % 2:
            continue
        x = orb.X(k, a, b, c, d)
        if x:
            tot += _sgn((jb + jc + J2) // 2 + k) * sixj2(ja, jb, J2, jd, jc, 2 * k) * x
    kmin = max(abs(ja - jd), abs(jb - jc)) // 2
    kmax = min(ja + jd, jb + jc) // 2
    for k in range(kmin, kmax + 1):
        if (la + ld + k) % 2 or (lb + lc + k) % 2:
            continue
        x = orb.X(k, a, b, d, c)
        if x:
            tot += _sgn((jb + jc) // 2 + k) * sixj2(ja, jb, J2, jc, jd, 2 * k) * x
    return tot


# ---------------------------------------------------------------- configuration states

def csfs(orb: Orbitals, J2: int, parity: int) -> list[tuple[int, int]]:
    """Pairs (a <= b) that couple to J (J2 = 2J) with parity (+1 even, -1 odd)."""
    out = []
    n = len(orb)
    for a in range(n):
        for b in range(a, n):
            ka, kb = orb.kappa(a), orb.kappa(b)
            if _sgn(_l(ka) + _l(kb)) != parity:
                continue
            ja, jb = _j2(ka), _j2(kb)
            if not (abs(ja - jb) <= J2 <= ja + jb):
                continue
            if a == b and (J2 // 2) % 2:               # two electrons in one orbital: J even only
                continue
            out.append((a, b))
    return out


def ci_matrix(orb: Orbitals, basis: Sequence[tuple[int, int]], J2: int) -> np.ndarray:
    N = len(basis)
    H = np.zeros((N, N))
    eta = [1 / math.sqrt(2) if a == b else 1.0 for a, b in basis]
    for p, (a, b) in enumerate(basis):
        H[p, p] += orb.eps(a) + orb.eps(b)
        for q in range(p, N):
            c, d = basis[q]
            v = eta[p] * eta[q] * coulomb_J(orb, a, b, c, d, J2)
            H[p, q] += v
            if q != p:
                H[q, p] += v
    return H


# ---------------------------------------------------------------- results

@dataclass(frozen=True)
class CIState:
    J: float
    parity: int
    energy_au: float                     # relative to the M2+ core
    composition: list[tuple[str, float]] # leading jj configurations and weights
    label: str                           # leading nonrelativistic configuration and LS term


@dataclass
class CIResult:
    Z: int
    states: list[CIState]
    n_orbitals: int
    sizes: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------- LS labels
#
# A state's LS term is read by projecting it onto LS-coupled states of each nonrelativistic
# configuration n1l1 n2l2, built (like the jj states) as antisymmetric two-electron amplitudes over
# the uncoupled spin-orbitals (ml, ms) of the two shells; the radial difference between j = l -+ 1/2
# is ignored for the label only.

def _cg(j1: int, m1: int, j2: int, m2: int, J: int, M: int) -> float:
    """<j1 m1 j2 m2 | J M> (doubled arguments)."""
    if m1 + m2 != M:
        return 0.0
    return _sgn((j1 - j2 + M) // 2) * math.sqrt(J + 1) * threej2(j1, j2, J, m1, m2, -M)


def _nl(orb: Orbitals, i: int) -> tuple[int, int]:
    """(n, l) of CI orbital i, from its label."""
    lab = orb.label[i]
    n = int(lab[: len(lab) - len(lab.lstrip("0123456789"))])
    return n, _l(orb.kappa(i))


def _spin_orbitals(shells: list[tuple[int, int]]) -> dict[tuple, int]:
    idx: dict[tuple, int] = {}
    for sh in shells:
        l = sh[1]
        for ml in range(-l, l + 1):
            for ms in (-1, 1):
                idx[(sh, ml, ms)] = len(idx)
    return idx


def _jj_vec(idx: dict, sh: tuple[int, int], j2: int, m2: int) -> np.ndarray:
    """|n l j m> in the uncoupled spin-orbitals: sum <1/2 ms l ml | j m> |ml ms>, spin coupled first,
    the phase of the spin-angle functions behind ``reduced_c`` (see ``rydberg_stark.zeeman._cg``)."""
    v = np.zeros(len(idx))
    l = sh[1]
    for ms in (-1, 1):
        ml2 = m2 - ms
        if ml2 % 2 or abs(ml2 // 2) > l:
            continue
        v[idx[(sh, ml2 // 2, ms)]] = _cg(1, ms, 2 * l, ml2, j2, m2)
    return v


def _pair(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """a+_u a+_w |0> as an antisymmetric amplitude matrix (first-quantised, normalised for u != w)."""
    return (np.outer(u, w) - np.outer(w, u)) / math.sqrt(2)


def _ls_states(idx: dict, s1: tuple[int, int], s2: tuple[int, int], J2: int) -> dict[tuple[int, int], np.ndarray]:
    """Normalised LS states (L, S) of configuration s1 s2 at J, M = J.  Coupled as (S, L) J, the
    same order as each electron's (s, l) j in ``_jj_vec``: coupling L first instead flips the sign of
    every term with L + S - J odd (3P1, 3D2, ...) and swaps 3P1/1P1 near the LS limit."""
    l1, l2 = s1[1], s2[1]
    out = {}
    for S in (0, 1):
        for L in range(abs(l1 - l2), l1 + l2 + 1):
            if not (abs(L - S) <= J2 // 2 <= L + S):
                continue
            C = np.zeros((len(idx), len(idx)))
            for ML in range(-L, L + 1):
                MS = J2 // 2 - ML
                if abs(MS) > S:
                    continue
                c1 = _cg(2 * S, 2 * MS, 2 * L, 2 * ML, J2, J2)      # S first, as in _jj_vec
                for m1 in range(-l1, l1 + 1):
                    m2_ = ML - m1
                    if abs(m2_) > l2:
                        continue
                    c2 = _cg(2 * l1, 2 * m1, 2 * l2, 2 * m2_, 2 * L, 2 * ML)
                    for sa in (-1, 1):
                        sb = 2 * MS - sa
                        if abs(sb) != 1:
                            continue
                        c3 = _cg(1, sa, 1, sb, 2 * S, 2 * MS)
                        if c1 * c2 * c3 == 0:
                            continue
                        u = np.zeros(len(idx))
                        w = np.zeros(len(idx))
                        u[idx[(s1, m1, sa)]] = 1.0
                        w[idx[(s2, m2_, sb)]] = 1.0
                        C += c1 * c2 * c3 * _pair(u, w)
            nrm = math.sqrt(float(np.sum(C * C)))
            if nrm > 1e-9:
                out[(L, S)] = C / nrm
    return out


def ls_weights(orb: Orbitals, basis: Sequence[tuple[int, int]], v: np.ndarray, J2: int) -> dict[tuple, float]:
    """Weight of each (configuration, L, S) in the CI state v."""
    groups: dict[tuple, list[int]] = {}
    for p, (a, b) in enumerate(basis):
        key = tuple(sorted((_nl(orb, a), _nl(orb, b))))
        groups.setdefault(key, []).append(p)
    out: dict[tuple, float] = {}
    for key, rows in groups.items():
        if sum(v[p] ** 2 for p in rows) < 1e-4:
            continue
        s1, s2 = key
        shells = [s1] if s1 == s2 else [s1, s2]
        idx = _spin_orbitals(shells)
        psi = np.zeros((len(idx), len(idx)))
        for p in rows:
            a, b = basis[p]
            ka, kb = orb.kappa(a), orb.kappa(b)
            ja, jb = _j2(ka), _j2(kb)
            sa, sb = _nl(orb, a), _nl(orb, b)
            eta = 1 / math.sqrt(2) if a == b else 1.0
            C = np.zeros((len(idx), len(idx)))
            for ma in range(-ja, ja + 1, 2):
                mb = J2 - ma
                if abs(mb) > jb:
                    continue
                cg = _cg(ja, ma, jb, mb, J2, J2)
                if cg:
                    C += cg * _pair(_jj_vec(idx, sa, ja, ma), _jj_vec(idx, sb, jb, mb))
            psi += v[p] * eta * C
        for (L, S), phi in _ls_states(idx, s1, s2, J2).items():
            amp = float(np.sum(phi * psi))
            if amp * amp > 1e-8:
                out[(key, L, S)] = out.get((key, L, S), 0.0) + amp * amp
    return out


def _conf_text(key: tuple) -> str:
    (n1, l1), (n2, l2) = key
    a, b = f"{n1}{L_LETTERS[l1]}", f"{n2}{L_LETTERS[l2]}"
    return f"{a}²" if (n1, l1) == (n2, l2) else f"{a}{b}"


def solve(orb: Orbitals, J2: int, parity: int, nroots: int = 6, sig: Sigma1 | None = None,
          sig2: Sigma2 | None = None) -> list[CIState]:
    """The lowest nroots CI states of J = J2/2 and parity; sig adds the core polarisation Sigma_1,
    sig2 its two-body screening Sigma_2."""
    basis = csfs(orb, J2, parity)
    if not basis:
        return []
    ints = getattr(orb, "_ints", None)
    if ints is None:
        ints = orb._ints = Integrals(orb)
    H = ci_matrix_fast(orb, ints, basis, J2, None if sig is None else sig.matrix)
    if sig2 is not None:
        H += sigma2_matrix(orb, sig2, basis, J2)
    E, V = eigh(H)
    out = []
    for i in range(min(nroots, len(E))):
        v = V[:, i]
        w = v ** 2
        order = np.argsort(-w)[:4]
        comp = [(f"{orb.label[basis[o][0]]} {orb.label[basis[o][1]]}", float(w[o])) for o in order]
        lw = ls_weights(orb, basis, v, J2)
        label = "?"
        if lw:
            key, L, S = max(lw, key=lambda t: lw[t])
            label = f"{_conf_text(key)} {2 * S + 1}{'SPDFGHIK'[L]}{J2 // 2}"
        out.append(CIState(J2 / 2, parity, float(E[i]), comp, label))
    return out


# ---------------------------------------------------------------- core polarisation (Sigma_1)

@dataclass
class Sigma1:
    """The one-body core polarisation Sigma(2)(E) of ``dhf_sigma`` on the CI orbitals.

    Sigma is energy dependent.  Its matrix element between CI orbitals p, q (one kappa) is taken at
    the Brueckner energies of the M+ ion: E_p solves E_p = eig_p(eps + lam Sigma(E_p)) in the CI
    orbitals of that kappa, and

        Sigma_1[p, q] = lam (Sigma_pq(E_p) + Sigma_pq(E_q)) / 2,

    so the one-electron spectrum of h + Sigma_1 reproduces the Brueckner levels of M+ (to the
    symmetrisation), and orbitals above the nodes keep Sigma at the top node (as ``Brueckner``)."""
    matrix: np.ndarray                    # [n, n] over the CI orbitals (block diagonal in kappa)
    nodes: np.ndarray
    lam: dict[int, float]
    ion_au: dict[int, np.ndarray]         # kappa -> Brueckner energies E_p of M+ (a.u.)
    S: dict[int, np.ndarray] = field(default_factory=dict, repr=False)   # kappa -> [node, p, q]


def _lagrange(nodes: np.ndarray, E: float) -> np.ndarray:
    E = float(np.clip(E, nodes.min(), nodes.max()))
    n = len(nodes)
    return np.array([np.prod([(E - nodes[j]) / (nodes[i] - nodes[j]) for j in range(n) if j != i])
                     for i in range(n)])


def sigma1(orb: Orbitals, *, lam: dict[int, float] | None = None, nodes: Sequence[float] | None = None,
           S: dict[int, np.ndarray] | None = None, shift: float = 0.0, kappas: Sequence[int] | None = None,
           progress: Callable[[str], None] | None = None) -> Sigma1:
    """Sigma_1 on the CI orbitals.  S: Sigma at the nodes from an earlier call (or a cache), to
    rescale without rebuilding; lam: scale factor per kappa (default 1, ab initio)."""
    say = progress or (lambda _m: None)
    mb = orb.mb
    kaps = list(orb.per_kappa) if kappas is None else list(kappas)
    if nodes is None:
        e0 = min(orb.eps(i) for i in range(len(orb)))
        nodes = _nodes(1.3 * e0, -0.004)
    nd = np.asarray(nodes, float)
    lam = {k: 1.0 for k in kaps} | dict(lam or {})
    S = dict(S or {})
    n = len(orb)
    M = np.zeros((n, n))
    ion: dict[int, np.ndarray] = {}
    for kap in kaps:
        idx = np.array([i for i in range(n) if orb.kappa(i) == kap])
        m = idx.size
        if kap not in S:
            say(f"Sigma_1 {kappa_label(0, kap)[1:]} ...")
            S[kap] = sigma2_matrices(mb, kap, nd)[:, :m, :m]
        sg = np.array([orb.sign[i] for i in idx])
        Sk = S[kap] * sg[None, :, None] * sg[None, None, :] * lam[kap]
        eps = np.array([orb.eps(int(i)) for i in idx])
        E = eps.copy()
        for p in range(m):                              # Brueckner energy of each ion level
            for _ in range(40):
                e_new = eigh(np.diag(eps) + np.tensordot(_lagrange(nd, E[p]), Sk, axes=1), eigvals_only=True)[p]
                done = abs(e_new - E[p]) < 1e-11
                E[p] = e_new
                if done:
                    break
        Sig = np.array([np.tensordot(_lagrange(nd, e + shift), Sk, axes=1) for e in E])   # Sigma(E_p + shift)
        blk = 0.5 * (Sig[np.arange(m), np.arange(m), :] + Sig[np.arange(m), np.arange(m), :].T)
        # blk[p, q] = (Sigma(E_p)[p, q] + Sigma(E_q)[q, p]) / 2, Sigma symmetric
        M[np.ix_(idx, idx)] = blk
        ion[kap] = E
    return Sigma1(M, nd, lam, ion, S)


# ---------------------------------------------------------------- two-body core polarisation (Sigma_2)
#
# The second-order two-body part of H_eff for two valence electrons over a closed core, intermediate
# states with at least one core hole (checked against a Fock-space brute force):
#
#   Sigma2(vw, xy) = T(vwxy) - T(wvxy) - T(vwyx) + T(wvyx) + sum_{a,b core} g_vwab gt_abxy / (e_a + e_b - e_v - e_w)
#   T(vwxy) = sum_{n core, m excited} gt_vmxn gt_wnym / (e_x + e_n - e_v - e_m),     gt_pqrs = g_pqrs - g_pqsr
#
# with ket-energy denominators (the CI matrix is symmetrised).  It is S(vw, xy) - S(vw, yx), with S of
# the Coulomb's angular form S = sum_k Y_k(vwxy) [t^k(v,x) . t^k(w,y)] (t: unit reduced tensors), so Y_k
# enters the CI matrix as c_k c_k R_k does, for every k the triangles allow (a pair can change parity):
#   S(vw, xy) = D(vw, xy) + D(wv, yx) + B(vw, xy)
#   D: screening g_vmxn g_wnym, the vertex exchanges -g_vmnx g_wnym and -g_vmxn g_wnmy (den. as T), and
#      the crossed ladder -g_vmny g_wnmx / (e_y + e_n - e_v - e_m);   B: the two-hole ladder g_vwab g_abxy.
# Each was reduced with 6j algebra and checked against explicit m sums.

@functools.cache
def _phi(A: int, B: int, k: int, ja: int, jc: int, ji: int) -> float:
    """[t^A(a,i) t^B(i,c)]^k reduced, summed over i (unit reduced t; j doubled)."""
    return _sgn(k + (ja + jc) // 2) * math.sqrt(2 * k + 1) * sixj2(2 * A, 2 * B, 2 * k, jc, ja, ji)


@functools.cache
def _Zc(K1: int, K2: int, k1: int) -> float:
    return sum(_sgn(q) * _cg(2 * K1, 2 * q, 2 * K2, 0, 2 * k1, 2 * q) * _cg(2 * k1, 2 * q, 2 * K1, -2 * q, 2 * K2, 0)
               for q in range(-min(K1, k1), min(K1, k1) + 1))


@functools.cache
def _W4(K1: int, K2: int, k: int) -> float:
    return sum(_cg(2 * K1, 2 * q, 2 * K2, -2 * q, 2 * k, 0) * _cg(2 * K2, 2 * q, 2 * K1, -2 * q, 2 * k, 0)
               for q in range(-min(K1, K2), min(K1, K2) + 1))


@functools.cache
def _WB(K1: int, K2: int, k: int) -> float:
    return sum(_cg(2 * K1, 2 * q, 2 * K2, -2 * q, 2 * k, 0) * _cg(2 * K1, -2 * q, 2 * K2, 2 * q, 2 * k, 0)
               for q in range(-min(K1, K2), min(K1, K2) + 1))


@functools.cache
def _G2(ja: int, jc: int, ji: int, jl: int, K1: int, k: int) -> float:
    """Chain a -K1- i -k- l -K1- c, reduced to rank k between a and c (j doubled)."""
    return sum(_Zc(K1, k, k1) * _phi(K1, k, k1, ja, jl, ji) * _phi(k1, K1, k, ja, jc, jl)
               for k1 in range(abs(K1 - k), K1 + k + 1))


def _by_j(fn: Callable[..., float], *js: np.ndarray) -> np.ndarray:
    """fn over the j values of several index sets, as an array [len(js[0]), len(js[1]), ...]."""
    uniq = [np.unique(j) for j in js]
    tab = np.array([fn(*map(int, t)) for t in itertools.product(*uniq)]).reshape([u.size for u in uniq])
    return tab[np.ix_(*[np.searchsorted(u, j) for u, j in zip(uniq, js)])]


def _pairs(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """sum_N A[v, x, N] B[w, y, N] as [v, w, x, y] (one matrix product)."""
    s1, s2 = A.shape[:2]
    t1, t2 = B.shape[:2]
    out = A.reshape(s1 * s2, -1) @ B.reshape(t1 * t2, -1).T
    return out.reshape(s1, s2, t1, t2).transpose(0, 2, 1, 3)


@dataclass
class Sigma2:
    """Y_k(vwxy) of S over the CI orbitals ``sub``: Y[k][v, w, x, y] (positions in sub)."""
    sub: list[int]
    Y: dict[int, np.ndarray]


def sigma2(orb: Orbitals, sub: Sequence[int] | None = None, *, n_virtual: int | None = None,
           shift: float = 0.0, chunk: int = 64, progress: Callable[[str], None] | None = None) -> Sigma2:
    """Sigma_2 on the CI orbitals ``sub`` (default all).  n_virtual: excited MBPT states per kappa in
    the sums over m (default all).  shift: added to the valence energies in the denominators (a.u.).
    The sums over m run in blocks of ``chunk`` states, which bounds the memory (~ len(sub)^2 x core x
    chunk per multipole)."""
    say = progress or (lambda _m: None)
    mb = orb.mb
    sub = list(range(len(orb))) if sub is None else list(sub)
    V = [orb.orbs[i] for i in sub]
    M = [o for kap in mb.kappas for o in mb.excited(kap)[:n_virtual]]
    D: dict[int, np.ndarray] = {}
    B: dict[int, np.ndarray] = {}
    for i0 in range(0, len(M), chunk):
        say(f"Sigma_2: excited states {i0 + 1}-{min(i0 + chunk, len(M))} of {len(M)} ...")
        d, bb = _sigma2_part(mb, V, M[i0:i0 + chunk], shift, i0 == 0)
        for k in d:
            D[k] = D.get(k, 0.0) + d[k]
            B[k] = B.get(k, 0.0) + bb[k]
    return Sigma2(sub, {k: D[k] + D[k].transpose(1, 0, 3, 2) + B[k] for k in D})


def _sigma2_part(mb: MBPT, V: list[Orb], M: list[Orb], shift: float,
                 with_B: bool) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """D and B (see sigma2) with the sums over excited states restricted to M; B only if with_B."""
    C = list(mb.core)
    s, nC, nM = len(V), len(C), len(M)
    kv, kc, km = [o.kappa for o in V], [o.kappa for o in C], [o.kappa for o in M]
    jv, jc, jm = (np.array([_j2(k) for k in ks]) for ks in (kv, kc, km))
    ev, ec, em = (np.array([o.eps for o in X]) for X in (V, C, M))
    ev = ev + shift
    Kmax = (int(jv.max()) + int(jc.max())) // 2      # each multipole meets a valence-core or valence-valence vertex
    kmax = int(jv.max())

    def cm(ka: Sequence[int], kb: Sequence[int], K: int) -> np.ndarray:
        return np.array([[reduced_c(x, y, K) for y in kb] for x in ka])

    def rho(A: Sequence[Orb], B: Sequence[Orb]) -> np.ndarray:
        return np.array([_rho(x, y) for x in A for y in B])

    b, w = mb.b, mb.w
    r_vv, r_cm, r_vc, r_mv = rho(V, V), rho(C, M), rho(V, C), rho(M, V)
    RA, RB, RC = {}, {}, {}
    for K in range(Kmax + 1):
        y_cm = psi_k(b, r_cm, K)
        RA[K] = ((r_vv * w) @ y_cm.T).reshape(s, s, nC, nM)          # [v, x, n, m]  rho_vx . rho_nm
        y_vc = psi_k(b, r_vc, K)
        RB[K] = (y_vc @ (r_mv * w).T).reshape(s, nC, nM, s)          # [a, n, m, c]  rho_an . rho_mc
        RC[K] = ((r_vc * w) @ y_vc.T).reshape(s, nC, s, nC)          # [v, a, w, b]  rho_va . rho_wb
    Ks = range(max(Kmax, kmax) + 1)
    cvv = {K: cm(kv, kv, K) for K in Ks}
    cvc = {K: cm(kv, kc, K) for K in Ks}
    ccv = {K: cm(kc, kv, K) for K in Ks}
    cvm = {K: cm(kv, km, K) for K in Ks}
    cmv = {K: cm(km, kv, K) for K in Ks}
    ccm = {K: cm(kc, km, K) for K in Ks}
    cmc = {K: cm(km, kc, K) for K in Ks}
    den = ev[None, :, None, None] - ev[:, None, None, None] + ec[None, None, :, None] - em[None, None, None, :]
    inv1 = 1.0 / den                                                   # [v, x, n, m]: e_x + e_n - e_v - e_m
    invB = 1.0 / (ec[None, None, :, None] + ec[None, None, None, :] - ev[:, None, None, None] - ev[None, :, None, None])
    sgn_nm = _sgn(0) * np.array([[_sgn((3 * m_ + n_) // 2) for m_ in jm] for n_ in jc])
    juv = np.unique(jv)
    Dout: dict[int, np.ndarray] = {}
    Bout: dict[int, np.ndarray] = {}
    for k in range(kmax + 1):
        Dk = np.zeros((s, s, s, s))
        Bk = np.zeros((s, s, s, s))
        if k <= Kmax:
            Rk = RA[k] * cvv[k][:, :, None, None]                      # c(v,x) R(vmxn), also c(w,y) R(wnym)
            # (1) screening g_vmxn g_wnym
            A = Rk * (sgn_nm * cmc[k].T * ccm[k])[None, None] * inv1 / (2 * k + 1)
            Dk += _pairs(A, Rk)
            # (2) -g_vmnx g_wnym: chain v-n-m-x
            L = np.zeros((s, s, nC, nM))
            for K1 in range(Kmax + 1):
                G = _by_j(lambda a, c, i, l, K1=K1, k=k: _G2(a, c, i, l, K1, k), jv, jv, jc, jm)
                if np.any(G):
                    L += G * cvc[K1][:, None, :, None] * cmv[K1].T[None, :, None, :] * RB[K1].transpose(0, 3, 1, 2)
            L *= ccm[k][None, None] * inv1
            Dk -= _pairs(L, Rk)
            # (3) -g_vmxn g_wnmy: chain w-m-n-y
            Rw = np.zeros((s, s, nC, nM))
            for K2 in range(Kmax + 1):
                G = _by_j(lambda a, c, i, l, K2=K2, k=k: _G2(a, c, l, i, K2, k), jv, jv, jc, jm)
                if np.any(G):
                    Rw += G * cvm[K2][:, None, None, :] * ccv[K2].T[None, :, :, None] * RB[K2].transpose(3, 0, 1, 2)
            A = Rk * cmc[k].T[None, None] * inv1
            Dk -= _pairs(A, Rw)
        # (4) crossed ladder -g_vmny g_wnmx / (e_y + e_n - e_v - e_m)
        # (B) two-hole ladder g_vwab g_abxy / (e_a + e_b - e_v - e_w)
        for K1 in range(Kmax + 1):
            for K2 in range(Kmax + 1):
                w4, wb = _W4(K1, K2, k), _WB(K1, K2, k)
                if w4:
                    F1 = cvc[K1][:, None, :, None] * cmv[K1].T[None, :, None, :] * RB[K1].transpose(0, 3, 1, 2) * inv1
                    F2 = ccv[K2].T[:, None, :, None] * cvm[K2][None, :, None, :] * RB[K2].transpose(0, 3, 1, 2)
                    if np.any(F1) and np.any(F2):
                        for jx_ in juv:
                            for jy_ in juv:
                                xs, ys = np.nonzero(jv == jx_)[0], np.nonzero(jv == jy_)[0]
                                p1 = _by_j(lambda a, n, K1=K1, K2=K2, j=jx_, k=k: _phi(K1, K2, k, a, int(j), n), jv, jc)
                                p2 = _by_j(lambda a, m, K1=K1, K2=K2, j=jy_, k=k: _phi(K2, K1, k, a, int(j), m), jv, jm)
                                f1 = (F1[:, ys] * p1[:, None, :, None]).reshape(s, ys.size, -1)
                                f2 = (F2[xs] * p2[None, :, None, :]).reshape(xs.size, s, -1)
                                Dk[:, :, xs[:, None], ys[None, :]] -= w4 * (f1.reshape(-1, f1.shape[-1]) @ f2.reshape(-1, f2.shape[-1]).T).reshape(s, ys.size, xs.size, s).transpose(0, 3, 2, 1)
                if wb and with_B:
                    g1 = cvc[K1][:, :, None, None] * cvc[K1][None, None] * RC[K1]          # [v, a, w, b]
                    g2 = ccv[K2].T[:, :, None, None] * ccv[K2].T[None, None] * RC[K2]      # [x, a, y, b]
                    if np.any(g1) and np.any(g2):
                        g1 = g1.transpose(0, 2, 1, 3) * invB                                  # [v, w, a, b]
                        g2 = g2.transpose(0, 2, 1, 3)                                         # [x, y, a, b]
                        for jx_ in juv:
                            for jy_ in juv:
                                xs, ys = np.nonzero(jv == jx_)[0], np.nonzero(jv == jy_)[0]
                                p1 = _by_j(lambda a, n, K1=K1, K2=K2, j=jx_, k=k: _phi(K1, K2, k, a, int(j), n), jv, jc)
                                p2 = _by_j(lambda a, n, K1=K1, K2=K2, j=jy_, k=k: _phi(K1, K2, k, a, int(j), n), jv, jc)
                                t1 = g1 * p1[:, None, :, None] * p2[None, :, None, :]
                                t2 = g2[xs[:, None], ys[None, :]]
                                Bk[:, :, xs[:, None], ys[None, :]] += wb * (t1.reshape(s * s, -1) @ t2.reshape(xs.size * ys.size, -1).T).reshape(s, s, xs.size, ys.size)
        Dout[k], Bout[k] = Dk, Bk
    return Dout, Bout


def sigma2_matrix(orb: Orbitals, sig: Sigma2, basis: Sequence[tuple[int, int]], J2: int) -> np.ndarray:
    """<ab; J|Sigma_2|cd; J> over the CSFs (zero unless all four orbitals are in sig.sub), symmetrised."""
    pos = -np.ones(len(orb), int)
    pos[sig.sub] = np.arange(len(sig.sub))
    N = len(basis)
    H = np.zeros((N, N))
    eta = [1 / math.sqrt(2) if a == b else 1.0 for a, b in basis]
    j2 = [_j2(orb.kappa(i)) for i in range(len(orb))]
    rows = [p for p, (a, b) in enumerate(basis) if pos[a] >= 0 and pos[b] >= 0]
    for p in rows:
        a, b = basis[p]
        ja, jb = j2[a], j2[b]
        pa, pb = pos[a], pos[b]
        for q in rows:
            c, d = basis[q]
            jc, jd = j2[c], j2[d]
            pc, pd = pos[c], pos[d]
            v = 0.0
            for k in range(max(abs(ja - jc), abs(jb - jd)) // 2, min(ja + jc, jb + jd) // 2 + 1):
                if k in sig.Y:
                    v += _sgn((jb + jc + J2) // 2) * sixj2(ja, jb, J2, jd, jc, 2 * k) * sig.Y[k][pa, pb, pc, pd]
            for k in range(max(abs(ja - jd), abs(jb - jc)) // 2, min(ja + jd, jb + jc) // 2 + 1):
                if k in sig.Y:
                    v += _sgn((jb + jc) // 2) * sixj2(ja, jb, J2, jc, jd, 2 * k) * sig.Y[k][pa, pb, pd, pc]
            H[p, q] = eta[p] * eta[q] * v
    return 0.5 * (H + H.T)


# ---------------------------------------------------------------- one-body tensor operators (E1)

def one_body_reduced(t: np.ndarray, kappas: Sequence[int], bra: Sequence[tuple[int, int]], J2: int,
                     ket: Sequence[tuple[int, int]], Jp2: int, k: int = 1) -> np.ndarray:
    """<ab; J|| sum_i t^k(i) ||cd; J'> between CSF lists (reduced, Edmonds), t[p, q] = <p||t^k||q>:

        eta_ab eta_cd [F(ab; cd) - (-1)^(ja + jb - J) F(ba; cd)],
        F(ab; cd) = d_bd t_ac (-1)^(ja+jb+J'+k) [J,J']^(1/2) {ja J jb; J' jc k}
                  + d_ac t_bd (-1)^(ja+jd+J+k)  [J,J']^(1/2) {jb J ja; J' jd k}."""
    j = np.array([_j2(x) for x in kappas])
    A = np.array([a for a, _ in bra])[:, None]
    B = np.array([b for _, b in bra])[:, None]
    C = np.array([c for c, _ in ket])[None, :]
    D = np.array([d for _, d in ket])[None, :]
    hat = math.sqrt((J2 + 1) * (Jp2 + 1))

    def s1(ja: int, jb: int, jc: int) -> float:
        return _sgn((ja + jb + Jp2) // 2 + k) * hat * sixj2(ja, J2, jb, Jp2, jc, 2 * k)

    def s2(ja: int, jb: int, jd: int) -> float:
        return _sgn((ja + jd + J2) // 2 + k) * hat * sixj2(jb, J2, ja, Jp2, jd, 2 * k)

    def F(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        S1 = _tab3(s1, j[a], j[b], j[c])
        S2 = _tab3(s2, j[a], j[b], j[d])
        return (b == d) * t[a, c] * S1 + (a == c) * t[b, d] * S2

    eta = np.where(A == B, 1 / math.sqrt(2), 1.0) * np.where(C == D, 1 / math.sqrt(2), 1.0)
    ph = np.where(((j[A] + j[B] - J2) // 2) % 2 == 1, -1.0, 1.0)
    return eta * (F(A, B, C, D) - ph * F(B, A, C, D))


def _tab3(fn: Callable[[int, int, int], float], x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """fn(x, y, z) elementwise over broadcast integer arrays, through a table of their distinct values."""
    ux, uy, uz = np.unique(x), np.unique(y), np.unique(z)
    tab = np.array([[[fn(int(a), int(b), int(c)) for c in uz] for b in uy] for a in ux])
    return tab[np.searchsorted(ux, x), np.searchsorted(uy, y), np.searchsorted(uz, z)]


# ---------------------------------------------------------------- setup and checks

def setup(Z: int, *, lmax: int = 3, per_kappa: int = 12, rmax: float = 40.0, n_int: int = 40,
          mbpt_lmax: int | None = None, mass_number: float | None = None,
          progress: Callable[[str], None] | None = None) -> Orbitals:
    """The M2+ core, the V^(N-2) orbitals and the CI orbital set (per_kappa per kappa, l <= lmax).
    mbpt_lmax: highest l of the MBPT basis (the virtual sums of Sigma_1; default lmax)."""
    say = progress or (lambda _m: None)
    core_nl, nv = one_valence_configuration(Z, charge=1)       # the M+ ion: M2+ core + one electron
    m = _Model(Z, core_nl, nv, 0.0, 0.0, mass_number)
    say("DHF M2+ core ...")
    m.scf_core()
    m.setup_valence()
    mb = MBPT(m, lmax=max(lmax, mbpt_lmax or lmax), rmax=rmax, n_int=n_int)
    kaps = [k for k in mb.kappas if _l(k) <= lmax]
    return Orbitals(mb, {k: per_kappa for k in kaps})


def mscheme_check(orb: Orbitals, basis: Sequence[tuple[int, int]], J2: int) -> float:
    """Largest difference between the coupled CI matrix and one built from Slater determinants
    (m-scheme, M = J) projected onto the coupled states.  Checks phases and 6j algebra."""
    # determinants |a ma, b mb> with ma + mb = M
    M2 = J2
    dets: list[tuple[int, int, int, int]] = []
    idx: dict[tuple[int, int, int, int], int] = {}
    for a in range(len(orb)):
        for ma in range(-_j2(orb.kappa(a)), _j2(orb.kappa(a)) + 1, 2):
            for b in range(len(orb)):
                for mb_ in range(-_j2(orb.kappa(b)), _j2(orb.kappa(b)) + 1, 2):
                    if ma + mb_ != M2 or (a, ma) >= (b, mb_):
                        continue
                    idx[(a, ma, b, mb_)] = len(dets)
                    dets.append((a, ma, b, mb_))

    def gk(a, ma, b, mb_, c, mc, d, md):
        """<a ma, b mb|1/r12|c mc, d md> (no antisymmetry)."""
        if ma + mb_ != mc + md:
            return 0.0
        tot = 0.0
        ka, kb, kc, kd = (orb.kappa(i) for i in (a, b, c, d))
        ja, jb, jc, jd = (_j2(x) for x in (ka, kb, kc, kd))
        for k in range(12):
            q2 = mc - ma
            if abs(q2) > 2 * k:
                continue
            xa = reduced_c(ka, kc, k)
            xb = reduced_c(kb, kd, k)
            if xa == 0 or xb == 0:
                continue
            ang = (_sgn((ja - ma) // 2) * threej2(ja, 2 * k, jc, -ma, ma - mc, mc) * xa
                   * _sgn((jb - mb_) // 2) * threej2(jb, 2 * k, jd, -mb_, mb_ - md, md) * xb
                   * _sgn((mc - ma) // 2))
            if ang:
                tot += ang * orb.R(k, a, b, c, d)
        return tot

    nd = len(dets)
    Hd = np.zeros((nd, nd))
    for p, (a, ma, b, mb_) in enumerate(dets):
        for q, (c, mc, d, md) in enumerate(dets):
            Hd[p, q] = gk(a, ma, b, mb_, c, mc, d, md) - gk(a, ma, b, mb_, d, md, c, mc)
    # coupled states in the determinant basis
    U = np.zeros((nd, len(basis)))
    for col, (a, b) in enumerate(basis):
        ja, jb = _j2(orb.kappa(a)), _j2(orb.kappa(b))
        eta = 1 / math.sqrt(2) if a == b else 1.0
        for ma in range(-ja, ja + 1, 2):
            mb_ = M2 - ma
            if abs(mb_) > jb:
                continue
            cg = _sgn((ja - jb + M2) // 2) * math.sqrt(J2 + 1) * threej2(ja, jb, J2, ma, mb_, -M2)
            if (a, ma) < (b, mb_):
                U[idx[(a, ma, b, mb_)], col] += eta * cg
            elif (a, ma) > (b, mb_):
                U[idx[(b, mb_, a, ma)], col] -= eta * cg
    Vc = U.T @ Hd @ U
    Vj = ci_matrix(orb, basis, J2) - np.diag([orb.eps(a) + orb.eps(b) for a, b in basis])
    return float(np.max(np.abs(Vc - Vj)))



def sigma2_mscheme_check(orb: Orbitals, sig: Sigma2, basis: Sequence[tuple[int, int]], J2: int,
                         n_virtual: int | None = None) -> float:
    """Largest difference between sigma2_matrix and the m-scheme Sigma_2 formula over Slater
    determinants projected onto the coupled states (checks the whole reduction; small bases only)."""
    mb = orb.mb
    allo = [orb.orbs[i] for i in sig.sub]
    nv = len(allo)
    allo += list(mb.core)
    nc = len(allo) - nv
    allo += [o for kap in mb.kappas for o in mb.excited(kap)[:n_virtual]]
    r, w, cum = mb.b.r, mb.w, mb.b.cumint

    @functools.cache
    def R(k: int, a: int, b: int, c: int, d: int) -> float:
        f, g_ = _rho(allo[a], allo[c]), _rho(allo[b], allo[d])
        return float(np.sum(w * f / r ** (k + 1) * cum(g_ * r ** k)) + np.sum(w * g_ / r ** (k + 1) * cum(f * r ** k)))

    def so(rng: range) -> list[tuple[int, int]]:
        return [(i, m) for i in rng for m in range(-_j2(allo[i].kappa), _j2(allo[i].kappa) + 1, 2)]

    def g(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int], d: tuple[int, int]) -> float:
        (A, ma), (B, mb_), (Cc, mc), (Dd, md) = a, b, c, d
        if ma + mb_ != mc + md:
            return 0.0
        ka, kb, kc, kd = (allo[i].kappa for i in (A, B, Cc, Dd))
        ja, jb, jc, jd = (_j2(x) for x in (ka, kb, kc, kd))
        tot = 0.0
        for k in range(max(abs(ja - jc), abs(jb - jd)) // 2, min(ja + jc, jb + jd) // 2 + 1):
            xa, xb = reduced_c(ka, kc, k), reduced_c(kb, kd, k)
            if xa and xb:
                ang = (_sgn((ja - ma) // 2) * threej2(ja, 2 * k, jc, -ma, ma - mc, mc) * xa
                       * _sgn((jb - mb_) // 2) * threej2(jb, 2 * k, jd, -mb_, mb_ - md, md) * xb * _sgn((mc - ma) // 2))
                if ang:
                    tot += ang * R(k, A, B, Cc, Dd)
        return tot

    def gt(a, b, c, d):
        return g(a, b, c, d) - g(a, b, d, c)

    e = [o.eps for o in allo]
    cs, ms_, vs = so(range(nv, nv + nc)), so(range(nv + nc, len(allo))), so(range(nv))

    def T(v, w_, x, y):
        return sum(gt(v, m, x, n) * gt(w_, n, y, m) / (e[x[0]] + e[n[0]] - e[v[0]] - e[m[0]])
                   for n in cs for m in ms_)

    def sig2(v, w_, x, y):
        tot = T(v, w_, x, y) - T(w_, v, x, y) - T(v, w_, y, x) + T(w_, v, y, x)
        return tot + sum(g(v, w_, a, b_) * gt(a, b_, x, y) / (e[a[0]] + e[b_[0]] - e[v[0]] - e[w_[0]])
                         for a in cs for b_ in cs)

    dets = [(p, q) for p in range(len(vs)) for q in range(p + 1, len(vs)) if vs[p][1] + vs[q][1] == J2]
    idx = {d: i for i, d in enumerate(dets)}
    Hd = np.array([[sig2(vs[p1], vs[p2], vs[q1], vs[q2]) for (q1, q2) in dets] for (p1, p2) in dets])
    where = {so_: i for i, so_ in enumerate(vs)}
    pos = {ci: p for p, ci in enumerate(sig.sub)}
    U = np.zeros((len(dets), len(basis)))
    for col, (a, b) in enumerate(basis):
        ja, jb = _j2(orb.kappa(a)), _j2(orb.kappa(b))
        eta = 1 / math.sqrt(2) if a == b else 1.0
        for ma in range(-ja, ja + 1, 2):
            mb_ = J2 - ma
            if abs(mb_) > jb:
                continue
            i1, i2 = where[(pos[a], ma)], where[(pos[b], mb_)]
            if i1 < i2:
                U[idx[(i1, i2)], col] += eta * _cg(ja, ma, jb, mb_, J2, J2)
            elif i1 > i2:
                U[idx[(i2, i1)], col] -= eta * _cg(ja, ma, jb, mb_, J2, J2)
    Vc = U.T @ Hd @ U
    return float(np.max(np.abs(0.5 * (Vc + Vc.T) - sigma2_matrix(orb, sig, basis, J2))))


# ---------------------------------------------------------------- one call: levels, E1 lines, lifetimes

CIMBPT_VERSION = 1            # bump when cached Sigma changes meaning (invalidates caches)
_A_COEF = 2.02613e18          # A (s-1) = _A_COEF * S (a.u.) / ((2J_u + 1) lambda^3 (Angstrom))


@dataclass(frozen=True)
class CILevel:
    label: str                       # leading configuration and LS term, e.g. '5s5p 3P1'
    J: float
    parity: int                      # +1 even, -1 odd
    energy_cm: float                 # above the ground level
    composition: tuple[tuple[str, float], ...]
    lifetime_s: float | None         # E1 to the computed lower levels; None: no E1 decay (metastable)


@dataclass(frozen=True)
class CILine:
    upper: str
    lower: str
    wavelength_nm: float             # vacuum, from the computed energies
    d_au: float                      # |<lower||D||upper>|, RPA-dressed (length form)
    d_bare_au: float                 # without the core's RPA response
    A_s: float                       # Einstein A (s-1)


@dataclass(frozen=True)
class CIClock:
    """The 1S0 - 3P0 pair: scalar polarisabilities (a.u.) and what follows from them."""
    ground: str
    excited: str
    alpha0_ground: float             # static, valence (whole CI spectrum) + core (RPA)
    alpha0_excited: float
    alpha_core: float                # the M2+ core's RPA polarisability, in both
    bbr_shift_hz: float              # static blackbody shift of the line at 300 K
    magic_nm: tuple[float, ...]      # wavelengths (vacuum) where the two are equal, 400-2000 nm
    curve_nm: tuple[float, ...]      # alpha(omega) of both on a wavelength grid
    curve_ground: tuple[float, ...]
    curve_excited: tuple[float, ...]
    requested: tuple[tuple[float, float, float], ...]   # (nm, alpha ground, alpha excited) for clock_nm
    energies: str                    # 'CI' or 'measured where given'


@dataclass(frozen=True)
class CISpectrum:
    """One level's RPA-dressed reduced dipoles to every CI state of the E1-allowed symmetries: the
    complete set (bound levels and the discretised continuum of the basis cavity) that sums over
    states such as alpha(omega) need.  Rows: (J, parity, energy above the ground level in cm-1,
    |<level||D||state>| in a.u., label of a computed level or '')."""
    level: int                        # index into CIMBPTResult.levels
    states: tuple[tuple[float, int, float, float, str], ...]


@dataclass(frozen=True)
class CIMBPTResult:
    Z: int
    removal_cm: float                # two-electron removal energy of the ground level
    levels: tuple[CILevel, ...]
    lines: tuple[CILine, ...]
    clock: CIClock | None            # polarisabilities, magic wavelengths, BBR shift of 1S0 - 3P0
    scale_factors: dict[str, float]  # Sigma_1 lambda per kappa ('s1/2': ...); 1 = ab initio
    model: str                       # 'CI', 'CI+Sigma1', 'CI+Sigma1+Sigma2'
    settings: dict[str, float]
    spectra: tuple[CISpectrum, ...] = ()   # each level's E1 dipoles to the whole CI spectrum


def _diag(orb: Orbitals, J2: int, parity: int, nroots: int, sig: Sigma1 | None, sig2: Sigma2 | None):
    basis = csfs(orb, J2, parity)
    if not basis:
        return basis, np.zeros(0), np.zeros((0, 0))
    if orb._ints is None:
        orb._ints = Integrals(orb)
    H = ci_matrix_fast(orb, orb._ints, basis, J2, None if sig is None else sig.matrix)
    if sig2 is not None:
        H += sigma2_matrix(orb, sig2, basis, J2)
    E, V = eigh(H)
    return basis, E[:nroots], V[:, :nroots]


def _label(orb: Orbitals, basis, v: np.ndarray, J2: int) -> str:
    lw = ls_weights(orb, basis, v, J2)
    if not lw:
        return "?"
    key, L, S = max(lw, key=lambda t: lw[t])
    return f"{_conf_text(key)} {2 * S + 1}{'SPDFGHIK'[L]}{J2 // 2}"


def fit_scale(orb: Orbitals, sig: Sigma1, ion_cm: dict[int, float]) -> dict[int, float]:
    """lambda per kappa so that the lowest ion level of each kappa in ion_cm (cm-1, relative to the
    M2+ core, negative) is reproduced; kappas without a target borrow the mean of the nearest l."""
    from scipy.optimize import brentq
    lam: dict[int, float] = {}
    for kap, target in ion_cm.items():
        if kap not in sig.S:
            continue

        def miss(x: float, kap: int = kap, target: float = target) -> float:
            one = sigma1(orb, nodes=sig.nodes, S={kap: sig.S[kap]}, lam={kap: x}, kappas=[kap])
            return one.ion_au[kap][0] * HARTREE_TO_CM1 - target
        try:
            lam[kap] = float(brentq(miss, 0.3, 1.6, xtol=1e-7))
        except ValueError:
            continue
    fitted = dict(lam)
    for kap in sig.S:
        if kap not in lam:
            l = _l(kap)
            near = sorted({_l(k) for k in fitted}, key=lambda x: (abs(x - l), -x))
            lam[kap] = float(np.mean([v for k, v in fitted.items() if _l(k) == near[0]])) if near else 1.0
    return lam


def compute(Z: int, *, lmax: int = 3, per_kappa: int = 12, mbpt_lmax: int = 5, n_int: int = 40,
            sigma1_on: bool = True, sigma2_on: bool = True, sigma2_per_kappa: int = 6, sigma2_lmax: int = 3,
            ion_cm: dict[int, float] | None = None, J_max: int = 3, nroots: int = 4,
            e1: bool = True, clock: bool = True, clock_nm: Sequence[float] = (), spectra: bool = True,
            measured_cm: dict[str, float] | None = None,
            cache: dict | None = None, progress: Callable[[str], None] | None = None) -> CIMBPTResult:
    """CI+MBPT levels, E1 lines and lifetimes of a two-valence atom (Ca, Sr, Ba).

    ion_cm      {kappa: lowest M+ level of that kappa, cm-1 relative to the M2+ core (negative)}: Sigma_1
                is scaled to reproduce them (kappa = -1 from the ion's ionization energy); None: ab initio
    J_max       levels of J = 0..J_max, both parities, nroots each
    clock       polarisabilities of the ground 1S0 and the lowest 3P0 (sum over the whole CI spectrum of
                J = 1, plus the core's RPA polarisability), their magic wavelengths and the static
                blackbody shift of the 1S0-3P0 line; clock_nm: wavelengths for alpha(omega)
    spectra     each computed level's dipoles to the whole CI spectrum (CISpectrum; |D| >= 1e-3 a.u.)
    measured_cm {label: measured energy above the ground, cm-1}: if given, the clock sums use these
                energies: each computed level takes the measured level of the same order in its J and
                parity, within 8 % (level_labels.match_by_order), the rest keep CI energies; the dipoles
                stay CI+MBPT
    cache       mapping kept between runs: Sigma_1 and Sigma_2 are read from it and written to it"""
    say = progress or (lambda _m: None)
    orb = setup(Z, lmax=lmax, per_kappa=per_kappa, mbpt_lmax=mbpt_lmax, n_int=n_int, progress=say)
    meta = np.array([CIMBPT_VERSION, Z, lmax, per_kappa, mbpt_lmax, n_int, sigma2_per_kappa, sigma2_lmax,
                     orb.mb.m.mass_number], float)
    cached = cache is not None and 'meta' in cache and np.array_equal(np.asarray(cache['meta']), meta)
    if cache is not None and not cached:
        cache.clear()
        cache['meta'] = meta
    sig = sig2 = None
    lam: dict[int, float] = {}
    if sigma1_on:
        S = {int(k.split(':')[1]): np.asarray(v) for k, v in (cache or {}).items() if k.startswith('S1:')}
        nodes = np.asarray(cache['S1nodes']) if cached and cache is not None and 'S1nodes' in cache else None
        sig = sigma1(orb, nodes=nodes, S=S or None, progress=say)
        if cache is not None:
            cache['S1nodes'] = sig.nodes
            for k, v in sig.S.items():
                cache[f'S1:{k}'] = v
        if ion_cm:
            lam = fit_scale(orb, sig, ion_cm)
            sig = sigma1(orb, nodes=sig.nodes, S=sig.S, lam=lam)
    if sigma2_on:
        cnt: dict[int, int] = {}
        sub = []
        for i in range(len(orb)):
            kap = orb.kappa(i)
            if _l(kap) <= sigma2_lmax and cnt.get(kap, 0) < sigma2_per_kappa:
                sub.append(i)
                cnt[kap] = cnt.get(kap, 0) + 1
        Y = {int(k.split(':')[1]): np.asarray(v) for k, v in (cache or {}).items() if k.startswith('S2:')}
        if Y:
            sig2 = Sigma2(sub, Y)
        else:
            sig2 = sigma2(orb, sub, progress=say)
            if cache is not None:
                for k, v in sig2.Y.items():
                    cache[f'S2:{k}'] = v

    say("CI ...")
    sym = {}
    for J in range(J_max + 1):
        for par in (1, -1):
            sym[(2 * J, par)] = _diag(orb, 2 * J, par, nroots, sig, sig2)
    ground = min(float(E[0]) for (_b, E, _V) in sym.values() if E.size)
    states = []                                  # (J2, parity, index, energy_au, label)
    for (J2, par), (basis, E, V) in sym.items():
        for i in range(E.size):
            states.append((J2, par, i, float(E[i]), _label(orb, basis, V[:, i], J2)))
    states.sort(key=lambda t: t[3])
    states = [(*st[:4], lab) for st, lab in zip(states, unique_labels([st[4] for st in states]))]   # keys of the lines

    omegas = [abs(a[3] - b[3]) for a in states for b in states
              if a[1] != b[1] and abs(a[0] - b[0]) <= 2 and a[0] + b[0] > 0]
    dip = _dipoles(orb, max(omegas), say) if (e1 or clock or spectra) and omegas else None
    found = _e1_lines(orb, sym, states, dip) if e1 and dip is not None else []
    clock_out = (_clock(orb, sig, sig2, sym, states, dip, clock_nm, measured_cm or {}, say)
                 if clock and dip is not None else None)
    spec_out = _spectra(orb, sig, sig2, sym, states, dip, ground, J_max, say) if spectra and dip is not None else ()
    lines = [ln for _key, ln in found]
    decay: dict[tuple[int, int, int], float] = {}
    for key, ln in found:
        decay[key] = decay.get(key, 0.0) + ln.A_s
    levels = []
    for J2, par, i, E, lab in states:
        basis, _E, V = sym[(J2, par)]
        w = V[:, i] ** 2
        order = np.argsort(-w)[:3]
        comp = tuple((f"{orb.label[basis[o][0]]} {orb.label[basis[o][1]]}", float(w[o])) for o in order)
        A = decay.get((J2, par, i))
        levels.append(CILevel(lab, J2 / 2, par, (E - ground) * HARTREE_TO_CM1, comp,
                              1.0 / A if A else None))
    model = "CI" + ("+Sigma1" if sigma1_on else "") + ("+Sigma2" if sigma2_on else "")
    return CIMBPTResult(Z, -ground * HARTREE_TO_CM1, tuple(levels), tuple(lines), clock_out,
                        {kappa_label(0, k)[1:]: float(v) for k, v in (lam or {k: 1.0 for k in orb.per_kappa}).items()},
                        model, {"lmax": lmax, "per_kappa": per_kappa, "mbpt_lmax": mbpt_lmax,
                                "sigma2_per_kappa": sigma2_per_kappa, "sigma2_lmax": sigma2_lmax}, spec_out)


@dataclass
class _Dipoles:
    """RPA-dressed reduced orbital dipoles <p||D||q> at frequency nodes (interpolated in between),
    and the bare ones; the core's RPA polarisability."""
    nodes: np.ndarray
    dressed: list[np.ndarray]
    bare: np.ndarray
    alpha_core: float

    def at(self, omega: float) -> np.ndarray:
        return sum(wt * d for wt, d in zip(_lagrange(self.nodes, omega), self.dressed))


def _dipoles(orb: Orbitals, omega_max: float, say: Callable[[str], None]) -> _Dipoles:
    from qali.physics.atomic_structure.dhf_rpa import CoreRPA, ValenceE1
    mb = orb.mb
    kap = [orb.kappa(i) for i in range(len(orb))]
    pairs = [(p, q) for p in range(len(orb)) for q in range(len(orb)) if reduced_c(kap[p], kap[q], 1)]
    say("RPA core response ...")
    rpa = CoreRPA(mb)
    ve = ValenceE1(rpa, mb.b, mb.c)
    nodes = np.linspace(0.0, max(omega_max, 1e-3), 4)
    dn, db = [], np.zeros((len(orb), len(orb)))
    for om in nodes:
        rpa.at(float(om))
        direct = ve._direct(float(om))
        d = np.zeros((len(orb), len(orb)))
        for p, q in pairs:
            o, w_ = orb.orbs[p], orb.orbs[q]
            bare, tot = ve.element(kap[p], (o.P, o.Q), kap[q], (w_.P, w_.Q), float(om), p, q, direct=direct)
            d[p, q] = tot
            db[p, q] = bare
        dn.append(d)
    return _Dipoles(nodes, dn, db, float(rpa.alpha_core(rpa=True)))


def _e1_lines(orb: Orbitals, sym, states, dip: _Dipoles) -> list[tuple[tuple[int, int, int], CILine]]:
    """E1 lines between the computed states, RPA-dressed orbital dipoles interpolated in frequency."""
    kap = [orb.kappa(i) for i in range(len(orb))]
    dn, db, nodes = dip.dressed, dip.bare, dip.nodes
    red: dict = {}
    out = []
    for lo in states:
        for up in states:
            if up[3] <= lo[3] or up[1] == lo[1] or abs(up[0] - lo[0]) > 2 or up[0] + lo[0] == 0:
                continue
            (bl, _El, Vl), (bu, _Eu, Vu) = sym[(lo[0], lo[1])], sym[(up[0], up[1])]
            key = (lo[0], lo[1], up[0], up[1])
            if key not in red:
                red[key] = ([one_body_reduced(d, kap, bl, lo[0], bu, up[0]) for d in dn],
                            one_body_reduced(db, kap, bl, lo[0], bu, up[0]))
            om = up[3] - lo[3]
            wts = _lagrange(np.array(nodes), om)
            M = sum(wt * m for wt, m in zip(wts, red[key][0]))
            d_rpa = float(abs(Vl[:, lo[2]] @ M @ Vu[:, up[2]]))
            d_bare = float(abs(Vl[:, lo[2]] @ red[key][1] @ Vu[:, up[2]]))
            lam_A = 1e8 / (om * HARTREE_TO_CM1)
            A = _A_COEF * d_rpa ** 2 / ((up[0] + 1) * lam_A ** 3)
            out.append((up[:3], CILine(up[4], lo[4], lam_A / 10.0, d_rpa, d_bare, A)))
    return out


_BBR_HZ_PER_AU = -0.5 * 831.945 ** 2 * 1.64877727436e-41 / 6.62607015e-34   # Delta nu (Hz) per a.u. of Delta alpha, 300 K
_NM_AU = 1e7 / HARTREE_TO_CM1                                                   # lambda (nm) = _NM_AU / omega (a.u.)


def _alpha_curve(orb: Orbitals, target, ket_sym, dip: _Dipoles):
    """(omega_n, |<target||D||n>|^2) over every CI state n of the ket symmetry."""
    kap = [orb.kappa(i) for i in range(len(orb))]
    (bT, ET, VT, i), (J2k, bK, EK, VK) = target, ket_sym
    v = VT[:, i]
    amps = np.array([v @ one_body_reduced(d, kap, bT, 0, bK, J2k) @ VK for d in dip.dressed])   # [node, n]
    om = EK - ET[i]
    d = np.array([_lagrange(dip.nodes, float(abs(o))) @ amps[:, n] for n, o in enumerate(om)])
    return om, d ** 2


def _alpha(om: np.ndarray, d2: np.ndarray, w: float, core: float) -> float:
    """Scalar polarisability of a J = 0 level at photon energy w (a.u.)."""
    return float(2.0 / 3.0 * np.sum(d2 * om / (om ** 2 - w ** 2))) + core


def _clock(orb, sig, sig2, sym, states, dip: _Dipoles, clock_nm, measured: dict[str, float], say) -> CIClock | None:
    g = next((t for t in states if t[0] == 0 and t[1] == 1), None)
    x = next((t for t in states if t[0] == 0 and t[1] == -1), None)
    if g is None or x is None:
        return None
    say("Polarisabilities (whole CI spectrum) ...")
    full = {par: _diag(orb, 2, par, 10 ** 6, sig, sig2) for par in (1, -1)}
    curves = []
    for t in (g, x):
        b, E, V = sym[(0, t[1])]
        bk, Ek, Vk = full[-t[1]]
        om, d2 = _alpha_curve(orb, (b, E, V, t[2]), (2, bk, Ek, Vk), dip)
        if measured:                                       # matched by order in each J and parity, not by label
            ground = min(st[3] for st in states)
            e_calc = (t[3] - ground) * HARTREE_TO_CM1
            own = match_by_order(((st[2], 0, st[1], (st[3] - ground) * HARTREE_TO_CM1)
                                  for st in states if st[0] == 0 and st[1] == t[1]), measured)
            e_t = own[t[2]][0] if t[2] in own else e_calc
            low = match_by_order(((n, 1, -t[1], (Ek[n] - ground) * HARTREE_TO_CM1)
                                  for n in range(min(len(Ek), 12))), measured)    # the low levels NIST has
            for n, (e_n, _lab) in low.items():
                om[n] = (e_n - e_t) / HARTREE_TO_CM1
            if t[2] in own:                                    # shift the rest with the target level
                rest = [n for n in range(len(om)) if n not in low]
                om[rest] -= (e_t - e_calc) / HARTREE_TO_CM1
        curves.append((om, d2))
    core = dip.alpha_core
    ag, ax = (_alpha(om, d2, 0.0, core) for om, d2 in curves)
    grid = np.geomspace(400.0, 2000.0, 400)
    cg = [_alpha(*curves[0], _NM_AU / lam, core) for lam in grid]
    cx = [_alpha(*curves[1], _NM_AU / lam, core) for lam in grid]
    diff = np.array(cg) - np.array(cx)
    magic = []
    poles = np.sort(np.concatenate([np.abs(c[0]) for c in curves]))
    for k in range(len(grid) - 1):
        if diff[k] * diff[k + 1] < 0:
            lo, hi = grid[k], grid[k + 1]
            # a sign change across a resonance is a pole, not a magic wavelength
            if np.any((poles > _NM_AU / hi) & (poles < _NM_AU / lo)):
                continue
            from scipy.optimize import brentq

            def f(lam: float) -> float:
                return _alpha(*curves[0], _NM_AU / lam, core) - _alpha(*curves[1], _NM_AU / lam, core)
            magic.append(float(brentq(f, lo, hi, xtol=1e-6)))
    req = tuple((float(lam), _alpha(*curves[0], _NM_AU / lam, core), _alpha(*curves[1], _NM_AU / lam, core))
                for lam in clock_nm)
    return CIClock(g[4], x[4], ag, ax, core, _BBR_HZ_PER_AU * (ax - ag), tuple(magic), tuple(grid.tolist()),
                   tuple(cg), tuple(cx), req, 'measured where given' if measured else 'CI')


def _spectra(orb, sig, sig2, sym, states, dip: _Dipoles, ground: float, J_max: int, say) -> tuple[CISpectrum, ...]:
    """Every computed level's dipoles to all CI states of J' = J, J +- 1 and the other parity."""
    say("Dipole spectra of the levels ...")
    kap = [orb.kappa(i) for i in range(len(orb))]
    full: dict = {}

    def whole(J2: int, par: int):
        if (J2, par) not in full:
            full[(J2, par)] = _diag(orb, J2, par, 10 ** 6, sig, sig2)
        return full[(J2, par)]

    names = {(t[0], t[1], t[2]): t[4] for t in states}
    reduced: dict = {}
    out = []
    for idx, t in enumerate(states):
        J2, par, i, E = t[0], t[1], t[2], t[3]
        bT, _ET, VT = sym[(J2, par)]
        rows = []
        for Jk in (J2 - 2, J2, J2 + 2):
            if Jk < 0 or (J2 == 0 and Jk == 0):
                continue
            bK, EK, VK = whole(Jk, -par)
            if not len(bK):
                continue
            key = (J2, par, Jk)
            if key not in reduced:
                reduced[key] = [one_body_reduced(d, kap, bT, J2, bK, Jk) for d in dip.dressed]
            amps = np.array([VT[:, i] @ M @ VK for M in reduced[key]])            # [node, n]
            for n in range(EK.size):
                d = float(abs(_lagrange(dip.nodes, abs(float(EK[n]) - E)) @ amps[:, n]))
                if d >= 1e-3:
                    rows.append((Jk / 2, -par, round((float(EK[n]) - ground) * HARTREE_TO_CM1, 3), float(f"{d:.6g}"),
                                 names.get((Jk, -par, n), "")))
        out.append(CISpectrum(idx, tuple(rows)))
    return tuple(out)
