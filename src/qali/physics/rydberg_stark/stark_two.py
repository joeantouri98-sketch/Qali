"""Stark maps of two-valence Rydberg atoms (Mg, Ca, Sr, Ba): a |n L S J M_J> basis of <core> nl LS states.

The core is a closed ns shell of the ion's valence electron coupled to the Rydberg electron, so L = l of
the Rydberg electron and S (0 or 1) is a spectator: the field couples states of one S only, and

    <n L S J M|z|n' L' S J' M> = <n L|r|n' L'> (-1)^(J-M) (J 1 J'; -M 0 M) <L S J||C1||L' S J'>,
    <L S J||C1||L' S J'> = (-1)^(L+S+J'+1) √((2J+1)(2J'+1)) {L J S; J' L' 1} <L||C1||L'>,
    <L||C1||L'> = (-1)^L √((2L+1)(2L'+1)) (L 1 L'; 0 0 0).

For S = 1/2 these are the alkali angular factors (``stark.angular_z``), the check. Energies are the
LS series of ``qali.physics.rydberg_two``; radial integrals are Coulomb functions at each level's n*
(``radial.solve`` with no model potential and no spin-orbit term), integrated inward to the inner
turning point; this is the Coulomb approximation ARC also uses for divalent atoms (where it takes a
semiclassical formula). A series with no fit and no NIST level at some n leaves that state out (Ca has
no fitted ³D₃, ³P₀ or F triplets); the basis says which.

Singlet-triplet mixing: with ``mixing=True`` (Sr, Ba) the J = 2 (and Ba 6snp J = 1) levels are the MQDT states of
``qali.physics.mqdt``, |Ψ> = a1 |5snd 1D2> + a3 |5snd 3D2> + (perturber channels), and every level
carries its spin components ({S: 1} for a pure level).  A dipole matrix element is then

    <a|z|b> = Σ_S c_a(S) c_b(S) <n_a L_a S J_a M|z|n_b L_b S J_b M>,

the two-electron dipole of Vaillant et al., J. Phys. B 47, 155001 (2014), eq. C3, with the 5snd channels'
Coulomb functions at the state's n* and the perturber channels left out (their dipoles reach only the
low, doubly excited states).  Both spins are then in the basis.  The relative sign of the S = 0 and S = 1
components follows the paper's 9j convention; a closed loop of couplings crosses spin an even number of
times, so a different spin phase convention would change no energy.  Without mixing (and for Ca) S is a
good quantum number, as in ARC.

Magnetic fields: ``magnetic_matrix_ls`` (μ_B B·(g_L L + g_S S) within each (n, L), from the uncoupled
|M_L>|M_S> with <L M_L S M_S|J M>, so the J of each (n, L) mix; a mixed level's own elements use its MQDT
g_J) and ``diamagnetic_matrix_ls`` ((B²/8) r² sin²θ_B, rank-2 factors <L S J||C2||L' S J'>).  ``zeeman``,
``stark._z_matrix`` and ``forster.Atom`` hand LS levels to these, so the Stark-Zeeman maps (parallel and
crossed), the dressed pair states and the Förster maps of the alkali code run on them unchanged.  Checked
against an uncoupled |L M_L>|S M_S> calculation in E and B, and by rotation of B at F = 0.

Engine contract: inputs as arguments; results as ``stark.StarkBasis`` (so the static, AC, polarisability
and ramp code of ``stark`` applies unchanged); no files, prints or plots.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qali.physics.atomic_structure.angular import sixj2, threej2
from qali.physics.rydberg_stark import radial
from qali.physics.rydberg_stark.stark import CM1_GHZ, StarkBasis
from qali.physics.rydberg_two import TERM_LETTERS, TwoElectronSeries, l_letter, term_letter


@dataclass(frozen=True)
class LSLevel:
    """One basis state; j2 = 2J so the m-filtering of ``stark.with_m`` applies."""
    n: int
    l: int
    S: int
    J: int
    label: str
    n_star: float
    binding_cm: float
    source: str
    mix: tuple[tuple[int, float], ...] = ()     # (S, amplitude) of a mixed level; () = pure S
    g: float = 0.0                              # g_J of a mixed level (MQDT, all channels); 0: from LS

    @property
    def comps(self) -> dict[int, float]:
        return dict(self.mix) if self.mix else {self.S: 1.0}

    @property
    def j2(self) -> int:
        return 2 * self.J

    @property
    def term(self) -> str:
        return f"{2 * self.S + 1}{term_letter(self.l)}{self.J}"


def reduced_c1_l(L: int, Lp: int) -> float:
    """<L||C1||L'>."""
    ph = -1.0 if L % 2 else 1.0
    return ph * np.sqrt((2 * L + 1) * (2 * Lp + 1)) * threej2(2 * L, 2, 2 * Lp, 0, 0, 0)


def reduced_c1(L: int, S2: int, J2: int, Lp: int, Jp2: int) -> float:
    """<L S J||C1||L' S J'> with doubled S, J (S = 1/2 gives the alkali <l j||C1||l' j'>)."""
    return reduced_ck(L, S2, J2, Lp, Jp2, 1)


def reduced_ck(L: int, S2: int, J2: int, Lp: int, Jp2: int, k: int) -> float:
    """<L S J||C^k||L' S J'> = (-1)^(L+S+J'+k) √((2J+1)(2J'+1)) {L J S; J' L' k} <L||C^k||L'> (doubled S, J)."""
    e = L + (S2 + Jp2) // 2 + k
    ph = -1.0 if e % 2 else 1.0
    lk = (-1.0 if L % 2 else 1.0) * np.sqrt((2 * L + 1) * (2 * Lp + 1)) * threej2(2 * L, 2 * k, 2 * Lp, 0, 0, 0)
    return ph * np.sqrt((J2 + 1) * (Jp2 + 1)) * sixj2(2 * L, J2, S2, Jp2, 2 * Lp, 2 * k) * lk


def angular_z_ls(L: int, S2: int, J2: int, Lp: int, Jp2: int, M2: int) -> float:
    """(-1)^(J-M) (J 1 J'; -M 0 M) <L S J||C1||L' S J'> (doubled S, J, M)."""
    if abs(L - Lp) != 1:
        return 0.0
    c = reduced_c1(L, S2, J2, Lp, Jp2)
    if c == 0.0:
        return 0.0
    ph = -1.0 if ((J2 - M2) // 2) % 2 else 1.0
    return ph * threej2(J2, 2, Jp2, -M2, 0, M2) * c


def parse_state(text: str) -> tuple[int, int, int, int]:
    """'50s 3S1', '5s50s 3S1', '40d 1D2' -> (n, L, S, J)."""
    import re

    m = re.match(r"^\s*(?:\d+[spdfg])?(\d+)([spdfghik])\s+([13])([SPDFGHIK])(\d+)\s*$", text)
    if not m:
        raise ValueError(f"state {text!r}: give n, l and the LS term, for example 50s 3S1 or 40d 1D2")
    n, l = int(m.group(1)), "spdfghik".index(m.group(2))
    S, L, J = (int(m.group(3)) - 1) // 2, TERM_LETTERS.index(m.group(4)), int(m.group(5))
    if L != l:
        raise ValueError(f"state {text!r}: the term's L must be the electron's l")
    if not abs(L - S) <= J <= L + S:
        raise ValueError(f"state {text!r}: J must be within |L - S| .. L + S")
    if l >= n:
        raise ValueError(f"state {text!r}: l must be below n")
    return n, L, S, J


def ls_levels(series: TwoElectronSeries, spins, n_lo: int, n_hi: int, l_max: int, M: int = 0,
              mixing: bool = False) -> tuple[list[LSLevel], dict[str, int]]:
    """Every LS level of the given spins (0, 1) with n_lo <= n <= n_hi, l <= l_max and J >= |M|, and the
    count of states left out per term (no fit, no NIST value).  mixing: the levels with an MQDT model carry
    their spin components (``TwoElectronSeries.mqdt_comps``); a component of a spin not in ``spins`` is left
    out (a one-spin basis keeps the level's own Rydberg weight, not its mixing).

    The NIST perturber levels that are states of a term's MQDT model (``TwoElectronSeries.perturber_levels``:
    Ca 4snp w 1P1 at 43933 cm-1, 3d5s 1D2) come in too when they lie between that term's lowest and highest
    level here, always with their Rydberg components (their share of the series; mixing or not), n < 0
    (-1, -2, ...: in no (n, l) group with a series member) and source 'NIST, perturber'."""
    levels: list[LSLevel] = []
    missing: dict[str, int] = {}
    n_pert = 0
    for S in spins:
        for ll in range(min(l_max, n_hi - 1) + 1):
            for JJ in range(abs(ll - S), ll + S + 1):
                if abs(M) > JJ:
                    continue
                term = f"{2 * S + 1}{term_letter(ll)}{JJ}"
                own: list[LSLevel] = []
                for nn in range(max(n_lo, ll + 1, series.n_lowest(ll, term)), n_hi + 1):
                    lv = series.level(nn, ll, term)
                    if lv is None:
                        missing[term] = missing.get(term, 0) + 1
                        continue
                    mix: tuple[tuple[int, float], ...] = ()
                    g = 0.0
                    if mixing:
                        c = series.mqdt_comps(nn, term, lv.energy_cm)
                        if c is not None:
                            mix = tuple(sa for sa in c[0] if sa[0] in spins)
                            g = c[1]
                    own.append(LSLevel(nn, ll, S, JJ, lv.label, lv.n_star, lv.binding_cm, lv.source, mix, g))
                if own:
                    b_hi, b_lo = max(x.binding_cm for x in own), min(x.binding_cm for x in own)
                    for lab, e, comps, g in series.perturber_levels(term):
                        b = series.ip_cm - e
                        mix = tuple(sa for sa in comps if sa[0] in spins)
                        if not b_lo <= b <= b_hi or S not in dict(mix):
                            continue
                        n_pert += 1
                        own.append(LSLevel(-n_pert, ll, S, JJ, lab, float(np.sqrt(series.r_cm / b)), b,
                                           "NIST, perturber", mix, g))
                levels += own
    levels.sort(key=lambda lv: (lv.S, abs(lv.n) if lv.n > 0 else 0, lv.l, lv.J))
    return levels, missing


def radial_matrix(levels: list[LSLevel], r_in: float = 1.0) -> np.ndarray:
    """<i|r|j> (a.u.) between the levels: Coulomb functions at each n*, for every l -> l ± 1 pair (the
    angular factors decide which spins couple)."""
    return radial_matrices(levels, r_in)[0]


def radial_matrices(levels: list[LSLevel], r_in: float = 1.0, r2: bool = False
                    ) -> tuple[np.ndarray, np.ndarray | None]:
    """<i|r|j> (l -> l ± 1) and, with r2, <i|r²|j> (l -> l, l ± 2, for the diamagnetic term), a.u."""
    x = radial.x_grid(max(lv.n_star for lv in levels), r_in)
    groups: dict[int, list[int]] = {}
    for i, st in enumerate(levels):
        groups.setdefault(st.l, []).append(i)
    chis = np.zeros((len(levels), len(x)))
    for ll, ids in groups.items():
        chis[ids] = radial.solve(None, ll, None, [levels[i].n_star for i in ids], x)
    R = np.zeros((len(levels), len(levels)))
    for la, ia in groups.items():
        for lb, ib in groups.items():
            if lb == la + 1:
                Rab = radial.dipole(chis[ia], chis[ib], x)
                R[np.ix_(ia, ib)] = Rab
                R[np.ix_(ib, ia)] = Rab.T
    R2 = None
    if r2:
        R2 = np.zeros((len(levels), len(levels)))
        for la, ia in groups.items():
            for lb, ib in groups.items():
                if lb - la in (0, 2):
                    M2 = radial.moment(chis[ia], chis[ib], x, 2)
                    R2[np.ix_(ia, ib)] = M2
                    R2[np.ix_(ib, ia)] = M2.T
    return R, R2


def is_ls(levels) -> bool:
    """Whether the levels are two-electron LS levels (this module) rather than alkali n l j levels."""
    return bool(levels) and hasattr(levels[0], "comps")


# ---------------------------------------------------------------- magnetic fields (LS)

def _cg_ls(L: int, S: int, J2: int, M2: int) -> dict[tuple[int, int], float]:
    """|L S J M> = Σ <L M_L S M_S|J M> |M_L>|M_S> (L coupled first, as the dipole factors above);
    keys (2 M_L, 2 M_S)."""
    out = {}
    for MS2 in range(-2 * S, 2 * S + 1, 2):
        ML2 = M2 - MS2
        if abs(ML2) <= 2 * L:
            ph = -1.0 if ((2 * L - 2 * S + M2) // 2) % 2 else 1.0
            c = ph * np.sqrt(J2 + 1.0) * threej2(2 * L, 2 * S, J2, ML2, MS2, -M2)
            if c:
                out[(ML2, MS2)] = c
    return out


def _op_ls(L: int, S: int, a: dict, b: dict, kind: str, gl: float, gs: float) -> float:
    """<a|O|b> in the uncoupled |M_L M_S>: 'z' gl L_z + gs S_z, '+' gl L_+ + gs S_+."""
    tot = 0.0
    for (ml2, ms2), cb in b.items():
        if kind == "z":
            ca = a.get((ml2, ms2))
            if ca:
                tot += ca * cb * (gl * ml2 / 2 + gs * ms2 / 2)
        else:
            ca = a.get((ml2 + 2, ms2))
            if ca:
                ml = ml2 / 2
                tot += ca * cb * gl * np.sqrt(L * (L + 1) - ml * (ml + 1))
            ca = a.get((ml2, ms2 + 2))
            if ca:
                ms = ms2 / 2
                tot += ca * cb * gs * np.sqrt(S * (S + 1) - ms * (ms + 1))
    return tot


def magnetic_matrix_ls(levels: list[LSLevel], m2s, cos_b: float, sin_b: float, gl: float, gs: float) -> np.ndarray:
    """<i|cos β (g_L L_z + g_S S_z) + sin β (g_L L_x + g_S S_x)|k> over states (levels[i], 2M = m2s[i]),
    within each (n, L), summed over the spin components the levels share (the operator keeps S); a mixed
    level's own matrix elements use its MQDT g_J (projection theorem: g_J <J M'|J|J M>), which holds the
    perturber channels too.  Radial overlaps within an (n, L) are taken as 1 (as the alkali term, ARC)."""
    N = len(levels)
    M = np.zeros((N, N))
    by_nl: dict[tuple[int, int], list[int]] = {}
    for i, lv in enumerate(levels):
        by_nl.setdefault((lv.n, lv.l), []).append(i)
    for (_n, L), idx in by_nl.items():
        for i in idx:
            for k in idx:
                a, b = levels[i], levels[k]
                Ma, Mb = int(m2s[i]), int(m2s[k])
                dm = Ma - Mb
                if dm not in (0, 2, -2) or (dm == 0 and not cos_b) or (dm and not sin_b):
                    continue
                if a is b and a.g:                       # the same mixed level: g_J times J
                    J = a.J
                    if dm == 0:
                        v = cos_b * a.g * Ma / 2
                    else:
                        m = min(Ma, Mb) / 2
                        v = 0.5 * sin_b * a.g * np.sqrt(J * (J + 1) - m * (m + 1))
                    M[i, k] = v
                    continue
                ca, cb = a.comps, b.comps
                v = 0.0
                for S in ca:
                    if S not in cb or abs(a.J - S) > L or abs(b.J - S) > L:
                        continue
                    ua, ub = _cg_ls(L, S, a.j2, Ma), _cg_ls(L, S, b.j2, Mb)
                    if dm == 0:
                        x = cos_b * _op_ls(L, S, ua, ub, "z", gl, gs)
                    elif dm == 2:                        # <a|O_x|b> = ½ <a|O_+|b>
                        x = 0.5 * sin_b * _op_ls(L, S, ua, ub, "+", gl, gs)
                    else:
                        x = 0.5 * sin_b * _op_ls(L, S, ub, ua, "+", gl, gs)
                    v += ca[S] * cb[S] * x
                M[i, k] = v
    return M


def diamagnetic_matrix_ls(levels: list[LSLevel], m2s, R2: np.ndarray, beta: float) -> np.ndarray:
    """<i|r² (1 - (r̂·b̂)²)|k> (a.u.) = (2/3) <r²> [δ - Σ_q (-1)^q C²_q(b̂) <i|C²_{-q}|k>], summed over
    shared spin components; the rank-2 factor (-1)^(J-M) (J 2 J'; -M q M') <L S J||C2||L' S J'>."""
    from qali.physics.rydberg_stark.zeeman import _c2_of_axis
    N = len(levels)
    M = np.zeros((N, N))
    cb = _c2_of_axis(beta)
    cache: dict[tuple, float] = {}
    for i in range(N):
        a, ma = levels[i], int(m2s[i])
        for k in range(N):
            b, mb = levels[k], int(m2s[k])
            r2 = R2[i, k]
            if r2 == 0.0 or abs(a.l - b.l) not in (0, 2):
                continue
            ang = 0.0
            for S in a.comps:
                if S not in b.comps:
                    continue
                key = (a.l, a.j2, ma, b.l, b.j2, mb, S)
                pure = cache.get(key)
                if pure is None:
                    pure = 0.0
                    if a.l == b.l and a.j2 == b.j2 and ma == mb:
                        pure += 2.0 / 3.0
                    q2 = ma - mb
                    q = -q2 // 2
                    if abs(q2) <= 4 and q in cb and cb[q]:
                        c = reduced_ck(a.l, 2 * S, a.j2, b.l, b.j2, 2)
                        if c:
                            ph = -1.0 if ((a.j2 - ma) // 2) % 2 else 1.0
                            el = ph * threej2(a.j2, 4, b.j2, -ma, q2, mb) * c
                            pure -= 2.0 / 3.0 * (-1.0 if q % 2 else 1.0) * cb[q] * el
                    cache[key] = pure
                ang += a.comps[S] * b.comps[S] * pure
            M[i, k] = ang * r2
    return M


def diamagnetic_pair_ls(levels: list[LSLevel], MJa: int, MJb: int, R2: np.ndarray, beta: float) -> np.ndarray:
    """``diamagnetic_matrix_ls`` from the levels at 2M = MJa (rows) to the same levels at 2M = MJb (columns),
    over the nonzero <r²> only."""
    from qali.physics.rydberg_stark.zeeman import _c2_of_axis
    N = len(levels)
    M = np.zeros((N, N))
    cb = _c2_of_axis(beta)
    q2 = MJa - MJb
    q = -q2 // 2
    cq = cb.get(q, 0.0) if abs(q2) <= 4 else 0.0
    if not cq and MJa != MJb:
        return M
    cache: dict[tuple, float] = {}
    for i, k in zip(*np.nonzero(R2)):
        a, b = levels[i], levels[k]
        if abs(a.l - b.l) not in (0, 2):
            continue
        ang = 0.0
        for S in a.comps:
            if S not in b.comps:
                continue
            key = (a.l, a.j2, b.l, b.j2, S)
            pure = cache.get(key)
            if pure is None:
                pure = 2.0 / 3.0 if (a.l == b.l and a.j2 == b.j2 and MJa == MJb) else 0.0
                if cq:
                    c = reduced_ck(a.l, 2 * S, a.j2, b.l, b.j2, 2)
                    if c:
                        ph = -1.0 if ((a.j2 - MJa) // 2) % 2 else 1.0
                        el = ph * threej2(a.j2, 4, b.j2, -MJa, q2, MJb) * c
                        pure -= 2.0 / 3.0 * (-1.0 if q % 2 else 1.0) * cq * el
                cache[key] = pure
            ang += a.comps[S] * b.comps[S] * pure
        M[i, k] = ang * R2[i, k]
    return M


def d_matrix(levels_a: list[LSLevel], levels_b: list[LSLevel], R: np.ndarray, m2: int, m2p: int) -> np.ndarray:
    """<a, M|d_q|b, M'> (q = M - M', doubled M), shared spin components summed (``reduced_ls``)."""
    out = np.zeros((len(levels_a), len(levels_b)))
    q2 = m2 - m2p
    if abs(q2) > 2:
        return out
    for i, a in enumerate(levels_a):
        if a.j2 < abs(m2):
            continue
        ph = -1.0 if ((a.j2 - m2) // 2) % 2 else 1.0
        for k in np.flatnonzero(R[i]).tolist():
            b = levels_b[k]
            if b.j2 < abs(m2p) or abs(a.l - b.l) != 1:
                continue
            c = reduced_ls(a, b)
            if c:
                out[i, k] = ph * threej2(a.j2, 2, b.j2, -m2, q2, m2p) * c * R[i, k]
    return out


def reduced_ls(a: LSLevel, b: LSLevel) -> float:
    """<a||C1||b> between two levels, summed over the spin components they share (zero across pure
    spins): the pair engine's angular factor."""
    ca, cb = a.comps, b.comps
    return sum(ca[S] * cb[S] * reduced_c1(a.l, 2 * S, a.j2, b.l, b.j2) for S in ca if S in cb)


def z_matrix(levels: list[LSLevel], R: np.ndarray, M: int) -> np.ndarray:
    """<a|z|b> at M_J = M: Σ_S c_a(S) c_b(S) (angular factor at S) <a|r|b>, by (l, J) blocks."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, st in enumerate(levels):
        groups.setdefault((st.l, st.J), []).append(i)
    spins = sorted({S for lv in levels for S in lv.comps})
    C = {S: np.array([lv.comps.get(S, 0.0) for lv in levels]) for S in spins}
    Z = np.zeros_like(R)
    for S in spins:
        ang = np.zeros_like(R)
        for (la, ja), ia in groups.items():
            for (lb, jb), ib in groups.items():
                if abs(la - lb) == 1:
                    a = angular_z_ls(la, 2 * S, 2 * ja, lb, 2 * jb, 2 * M)
                    if a:
                        ang[np.ix_(ia, ib)] = a
        Z += np.outer(C[S], C[S]) * ang * R
    return Z


def build_basis(series: TwoElectronSeries, n: int, L: int, S: int, J: int, M: int, n_lo: int, n_hi: int,
                l_max: int, r_in: float = 1.0, mixing: bool = False, r2: bool = False) -> StarkBasis:
    """Basis around n, L, S, J at M_J = M: the states of spin S, or with mixing (Sr, Ba) both spins and the
    MQDT 5snd J = 2 states. r_in: inner limit of the radial functions, a0."""
    if abs(M) > J:
        raise ValueError("|M_J| > J")
    both = mixing and series.mixes(n_lo, n_hi)          # Ca: only where its localised mixing reaches the basis
    levels, missing = ls_levels(series, (0, 1) if both else (S,), n_lo, n_hi, l_max, M, mixing)
    idx = {(lv.n, lv.l, lv.J, lv.S): i for i, lv in enumerate(levels)}
    if (n, L, J, S) not in idx:
        raise ValueError(f"{n}{l_letter(L)} {2 * S + 1}{term_letter(L)}{J} has no level (no fit or NIST value)")
    t = idx[(n, L, J, S)]
    E = np.array([-lv.binding_cm for lv in levels]) * CM1_GHZ
    E0 = E - E[t]
    R, R2 = radial_matrices(levels, r_in, r2)
    Z = z_matrix(levels, R, M)
    meta = dict(n_lo=n_lo, n_hi=n_hi, l_max=l_max, S=S, missing=missing, mixing=both)
    return StarkBasis(levels, 2 * M, t, E0, Z, meta, R, R2_au=R2)  # type: ignore[arg-type]


def with_M(basis: StarkBasis, M: int) -> StarkBasis:
    """The same basis at another M_J (states with J < |M| dropped); radial integrals reused."""
    assert basis.R_au is not None
    keep = [i for i, lv in enumerate(basis.levels) if lv.J >= abs(M)]  # type: ignore[attr-defined]
    if basis.target not in keep:
        raise ValueError("|M_J| > J of the chosen state")
    levels = [basis.levels[i] for i in keep]
    R = basis.R_au[np.ix_(keep, keep)]
    Z = z_matrix(levels, R, M)  # type: ignore[arg-type]
    R2 = None if basis.R2_au is None else basis.R2_au[np.ix_(keep, keep)]
    return StarkBasis(levels, 2 * M, keep.index(basis.target), basis.E0_ghz[keep], Z, dict(basis.meta), R, R2_au=R2)
