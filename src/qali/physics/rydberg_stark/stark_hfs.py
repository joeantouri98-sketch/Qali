"""Stark maps of the Rydberg states of an odd isotope of a two-valence atom (25Mg, 43Ca, 87Sr, 135Ba, 137Ba):
the LS basis of ``stark_two`` coupled to the nuclear spin, |n L S J, I; F M_F>, with the hyperfine interaction of
``qali.physics.rydberg_hfs`` in the field-free Hamiltonian.

    H = H0 + a_s I·s1 + F z,      M_F = M_J + M_I conserved by a field along z

H0 + a_s I·s1 is block-diagonal in (l, F) and is diagonalised first (``rydberg_hfs``: the levels of one l, both
spins and all J, coupled through their spin components and the overlap of their radial functions; isotope shifts
left out); the map is then built on those hyperfine states, so the field-free energies are diagonal and the
static, AC, polarisability and ramp code of ``stark`` applies unchanged.  The field acts on the Rydberg electron
only, so I is a spectator (Edmonds 7.1.7):

    <(J I) F M|z|(J' I) F' M> = (-1)^(F-M) (F 1 F'; -M 0 M) (-1)^(J+I+F'+1) √((2F+1)(2F'+1)) {J F I; F' J' 1}
                                 <n L S J||C1||n' L' S J'> <n L|r|n' L'>,

the LS reduced element summed over the spin components two levels share (``stark_two.reduced_ls``).  Checked
against the product basis |n L S J M_J>|I M_I> (tests/test_stark_hfs.py); with a_s = 0 the polarisability of
|J I F M_F> is Σ_{M_J} <J M_J I M_I|F M_F>² α(J, M_J).

Each basis state is labelled by an LS level and F: within each (l, F) block the one-to-one assignment that keeps the
most weight (at high n two states can both be mostly one level: 87Sr 5sns F = 9/2 near 50/50 singlet-triplet);
``meta['target']`` gives the chosen state's make-up.  The basis grows by up to 2I + 1 over the even isotope's, so the default l_max of the stage is
lower in this mode.

Magnetic field along z (``HfsAtom``, for the pair stage's dressed states and Förster maps): the electron's
Zeeman and diamagnetic terms of ``stark_two`` (within each (n, L), MQDT g_J for a mixed level's own elements) and
the nucleus's -g_I μ_N B I_z (g_I = μ_I / I, ``NUCLEAR_MU``), coupled to F through the M_J sum

    <(J I) F M|O|(J' I) F' M> = Σ_{M_J} <J M_J I M_I|F M> <J' M_J I M_I|F' M> <J M_J|O|J' M_J>,

with the same level phase as the dipoles; checked against |l m_l>|s1>|s2>|I M_I> (tests/test_stark_hfs.py).
B mixes F (and, through it, J and S); M_F stays good.

B at an angle to the electric field (``crossed_basis``): every M_F with |M_F| <= m_max, coupled by the x parts,
the electron's (M_J ± 1, ± 2 at a common M_I) and the nucleus's I_x (M_I ± 1 at a common M_J).  Checks: at zero
electric field the spectrum does not depend on B's direction; with a_s = 0, E and B crossed give the even
isotope's crossed-field map with the nuclear spin's -g_I μ_N B M_I beside it.

Not here: ionisation widths (``ionisation_hfs``).

Engine contract: inputs as arguments; results as ``stark.StarkBasis``; no files, prints or plots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import cache

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from qali.physics.atomic_structure.angular import sixj2, threej2
from qali.physics.rydberg_hfs import DN_MAX, ION_HFS, angular, overlap, spin_comps
from qali.physics.rydberg_stark.forster import Atom
from qali.physics.rydberg_stark.stark import CM1_GHZ, StarkBasis
from qali.physics.rydberg_stark.stark_two import LSLevel, ls_levels, radial_matrices, reduced_ls
from qali.physics.rydberg_two import TwoElectronSeries, l_letter, term_letter


# Nuclear magnetic moments μ_I (nuclear magnetons) of the odd isotopes of ``rydberg_hfs.ION_HFS``: Stone, IAEA
# nuclear moments (2025 update), as in the bundled nuclear_data.json.  g_I = μ_I / I.
NUCLEAR_MU: dict[str, float] = {"25Mg": -0.85533, "43Ca": -1.31733, "87Sr": -1.09316, "135Ba": 0.8381,
                                "137Ba": 0.9375}
MU_N_GHZ_PER_G = 7.622593285e-7          # μ_N/h


@dataclass(frozen=True)
class HfsLevel:
    """A hyperfine state of the field-free atom: j2 = 2F so the m-filtering of the stage applies to M_F."""
    n: int                     # of the LS level with the largest weight (its parent)
    l: int
    S: int
    J: int
    F2: int
    label: str
    n_star: float
    binding_cm: float          # binding energy of the hyperfine state
    source: str
    parent: str                # the parent's LS label
    weight: float              # the parent's weight

    @property
    def j2(self) -> int:
        return self.F2

    @property
    def term(self) -> str:
        return f"{2 * self.S + 1}{term_letter(self.l)}{self.J}"


@dataclass
class HfsContext:
    """What does not depend on M_F: the LS levels, their radial integrals and the isotope."""
    levels: list[LSLevel]
    R: np.ndarray
    isotope: str
    I2: int
    a_MHz: float
    a_source: str
    missing: dict
    target: tuple[int, int, int, int]       # n, L, S, J
    F2: int
    meta: dict


def f_label(F2: int) -> str:
    return f"{F2}/2" if F2 % 2 else f"{F2 // 2}"


@cache
def _fz(J: int, F2: int, Jp: int, Fp2: int, I2: int, M2: int) -> float:
    """The F-basis factor of <(J I)F M|z|(J' I)F' M> / <J||C1||J'>."""
    e = (F2 - M2) // 2
    ph = -1.0 if e % 2 else 1.0
    e2 = (2 * J + I2 + Fp2 + 2) // 2
    ph2 = -1.0 if e2 % 2 else 1.0
    return (ph * threej2(F2, 2, Fp2, -M2, 0, M2) * ph2 * math.sqrt((F2 + 1) * (Fp2 + 1))
            * sixj2(2 * J, F2, I2, Fp2, 2 * Jp, 2))


def context(series: TwoElectronSeries, isotope: str, n: int, L: int, S: int, J: int, F2: int, n_lo: int,
            n_hi: int, l_max: int, r_in: float = 1.0, mixing: bool = True) -> HfsContext:
    """The LS levels (both spins, every J) of n_lo..n_hi, l <= l_max, with their spin components (MQDT where Qali
    has a model, unless mixing is False; the singlet-triplet angles of ``rydberg_hfs.ST_ANGLE``)."""
    if isotope not in ION_HFS:
        raise ValueError(f"no hyperfine constant for {isotope} (have {', '.join(ION_HFS)})")
    el, I2, a_MHz, src = ION_HFS[isotope]
    if el != series.species:
        raise ValueError(f"{isotope} is not an isotope of {series.species}")
    if not abs(2 * J - I2) <= F2 <= 2 * J + I2 or (F2 - 2 * J - I2) % 2:
        raise ValueError(f"F = {f_label(F2)} is not in |J - I| .. J + I (J = {J}, I = {f_label(I2)})")
    if mixing:                                   # solve each MQDT model once for the whole range
        for ll in range(min(l_max, n_hi - 1) + 1):
            for SS in (0, 1):
                for JJ in range(abs(ll - SS), ll + SS + 1):
                    model = series.mqdt_model(f"{2 * SS + 1}{term_letter(ll)}{JJ}")
                    if model is not None:
                        series.model_states(model, max(30, n_hi + 2))
    raw, missing = ls_levels(series, (0, 1), n_lo, n_hi, l_max, 0, mixing)
    levels = [replace(lv, mix=spin_comps(series.species, lv.l, lv.S, lv.J, tuple(lv.comps.items())))
              for lv in raw]
    if not any((lv.n, lv.l, lv.S, lv.J) == (n, L, S, J) for lv in levels):
        raise ValueError(f"{n}{l_letter(L)} {2 * S + 1}{term_letter(L)}{J} has no level (no fit or NIST value)")
    R, _ = radial_matrices(levels, r_in)
    meta = dict(n_lo=n_lo, n_hi=n_hi, l_max=l_max, S=S, missing=missing, mixing=mixing, isotope=isotope,
                I=I2 / 2, a_s_MHz=a_MHz, a_s_source=src, ls_levels=len(levels), r_in=r_in)
    return HfsContext(levels, R, isotope, I2, a_MHz, src, missing, (n, L, S, J), F2, meta)


def _product_states(ctx: HfsContext, MF2: int) -> list[tuple[int, int]]:
    out = []
    for i, lv in enumerate(ctx.levels):
        for F2 in range(abs(2 * lv.J - ctx.I2), 2 * lv.J + ctx.I2 + 1, 2):
            if F2 >= abs(MF2):
                out.append((i, F2))
    return out


def product_z(ctx: HfsContext, states: list[tuple[int, int]], MF2: int) -> np.ndarray:
    """<i F M_F|z|k F' M_F> (a.u.) over the product states (LS level, F)."""
    by_level: dict[int, list[int]] = {}
    for p, (i, _F2) in enumerate(states):
        by_level.setdefault(i, []).append(p)
    Z = np.zeros((len(states), len(states)))
    lv = ctx.levels
    for i, ps in by_level.items():
        for k in np.flatnonzero(ctx.R[i]).tolist():
            if k not in by_level or abs(lv[i].l - lv[k].l) != 1:
                continue
            # (-1)^(l - J + l' - J'): from the (L S) J coupling of ``stark_two``'s dipoles to the (S L) J of the
            # hyperfine operator and of the MQDT spin components (a level's phase; it matters once a_s I·s1
            # mixes levels of different J)
            sig = -1.0 if (lv[i].l - lv[i].J + lv[k].l - lv[k].J) % 2 else 1.0
            red = sig * reduced_ls(lv[i], lv[k]) * ctx.R[i, k]
            if red == 0.0:
                continue
            for p in ps:
                for q in by_level[k]:
                    f = _fz(lv[i].J, states[p][1], lv[k].J, states[q][1], ctx.I2, MF2)
                    if f:
                        Z[p, q] = f * red
    return Z


def product_h0(ctx: HfsContext, states: list[tuple[int, int]]) -> np.ndarray:
    """H0 + a_s I·s1 over the product states, GHz (absolute: minus the binding energy)."""
    lv = ctx.levels
    N = len(states)
    H = np.zeros((N, N))
    a_ghz = ctx.a_MHz * 1e-3
    groups: dict[tuple[int, int], list[int]] = {}
    for p, (i, F2) in enumerate(states):
        H[p, p] = -lv[i].binding_cm * CM1_GHZ
        groups.setdefault((lv[i].l, F2), []).append(p)
    for (ll, F2), ps in groups.items():
        for x, p in enumerate(ps):
            a = lv[states[p][0]]
            for q in ps[x:]:
                b = lv[states[q][0]]
                if abs(a.n_star - b.n_star) > DN_MAX + 0.5:
                    continue
                v = 0.0
                for S, ca in a.comps.items():
                    for Sp, cb in b.comps.items():
                        v += ca * cb * angular(S, ll, a.J, Sp, b.J, ctx.I2, F2)
                if v == 0.0:
                    continue
                v *= a_ghz * overlap(a.n_star, b.n_star)
                H[p, q] += v
                if q != p:
                    H[q, p] += v
    return H


def _diagonalise(ctx: HfsContext, states: list[tuple[int, int]], H: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[HfsLevel]]:
    """H0 + hfs block by block ((l, F) blocks; S, J and n mix): eigenvectors V (columns), energies (GHz),
    the product state each eigenstate is labelled by, and the eigenstates as levels."""
    lv = ctx.levels
    N = len(states)
    V = np.zeros((N, N))
    E = np.zeros(N)
    blocks: dict[tuple[int, int], list[int]] = {}
    for p, (i, F2) in enumerate(states):
        blocks.setdefault((lv[i].l, F2), []).append(p)
    parent = np.zeros(N, int)               # eigenstate k -> the product state it is labelled by
    for ps in blocks.values():
        w, v = eigh(H[np.ix_(ps, ps)])
        V[np.ix_(ps, ps)] = v
        E[ps] = w
        # one label per state: the assignment that keeps most weight in total (at high n two states can
        # both have most of their weight on one level, e.g. 87Sr 5sns F = 9/2 near 50/50 singlet-triplet)
        rows, cols = linear_sum_assignment(-(v ** 2))
        parent[np.asarray(ps)[cols]] = np.asarray(ps)[rows]
    levels = []
    for k in range(N):
        par = int(parent[k])
        i, F2 = states[par]
        a = lv[i]
        levels.append(HfsLevel(a.n, a.l, a.S, a.J, F2, f"{a.label} F={f_label(F2)}", a.n_star, -E[k] / CM1_GHZ,
                               a.source, a.label, float(V[par, k] ** 2)))
    return V, E, parent, levels


def _target_product(ctx: HfsContext, states: list[tuple[int, int]], target=None, F2=None) -> int:
    n, L, S, J = ctx.target if target is None else target
    F2 = ctx.F2 if F2 is None else F2
    lv = ctx.levels
    return next(p for p, (i, f2) in enumerate(states)
                if (lv[i].n, lv[i].l, lv[i].S, lv[i].J) == (n, L, S, J) and f2 == F2)


def basis_at(ctx: HfsContext, MF2: int) -> StarkBasis:
    """The Stark basis of hyperfine states at M_F = MF2/2."""
    if abs(MF2) > ctx.F2:
        raise ValueError("|M_F| > F of the chosen state")
    states = _product_states(ctx, MF2)
    H = product_h0(ctx, states)
    Zp = product_z(ctx, states, MF2)
    V, E, parent, levels = _diagonalise(ctx, states, H)
    lv = ctx.levels
    # the chosen state: the hyperfine state labelled by (chosen LS level, chosen F)
    p_t = _target_product(ctx, states)
    t = int(np.flatnonzero(parent == p_t)[0])
    Z = V.T @ Zp @ V
    w2 = V[:, t] ** 2
    top = [(f"{lv[states[p][0]].label} F={f_label(states[p][1])}", float(w2[p])) for p in np.argsort(-w2)[:4]
           if w2[p] >= 0.01]
    shift = (E[t] - H[p_t, p_t]) * 1e3
    meta = dict(ctx.meta, F=ctx.F2 / 2, M_F=MF2 / 2, target=top, hfs_shift_MHz=float(shift), states=len(levels))
    return StarkBasis(levels, MF2, t, E - E[t], Z, meta)  # type: ignore[arg-type]


@cache
def _f_red(J: int, F2: int, Jp: int, Fp2: int, I2: int) -> float:
    """<(J I)F||T1||(J' I)F'> / <J||T1||J'> (Edmonds 7.1.7, T1 acting on J)."""
    e2 = (2 * J + I2 + Fp2 + 2) // 2
    ph = -1.0 if e2 % 2 else 1.0
    return ph * math.sqrt((F2 + 1) * (Fp2 + 1)) * sixj2(2 * J, F2, I2, Fp2, 2 * Jp, 2)


def _eigen(ctx: HfsContext):
    """The product states (every F), H0 + hfs, its eigenvectors and energies, and the labelled levels."""
    states = _product_states(ctx, 0)
    H = product_h0(ctx, states)
    V, E, parent, levels = _diagonalise(ctx, states, H)
    return states, V, E, parent, levels


def hfs_levels(ctx: HfsContext) -> tuple[list[HfsLevel], np.ndarray, dict[tuple[int, int, int, int, int], int]]:
    """Every hyperfine state of the context (each (l, F) eigenvector of H0 + a_s I·s1; it does not depend on
    M_F), the reduced dipoles <k F||d||k' F'> between them (a.u.; the pair engine's ``single_states`` with
    reduced = 1 turns them into <k F M|d_q|k' F' M'>), and {(n, L, S, J, 2F): index} of the labelled states."""
    states, V, _E, parent, levels = _eigen(ctx)
    return levels, _reduced_dipoles(ctx, states, V), _index(ctx, states, parent)


def _index(ctx: HfsContext, states, parent) -> dict[tuple[int, int, int, int, int], int]:
    lv = ctx.levels
    index = {}
    for k, pr in enumerate(parent.tolist()):
        i, F2 = states[pr]
        index[(lv[i].n, lv[i].l, lv[i].S, lv[i].J, F2)] = k
    return index


def _reduced_dipoles(ctx: HfsContext, states, V) -> np.ndarray:
    lv = ctx.levels
    N = len(states)
    by_level: dict[int, list[int]] = {}
    for p, (i, _F2) in enumerate(states):
        by_level.setdefault(i, []).append(p)
    red = np.zeros((N, N))
    for i, ps in by_level.items():
        for k in np.flatnonzero(ctx.R[i]).tolist():
            if k not in by_level or abs(lv[i].l - lv[k].l) != 1:
                continue
            sig = -1.0 if (lv[i].l - lv[i].J + lv[k].l - lv[k].J) % 2 else 1.0
            r = sig * reduced_ls(lv[i], lv[k]) * ctx.R[i, k]
            if r == 0.0:
                continue
            for p in ps:
                for q in by_level[k]:
                    red[p, q] = _f_red(lv[i].J, states[p][1], lv[k].J, states[q][1], ctx.I2) * r
    Rk = V.T @ red @ V
    Rk[np.abs(Rk) < 1e-12 * max(1.0, float(np.abs(Rk).max()))] = 0.0
    return Rk


@cache
def _cg(j2a: int, m2a: int, j2b: int, m2b: int, J2: int, M2: int) -> float:
    """<ja ma jb mb|J M> (doubled arguments)."""
    if m2a + m2b != M2 or abs(m2a) > j2a or abs(m2b) > j2b or abs(M2) > J2:
        return 0.0
    ph = -1.0 if ((j2a - j2b + M2) // 2) % 2 else 1.0
    return ph * math.sqrt(J2 + 1) * threej2(j2a, j2b, J2, m2a, m2b, -M2)


@dataclass
class HfsAtom(Atom):
    """The hyperfine states of one atom as a ``forster.Atom`` (blocks of M_F; ``forster_map`` and
    ``dressed_states`` work on it unchanged): dipoles from the reduced ones, the magnetic terms through the M_J
    sum of the module docstring.  R_au holds the reduced dipoles <k F||d||k' F'>."""
    ctx: HfsContext | None = None
    states: list = field(default_factory=list)          # product states (LS level, 2F); index = eigenstate's
    V: np.ndarray | None = None
    mu_I: float = 0.0
    _ls_mag: dict = field(default_factory=dict, repr=False)

    def d(self, m2: int, m2p: int) -> np.ndarray:
        ki, kk = self.block(m2), self.block(m2p)
        q2 = m2 - m2p
        out = np.zeros((len(ki), len(kk)))
        if abs(q2) > 2:
            return out
        Fi = [self.levels[i].j2 for i in ki]
        Fk = [self.levels[k].j2 for k in kk]
        ang = np.array([[(-1.0 if ((a - m2) // 2) % 2 else 1.0) * threej2(a, 2, b, -m2, q2, m2p) for b in Fk]
                        for a in Fi])
        return ang * self.R_au[np.ix_(ki, kk)]

    def z(self, m2: int) -> np.ndarray:
        return self.d(m2, m2)

    def _ls(self, MJ2: int) -> tuple[np.ndarray, np.ndarray]:
        """Electron Zeeman term per gauss and diamagnetic per gauss² between the LS levels at M_J (GHz)."""
        if MJ2 not in self._ls_mag:
            from qali.physics.rydberg_stark import stark_two as st
            from qali.physics.rydberg_stark import zeeman as zm
            assert self.ctx is not None
            if self.R2_au is None:
                raise ValueError("a magnetic field needs the <r²> integrals (hfs_atom(..., r2=True))")
            lv = self.ctx.levels
            ms = np.full(len(lv), MJ2)
            self._ls_mag[MJ2] = (zm.MU_B_GHZ_PER_G * st.magnetic_matrix_ls(lv, ms, 1.0, 0.0, zm.g_l(self.rydberg_cm),
                                                                            zm.G_S),
                                 zm._dia_ghz(1.0) * st.diamagnetic_matrix_ls(lv, ms, self.R2_au, 0.0))
        return self._ls_mag[MJ2]

    def magnetic_product(self, m2: int, B_gauss: float | None = None) -> np.ndarray:
        """The magnetic terms over the product states with 2F >= |m2| (GHz) at B (default: the atom's)."""
        para, dia = self._product_unit(m2)
        B = self.B_gauss if B_gauss is None else B_gauss
        return B * para + B * B * dia

    def _product_unit(self, m2: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.ctx is not None
        ctx = self.ctx
        S = [p for p, (_i, F2) in enumerate(self.states) if F2 >= abs(m2)]
        lvl = np.array([self.states[p][0] for p in S])
        F2s = [self.states[p][1] for p in S]
        J2s = [2 * ctx.levels[i].J for i in lvl]
        sig = np.array([-1.0 if (ctx.levels[i].l - ctx.levels[i].J) % 2 else 1.0 for i in lvl])
        same = lvl[:, None] == lvl[None, :]
        nuc = -(self.mu_I / (ctx.I2 / 2)) * MU_N_GHZ_PER_G      # per gauss; the electronic state is unchanged
        para, dia = np.zeros((len(S), len(S))), np.zeros((len(S), len(S)))
        jmax = max(J2s)
        for MJ2 in range(-jmax, jmax + 1, 2):
            MI2 = m2 - MJ2
            if abs(MI2) > ctx.I2:
                continue
            c = np.array([_cg(j, MJ2, ctx.I2, MI2, f, m2) for j, f in zip(J2s, F2s)])
            if not c.any():
                continue
            cs = np.outer(c * sig, c * sig)
            P, D = self._ls(MJ2)
            para += cs * P[np.ix_(lvl, lvl)] + np.outer(c, c) * same * (nuc * MI2 / 2)
            dia += cs * D[np.ix_(lvl, lvl)]
        return para, dia

    def _ls_pair(self, MJa: int, MJb: int, cos_b: float, sin_b: float, beta: float
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Electron Zeeman term per gauss and diamagnetic per gauss² from the LS levels at M_J = MJa/2 (rows) to
        M_J = MJb/2 (columns), B at β to z in the xz plane (GHz)."""
        key = (MJa, MJb, round(beta, 12))
        if key not in self._ls_mag:
            from qali.physics.rydberg_stark import stark_two as st
            from qali.physics.rydberg_stark import zeeman as zm
            assert self.ctx is not None
            if self.R2_au is None:
                raise ValueError("a magnetic field needs the <r²> integrals (hfs_atom(..., r2=True))")
            lv = self.ctx.levels
            n = len(lv)
            ms = np.array([MJa] * n + [MJb] * n)
            with np.errstate(invalid="ignore"):          # |M_J| > J: no such state (its CG factors are 0)
                P = st.magnetic_matrix_ls(lv + lv, ms, cos_b, sin_b, zm.g_l(self.rydberg_cm), zm.G_S)[:n, n:]
            ok_a = np.array([2 * x.J >= abs(MJa) for x in lv])
            ok_b = np.array([2 * x.J >= abs(MJb) for x in lv])
            P = np.where(np.outer(ok_a, ok_b), P, 0.0)
            self._ls_mag[key] = (zm.MU_B_GHZ_PER_G * P,
                                 zm._dia_ghz(1.0) * st.diamagnetic_pair_ls(lv, MJa, MJb, self.R2_au, beta))
        return self._ls_mag[key]

    def crossed_unit(self, ma: int, mb: int, beta: float) -> tuple[np.ndarray, np.ndarray]:
        """The magnetic terms per gauss and per gauss² of B at β to z (in the xz plane) between the hyperfine
        states of M_F = ma/2 (rows, ``block(ma)``) and M_F = mb/2 (columns): the electron's terms through the
        M_J sums at a common M_I, the nucleus's -g_I μ_N B·I at a common M_J (I_x changes M_I by ±1)."""
        assert self.ctx is not None and self.V is not None
        ctx = self.ctx
        cos_b, sin_b = float(np.cos(beta)), float(np.sin(beta))
        if abs(sin_b) < 1e-12:
            sin_b, cos_b = 0.0, (1.0 if cos_b > 0 else -1.0)
        Sa = [p for p, (_i, F2) in enumerate(self.states) if F2 >= abs(ma)]
        Sb = [p for p, (_i, F2) in enumerate(self.states) if F2 >= abs(mb)]
        la = np.array([self.states[p][0] for p in Sa])
        lb = np.array([self.states[p][0] for p in Sb])
        Fa = [self.states[p][1] for p in Sa]
        Fb = [self.states[p][1] for p in Sb]
        Ja = [2 * ctx.levels[i].J for i in la]
        Jb = [2 * ctx.levels[i].J for i in lb]
        siga = np.array([-1.0 if (ctx.levels[i].l - ctx.levels[i].J) % 2 else 1.0 for i in la])
        sigb = np.array([-1.0 if (ctx.levels[i].l - ctx.levels[i].J) % 2 else 1.0 for i in lb])
        same = la[:, None] == lb[None, :]
        nuc = -(self.mu_I / (ctx.I2 / 2)) * MU_N_GHZ_PER_G      # per gauss
        I = ctx.I2 / 2
        para, dia = np.zeros((len(Sa), len(Sb))), np.zeros((len(Sa), len(Sb)))
        jmax = max(Ja + Jb)
        for MJa in range(-jmax, jmax + 1, 2):
            MIa = ma - MJa
            if abs(MIa) > ctx.I2:
                continue
            ca = np.array([_cg(j, MJa, ctx.I2, MIa, f, ma) for j, f in zip(Ja, Fa)])
            if not ca.any():
                continue
            MJb = mb - MIa                       # the electron's terms: M_I unchanged
            if abs(MJb) <= jmax and abs(MJa - MJb) <= 4 and (MJa == MJb or sin_b):
                cb = np.array([_cg(j, MJb, ctx.I2, MIa, f, mb) for j, f in zip(Jb, Fb)])
                if cb.any():
                    P, D = self._ls_pair(MJa, MJb, cos_b, sin_b, beta)
                    cs = np.outer(ca * siga, cb * sigb)
                    para += cs * P[np.ix_(la, lb)]
                    dia += cs * D[np.ix_(la, lb)]
            MIb = mb - MJa                       # the nucleus's term: M_J unchanged
            if abs(MIb) > ctx.I2:
                continue
            if MIa == MIb:
                v = cos_b * MIa / 2
            elif abs(MIa - MIb) == 2:
                m = min(MIa, MIb) / 2
                v = 0.5 * sin_b * math.sqrt(I * (I + 1) - m * (m + 1))
            else:
                v = 0.0
            if v:
                cb = np.array([_cg(j, MJa, ctx.I2, MIb, f, mb) for j, f in zip(Jb, Fb)])
                para += np.outer(ca, cb) * same * (nuc * v)
        Va = self.V[np.ix_(Sa, Sa)]
        Vb = self.V[np.ix_(Sb, Sb)]
        return Va.T @ para @ Vb, Va.T @ dia @ Vb

    def _magnetic_unit(self, m2: int) -> tuple[np.ndarray, np.ndarray]:
        if m2 not in self._mag:
            assert self.V is not None
            S = np.array([p for p, (_i, F2) in enumerate(self.states) if F2 >= abs(m2)])
            Vs = self.V[np.ix_(S, S)]
            para, dia = self._product_unit(m2)
            self._mag[m2] = (Vs.T @ para @ Vs, Vs.T @ dia @ Vs)
        return self._mag[m2]


def hfs_atom(ctx: HfsContext, B_gauss: float = 0.0, rydberg_cm: float | None = None, r_in: float | None = None,
             r2: bool = False) -> tuple[HfsAtom, dict[tuple[int, int, int, int, int], int]]:
    """The context's hyperfine states as an ``HfsAtom`` (in a field B along z, gauss; r2: the <r²> integrals for
    magnetic fields other than the atom's), and {(n, L, S, J, 2F): index} of the labelled states.  r_in: the
    radial integrals' inner cut (default: the context's)."""
    if r_in is None:
        r_in = float(ctx.meta.get("r_in", 1.0))
    states, V, E, parent, levels = _eigen(ctx)
    R2 = radial_matrices(ctx.levels, r_in, r2=True)[1] if (B_gauss or r2) else None
    atom = HfsAtom(levels, _reduced_dipoles(ctx, states, V), E, float(B_gauss), R2, rydberg_cm,  # type: ignore[arg-type]
                   ctx=ctx, states=states, V=V, mu_I=NUCLEAR_MU.get(ctx.isotope, 0.0))
    return atom, _index(ctx, states, parent)


def zeeman_basis(ctx: HfsContext, base: StarkBasis, B_gauss: float, rydberg_cm: float | None = None) -> StarkBasis:
    """``base`` (``basis_at(ctx, M_F)``) with B along the field: the magnetic terms of ``HfsAtom`` as H0_extra."""
    atom, _ = hfs_atom(ctx, B_gauss, rydberg_cm)
    m2 = base.m2
    k = atom.block(m2)
    if len(k) != len(base.levels):
        raise AssertionError("the hyperfine states of the map and of the field differ")
    E = atom.E_ghz[k]
    mag = atom.magnetic(m2)
    return StarkBasis(base.levels, m2, base.target, E - E[base.target], atom.z(m2),
                      dict(base.meta, B_gauss=B_gauss, angle_deg=0.0, diamagnetic=True, mu_I=atom.mu_I),
                      None, H0_extra=mag)


def crossed_basis(ctx: HfsContext, base: StarkBasis, B_gauss: float, angle_deg: float, m_max2: int | None = None,
                  rydberg_cm: float | None = None) -> StarkBasis:
    """``base`` (``basis_at(ctx, M_F)``) with B at angle_deg to the field (in the xz plane): every M_F with
    |M_F| <= m_max2/2 (default |M_F| + 2) of each hyperfine state, coupled by the x part of the magnetic terms.
    The chosen state is |k F M_F> turned from z onto b̂ (d^F(β)), the Zeeman sublevel at zero electric field."""
    from qali.physics.rydberg_stark.zeeman import wigner_d
    m2 = base.m2
    mm = abs(m2) + 4 if m_max2 is None else m_max2
    if mm < abs(m2):
        raise ValueError("--m-max is below |M_F| of the chosen state")
    atom, _ = hfs_atom(ctx, 0.0, rydberg_cm, r2=True)
    beta = math.radians(angle_deg)
    blocks = [q for q in range(-mm, mm + 1, 2) if len(atom.block(q))]
    ks = {q: atom.block(q) for q in blocks}
    off = {}
    N = 0
    for q in blocks:
        off[q] = N
        N += len(ks[q])
    kt = int(atom.block(m2)[base.target])
    E0 = np.concatenate([atom.E_ghz[ks[q]] for q in blocks])
    E0 = E0 - atom.E_ghz[kt]
    Z = np.zeros((N, N))
    H = np.zeros((N, N))
    for qa in blocks:
        sa = slice(off[qa], off[qa] + len(ks[qa]))
        Z[sa, sa] = atom.z(qa)
        for qb in blocks:
            if abs(qa - qb) > 4 or qb < qa:
                continue
            para, dia = atom.crossed_unit(qa, qb, beta)
            blk = B_gauss * para + B_gauss * B_gauss * dia
            sb = slice(off[qb], off[qb] + len(ks[qb]))
            H[sa, sb] = blk
            if qb != qa:
                H[sb, sa] = blk.T
    levels = [atom.levels[k] for q in blocks for k in ks[q]]
    m2s = np.array([q for q in blocks for _k in ks[q]])
    F2t = atom.levels[kt].j2
    tv = np.zeros(N)
    for q in blocks:
        hit = np.flatnonzero(ks[q] == kt)
        if len(hit) and abs(q) <= F2t:
            tv[off[q] + int(hit[0])] = wigner_d(F2t, q, m2, beta)
    kept = float(np.linalg.norm(tv))
    tv /= kept
    t = off[m2] + int(base.target)
    return StarkBasis(levels, m2, t, E0, Z, dict(base.meta, B_gauss=B_gauss, angle_deg=angle_deg, m_max2=mm,
                                                 diamagnetic=True, mu_I=atom.mu_I, target_norm=kept),
                      None, H0_extra=H, m2s=m2s, target_vec=tv)


def build_basis(series: TwoElectronSeries, isotope: str, n: int, L: int, S: int, J: int, F2: int, MF2: int,
                n_lo: int, n_hi: int, l_max: int, r_in: float = 1.0, mixing: bool = True
                ) -> tuple[StarkBasis, HfsContext]:
    """The basis around n L S J, F at M_F = MF2/2, and the context for other M_F (``basis_at``)."""
    ctx = context(series, isotope, n, L, S, J, F2, n_lo, n_hi, l_max, r_in, mixing)
    return basis_at(ctx, MF2), ctx
