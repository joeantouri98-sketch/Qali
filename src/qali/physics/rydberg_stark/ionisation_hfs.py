"""Field ionisation of an odd isotope's Rydberg states: the hyperfine coupling in the basis of the LS Stark
resonances.

``ionisation`` solves a two-valence atom in a static field by complex scaling, in LS channels (l, J) of one spin
S at one M_J.  An odd isotope's state |n L S J, I; F M_F> needs every S, J and M_J = M_F - M_I at once, coupled by
the ion's hyperfine term a_s I·s1 (``rydberg_hfs``).  On the mesh itself that is a dense block of ~10⁴ per l and
field.  The hyperfine term acts on the spins only, so it is evaluated instead between the complex-scaled Stark
resonances of each sector (S, M_J), with the nuclear spin M_I = M_F - M_J beside them:

    H = Σ_k (E_k - iΓ_k/2) |k><k| + a_s Σ <k|I·s1|k'>,
    <k|I·s1|k'> = Σ_(l, J, J') u_kᵀ[l J] u_k'[l J'] Σ_F <J M_J I M_I|F M_F> <J' M_J' I M_I'|F M_F>
                  <(S l) J, I; F|I·s1|(S' l) J', I; F>,

with u_k the resonances' c-normalised channel vectors (all sectors share one mesh, so u_kᵀ u_k' is the product
of their radial functions; complex symmetric, no conjugation).  A channel (l, J) of spin S is coupled as (l S) J
by ``ionisation`` and as (S l) J by the hyperfine operator: its components take the phase (-1)^(S+l-J).
H is diagonalised at each field: positions, widths E - iΓ/2 and the share of the chosen state (the hyperfine
eigenstate of the field-free H that has most of the LS state with F, as in ``stark_hfs``).

The resonances of each sector are those within the window plus a margin of a few a_s (the coupling between a
kept and a dropped resonance is at most a_s times their overlap).  mixing: one sector per M_J with both spins,
every level with its MQDT amplitudes (``ionisation.build_mixed``; the perturbers' dark share takes no part in the
hyperfine term).  B_gauss: a magnetic field along the electric field, the electron's terms on the mesh and the
nucleus's -g_I μ_N B M_I per sector.  Isotope shift and the Rydberg electron's own hyperfine term left out.
Check: below the ionisation fields the positions are the bound hyperfine Stark map's (``stark_hfs``, pure LS
and mixed, with and without B) (tests/test_stark_hfs.py).

Units: a.u. inside, GHz and V/cm out.  Engine contract: inputs as arguments, results as dataclasses.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eig

from qali.physics.rydberg_hfs import ION_HFS, angular
from qali.physics.rydberg_stark.ionisation import (CORE_ALPHA_D, THETA, LSEnergies, ResonanceMap, ResonanceSystem,
                                                   _au, _target_vector, build_mixed, build_system,
                                                   layout, resonances, with_b)
from qali.physics.rydberg_stark.stark import HARTREE_GHZ
from qali.physics.rydberg_stark.stark_hfs import MU_N_GHZ_PER_G, NUCLEAR_MU, _cg

MARGIN_A = 3.0              # resonances kept beyond the window: this many |a_s| ...
MARGIN_SPACING = 0.3        # ... or this many manifold spacings, the larger (the same-n singlet or triplet)


@dataclass
class Sector:
    S: int | None                               # None: both spins, MQDT-mixed (``ionisation.build_mixed``)
    MJ2: int                                    # 2 M_J
    MI2: int                                    # 2 M_I = 2 M_F - 2 M_J
    sys: ResonanceSystem
    rows: dict[tuple[int, int, int], slice]     # channel (l, 2J, S) -> its mesh rows in the block order
    target: np.ndarray | None = None            # the LS target state |L S J M_J> on the mesh (its spin only)


@dataclass
class HfsResonanceSystem:
    sectors: list[Sector]
    I2: int
    MF2: int
    a_au: float
    E0_au: float                                # the LS target level (window centre)
    target: tuple[int, int, int, int, int]      # n, L, S, J, 2F
    meta: dict = field(default_factory=dict)
    psi0: list[np.ndarray] | None = None        # the chosen hyperfine state, per sector (mesh vectors)
    E_target_au: float = 0.0                    # its field-free energy
    nuc_au: float = 0.0                         # -g_I μ_N B (a.u.): the nuclear Zeeman term per unit M_I
    _V: dict = field(default_factory=dict, repr=False)


def _rows(sys_: ResonanceSystem) -> dict[tuple[int, int, int], slice]:
    """(l, 2J, S) -> the channel's mesh rows (its dark dimensions, ``ionisation._dress``, take no part in the
    hyperfine coupling: the perturbers' share of the levels)."""
    N = len(sys_.x)
    out = {}
    for i, sl in layout(sys_).items():
        c = sys_.channels[i]
        S = next(iter(c.spins)) if c.spins else (sys_.spin2 or 0) // 2
        out[(c.l, c.j2, S)] = slice(sl.start, sl.start + N)
    return out


def _ref_level(en: LSEnergies, n: int, L: int, MJ: int, l_max: int) -> tuple[int, int, int] | None:
    """A level of spin en.S near (n, L) with J >= |M_J|, to anchor a sector's channels."""
    for dl in range(l_max + 1):
        for ll in sorted({L + dl, L - dl}):
            if not 0 <= ll <= l_max:
                continue
            for J in range(max(abs(ll - en.S), abs(MJ)), ll + en.S + 1):
                for nn in (n, n + 1, n - 1):
                    if en._has(nn, ll, J):
                        return nn, ll, 2 * J
    return None


def build(series, isotope: str, n: int, L: int, S: int, J: int, F2: int, MF2: int, n_lo: int, n_hi: int,
          l_max: int, theta: float = THETA, N: int | None = None, scale: float | None = None,
          progress=None, B_gauss: float = 0.0, mixing: bool = False) -> HfsResonanceSystem:
    """The sectors (S, M_J) of |n L S J, I; F M_F> (every S, every M_J with |M_F - M_J| <= I).
    B_gauss: a magnetic field along the electric field (M_J and M_I stay good in each sector: the electron's
    Zeeman and diamagnetic terms on the mesh, ``ionisation.with_b``; the nucleus's -g_I μ_N B M_I a shift)."""
    el, I2, a_MHz, _src = ION_HFS[isotope]
    if el != series.species:
        raise ValueError(f"{isotope} is not an isotope of {series.species}")
    alpha = CORE_ALPHA_D.get(series.species, 0.0)
    ens = {s: LSEnergies(series, s, alpha) for s in (0, 1)}
    E0 = _au(ens[S].level(n, L, 2 * J))
    sectors = []
    if mixing:
        # one sector per M_J, both spins with every level's MQDT amplitudes (the even isotope's mixed map)
        for MJ2 in range(-2 * (l_max + 1), 2 * (l_max + 1) + 1, 2):
            MI2 = MF2 - MJ2
            if abs(MI2) > I2:
                continue
            own = abs(MJ2) <= 2 * J
            try:
                sy = build_mixed(series, n, L, S, J, MJ2, n_lo, n_hi, l_max, theta=theta, N=N, scale=scale, own=own)
            except ValueError:
                continue
            if B_gauss:
                sy = with_b(sy, B_gauss, series.r_cm)
            sectors.append(Sector(None, MJ2, MI2, sy, _rows(sy), sy.target_full if own else None))
            if progress:
                progress(f"    sector M_J = {MJ2 // 2}: {len(sy.channels)} channels, both spins")
    for s in ((0, 1) if not mixing else ()):
        for MJ2 in range(-2 * (l_max + 1), 2 * (l_max + 1) + 1, 2):
            MI2 = MF2 - MJ2
            if abs(MI2) > I2:
                continue
            own = s == S and abs(MJ2) <= 2 * J
            ref = (n, L, 2 * J) if own else _ref_level(ens[s], n, L, MJ2 // 2, l_max)
            if ref is None:
                continue
            sy = build_system(ens[s], series.species, *ref, MJ2, n_lo, n_hi, l_max, theta=theta, N=N, scale=scale,
                              spin2=2 * s)
            if B_gauss:
                sy = with_b(sy, B_gauss, series.r_cm)
            rows = _rows(sy)
            tv = None
            if own:
                tv = _target_vector(sy)
            sectors.append(Sector(s, MJ2, MI2, sy, rows, tv))
            if progress:
                progress(f"    sector S = {s}, M_J = {MJ2 // 2}: {len(sy.channels)} channels")
    nuc = -(NUCLEAR_MU[isotope] / (I2 / 2)) * MU_N_GHZ_PER_G * B_gauss / HARTREE_GHZ
    hs = HfsResonanceSystem(sectors, I2, MF2, a_MHz * 1e-3 / HARTREE_GHZ, E0, (n, L, S, J, F2),
                            dict(isotope=isotope, a_s_MHz=a_MHz, sectors=len(sectors), N=len(sectors[0].sys.x),
                                 theta=theta, scale_a0=sectors[0].sys.meta["scale_a0"], B_gauss=B_gauss,
                                 mixing=bool(mixing)),
                            nuc_au=nuc)
    _target(hs)
    return hs


def _phase(S: int, l: int, J2: int) -> float:
    return -1.0 if (S + l - J2 // 2) % 2 else 1.0


def _factors(hs: HfsResonanceSystem, a: Sector, b: Sector) -> list[tuple[slice, slice, float]]:
    """(rows of a's channel, rows of b's channel, a_s <..|I·s1|..>) for every channel pair the hyperfine term
    couples (same l)."""
    key = (id(a), id(b))
    if key in hs._V:
        return hs._V[key]
    out = []
    for (l1, J2a, Sa), ra in a.rows.items():
        for (l2, J2b, Sb), rb in b.rows.items():
            if l1 != l2:
                continue
            v = 0.0
            for F2 in range(abs(hs.MF2), max(J2a, J2b) + hs.I2 + 1, 2):
                ca = _cg(J2a, a.MJ2, hs.I2, a.MI2, F2, hs.MF2)
                cb = _cg(J2b, b.MJ2, hs.I2, b.MI2, F2, hs.MF2)
                if ca and cb:
                    v += ca * cb * angular(Sa, l1, J2a // 2, Sb, J2b // 2, hs.I2, F2)
            if v:
                out.append((ra, rb, hs.a_au * v * _phase(Sa, l1, J2a) * _phase(Sb, l2, J2b)))
    hs._V[key] = out
    return out


def _sector_resonances(hs: HfsResonanceSystem, f: float, W: float, kk: list[int]):
    out = []
    for i, sec in enumerate(hs.sectors):
        # the nuclear Zeeman term shifts the whole sector: its window moves the other way
        sh = hs.nuc_au * sec.MI2 / 2
        w, v, kk[i] = resonances(sec.sys, f, W, kk[i], hs.E0_au - sh)
        out.append((w + sh, v))
    return out


def _h_eff(hs: HfsResonanceSystem, res) -> np.ndarray:
    sizes = [len(w) for w, _ in res]
    off = np.cumsum([0] + sizes)
    H = np.diag(np.concatenate([w for w, _ in res])).astype(complex)
    for i, a in enumerate(hs.sectors):
        for j, b in enumerate(hs.sectors):
            if j < i or not sizes[i] or not sizes[j]:
                continue
            Ua, Ub = res[i][1], res[j][1]
            blk = np.zeros((sizes[i], sizes[j]), complex)
            for ra, rb, x in _factors(hs, a, b):
                blk += x * (Ua[ra].T @ Ub[rb])
            H[off[i]:off[i + 1], off[j]:off[j + 1]] += blk
            if j != i:
                H[off[j]:off[j + 1], off[i]:off[i + 1]] += blk.T
    return H


def _eig(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, Y = eig(H)
    return w, Y / np.sqrt(np.sum(Y * Y, axis=0))


def _margin(hs: HfsResonanceSystem) -> float:
    nu = 1.0 / np.sqrt(-2.0 * hs.E0_au)
    return max(MARGIN_A * abs(hs.a_au), MARGIN_SPACING / nu ** 3)


def _window(hs: HfsResonanceSystem, W: float) -> float:
    return W + _margin(hs)


def _target(hs: HfsResonanceSystem) -> None:
    """The chosen hyperfine state at zero field: the eigenstate of H with most of |L S J, I; F M_F>."""
    n, L, S, J, F2 = hs.target
    W = _margin(hs)
    kk = [24] * len(hs.sectors)
    res = _sector_resonances(hs, 0.0, W, kk)
    w, Y = _eig(_h_eff(hs, res))
    sizes = [len(x) for x, _ in res]
    off = np.cumsum([0] + sizes)
    prod = np.zeros(len(w), complex)
    for i, sec in enumerate(hs.sectors):
        if sec.target is not None:
            prod[off[i]:off[i + 1]] = _cg(2 * J, sec.MJ2, hs.I2, sec.MI2, F2, hs.MF2) * (sec.target @ res[i][1])
    k = int(np.argmax(np.abs(prod @ Y) ** 2))
    hs.E_target_au = float(w[k].real)
    hs.psi0 = [res[i][1] @ Y[off[i]:off[i + 1], k] for i in range(len(hs.sectors))]
    hs.meta["target_share"] = float(np.abs(prod @ Y[:, k]) ** 2)


def solve_field(hs: HfsResonanceSystem, f: float, W: float, kk: list[int]):
    """Positions (GHz from the chosen state's field-free energy), widths Γ (GHz) and the chosen state's share
    of the resonances within ± W (a.u.) at field f (V/cm)."""
    res = _sector_resonances(hs, f, _window(hs, W), kk)
    w, Y = _eig(_h_eff(hs, res))
    assert hs.psi0 is not None
    amp = np.zeros(len(w), complex)
    o = 0
    for i, (_wi, U) in enumerate(res):
        m = U.shape[1]
        if m:
            amp += (hs.psi0[i] @ U) @ Y[o:o + m]
        o += m
    E0 = hs.E_target_au
    keep = (np.abs(w.real - E0) <= W) & (-w.imag <= 2 * W)
    w, c = w[keep], np.clip(np.abs(amp[keep]) ** 2, 0.0, 1.0)
    order = np.argsort(w.real)
    return ((w.real[order] - E0) * HARTREE_GHZ, np.maximum(-2.0 * w.imag[order], 0.0) * HARTREE_GHZ, c[order])


_WORKER: dict = {}


def _worker_init(hs: HfsResonanceSystem, W: float) -> None:
    _WORKER.update(hs=hs, W=W, kk=[24] * len(hs.sectors))


def _worker_field(i: int, f: float):
    return (i,) + solve_field(_WORKER["hs"], f, _WORKER["W"], _WORKER["kk"])


def resonance_map(hs: HfsResonanceSystem, fields_V_cm, window_ghz: float, progress=None,
                  workers: int = 1) -> ResonanceMap:
    """``ionisation.resonance_map`` for the hyperfine state; workers > 1 solves the fields in that many
    processes (one copy of the system each, one BLAS thread each)."""
    F = np.asarray(fields_V_cm, float)
    W = window_ghz / HARTREE_GHZ
    rows: list = [None] * len(F)
    workers = max(1, min(int(workers), len(F)))
    if workers > 1:
        import os
        from concurrent.futures import ProcessPoolExecutor, as_completed
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        for k in saved:
            os.environ[k] = "1"
        try:
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(hs, W)) as ex:
                futs = [ex.submit(_worker_field, i, float(F[i])) for i in range(len(F))]
                for done, fut in enumerate(as_completed(futs), 1):
                    i, e, g, c = fut.result()
                    rows[i] = (e, g, c)
                    if progress and (done % 10 == 0 or done == len(F)):
                        progress(f"    {done}/{len(F)} fields ({workers} processes)")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    else:
        kk = [24] * len(hs.sectors)
        for i, f in enumerate(F):
            rows[i] = solve_field(hs, float(f), W, kk)
            if progress and (i % 10 == 0 or i == len(F) - 1):
                progress(f"    field {i + 1}/{len(F)}")
    width = max((len(r[0]) for r in rows), default=0)
    En = np.full((len(F), width), np.nan)
    Gm = np.full((len(F), width), np.nan)
    Ch = np.zeros((len(F), width))
    for i, (e, g, c) in enumerate(rows):
        En[i, :len(e)] = e
        Gm[i, :len(g)] = g
        Ch[i, :len(c)] = c
    return ResonanceMap(F, En, Gm, Ch)
