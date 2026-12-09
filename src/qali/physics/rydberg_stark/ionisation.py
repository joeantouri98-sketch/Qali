"""Field ionisation of alkali Rydberg states: Stark resonances by complex scaling.

The bound-state Stark map (``stark``) cannot ionise: its basis has no continuum.  Here the atom in
a static field is solved on a radial Lagrange-Laguerre mesh (Baye, Phys. Rep. 565, 1 (2015)) in
channels (l, j) at fixed m_j, with r rotated into the complex plane, r -> r e^(iθ) (complex
scaling; Reinhardt 1982, Ho 1983).  Outgoing waves then decay, the continuum rotates away from the
real axis, and each Stark state becomes an isolated eigenvalue E - iΓ/2: position and ionisation
width, independent of θ once converged.

Hamiltonian per channel, with r = h e^(iθ) x on the Laguerre zeros x_i (regularised by x):
    T/(2 h² e^(2iθ)) + l(l+1)/(2r²) + V_lj(r),   and F r <l j m|cos θ|l' j' m> between channels,
diagonal on the mesh.

Core: Rydberg states, their Stark mixing and their ionisation depend on the core only through the
quantum defects (quantum-defect theory), and a mesh that reaches 10⁴ a0 cannot resolve a Z = 37
core.  So each channel has a soft, analytic model potential
    V_lj(r) = -1/r - α_d / (2 (r² + a²)²) - c_lj e^(-r/a)/r,   a = 3 a0,
with c_lj tuned so that the channel's Rydberg levels have the precision quantum defect of
``defects`` modulo 1 (the integer part only counts deep core-like states).  The levels that
remain slightly off (the defect's energy dependence) are then moved exactly onto the precision
energies by adding Σ_k ΔE_k φ_k φ_kᵀ, φ_k the channel's complex-scaled eigenvectors
(c-normalised, φᵀφ = 1), the analytic continuation of a small short-range correction.  The
potential is analytic for any θ < π/2; the default θ = 0.2 (larger angles amplify the coarse mesh near the core).

Checks (hydrogen, against Fernández & Garcia, Appl. Math. Comput. 273, 11 (2016), and the
1s values of Benassi & Grecchi): 1s at F = 0.04-0.1 a.u. and |n1 n2 m> = |0 9 0>, |0 0 9> to
1e-4 in Γ at θ = 0.2 (1e-7 at θ = 0.45, allowed for hydrogen).

Two-valence atoms (Mg, Ca, Sr, Ba): the Rydberg electron moves outside the M+ ion, so the same
picture holds with LS channels (l, J) at fixed total spin S and M_J (``spin2`` = 2S; the field does not
change S), angular factors <(l S) J M|cos θ|(l' S) J' M> (``stark_two.angular_z_ls``), the M+ ground-state
polarisability as α_d (CORE_ALPHA_D) and each channel tuned to its series (``LSEnergies``).  In
``build_system`` the channels are pure LS (the perturbers' share is left out, their energies kept: the projector
puts every level at its series energy); ``build_mixed`` below adds the singlet-triplet mixing.  Check: with S = 0 or 1 and hydrogenic
levels the |0 9 0> resonance of n = 10 is the benchmark's (S = 1 at M_J = 1 tests the 6j factors).

Each level's own radial phase (``_local_levels``, levels n_lo - 3 .. n_hi + 3): one core tuned at the chosen n
gives every level that n's defect; where the defect changes with n (a perturber nearby: Ba 6snd 1D2 2.654 at
n = 30, 2.637 at 29) the projector still puts each level at its energy, but its radial function keeps the tuned
phase.  Each level takes instead the function of a core tuned to its own defect (its dipoles are then the bound
map's, whose radial functions have each level's n*).  Those functions are not orthogonal; in the atom the
perturbers' share of each level makes up the difference, here one dark dimension per level that the field does
not couple (``_dress``).  Ba 30p 1P1: 30 % off on one core (a near cancellation of 30s and 29d), 1 % so.

Singlet-triplet mixing (``build_mixed``; Sr and Ba J = 2, Ba 6snp J = 1 and 6snf J = 3, Ca 4snd J = 2 near
n = 15): both spins' channels at one M_J; every level of a mixed (l, J) pair is its own radial function in both
LS channels with its MQDT amplitudes, Ψ_k = Σ_S u_S(k) ψ_k |S> (u_S on |(S l) J>, as the hyperfine model's; the
perturbers' share, 1 - Σ u², in the dark dimensions), and the perturber levels the MQDT finds (Ba 5d7d 1D2) are
levels too.  The amplitudes follow n (Ba 6snp J = 1: 13 % triplet at n = 30, 45 % at 24; one mixture per series
was 6 % off at Ba 30p 1P1).  The field couples a spin part only to channels of that spin.  Check: below
ionisation the positions are the bound mixed map's (Sr 20d, 30d and 25p, Ca 15d, Ba 30p and 25d: 0.03-0.3 %).

Magnetic field along the electric field (``with_b``): (B/2)(g_L L_z + g_S S_z) between the channels of each l,
and (B²/8) r² sin²θ (Δl = 0, ±2; the block solver then takes the l groups in pairs).  Check: the bound Zeeman
maps (Rb 30s, 30d; Sr 30s 3S1 to 1 kG).

Units: GHz, V/cm; Γ is the full width (ionisation rate Γ/ħ).
Engine contract: inputs as arguments, results as dataclasses; no files, prints or plots.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.linalg import eig, eigvalsh_tridiagonal

from qali.physics.rydberg_stark.defects import Level, RydbergEnergies
from qali.physics.rydberg_stark.stark import AU_FIELD_V_CM, CM1_GHZ, HARTREE_GHZ, angular_z

THETA = 0.2
LOCAL_DN = 3                # levels this far beyond n_lo..n_hi get the radial phase of their own defect
SOFT = 3.0                  # a0: range of the soft core terms (resolved by the mesh)
SOFT_POL_LS = 8.0           # a0: cut-off of the polarisation term for the M+ cores (see build_system)
N_CORR_MIN = 6              # levels below n* = 6 are not moved (core-like, far from any window)
L_TUNE = 4                  # channels above: polarisation term only, levels set by the projector


def laguerre_mesh(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Zeros of L_N (Golub-Welsch, stable for any N) and the regularised kinetic matrix -d²/dx²."""
    k = np.arange(1, N)
    x = eigvalsh_tridiagonal(2.0 * np.arange(N) + 1.0, k.astype(float))
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    sgn = (-1.0) ** (np.arange(N)[:, None] - np.arange(N)[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        T = sgn * (X1 + X2) / (np.sqrt(X1 * X2) * (X1 - X2) ** 2)
    T[np.diag_indices(N)] = -(x ** 2 - 2 * (2 * N + 1) * x - 4) / (12 * x ** 2)
    return x, T


def mesh_for(n_max: float, box: float = 8.0) -> tuple[int, float]:
    """Mesh size and scale for states up to n_max, the box reaching ~box n_max² a0."""
    N = int(np.ceil(6 * n_max))
    x_last = 4.0 * N + 2.0
    return N, box * n_max ** 2 / x_last


# Ground-state dipole polarisabilities of the M+ cores of the two-valence atoms (a.u.).  Mg+ and Ba+:
# RESIS (Snow & Lundeen, PRA 77, 052501 (2008): 35.00(5); PRA 76, 052505 (2007): 123.88(5)); Ca+, Sr+:
# relativistic all-order theory (Safronova et al., 76.1(1.1) and 91.3(9); Mitroy, Safronova & Clark,
# J. Phys. B 43, 202001 (2010), table VI).  They shape only the energy dependence of the soft core: the
# levels themselves are set by the projector.
CORE_ALPHA_D = {"Mg": 35.00, "Ca": 76.1, "Sr": 91.3, "Ba": 123.88}


@dataclass(frozen=True)
class _LSLevel(Level):
    """A level of an LS series in the alkali ``Level`` interface (j2 = 2J; label from the series)."""
    text: str = ""

    @property
    def label(self) -> str:
        return self.text


class LSEnergies:
    """The levels of one spin S of a two-electron series (``rydberg_two.TwoElectronSeries``) in the
    interface ``build_system`` uses (j2 = 2J); a level the series does not have raises KeyError."""

    def __init__(self, series, S: int, alpha_d: float):
        self.series, self.S, self.alpha_d = series, S, alpha_d

    def term(self, l: int, j2: int) -> str:
        from qali.physics.rydberg_two import TERM_LETTERS
        return f"{2 * self.S + 1}{TERM_LETTERS[l] if l < len(TERM_LETTERS) else f'[l={l}]'}{j2 // 2}"

    def level(self, n: int, l: int, j2: int) -> _LSLevel:
        lv = self.series.level(n, l, self.term(l, j2)) if n > l else None
        if lv is None:
            raise KeyError((n, l, j2))
        return _LSLevel(n, l, j2, lv.binding_cm, lv.n_star, lv.source, lv.label)

    def exists(self, n: int, l: int) -> bool:
        return any(self._has(n, l, J) for J in range(abs(l - self.S), l + self.S + 1))

    def _has(self, n: int, l: int, J: int) -> bool:
        try:
            self.level(n, l, 2 * J)
            return True
        except KeyError:
            return False

    def defect(self, n: int, l: int, j2: int) -> tuple[float, str]:
        lv = self.level(n, l, j2)
        return n - lv.n_star, lv.source


@dataclass
class Channel:
    l: int
    j2: int
    levels: list[Level]                   # precision levels assigned to its bound states
    H: np.ndarray                         # field-free channel Hamiltonian (a.u., complex scaled, corrected)
    target_vec: np.ndarray | None = None  # φ of the chosen state (c-normalised)
    phis: list = field(default_factory=list)   # φ of each level (c-normalised), as levels
    spins: dict | None = None             # {S: amplitude} in a two-spin system (``build_mixed``); None: one spin
    others: list = field(default_factory=list)  # (w, φ) of the model's bound states no level is assigned to
    c_core: float = 0.0                   # its tuned core (``tune_core``)


@dataclass
class ResonanceSystem:
    channels: list[Channel]
    x: np.ndarray
    h: complex                                # complex mesh scale h e^(iθ)
    m2: int
    target: Level
    E_target_au: float
    meta: dict = field(default_factory=dict)
    spin2: int | None = None                  # 2S: LS channels (l, J) (two-valence atoms); None: (l, j)
    target_full: np.ndarray | None = None     # the chosen state over every channel (block order)
    B_gauss: float = 0.0                      # magnetic field along the electric field (``with_b``)
    static: dict = field(default_factory=dict)   # (i, k) -> field-free block between channels i and k (same l)
    level_vectors: dict = field(default_factory=dict, repr=False)   # build_mixed: (n, l, 2J, S) -> full vector
    g_l: float = 1.0                          # orbital g factor 1 - m_e/M

    def angular(self, a: Channel, b: Channel) -> float:
        if a.spins is not None:               # two-spin system: the field keeps S
            from qali.physics.rydberg_stark.stark_two import angular_z_ls
            assert b.spins is not None
            return sum(ua * b.spins[S] * angular_z_ls(a.l, 2 * S, a.j2, b.l, b.j2, self.m2)
                       for S, ua in a.spins.items() if S in b.spins)
        if self.spin2 is None:
            return angular_z(a.l, a.j2, b.l, b.j2, self.m2)
        from qali.physics.rydberg_stark.stark_two import angular_z_ls
        return angular_z_ls(a.l, self.spin2, a.j2, b.l, b.j2, self.m2)


    def _spin_parts(self, c: Channel) -> dict:
        """{2S: amplitude} of a channel: its spin mixture, its system's spin, or 1/2 (alkali)."""
        if c.spins is not None:
            return {2 * S: u for S, u in c.spins.items()}
        return {1 if self.spin2 is None else self.spin2: 1.0}

    def paramagnetic(self, a: Channel, b: Channel) -> float:
        """<a|g_L L_z + g_S S_z|b> at M = m2/2 (same l; the radial part is the identity on the mesh)."""
        if a.l != b.l:
            return 0.0
        from qali.physics.rydberg_stark.stark_two import _cg_ls, _op_ls
        from qali.physics.rydberg_stark.zeeman import G_S, _op, _uncoupled
        pa, pb = self._spin_parts(a), self._spin_parts(b)
        tot = 0.0
        for S2, ua in pa.items():
            if S2 not in pb:
                continue
            if S2 == 1:
                x = _op(a.l, _uncoupled(a.l, a.j2, self.m2), _uncoupled(b.l, b.j2, self.m2), "z", self.g_l, G_S)
            else:
                S = S2 // 2
                x = _op_ls(a.l, S, _cg_ls(a.l, S, a.j2, self.m2), _cg_ls(b.l, S, b.j2, self.m2), "z", self.g_l, G_S)
            tot += ua * pb[S2] * x
        return tot

    def diamagnetic(self, a: Channel, b: Channel) -> float:
        """<a|(2/3)(1 - P2(cos θ))|b> = <a|sin²θ|b> at M = m2/2 (Δl = 0, ±2)."""
        if abs(a.l - b.l) not in (0, 2):
            return 0.0
        from qali.physics.atomic_structure.angular import reduced_c, threej2
        from qali.physics.rydberg_stark.stark import _kappa
        from qali.physics.rydberg_stark.stark_two import reduced_ck
        pa, pb = self._spin_parts(a), self._spin_parts(b)
        ph = -1.0 if ((a.j2 - self.m2) // 2) % 2 else 1.0
        tot = 0.0
        for S2, ua in pa.items():
            if S2 not in pb:
                continue
            x = 2.0 / 3.0 if (a.l == b.l and a.j2 == b.j2) else 0.0
            if S2 == 1:     # alkali (l, j): the phases of ``angular_z`` (``zeeman.diamagnetic_matrix``)
                c = -reduced_c(_kappa(a.l, a.j2), _kappa(b.l, b.j2), 2)
            else:
                c = reduced_ck(a.l, S2, a.j2, b.l, b.j2, 2)
            if c:
                x -= 2.0 / 3.0 * ph * threej2(a.j2, 4, b.j2, -self.m2, 0, self.m2) * c
            tot += ua * pb[S2] * x
        return tot


def with_b(sys_: ResonanceSystem, B_gauss: float, rydberg_cm: float | None = None) -> ResonanceSystem:
    """The system in a magnetic field B (gauss) along the electric field: the Zeeman term (B/2)(g_L L_z + g_S S_z)
    between the channels of each l, and the diamagnetic term (B²/8) r² sin²θ (Δl = 0, ±2; the l groups of the
    block solver are then taken in pairs).  M stays good."""
    from dataclasses import replace
    from qali.physics.rydberg_stark.zeeman import g_l
    return replace(sys_, B_gauss=float(B_gauss), g_l=g_l(rydberg_cm))


def build_system(energies: RydbergEnergies | LSEnergies, symbol: str | None, n: int, l: int, j2: int, m2: int,
                 n_lo: int, n_hi: int, l_max: int, theta: float = THETA, N: int | None = None,
                 scale: float | None = None, spin2: int | None = None, local: bool = True) -> ResonanceSystem:
    """Channels (l', j') with l' <= l_max and j' >= |m_j|; field-free levels moved to the precision
    energies for n' in [n_lo, n_hi + 6] (and every lower level of the channel the mesh holds).
    spin2 = 2S: LS channels (l', J') of a two-valence atom (``LSEnergies``; j2 = 2J, m2 = 2M_J); a channel
    whose series has no levels is left out."""
    if abs(m2) > j2:
        raise ValueError("|m_j| > j")
    if not 0 < theta < 1.0:
        raise ValueError("θ must be between 0 and 1 rad")
    tgt = energies.level(n, l, j2)
    n_top = n_hi + 6
    # the M+ cores polarise 4-14 times more than the alkali cores: with the 3 a0 cut-off their -α/2r⁴
    # well (0.56 au deep for Sr+) is not resolved by the rotated mesh and the widths do not converge
    # (Sr 20s 1S0 at 2.1 kV/cm: 22 MHz at θ 0.2, 0.4 at θ 0.15 and N x 1.25); at 8 a0 they converge to
    # 1e-5 and change by 1 % from 5 to 8 a0 (the levels are tuned and projected whatever the cut-off)
    a_pol = SOFT if spin2 is None else SOFT_POL_LS
    N0, h0 = mesh_for(n_top)
    N = N or N0
    h = scale or h0
    x, T = laguerre_mesh(N)
    hc = h * np.exp(1j * theta)
    r = hc * x
    chans: list[Channel] = []
    for ll in range(l_max + 1):
        if spin2 is None:
            jjs: list[int] = [2 * ll - 1, 2 * ll + 1]
        else:
            jjs = [2 * J for J in range(abs(ll - spin2 // 2), ll + spin2 // 2 + 1)]
        for jj in jjs:
            if jj < 0 or (spin2 is None and jj < 1) or abs(m2) > jj:
                continue
            if isinstance(energies, LSEnergies) and not any(energies._has(k, ll, jj // 2)
                                                            for k in (n, n_hi, n_top, ll + 1)):
                continue
            c = tune_core(energies, ll, jj, n, x, T, h, a_pol) if symbol is not None and ll <= L_TUNE else 0.0
            V = soft_potential(r, energies.alpha_d if symbol else 0.0, c, a_pol)
            H = T / (2 * hc * hc) + np.diag(ll * (ll + 1) / (2 * r * r) + V)
            w, v = eig(H)
            # bound states: (nearly) real and negative, and inside the mesh
            # well-resolved bound states only: (nearly) real, negative; box states and deep core-like
            # states are left alone (their c-norm is ill-conditioned or they do not matter)
            # (the large M+ polarisabilities of the two-valence atoms leave the bound states up to ~4e-5 of
            # E off the real axis on the coarse mesh near the core: a looser test there; the projector then
            # puts these levels exactly on the real axis)
            tol = 1e-5 if spin2 is None else 1e-4
            bound = np.flatnonzero((w.real < 0) & (np.abs(w.imag) < tol * np.abs(w.real))
                                   & (w.real > -0.5 / N_CORR_MIN ** 2))
            bound = bound[np.argsort(w[bound].real)]
            lev: list[Level] = []
            phis: list[np.ndarray] = []
            wb: list[complex] = []
            taken: set[int] = set()
            corr = np.zeros_like(H)
            # assign by energy: the model's k-th bound level to the nearest precision level
            for b in bound:
                e_model = w[b].real
                nstar_model = 1.0 / np.sqrt(-2.0 * e_model)
                nn = int(round(nstar_model + _defect_guess(energies, ll, jj)))
                if nn <= ll or nn > n_top or not energies.exists(nn, ll):
                    continue
                try:
                    lv = energies.level(nn, ll, jj)
                except KeyError:                                     # LS: no level of this J
                    continue
                e_prec = _au(lv)
                if abs(e_prec - e_model) > 0.3 / lv.n_star ** 3:      # not the same level
                    continue
                phi = v[:, b] / np.sqrt(np.sum(v[:, b] ** 2))
                # the sign convention of ``radial.solve`` (positive just inside the outer turning point), which
                # the MQDT spin amplitudes of ``build_mixed`` assume
                kref = int(np.argmin(np.abs(np.abs(r) - 1.8 * nstar_model ** 2)))
                if phi[kref].real < 0:
                    phi = -phi
                corr += (e_prec - w[b]) * np.outer(phi, phi)
                lev.append(lv)
                phis.append(phi)
                wb.append(w[b])
                taken.add(int(b))
            others = []
            for b in bound:
                # (the states beyond the levels the mesh holds, n* > n_top, are box states: left out)
                if int(b) not in taken and 1.0 / np.sqrt(-2.0 * w[b].real) < n_top + 0.5:
                    ph = v[:, b] / np.sqrt(np.sum(v[:, b] ** 2))
                    kr = int(np.argmin(np.abs(np.abs(r) - 1.8 / (-2.0 * w[b].real))))
                    others.append((w[b], -ph if ph[kr].real < 0 else ph))
            Hc = H + corr
            if local and symbol is not None and ll <= L_TUNE and phis:
                loc = _local_levels(energies, ll, jj, lev, phis, wb, others, n_lo - LOCAL_DN, n_hi + LOCAL_DN,
                                    x, T, h, hc, a_pol, H, c)
                if loc is not None:
                    Hc, phis = loc
            tvec = next((ph for lv, ph in zip(lev, phis) if (lv.n, ll, jj) == (n, l, j2)), None)
            chans.append(Channel(ll, jj, lev, Hc, tvec, phis, others=others, c_core=c))
    t_ch = [c for c in chans if (c.l, c.j2) == (l, j2)]
    if not t_ch or t_ch[0].target_vec is None:
        raise ValueError(f"{tgt.label} is not resolved on the mesh: raise N")
    meta = dict(N=N, scale_a0=h, theta=theta, r_max_a0=float(h * x[-1]), n_lo=n_lo, n_hi=n_hi, l_max=l_max)
    return ResonanceSystem(chans, x, hc, m2, tgt, _au(tgt), meta, spin2)


def ref_level(en: LSEnergies, n: int, L: int, MJ: int, l_max: int) -> tuple[int, int, int] | None:
    """A level of spin en.S near (n, L) with J >= |M_J|, to anchor a system's channels."""
    for dl in range(l_max + 1):
        for ll in sorted({L + dl, L - dl}):
            if not 0 <= ll <= l_max:
                continue
            for J in range(max(abs(ll - en.S), abs(MJ)), ll + en.S + 1):
                for nn in (n, n + 1, n - 1):
                    if en._has(nn, ll, J):
                        return nn, ll, 2 * J
    return None


def build_mixed(series, n: int, l: int, S: int, J: int, m2: int, n_lo: int, n_hi: int, l_max: int,
                theta: float = THETA, N: int | None = None, scale: float | None = None,
                own: bool = True) -> ResonanceSystem:
    """Both spins' LS channels at M_J = m2/2, every level with its MQDT spin amplitudes (``_dress``); the chosen
    level is (n, l, S, J).  own=False: M_J beyond the chosen J (an odd isotope's other sectors), no chosen level."""
    from qali.physics.rydberg_stark.stark_two import ls_levels
    alpha = CORE_ALPHA_D.get(series.species, 0.0)
    ens = {s: LSEnergies(series, s, alpha) for s in (0, 1)}
    subs: dict[int, ResonanceSystem] = {}
    for s in (0, 1):
        ref = (n, l, 2 * J) if (s == S and own) else ref_level(ens[s], n, l, m2 // 2, l_max)
        if ref is None:
            continue
        subs[s] = build_system(ens[s], series.species, *ref, m2, n_lo, n_hi, l_max, theta=theta, N=N, scale=scale,
                               spin2=2 * s, local=False)
    if not subs:
        raise ValueError(f"no channel holds M_J = {m2 // 2}")
    first = subs[S] if S in subs else next(iter(subs.values()))
    chans: list[Channel] = []
    idx: dict[tuple[int, int, int], int] = {}
    for s in sorted(subs):
        for c in subs[s].channels:
            c.spins = {s: 1.0}
            c.target_vec = None
            idx[(c.l, c.j2, s)] = len(chans)
            chans.append(c)
    sys_ = ResonanceSystem(chans, first.x, first.h, m2, first.target, first.E_target_au,
                           dict(first.meta, spins=sorted(subs), mixed=[]))
    levels, _ = ls_levels(series, sorted(subs), max(1, n_lo - LOCAL_DN), n_hi + 6, l_max, m2 // 2, mixing=True)
    amp = {(lv.n, lv.l, lv.J, lv.S): lv.comps for lv in levels if lv.n > 0}
    perturbers = [lv for lv in levels if lv.n <= 0]
    x, T = laguerre_mesh(len(first.x))
    h = first.meta["scale_a0"]
    a_pol = SOFT_POL_LS
    n_a, n_b = n_lo - LOCAL_DN, n_hi + LOCAL_DN
    target = (n, l, 2 * J, S) if own else None
    tvecs: dict[int, np.ndarray] = {}                       # channel -> its part of the chosen level
    parts: dict[tuple, dict] = {}
    done: set[int] = set()
    for i, c in enumerate(chans):
        if i in done:
            continue
        s0 = _spin(c)
        group = [i]
        partner = idx.get((c.l, c.j2, 1 - s0))
        if partner is not None and any(len(amp.get((lv.n, c.l, c.j2 // 2, s0), {})) > 1 for lv in c.levels):
            group.append(partner)
            sys_.meta["mixed"].append(dict(l=c.l, J=c.j2 // 2))
        done.update(group)
        items: list = []
        owners: list = []
        for gi, ci in enumerate(group):
            ch, sp = chans[ci], _spin(chans[ci])
            for k, lv in enumerate(ch.levels):
                # the MQDT amplitudes of the level (n_lo - LOCAL_DN..n_hi + 6; pure LS beyond)
                comps = amp.get((lv.n, ch.l, ch.j2 // 2, sp), {sp: 1.0}) if len(group) > 1 else {sp: 1.0}
                a = {gj: comps.get(_spin(chans[cj]), 0.0) * _ls_phase(_spin(chans[cj]), ch.l, ch.j2)
                     for gj, cj in enumerate(group)}
                psi = None
                if ch.l <= L_TUNE and n_a <= lv.n <= n_b:
                    psi = _own_function(ens[sp], ch.l, ch.j2, lv, ch.phis[k], x, T, h, first.h, a_pol, ch.c_core)
                items.append((_au(lv), a, ch.phis[k] if psi is None else psi))
                owners.append((ci, lv.n, ch.l, ch.j2, sp))
        # the perturber levels of these channels (5d7d 1D2 among Ba's 6snd J = 2): their Rydberg amplitudes, at
        # their energy (the bound map's basis holds them too)
        spins_g = [_spin(chans[ci]) for ci in group]
        for pl in perturbers:
            if pl.l != c.l or 2 * pl.J != c.j2 or not any(sp in pl.comps for sp in spins_g):
                continue
            ci = group[next(g for g, sp in enumerate(spins_g) if sp in pl.comps)]
            ch = chans[ci]
            near = int(np.argmin([abs(_au(x_) - _au(pl)) for x_ in ch.levels]))
            psi = _own_function(ens[_spin(ch)], ch.l, ch.j2, pl, ch.phis[near], x, T, h, first.h, a_pol,
                                ch.c_core)
            if psi is None:
                continue
            items.append((_au(pl), {g: pl.comps.get(sp, 0.0) * _ls_phase(sp, ch.l, ch.j2) for g, sp in enumerate(spins_g)},
                          psi))
            owners.append((ci, pl.n, ch.l, ch.j2, -1))
            sys_.meta.setdefault("perturbers", []).append(pl.label)
        for ci in group:                        # the model's unassigned bound states, unchanged (``_local_levels``)
            gi = group.index(ci)
            for wo, ph in chans[ci].others:
                items.append((wo, {gi: 1.0}, ph))
                owners.append((ci, 0, chans[ci].l, chans[ci].j2, -2))
        Hs = [chans[ci].H for ci in group]
        Phis = [np.array(chans[ci].phis + [ph for _w, ph in chans[ci].others]).T for ci in group]
        Ws = [np.concatenate([[_au(lv) for lv in chans[ci].levels], [wo for wo, _p in chans[ci].others]])
              for ci in group]
        out = _dress(Hs, Phis, Ws, items) if items else None
        Nm = len(first.x)
        if out is None:
            Psi = np.zeros((len(group) * Nm, len(items)), complex)
            for k, (_e, amps, psi) in enumerate(items):
                for gi, av in amps.items():
                    Psi[gi * Nm:(gi + 1) * Nm, k] = av * psi
            Hf = None
        else:
            Hf, Psi = out
        nd = Psi.shape[0] - len(group) * Nm                  # dark rows: with the group's first channel
        rows = [list(range(Nm)) + list(range(len(group) * Nm, len(group) * Nm + nd))]
        rows += [list(range(gi * Nm, (gi + 1) * Nm)) for gi in range(1, len(group))]
        if Hf is not None:
            for gi, ci in enumerate(group):
                chans[ci].H = Hf[np.ix_(rows[gi], rows[gi])]
            for gi in range(len(group)):
                for gj in range(gi + 1, len(group)):
                    sys_.static[(group[gi], group[gj])] = Hf[np.ix_(rows[gi], rows[gj])]
        for k, (ci, nn, ll, jj, sp) in enumerate(owners):
            if sp == -2:
                continue
            parts[(nn, ll, jj, sp)] = {cj: Psi[rows[gi], k] for gi, cj in enumerate(group)}
            if target is not None and (nn, ll, jj, sp) == target:
                for gi, cj in enumerate(group):
                    tvecs[cj] = Psi[rows[gi], k]
    if target is not None:
        if not tvecs:
            raise ValueError("the chosen level is not resolved on the mesh: raise N")
        lay = layout(sys_)
        tv = np.zeros(max(x.stop for x in lay.values()), complex)
        for ci, v in tvecs.items():
            tv[lay[ci]] = v
        sys_.target_full = tv
    lay = layout(sys_)
    size = max(x.stop for x in lay.values())
    for key, pv in parts.items():
        v = np.zeros(size, complex)
        for ci, part in pv.items():
            v[lay[ci]] = part
        sys_.level_vectors[key] = v
    return sys_


def _au(lv) -> float:
    """Level energy in hartree (below the limit), from its binding energy."""
    return -lv.binding_cm * CM1_GHZ / HARTREE_GHZ


def soft_potential(r, alpha_d: float, c: float, a_pol: float = SOFT):
    """-1/r - α_d / (2 (r² + a_pol²)²) - c e^(-r/a)/r with a = SOFT, a.u. (r may be complex)."""
    return -1.0 / r - alpha_d / (2.0 * (r * r + a_pol * a_pol) ** 2) - c * np.exp(-r / SOFT) / r


def _frac_defect(l: int, c: float, alpha_d: float, n_ref: float, x, T, h, a_pol: float = SOFT) -> float:
    """Signed fractional quantum defect of the channel's level nearest n_ref (real mesh)."""
    from scipy.linalg import eigh
    r = h * x
    w = eigh(T / (2 * h * h) + np.diag(l * (l + 1) / (2 * r * r) + soft_potential(r, alpha_d, c, a_pol)),
             eigvals_only=True)
    w = w[w < 0]
    ns = 1.0 / np.sqrt(-2.0 * w)
    k = int(np.argmin(np.abs(ns - n_ref)))
    return float((-ns[k]) % 1.0)


_TUNED: dict[tuple, float] = {}        # the tuned cores (each depends only on the key's numbers)


def tune_core(energies: RydbergEnergies | LSEnergies, l: int, j2: int, n: int, x, T, h, a_pol: float = SOFT,
              hint: float | None = None) -> float:
    """c_lj that gives the channel the precision quantum defect (mod 1) near n.  hint: a core tuned nearby (the
    channel's): the root next to it, on the same branch (the same number of deep states)."""
    from scipy.optimize import brentq
    n_ref = max(n, l + 2)
    if not energies.exists(n_ref, l):
        return 0.0
    try:
        target = energies.defect(n_ref, l, j2)[0] % 1.0
    except KeyError:                                                 # LS: no level of this J here
        return 0.0
    ad = energies.alpha_d
    n_star = n_ref - energies.defect(n_ref, l, j2)[0]
    # (the hint picks the branch, the number of deep states: part of the key)
    key = (l, round(target, 12), round(n_star, 9), ad, len(x), round(float(h), 12), a_pol,
           None if hint is None else round(float(hint), 9))
    if key in _TUNED:
        return _TUNED[key]

    def g(c: float) -> float:
        d = _frac_defect(l, c, ad, n_star, x, T, h, a_pol) - target
        return (d + 0.5) % 1.0 - 0.5
    a = 0.0 if hint is None else float(hint)
    ga = g(a)
    if abs(ga) < 1e-9:
        return a
    # δ grows with c (more attraction): walk towards the root and bracket it (from a hint: small steps, doubled)
    step = (0.25 if hint is None else 0.01) * (1.0 if ga < 0 else -1.0)
    for _ in range(400):
        b = a + step
        gb = g(b)
        if ga * gb <= 0 and abs(ga - gb) < 0.5:          # a real crossing, not the wrap of δ mod 1
            c = float(brentq(g, min(a, b), max(a, b), xtol=1e-12))
            if len(_TUNED) > 20000:
                _TUNED.clear()
            _TUNED[key] = c
            return c
        a, ga = b, gb
        if hint is not None and abs(step) < 0.25:
            step *= 2.0
    raise ValueError(f"could not tune the core of l = {l}, j = {j2}/2")


class _AtEnergy:
    """The RydbergEnergies interface for one energy (a perturber level): its n* as the defect of n = round(n*)."""

    def __init__(self, e_au: float, alpha_d: float, l: int):
        self.nu = 1.0 / np.sqrt(-2.0 * e_au)
        self.n = max(int(round(self.nu)), l + 2)
        self.alpha_d = alpha_d

    def exists(self, n: int, l: int) -> bool:
        return True

    def defect(self, n: int, l: int, j2: int) -> tuple[float, str]:
        return n - self.nu, "level"


def _spin(c: Channel) -> int:
    return next(iter(c.spins)) if c.spins else 0


def _ls_phase(S: int, l: int, j2: int) -> float:
    """(-1)^(S+l-J): the MQDT amplitudes are on |(S l) J> (as the hyperfine model's, ``stark_hfs``, checked against
    the ⁸⁷Sr 5snd splittings); the channels here are (l S) J (``angular_z_ls``).  The dipoles do not see it (a
    sign per level); the hyperfine term between S = 0 and 1 does."""
    return -1.0 if (S + l - j2 // 2) % 2 else 1.0


def _own_function(energies, l: int, j2: int, lv, guess: np.ndarray, x, T, h, hc, a_pol: float,
                  hint: float | None = None) -> np.ndarray | None:
    """The radial function of level lv on the core tuned to its own quantum defect (``tune_core`` at lv.n; a
    perturber level, n <= 0, at its energy), on the complex mesh, c-normalised, positive just inside the outer
    turning point (``radial.solve``); None if the core cannot be tuned there."""
    from scipy.linalg import lu_factor, lu_solve
    e = _au(lv)
    en, nn = energies, lv.n
    if lv.n <= 0:
        en = _AtEnergy(e, energies.alpha_d, l)
        nn = en.n
    try:
        ck = tune_core(en, l, j2, nn, x, T, h, a_pol, hint)
    except ValueError:
        return None
    r = hc * x
    Hk = T / (2 * hc * hc) + np.diag(l * (l + 1) / (2 * r * r) + soft_potential(r, energies.alpha_d, ck, a_pol))
    lu = lu_factor(Hk - (e * (1 + 1e-9)) * np.eye(len(x)))
    psi = guess.astype(complex)
    for _ in range(4):                                      # inverse iteration: the level of its own core
        psi = lu_solve(lu, psi)
        psi = psi / np.sqrt(np.sum(psi * psi))
    kref = int(np.argmin(np.abs(np.abs(r) - 1.8 / (-2.0 * e))))     # 1.8 n*²
    return -psi if psi[kref].real < 0 else psi


def _dress(Hs: list, Phis: list, Ws: list, items: list) -> tuple[np.ndarray, np.ndarray] | None:
    """Channels with their bound levels on given radial functions and spin amplitudes (module docstring).

    Hs[c]: channel c's Hamiltonian (N x N) whose bound levels are Phis[c] (columns, c-normalised) at Ws[c];
    items: one (E_k, {c: amplitude}, ψ_k) per bound level of all the channels together, and any perturber levels
    (MQDT: a level of another configuration with amplitudes in these channels).  Level k is
    Σ_c amplitude_c P_c ψ_k on the channels' meshes, P_c the projector on channel c's bound levels; those are not
    orthonormal (each level's own radial phase, the perturbers' share of its amplitudes), and in the atom the
    perturber channels make up the difference: here one dark dimension per level, which the field does not
    couple, with D = √(1 - G) (G the Gram matrix), so the levels |Ψ_k> = (Σ_c amplitude_c P_c ψ_k, d_k) are
    orthonormal.  H holds Σ_k E_k |Ψ_k><Ψ_k| on the bound levels and the dark space (the rest of that space at the
    limit, E = 0: far from any window, and exact: any other energy would carry eig's ~1e-10 c-orthogonality of
    the long complex-scaled vectors into the levels), each channel's model elsewhere.
    Returns (H over [mesh of each channel, dark], level vectors as columns) or None when nothing changes."""
    from scipy.linalg import inv, sqrtm
    N = Hs[0].shape[0]
    ms = [P.shape[1] for P in Phis]
    off = np.cumsum([0] + ms)
    m = int(off[-1])
    if len(items) < m:
        raise ValueError("one level per bound level of the channels, at least")
    q = len(items)
    C = np.zeros((m, q), complex)
    for k, (_e, amps, psi) in enumerate(items):
        for c, a in amps.items():
            C[off[c]:off[c + 1], k] = a * (Phis[c].T @ psi)
    G = C.T @ C
    if q == m and np.max(np.abs(G - np.eye(m))) < 1e-9:
        return None
    K = np.vstack([C, sqrtm(np.eye(q) - G)])
    K = K @ inv(sqrtm(K.T @ K))                             # polish: 1 - G is near singular for sqrtm
    # built in the coordinates (bound levels, dark), where it is small, not on the mesh (vectors ~10² long)
    E = np.array([it[0] for it in items])
    M = (K * E) @ K.T
    M[np.arange(m), np.arange(m)] -= np.concatenate(Ws)
    nc = len(Hs)
    X = np.zeros((nc * N + q, m + q), complex)
    Hf = np.zeros((nc * N + q, nc * N + q), complex)
    for c in range(nc):
        X[c * N:(c + 1) * N, off[c]:off[c + 1]] = Phis[c]
        Hf[c * N:(c + 1) * N, c * N:(c + 1) * N] = Hs[c]
    X[nc * N:, m:] = np.eye(q)
    Hf += X @ M @ X.T
    return Hf, X @ K


def _local_levels(energies, l: int, j2: int, lev: list, phis: list, wb: list, others: list, n_a: int, n_b: int,
                  x, T, h, hc, a_pol: float, H: np.ndarray, c_core: float = 0.0) -> tuple[np.ndarray, list] | None:
    """One channel with its levels n_a..n_b on the radial functions of their own quantum defects (``_dress``).

    One tuned core (``tune_core`` at the chosen n) gives each level the defect of the chosen n: where the defect
    changes with n (a perturber nearby), the projector puts the level at its energy but its radial function keeps
    the tuned phase (Ba 6snd 1D2: 2.654 at n = 30, 2.637 at 29; the 30p-29d dipole 1 % off, the 30p-28d one 11 %,
    and the 30p 1P1 polarisability, a near cancellation, 30 %).  Each such level takes instead the function of
    the core tuned to its own defect: its dipoles are then the bound map's, whose radial functions have each
    level's n*.  Returns (H, the level vectors) over the mesh and the dark dimensions, or None."""
    items = []
    for k, lv in enumerate(lev):
        psi = (_own_function(energies, l, j2, lv, phis[k], x, T, h, hc, a_pol, c_core) if n_a <= lv.n <= n_b
               else None)
        items.append((_au(lv), {0: 1.0}, phis[k] if psi is None else psi))
    # the model's other bound states (no level assigned: far from the tuned defect) stay as they are, and take
    # their share of the projections
    items += [(wo, {0: 1.0}, ph) for wo, ph in others]
    Phi = np.array(phis + [ph for _w, ph in others]).T
    out = _dress([H], [Phi], [np.concatenate([np.array(wb), [wo for wo, _p in others]])], items)
    if out is None:
        return None
    Hf, Psi = out
    return Hf, [Psi[:, k] for k in range(len(lev))]


def _defect_guess(energies: RydbergEnergies | LSEnergies, l: int, j2: int) -> float:
    try:
        return float(energies.defect(40, l, j2)[0])
    except Exception:
        return 0.0


def _groups(sys_: ResonanceSystem) -> list[list[int]]:
    """Channel indices grouped by l (the field couples a group only to its neighbours); with a magnetic field,
    by pairs of l (its diamagnetic term couples l to l ± 2)."""
    out: dict[int, list[int]] = {}
    for i, c in enumerate(sys_.channels):
        out.setdefault(c.l // 2 if sys_.B_gauss else c.l, []).append(i)
    return [out[k] for k in sorted(out)]


def _coupling(sys_: ResonanceSystem, i: int, k: int, F_au: float, r, r2) -> np.ndarray | None:
    """The diagonal (on the mesh) coupling of channels i and k: F r cos θ, and with B the Zeeman and
    diamagnetic terms; None if zero."""
    a, b = sys_.channels[i], sys_.channels[k]
    out = None
    if abs(a.l - b.l) == 1 and F_au:
        ang = sys_.angular(a, b)
        if ang:
            out = F_au * ang * r
    if sys_.B_gauss:
        from qali.physics.rydberg_stark.zeeman import B_AU_GAUSS
        B = sys_.B_gauss / B_AU_GAUSS
        p = 0.5 * B * sys_.paramagnetic(a, b)
        d = B * B / 8.0 * sys_.diamagnetic(a, b)
        if p or d:
            v = p + d * r2
            out = v if out is None else out + v
    return out


def layout(sys_: ResonanceSystem) -> dict[int, slice]:
    """Channel index -> its rows in the matrix (block order of ``_groups``): its mesh, then its dark dimensions
    (``_local_levels``); the mesh rows are the first len(x)."""
    out, o = {}, 0
    for g in _groups(sys_):
        for i in g:
            d = sys_.channels[i].H.shape[0]
            out[i] = slice(o, o + d)
            o += d
    return out


def _blocks(sys_: ResonanceSystem, F_au: float):
    """Diagonal blocks D_g (one per group of ``_groups``) and couplings C_g between groups g and g+1, dense."""
    ch = sys_.channels
    N = len(sys_.x)
    r = sys_.h * sys_.x
    r2 = r * r
    groups = _groups(sys_)

    def fill(ra: list[int], rb: list[int], diag: bool) -> np.ndarray:
        sa = [ch[i].H.shape[0] for i in ra]
        sb = [ch[k].H.shape[0] for k in rb]
        oa, ob = np.cumsum([0] + sa), np.cumsum([0] + sb)
        M = np.zeros((oa[-1], ob[-1]), complex)
        for a, i in enumerate(ra):
            for b, k in enumerate(rb):
                v = _coupling(sys_, i, k, F_au, r, r2)
                blk = M[oa[a]:oa[a + 1], ob[b]:ob[b + 1]]
                if diag and i == k:
                    blk += ch[i].H
                elif diag:
                    if (i, k) in sys_.static:
                        blk += sys_.static[(i, k)]
                    elif (k, i) in sys_.static:
                        blk += sys_.static[(k, i)].T
                if v is not None:
                    blk[np.arange(N), np.arange(N)] += v
        return M

    D = [fill(ids, ids, True) for ids in groups]
    C = [fill(groups[g], groups[g + 1], False) for g in range(len(groups) - 1)]
    return D, C


class _ShiftInvert(sla.LinearOperator):
    """(H - σ)⁻¹ for the block-tridiagonal H (groups of l), by block elimination; H is complex
    symmetric.  S_0 = D_0 - σ, S_g = D_g - σ - C_(g-1)ᵀ S_(g-1)⁻¹ C_(g-1); the S_g⁻¹ are kept."""

    def __init__(self, D, C, sigma: complex):
        from scipy.linalg import inv
        self.sizes = [d.shape[0] for d in D]
        self.off = np.cumsum([0] + self.sizes)
        self.Ct = [sp.csr_matrix(c.T) for c in C]           # couplings are diagonal per channel pair
        self.Si: list[np.ndarray] = []
        self.G: list[np.ndarray] = []                        # G_g = S_g⁻¹ C_g
        for g in range(len(D)):
            S = D[g] - sigma * np.eye(self.sizes[g])
            if g:
                S -= self.Ct[g - 1] @ self.G[g - 1]          # sparse x dense: the couplings are diagonal
            Si = inv(S, check_finite=False)
            self.Si.append(Si)
            if g < len(C):
                self.G.append((self.Ct[g] @ Si.T).T)         # S_g⁻¹ C_g, as (C_gᵀ S_g⁻ᵀ)ᵀ
        super().__init__(complex, (int(self.off[-1]), int(self.off[-1])))

    def _matvec(self, b):
        b = np.asarray(b, complex).ravel()
        n = len(self.sizes)
        z = []
        for g in range(n):                                     # forward: z_g = S_g⁻¹ y_g
            yg = b[self.off[g]:self.off[g + 1]]
            if g:
                yg = yg - self.Ct[g - 1] @ z[g - 1]
            z.append(self.Si[g] @ yg)
        x = [None] * n
        x[n - 1] = z[n - 1]
        for g in range(n - 2, -1, -1):                         # back: x_g = z_g - G_g x_(g+1)
            x[g] = z[g] - self.G[g] @ x[g + 1]
        return np.concatenate(x)


def _apply(D, C, v: np.ndarray) -> np.ndarray:
    """H @ v for the block-tridiagonal H of _blocks (v: one vector per column)."""
    sizes = [d.shape[0] for d in D]
    off = np.cumsum([0] + sizes)
    out = np.empty_like(v)
    for g in range(len(D)):
        a, b = off[g], off[g + 1]
        y = D[g] @ v[a:b]
        if g:
            y += C[g - 1].T @ v[off[g - 1]:a]
        if g < len(C):
            y += C[g] @ v[b:off[g + 2]]
        out[a:b] = y
    return out


def hamiltonian(sys_: ResonanceSystem, F_V_cm: float) -> sp.csr_matrix:
    """The whole complex-scaled Hamiltonian (a.u.), sparse."""
    D, C = _blocks(sys_, F_V_cm / AU_FIELD_V_CM)
    n = len(D)
    bl: list[list] = [[None] * n for _ in range(n)]
    for g in range(n):
        bl[g][g] = sp.csr_matrix(D[g])
        if g + 1 < n:
            bl[g][g + 1] = sp.csr_matrix(C[g])
            bl[g + 1][g] = sp.csr_matrix(C[g].T)
    return sp.bmat(bl, format="csr")


@dataclass(frozen=True)
class ResonanceMap:
    fields_V_cm: np.ndarray
    energies_ghz: np.ndarray          # [nF, K] positions relative to the chosen state's level (NaN padded)
    widths_ghz: np.ndarray            # [nF, K] Γ (full width)
    character: np.ndarray             # [nF, K] |φ_targetᵀ v|² (c-product, v c-normalised), clipped to [0, 1]


def _target_vector(sys_: ResonanceSystem) -> np.ndarray:
    if sys_.target_full is not None:
        return sys_.target_full
    ch = sys_.channels
    lay = layout(sys_)
    it = next(i for i, c in enumerate(ch) if (c.l, c.j2) == (sys_.target.l, sys_.target.j2) and c.target_vec is not None)
    tv = np.zeros(max(sl.stop for sl in lay.values()), complex)
    tv[lay[it]] = ch[it].target_vec
    return tv


def resonances(sys_: ResonanceSystem, f: float, W: float, kk: int, E0: float | None = None
               ) -> tuple[np.ndarray, np.ndarray, int]:
    """The complex eigenvalues E - iΓ/2 (a.u., absolute) within |E - E0| <= W, Γ/2 <= 2W at field f (V/cm),
    their eigenvectors (columns, c-normalised: vᵀv = 1, in the block order of ``_blocks``), and the number of
    eigenvalues to ask for at the next field.  E0: the window's centre (default: the chosen level)."""
    E0 = sys_.E_target_au if E0 is None else E0
    D, C = _blocks(sys_, f / AU_FIELD_V_CM)
    # the shift sits a little off the real axis: E0 itself is an exact eigenvalue of its
    # channel's block, which the block LU would have to invert
    sigma = E0 + W * (0.013 - 0.021j)
    op = _ShiftInvert(D, C, sigma)
    kk_i = min(kk, op.shape[0] - 2)
    # ask for the k eigenvalues nearest σ until they reach beyond every corner of the region
    # kept (|E - E0| <= W, Γ/2 <= 2W): then none in it is missing
    reach = abs(complex(W, 2 * W)) + abs(sigma - E0)
    while True:
        # a fixed start vector: the same field gives the same digits from run to run
        mu, v = sla.eigs(op, k=kk_i, which="LM", tol=1e-11, v0=np.ones(op.shape[0], complex))  # μ = 1/(E - σ)
        w = sigma + 1.0 / mu
        if np.max(np.abs(w - sigma)) >= reach or kk_i >= op.shape[0] - 2:
            break
        kk_i = min(int(kk_i * 1.6) + 10, op.shape[0] - 2)
    keep = (np.abs(w.real - E0) <= W) & (-w.imag <= 2 * W)
    # next field: as many as this one needed inside the reach, with a margin (k can fall)
    kk_next = max(12, int(1.3 * np.sum(np.abs(w - sigma) <= reach)) + 10)
    w, v = w[keep], v[:, keep]
    # the eigenvalues of the shift-inverted operator carry its rounding (~1 MHz at n = 30);
    # the Rayleigh quotient vᵀHv / vᵀv with the Hamiltonian itself is second order in the
    # eigenvector's error (one more inverse-iteration step moves it by ~1 kHz)
    if v.shape[1]:
        Hv = _apply(D, C, v)
        w = np.sum(v * Hv, axis=0) / np.sum(v * v, axis=0)
    v = v / np.sqrt(np.sum(v * v, axis=0))
    return w, v, kk_next


def _solve_field(sys_: ResonanceSystem, tv: np.ndarray, f: float, W: float, kk: int):
    """Positions (GHz from the level), widths (GHz) and shares of the resonances at one field, and
    the number of eigenvalues to ask for at the next field."""
    E0 = sys_.E_target_au
    w, v, kk_next = resonances(sys_, f, W, kk)
    c = np.abs(tv @ v) ** 2
    o = np.argsort(w.real)
    return ((w.real[o] - E0) * HARTREE_GHZ, np.maximum(-2.0 * w.imag[o], 0.0) * HARTREE_GHZ,
            np.clip(c[o], 0.0, 1.0), kk_next)


# one copy of the system per worker process, sent once when the worker starts
_WORKER: dict = {}


def _worker_init(sys_: ResonanceSystem, W: float, kk: int) -> None:
    _WORKER.update(sys=sys_, tv=_target_vector(sys_), W=W, kk=kk)


def _worker_field(i: int, f: float):
    e, g, c, kk = _solve_field(_WORKER["sys"], _WORKER["tv"], f, _WORKER["W"], _WORKER["kk"])
    _WORKER["kk"] = kk                      # the worker's next field starts from this one's need
    return i, e, g, c


def default_workers(n_fields: int) -> int:
    """Worker processes for a map of n_fields: every core but one, at most 16, none for a few fields.
    The packaged app runs on one: its executable is not set up to start worker processes."""
    import os
    from qali.core.paths import is_frozen_app
    if is_frozen_app() or n_fields < 4:
        return 1
    return max(1, min((os.cpu_count() or 1) - 1, 16, n_fields // 2))


def resonance_map(sys_: ResonanceSystem, fields_V_cm, window_ghz: float, k: int | None = None,
                  progress=None, workers: int = 1) -> ResonanceMap:
    """Positions and widths of the resonances within ± window of the chosen level at each field.

    workers > 1 solves the fields in that many processes (each gets one copy of the system, and
    BLAS runs on one thread in each, so the cores are not oversubscribed)."""
    F = np.asarray(fields_V_cm, float)
    W = window_ghz / HARTREE_GHZ
    E0 = sys_.E_target_au
    tv = _target_vector(sys_)
    # number of field-free levels in the window, a guide for how many eigenvalues to ask for
    nlev = sum(1 for c in sys_.channels for lv in c.levels if abs(_au(lv) - E0) <= W)
    kk = k or max(12, int(1.6 * nlev) + 10)
    rows: list = [None] * len(F)
    workers = max(1, min(int(workers), len(F)))
    if workers > 1:
        rows = _parallel(sys_, F, W, kk, workers, progress)
    else:
        for i, f in enumerate(F):
            e, g, c, kk = _solve_field(sys_, tv, f, W, kk)
            rows[i] = (e, g, c)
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


def _parallel(sys_: ResonanceSystem, F: np.ndarray, W: float, kk: int, workers: int, progress) -> list:
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed
    rows: list = [None] * len(F)
    # one BLAS thread in each worker (read when the worker imports numpy)
    saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    for k in saved:
        os.environ[k] = "1"
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(sys_, W, kk)) as ex:
            # interleaved, so each worker walks up the field and its eigenvalue count follows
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
    return rows


def classical_limit_ghz(F_V_cm, E_target_au: float) -> np.ndarray:
    """Saddle-point energy -2√F (a.u.) of the Coulomb + field potential, relative to the state."""
    F = np.asarray(F_V_cm, float) / AU_FIELD_V_CM
    return (-2.0 * np.sqrt(F) - E_target_au) * HARTREE_GHZ
