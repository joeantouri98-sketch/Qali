"""Hyperfine-induced properties of the ³P₀ clock state of an odd two-valence isotope (⁸⁷Sr, ⁴³Ca, ...).

The ns np manifold (³P₀,₁,₂ and ¹P₁) is built explicitly: an s electron, a p electron and the nucleus, in
the product space of their angular momenta.  Two electronic terms and the hyperfine operator act there:

* the levels: each LS level (projectors on S and J) at an energy chosen so that, with
* the spin-orbit coupling of ³P₁ and ¹P₁, λ (l·s_p) between the two J = 1 levels (λ > 0: normal
  ordering of the ³P multiplet), the four eigenvalues are the measured levels and the physical
  ³P₁ = α ³P₁⁰ + β ¹P₁⁰ has the β of the measured lifetimes (Boyd et al. eq. 15:
  α²/β² = τ(³P₁)/τ(¹P₁) (ν(³P₁)/ν(¹P₁))³);
* the magnetic-dipole hyperfine operator K·I with K = a_s s_s + a_p [l + (g_S/2) Σ_ij s_p,i (3 n_i n_j - δ_ij)]
  (contact term of the s electron; orbital and spin-dipolar terms of the p electron, which share its
  <r⁻³>, with <Y_1|n_i n_j|Y_1> integrated numerically), whose two constants are fitted to the measured A
  of ³P₁ and ³P₂: the Breit-Wills analysis of Boyd et al.  Relativistic radial factors scale the p part in
  the p₁/₂, p₃/₂ basis: F(½) and F(3/2) on the diagonal blocks, G on the p₁/₂-p₃/₂ block, the ratios of
  the Dirac to the Schrödinger radial integrals of zero-energy Coulomb functions of charge Z_i = Z - 4
  (Casimir's construction; the inner effective charge of a p electron).  ``p_relativistic_factors``
  integrates both equations; its F agree with Casimir's closed form 4j(j+½)(j+1)/[ρ(4ρ²-1)],
  ρ = √((j+½)² - (Z_iα)²), to 1e-3.  ⁸⁷Sr (Z_i = 34): F = 1.124, 1.024, G = 1.027.

A(¹P₁) is not used: it is a small difference between the orbital term and the contact cross term
2αβ<¹P₁⁰|K|³P₁⁰>, so fitting it (with a_l and a_sd free, as before 2026-12) pulls the p constants far
from one <r⁻³> (a_sd/a_l = 2.4-3.2) and makes α₀ 15-20 % too large.  Lifetimes then and now:
⁸⁷Sr 119 -> 151.1 s (measured 151.4(48) s, Lu et al. 2024; Breit-Wills 152 s), ⁴³Ca 358 -> 449 s and
²⁵Mg 1621 -> 2115 s (ab initio 455 and 2270 s, Porsev & Derevianko, PRA 69, 042506 (2004)).  Sr, with
nothing fitted to it: Zeeman shift 108.05 Hz/G (measured 108.4(4)), α₀ = 2.349e-4 (2.356e-4 from the
measured shift; Breit-Wills 2.37e-4), β₀ = -4.24e-6 (-4.12e-6).  Without the relativistic factors Sr
gives 104.7 Hz/G and 159 s; Ca and Mg move by 1 % and 0.2 %.
The predicted A(¹P₁) is -26 (Mg), -35 (Ca) and -30 MHz (Sr; Breit-Wills -32.7) against the measured
-7.7, -15.5 and -3.4 MHz, the known failure of the two-level picture for that constant.

Diagonalising the whole Hamiltonian in each M_F block gives the clock state |³P₀> with its admixtures of
³P₁⁰ and ¹P₁⁰ (Boyd's α₀, β₀ at first order), its E1 decay through the ¹P₁⁰ part,

    Γ(³P₀) = Γ(¹P₁) (ν(³P₀)/ν(¹P₁))³ w(¹P₁⁰)/α²,

and its linear Zeeman shift with B (electron g_L, g_S and the nuclear moment): the hyperfine-induced part,
-δg m_F μ_B B in the notation of Boyd et al., PRA 76, 022510 (2007), who measured μ_B δg = -108.4(4)
Hz/G for ⁸⁷Sr (their Breit-Wills theory: α₀ = 2.371e-4, β₀ = -4.121e-6, -109.11 Hz/G, τ = 152 s).
The quadrupole mixing with ³P₂ (their γ₀ ≈ -1.4e-6) is left out: it changes neither the E1 decay nor
the linear Zeeman shift at first order.

Engine contract: inputs as arguments; no files.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

MHZ_PER_CM = 29979.2458
C_AU = 137.035999084                      # speed of light, atomic units
MU_B_MHZ_PER_G = 1.39962449361            # μ_B/h
MU_N_MHZ_PER_G = 7.6225932291e-4          # μ_N/h
G_S = 2.00231930436


def _spin(j2: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(J_x, J_y, J_z) for spin j = j2/2 in the basis m = j, j-1, ..., -j (Condon-Shortley)."""
    j = j2 / 2
    m = np.arange(j, -j - 1, -1)
    jp = np.zeros((len(m), len(m)), complex)
    for k in range(1, len(m)):
        jp[k - 1, k] = math.sqrt(j * (j + 1) - m[k] * (m[k] + 1))
    jm = jp.conj().T
    return (jp + jm) / 2, (jp - jm) / 2j, np.diag(m).astype(complex)


def _nn_l1() -> np.ndarray:
    """<Y_1m'|n_i n_j|Y_1m> for m = 1, 0, -1 (Condon-Shortley Y_lm), shape [3, 3, 3, 3] (i, j, m', m)."""
    x, w = np.polynomial.legendre.leggauss(12)
    phi = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ct, ph = np.meshgrid(x, phi, indexing="ij")
    wt = np.outer(w, np.full(len(phi), 2 * np.pi / len(phi)))
    st = np.sqrt(1 - ct ** 2)
    c = math.sqrt(3 / (8 * math.pi))
    Y = [-c * st * np.exp(1j * ph), math.sqrt(3 / (4 * math.pi)) * ct + 0j, c * st * np.exp(-1j * ph)]
    n = [st * np.cos(ph), st * np.sin(ph), ct]
    out = np.zeros((3, 3, 3, 3), complex)
    for i in range(3):
        for j in range(3):
            for a in range(3):
                for b in range(3):
                    out[i, j, a, b] = np.sum(wt * np.conj(Y[a]) * n[i] * n[j] * Y[b])
    return out


@functools.lru_cache(maxsize=32)
def p_relativistic_factors(Z_i: float) -> tuple[float, float, float]:
    """(F(p½), F(p3/2), G(p½-p3/2)): Dirac over Schrödinger hyperfine radial integrals of the zero-energy
    Coulomb functions of charge Z_i, normalised to the same amplitude outside the core.  Schrödinger:
    <r⁻³>; Dirac: 2c∫PQ r⁻² dr/(1+κ) (diagonal), 2c∫(P₁Q₃ + Q₁P₃) r⁻² dr (p½-p3/2), both -> <r⁻³> as Z_iα -> 0."""
    if Z_i <= 0:
        return 1.0, 1.0, 1.0
    from scipy.integrate import solve_ivp
    r = np.geomspace(1e-7, 400.0, 40000)
    t = np.log(r)

    def run(f, y0):
        sol = solve_ivp(f, (t[0], t[-1]), y0, t_eval=t, rtol=1e-11, atol=1e-30, method="DOP853")
        return sol.y

    def schr(tt, y):
        x = math.exp(tt)
        return [x * y[1], x * (2.0 / x ** 2 - 2 * Z_i / x) * y[0]]
    u = run(schr, [r[0] ** 2, 2 * r[0]])[0]

    def dirac(kappa):
        g = math.sqrt(kappa ** 2 - (Z_i / C_AU) ** 2)

        def f(tt, y):
            x = math.exp(tt)
            v = -Z_i / x
            return [x * (-kappa * y[0] / x + (2 * C_AU - v / C_AU) * y[1]), x * (kappa * y[1] / x + v / C_AU * y[0])]
        return run(f, [r[0] ** g, (g + kappa) / (Z_i / C_AU) * r[0] ** g])
    out = (r > 150.0)
    inner = ~out

    def normed(PQ):
        P, Q = PQ
        k = math.copysign(math.sqrt(np.trapezoid(u[out] ** 2, r[out]) / np.trapezoid(P[out] ** 2, r[out])),
                          np.trapezoid((P * u)[out], r[out]))
        return k * P, k * Q
    P1, Q1 = normed(dirac(1))
    P3, Q3 = normed(dirac(-2))
    r3 = np.trapezoid((u ** 2 / r ** 3)[inner], r[inner])

    def I(y):
        return float(np.trapezoid((y / r ** 2)[inner], r[inner]))
    return (2 * C_AU * I(P1 * Q1) / 2 / r3, 2 * C_AU * I(P3 * Q3) / -1 / r3, 2 * C_AU * I(P1 * Q3 + Q1 * P3) / r3)


@dataclass(frozen=True)
class ClockResult:
    isotope: str
    I2: int
    alpha: float              # physical 3P1 = alpha 3P1^0 + beta 1P1^0
    beta: float
    a_s_MHz: float
    a_l_MHz: float
    a_sd_MHz: float
    w_3P1: float              # weight of 3P1^0 in the clock state
    w_1P1: float              # weight of 1P1^0
    alpha0: float             # first-order amplitudes (Boyd et al.), signed by the 3P0^0 component
    beta0: float
    lifetime_s: float
    rate_per_s: float
    zeeman_hz_per_g: float    # hyperfine-induced linear Zeeman shift of 3P0, per m_F (Hz/G) = -μ_B δg
    nuclear_hz_per_g: float   # the nuclear term alone, per m_F (shared by 1S0 and 3P0)
    check_A: dict
    calibrated: dict | None = None    # α0 from the measured Zeeman shift, β0 from the model, the lifetime
    references: tuple = ()            # published values to compare with ({'what', 'value', 'source'})
    rel_factors: tuple = (1.0, 1.0, 1.0)   # F(p½), F(p3/2), G of the p hyperfine (p_relativistic_factors)


def clock_state(energies_cm: dict[str, float], A_MHz: dict[str, float], I2: int, mu_I: float,
                tau_1P1_s: float, tau_3P1_s: float, isotope: str = "", sigma_d: float = 0.0,
                zeeman_measured: float | None = None, Z: int = 0) -> ClockResult:
    """The ³P₀ clock state of an ns np manifold.  energies_cm: '3P0', '3P1', '3P2', '1P1', '1S0' (cm-1);
    A_MHz: measured A of '3P1' and '3P2' (an 'A(1P1)' is not used); I2 = 2I; mu_I in nuclear magnetons; sigma_d: diamagnetic
    shielding of the nuclear moment; lifetimes in seconds; Z: the atomic number, for the relativistic factors
    of the p electron (0: none)."""
    E = {k: (energies_cm[k] - energies_cm["1S0"]) * MHZ_PER_CM for k in ("3P0", "3P1", "3P2", "1P1")}
    nu = {k: E[k] for k in E}
    # singlet-triplet coefficients from the lifetimes (Boyd eq. 15)
    r = tau_3P1_s / tau_1P1_s * (nu["3P1"] / nu["1P1"]) ** 3
    beta2 = 1.0 / (1.0 + r)
    alpha, beta_abs = math.sqrt(1 - beta2), math.sqrt(beta2)
    # electronic space: s electron spin (2) x p orbital (3) x p spin (2)
    hx = [m for m in _spin(1)]
    lx = [m for m in _spin(2)]
    I1, I3 = np.eye(2), np.eye(3)
    S1 = [np.kron(np.kron(s, I3), I1) for s in hx]
    L = [np.kron(np.kron(I1, l), I1) for l in lx]
    S2 = [np.kron(np.kron(I1, I3), s) for s in hx]
    S = [a + b for a, b in zip(S1, S2)]
    J = [a + b for a, b in zip(L, S)]
    S2t = sum(s @ s for s in S)
    J2t = sum(j @ j for j in J)
    d = 12
    eye = np.eye(d)

    def proj(op, val, others):
        P = eye.copy()
        for o in others:
            P = P @ (op - o * eye) / (val - o)
        return P
    PS = {0: proj(S2t, 0.0, [2.0]), 1: proj(S2t, 2.0, [0.0])}
    PJ = {Jv: proj(J2t, Jv * (Jv + 1.0), [x * (x + 1.0) for x in (0, 1, 2) if x != Jv]) for Jv in (0, 1, 2)}
    P = {"3P0": PS[1] @ PJ[0], "3P1": PS[1] @ PJ[1], "3P2": PS[1] @ PJ[2], "1P1": PS[0] @ PJ[1]}
    ls2 = sum(a @ b for a, b in zip(L, S2))
    X = P["1P1"] @ ls2 @ P["3P1"]
    c = float(np.linalg.svd(X, compute_uv=False)[0])            # |<1P1^0|l.s_p|3P1^0>| (1/√2)
    lam = (nu["1P1"] - nu["3P1"]) * alpha * beta_abs / c
    e3 = nu["3P1"] * alpha ** 2 + nu["1P1"] * beta_abs ** 2
    e1 = nu["1P1"] * alpha ** 2 + nu["3P1"] * beta_abs ** 2
    # energies from 3P0 (the clock state's eigenvalue stays near 0, so its Zeeman slope keeps full precision)
    z0 = nu["3P0"]
    Hel = ((nu["3P0"] - z0) * P["3P0"] + (e3 - z0) * P["3P1"] + (nu["3P2"] - z0) * P["3P2"] + (e1 - z0) * P["1P1"]
           + lam * (X + X.conj().T))
    # the hyperfine vector operator K = a_s K_s + a_l K_l + a_sd K_sd
    nn = _nn_l1()
    T = [[np.kron(np.kron(I1, 3 * nn[i, j] - (1.0 if i == j else 0.0) * np.eye(3)), I1) for j in range(3)]
         for i in range(3)]
    Ksd = [sum(S2[i] @ T[i][j] for i in range(3)) for j in range(3)]
    rel = p_relativistic_factors(float(Z - 4)) if Z > 4 else (1.0, 1.0, 1.0)
    jp = [L[k] + S2[k] for k in range(3)]
    Q1 = (sum(x @ x for x in jp) - 3.75 * eye) / (0.75 - 3.75)      # projector on j_p = 1/2
    Q3 = eye - Q1
    Kp = [rel[0] * Q1 @ k @ Q1 + rel[1] * Q3 @ k @ Q3 + rel[2] * (Q1 @ k @ Q3 + Q3 @ k @ Q1)
          for k in (L[i] + 0.5 * G_S * Ksd[i] for i in range(3))]
    parts = (S1, Kp)                         # s contact; p orbital + spin-dipolar (one <r^-3>)
    w, V = np.linalg.eigh(Hel)
    # physical states of maximal M_J: the eigenvector of each level with M_J = J
    Jz = J[2]

    def state(level: str, Jv: int) -> np.ndarray:
        target = {"3P0": 0.0, "3P1": nu["3P1"] - z0, "3P2": nu["3P2"] - z0, "1P1": nu["1P1"] - z0}[level]
        idx = [k for k in range(d) if abs(w[k] - target) < 1e-6 * max(1.0, abs(nu["1P1"]))]
        sub = V[:, idx]
        mz = sub.conj().T @ Jz @ sub
        mw, mv = np.linalg.eigh(mz)
        return sub @ mv[:, int(np.argmax(mw))] if Jv else sub[:, 0]
    rows, rhs = [], []
    for lev, Jv in (("3P1", 1), ("3P2", 2)):
        v = state(lev, Jv)
        rows.append([float(np.real(v.conj() @ p[2] @ v)) / Jv for p in parts])
        rhs.append(A_MHz[lev])
    Rm, rv = np.array(rows), np.array(rhs)
    Ix = _spin(I2)
    nI = I2 + 1
    Ie = np.eye(nI)

    def big(op_el, op_n=None):
        return np.kron(op_el, Ie if op_n is None else op_n)
    MF = big(Jz) + big(eye, Ix[2])
    mF2 = I2 - 2 if I2 >= 2 else I2                  # an m_F with |m_F| < I: the 3P0 state there is F = I
    sel = np.flatnonzero(np.abs(np.diag(MF).real - mF2 / 2) < 1e-9)
    nucz = -(mu_I * (1 - sigma_d) / (I2 / 2)) * MU_N_MHZ_PER_G * big(eye, Ix[2])

    def zeeman_of(Kc) -> tuple[float, np.ndarray, float]:
        """3P0 energy shift per m_F per gauss (Hz/G) from the hyperfine operator Kc, without the nuclear term;
        also its state at B = 0 and energy."""
        H0 = big(Hel) + sum(big(Kc[k], Ix[k]) for k in range(3))
        out = []
        for B in (BZ, -BZ, 0.0):
            Hz = MU_B_MHZ_PER_G * B * big(L[2] + G_S * S[2]) + B * nucz
            h = (H0 + Hz)[np.ix_(sel, sel)]
            ww, vv = np.linalg.eigh(h)
            p0 = big(P["3P0"])[np.ix_(sel, sel)]
            k = int(np.argmax(np.real(np.einsum("ik,ij,jk->k", vv.conj(), p0, vv))))
            full = np.zeros(H0.shape[0], complex)
            full[sel] = vv[:, k]
            out.append((float(ww[k]), full))
        slope = (out[0][0] - out[1][0]) / (2 * BZ) / (mF2 / 2) * 1e6 \
            + (mu_I * (1 - sigma_d) / (I2 / 2)) * MU_N_MHZ_PER_G * 1e6      # less the nuclear term
        return float(np.real(slope)), out[2][1], out[2][0]
    BZ = 10.0                                    # gauss: linear regime (the quadratic shift is ~0.2 Hz/G²)
    # two constants for the two triplet A values (see the module notes for why not A(1P1)); the measured
    # Zeeman shift, where there is one, calibrates α0 (below), as Boyd et al.'s model II does
    a_s, a_p = np.linalg.solve(Rm, rv)
    a_l, a_sd = a_p, 0.5 * G_S * a_p
    K = [a_s * S1[k] + a_p * Kp[k] for k in range(3)]
    check = {lev: float(np.real(state(lev, Jv).conj() @ K[2] @ state(lev, Jv))) / Jv
             for lev, Jv in (("3P1", 1), ("3P2", 2), ("1P1", 1))}
    slope, psi, _e0 = zeeman_of(K)
    w31 = float(np.real(psi.conj() @ big(P["3P1"]) @ psi))
    w11 = float(np.real(psi.conj() @ big(P["1P1"]) @ psi))
    # amplitudes on the pure LS states, with |1P1^0> = P(1P1) (l.s_p) |3P1^0> normalised: the phase under
    # which <1P1^0|l.s_p|3P1^0> > 0, so λ > 0 gives the physical 3P1 a β < 0 (Boyd et al.'s sign)
    phi3 = big(P["3P1"]) @ psi
    a31 = float(np.linalg.norm(phi3))
    phi3 = phi3 / a31
    phi1 = big(P["1P1"]) @ big(ls2) @ phi3
    phi1 = phi1 / np.linalg.norm(phi1)
    a11 = float(np.real(phi1.conj() @ psi))
    beta = -beta_abs
    # Boyd's first-order amplitudes on the physical 3P1, 1P1: a31 = α0 α - β0 β, a11 = α0 β + β0 α
    alpha0, beta0 = np.linalg.solve(np.array([[alpha, -beta], [beta, alpha]]), np.array([a31, a11]))
    rate = (1.0 / tau_1P1_s) * (nu["3P0"] / nu["1P1"]) ** 3 * w11 / alpha ** 2
    # calibrated to the measured Zeeman shift: α0 scaled to it (the shift is α0's to first order), β0 kept
    cal = None
    if zeeman_measured is not None:
        a0c = alpha0 * zeeman_measured / slope
        a11c = a0c * beta + beta0 * alpha
        rate_c = (1.0 / tau_1P1_s) * (nu["3P0"] / nu["1P1"]) ** 3 * a11c ** 2 / alpha ** 2
        cal = dict(zeeman_hz_per_g=float(zeeman_measured), alpha0=float(a0c), beta0=float(beta0),
                   rate_per_s=float(rate_c), lifetime_s=float(1.0 / rate_c))
    nuc = -(mu_I * (1 - sigma_d) / (I2 / 2)) * MU_N_MHZ_PER_G * 1e6
    return ClockResult(isotope, I2, alpha, beta, float(a_s), float(a_l), float(a_sd), w31, w11, float(alpha0),
                       float(beta0), 1.0 / rate if rate > 0 else math.inf, rate, slope, nuc, check, cal,
                       rel_factors=tuple(float(x) for x in rel))
