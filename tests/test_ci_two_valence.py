"""Two-valence configuration interaction (CI+MBPT phase 1: frozen-core CI) on a small Ca basis."""
from __future__ import annotations

import numpy as np
import pytest

from qali.physics.atomic_structure import ci2

HARTREE_CM = 219474.6313


@pytest.fixture(scope="module")
def ca():
    """Ca: Ca2+ core, V^(N-2) orbitals s, p, d with a few per kappa."""
    return ci2.setup(20, lmax=2, per_kappa=4, n_int=30)


def test_coupled_matrix_agrees_with_determinants(ca):
    """The jj-coupled Coulomb matrix (6j algebra and phases) equals the one from Slater
    determinants projected onto the coupled states."""
    for J2, parity in ((2, -1), (4, 1)):
        basis = ci2.csfs(ca, J2, parity)[:10]
        assert ci2.mscheme_check(ca, basis, J2) < 1e-12


def test_fast_matrix_equals_the_reference_one(ca):
    ints = ci2.Integrals(ca)
    for J2, parity in ((0, 1), (2, -1), (4, 1), (6, 1)):
        basis = ci2.csfs(ca, J2, parity)
        assert np.max(np.abs(ci2.ci_matrix_fast(ca, ints, basis, J2) - ci2.ci_matrix(ca, basis, J2))) < 1e-12


def test_j_partners_have_the_same_sign(ca):
    """np1/2 and np3/2 (and nd3/2, nd5/2) differ only relativistically: their overlap is ~1, not ~-1.
    The labels' jj -> LS projection depends on it."""
    for i, lab in enumerate(ca.label):
        if lab.endswith(("p1/2", "d3/2")):
            j2 = int(lab[-3])
            j = ca.label.index(lab[:-3] + f"{j2 + 2}/2")
            a, b = ca.orbs[i], ca.orbs[j]
            assert np.sum(ca.w * (a.P * b.P + a.Q * b.Q)) > 0.9


def test_calcium_4s4p_terms_are_labelled_by_spin(ca):
    """Ca is close to LS coupling: the J = 1 state among 3P0 and 3P2 is 3P1, the one ~10^4 cm-1 above
    is 1P1, and each is nearly pure in LS."""
    p0 = ci2.solve(ca, 0, -1, 1)[0]
    p1, s1 = ci2.solve(ca, 2, -1, 2)
    p2 = ci2.solve(ca, 4, -1, 1)[0]
    assert (p0.label, p1.label, s1.label, p2.label) == ("4s4p 3P0", "4s4p 3P1", "4s4p 1P1", "4s4p 3P2")
    assert p0.energy_au < p1.energy_au < p2.energy_au
    assert (s1.energy_au - p1.energy_au) * HARTREE_CM > 5000
    basis = ci2.csfs(ca, 2, -1)
    ints = ci2.Integrals(ca)
    _, V = np.linalg.eigh(ci2.ci_matrix_fast(ca, ints, basis, 2))
    for col, S in ((0, 1), (1, 0)):
        w = ci2.ls_weights(ca, basis, V[:, col], 2)
        lead = w[(((4, 0), (4, 1)), 1, S)]
        assert lead / sum(v for (key, _L, _S), v in w.items() if key == ((4, 0), (4, 1))) > 0.95


def test_calcium_ground_state(ca):
    g = ci2.solve(ca, 0, 1, 1)[0]
    assert g.label == "4s² 1S0"
    # frozen-core CI underbinds: removal energy a few % below the measured 145 058 cm-1
    assert 0.93 < -g.energy_au * HARTREE_CM / 145058.0 < 0.99



def test_one_body_operator_in_the_coupled_basis(ca):
    """For two electrons with a one-body h only (mixing orbitals of one kappa), the coupled matrix
    has the spectrum w_p + w_q over the CSF list in h's own orbitals: it is h in another basis."""
    rng = np.random.default_rng(1)
    n = len(ca)
    kap = [ca.kappa(i) for i in range(n)]
    h = np.zeros((n, n))
    w = np.zeros(n)
    for k in set(kap):
        ix = [i for i in range(n) if kap[i] == k]
        a = rng.normal(size=(len(ix), len(ix)))
        h[np.ix_(ix, ix)] = a + a.T
        w[ix] = np.linalg.eigvalsh(a + a.T)
    for J2, parity in ((0, 1), (2, -1), (4, 1), (6, 1)):
        basis = ci2.csfs(ca, J2, parity)
        diag = ci2.one_body_matrix(np.diag(np.diag(h)), basis, J2, kap)
        assert np.allclose(diag, np.diag([h[a, a] + h[b, b] for a, b in basis]))
        M = ci2.one_body_matrix(h, basis, J2, kap)
        assert np.allclose(M, M.T)
        assert np.allclose(np.linalg.eigvalsh(M), np.sort([w[a] + w[b] for a, b in basis]))


@pytest.fixture(scope="module")
def ca_sigma(ca):
    return ci2.sigma1(ca)


def test_sigma1_reproduces_the_ion_levels(ca, ca_sigma):
    """The one-electron levels of h + Sigma_1 are the Brueckner levels of Ca+ (to the symmetrisation
    of the energy argument), below the DHF ones."""
    n = len(ca)
    for k, E in ca_sigma.ion_au.items():
        ix = [i for i in range(n) if ca.kappa(i) == k]
        eps = np.array([ca.eps(i) for i in ix])
        lev = np.linalg.eigvalsh(np.diag(eps) + ca_sigma.matrix[np.ix_(ix, ix)])
        assert np.all(E[:2] < eps[:2])
        assert np.max(np.abs(lev[:2] - E[:2])) * HARTREE_CM < 60


def test_sigma1_binds_the_atom_and_scales(ca, ca_sigma):
    frozen = ci2.solve(ca, 0, 1, 1)[0].energy_au
    full = ci2.solve(ca, 0, 1, 1, ca_sigma)[0].energy_au
    assert full < frozen
    off = ci2.sigma1(ca, lam={k: 0.0 for k in ca_sigma.lam}, nodes=ca_sigma.nodes, S=ca_sigma.S)
    assert np.allclose(off.matrix, 0.0)
    assert ci2.solve(ca, 0, 1, 1, off)[0].energy_au == pytest.approx(frozen, abs=1e-12)


# ---------------------------------------------------------------- Sigma_2

def _fock_space_heff(eps, g, core, val, nval):
    """Second-order H_eff over the P space (core full, nval electrons in val) with Q = every determinant
    with a core hole: sum_I <P|V|I><I|V|P'> / (E0_P' - E0_I), V the Coulomb interaction minus the core's
    HF potential (the residual interaction of an HF core)."""
    import itertools
    N = len(eps)
    gt = g - g.transpose(0, 1, 3, 2)
    U = sum(gt[:, n, :, n] for n in core)

    def act(ops, det):
        s, sgn = set(det), 1
        for dag, p in reversed(ops):
            sgn *= (-1) ** sum(1 for q in s if q < p)
            if dag == (p in s):
                return None
            (s.add if dag else s.remove)(p)
        return sgn, frozenset(s)

    D = [frozenset(c) for c in itertools.combinations(range(N), len(core) + nval)]
    ix = {d: i for i, d in enumerate(D)}
    V = np.zeros((len(D), len(D)))
    for j, d in enumerate(D):
        for p, q, r, s in itertools.product(range(N), repeat=4):
            res = act([(1, p), (1, q), (0, s), (0, r)], d)
            if res:
                V[ix[res[1]], j] += 0.5 * g[p, q, r, s] * res[0]
        for p, q in itertools.product(range(N), repeat=2):
            res = act([(1, p), (0, q)], d)
            if res:
                V[ix[res[1]], j] -= U[p, q] * res[0]
    E0 = np.array([sum(eps[list(d)]) for d in D])
    P = [i for i, d in enumerate(D) if set(core) <= d and d - set(core) <= set(val)]
    Q = [i for i, d in enumerate(D) if not set(core) <= d]
    H = np.array([[sum(V[i, q] * V[q, j] / (E0[j] - E0[q]) for q in Q) for j in P] for i in P])
    return [tuple(sorted(D[i] - set(core))) for i in P], H


def test_sigma2_formula_against_a_fock_space_calculation():
    """The m-scheme Sigma_2 formula behind ci2.sigma2 is the two-body part of second-order H_eff:
    two-electron H_eff minus the core and one-body (Sigma_1) parts of the one- and zero-electron
    systems, for random Coulomb-like integrals."""
    rng = np.random.default_rng(3)
    core, val, vir = [0, 1], [2, 3, 4, 5], [6, 7]
    N = 8
    eps = np.array([-3.0, -2.6, -0.5, -0.42, -0.3, -0.22, 0.4, 1.1])
    g = np.zeros((N,) * 4)
    for _ in range(3):
        A = rng.normal(size=(N, N)) * 0.15
        A = A + A.T
        g += np.einsum("pr,qs->pqrs", A, A)
    gt = g - g.transpose(0, 1, 3, 2)
    Ec = _fock_space_heff(eps, g, core, val, 0)[1][0, 0]
    s1, H1 = _fock_space_heff(eps, g, core, val, 1)
    sig1 = {(a[0], b[0]): H1[i, j] - (Ec if a == b else 0) for i, a in enumerate(s1) for j, b in enumerate(s1)}
    s2, H2 = _fock_space_heff(eps, g, core, val, 2)
    noncore = val + vir

    def T(v, w, x, y):
        return sum(gt[v, m, x, n] * gt[w, n, y, m] / (eps[x] + eps[n] - eps[v] - eps[m]) for n in core for m in noncore)

    for i, (v, w) in enumerate(s2):
        for j, (x, y) in enumerate(s2):
            two = H2[i, j] - (Ec if (v, w) == (x, y) else 0) - sum(
                sg * sig1[(a, c)] for sg, a, c, same in ((1, v, x, w == y), (1, w, y, v == x),
                                                         (-1, v, y, w == x), (-1, w, x, v == y)) if same)
            formula = T(v, w, x, y) - T(w, v, x, y) - T(v, w, y, x) + T(w, v, y, x) + sum(
                g[v, w, a, b] * gt[a, b, x, y] / (eps[a] + eps[b] - eps[v] - eps[w]) for a in core for b in core)
            assert formula == pytest.approx(two, abs=1e-13)


def test_sigma2_reduction_agrees_with_determinants():
    """Y_k (6j reduction of the screening, exchange, crossed and two-hole terms) and the coupled CI
    matrix reproduce the m-scheme formula projected onto the J states."""
    small = ci2.setup(20, lmax=1, per_kappa=2, n_int=30)
    sig = ci2.sigma2(small, n_virtual=3)
    basis = ci2.csfs(small, 2, -1)
    M = ci2.sigma2_matrix(small, sig, basis, 2)
    assert np.allclose(M, M.T) and np.max(np.abs(M)) > 1e-5
    assert ci2.sigma2_mscheme_check(small, sig, basis, 2, n_virtual=3) < 1e-12
    blocks = ci2.sigma2(small, n_virtual=3, chunk=2)            # the m sums in blocks: same result
    assert all(np.allclose(blocks.Y[k], sig.Y[k], atol=1e-15) for k in sig.Y)


def test_one_body_tensor_between_csfs_agrees_with_determinants(ca):
    """<ab; J||t^1||cd; J'> (rank-1, e.g. E1) equals the determinant-space matrix element divided by
    the Wigner-Eckart 3j, for random reduced one-electron elements."""
    import math

    from qali.physics.atomic_structure.angular import threej2
    n = len(ca)
    kap = [ca.kappa(i) for i in range(n)]
    j = [ci2._j2(x) for x in kap]
    rng = np.random.default_rng(0)
    t = np.array([[rng.normal() if (ci2._l(kap[a]) + ci2._l(kap[c])) % 2 and abs(j[a] - j[c]) <= 2 <= j[a] + j[c]
                   else 0.0 for c in range(n)] for a in range(n)])
    so = [(i, m) for i in range(n) for m in range(-j[i], j[i] + 1, 2)]
    where = {x: i for i, x in enumerate(so)}

    def states(J2, par, M2):
        basis = ci2.csfs(ca, J2, par)
        dets = [(p, q) for p in range(len(so)) for q in range(p + 1, len(so)) if so[p][1] + so[q][1] == M2]
        idx = {d: i for i, d in enumerate(dets)}
        U = np.zeros((len(dets), len(basis)))
        for col, (a, b) in enumerate(basis):
            eta = 1 / math.sqrt(2) if a == b else 1.0
            for ma in range(-j[a], j[a] + 1, 2):
                if abs(M2 - ma) <= j[b]:
                    i1, i2 = where[(a, ma)], where[(b, M2 - ma)]
                    c = eta * ci2._cg(j[a], ma, j[b], M2 - ma, J2, M2)
                    if i1 < i2:
                        U[idx[(i1, i2)], col] += c
                    elif i1 > i2:
                        U[idx[(i2, i1)], col] -= c
        return basis, dets, U

    def tm(a, ma, c, mc):
        return (-1) ** ((j[a] - ma) // 2) * threej2(j[a], 2, j[c], -ma, 0, mc) * t[a, c]

    for (J2, par), (Jp2, parp) in (((0, 1), (2, -1)), ((2, -1), (2, 1)), ((2, -1), (4, 1))):
        b1, d1, U1 = states(J2, par, J2)
        b2, d2, U2 = states(Jp2, parp, J2)      # M = M' = J: the q = 0 component
        M = np.zeros((len(d1), len(d2)))
        for x, (p1, p2) in enumerate(d1):
            for y, (q1, q2) in enumerate(d2):
                for s1, s2, sg in ((q1, q2, 1), (q2, q1, -1)):
                    if so[s2] == so[p2]:
                        M[x, y] += sg * tm(*so[p1], *so[s1])
                    if so[s1] == so[p1]:
                        M[x, y] += sg * tm(*so[p2], *so[s2])
        we = threej2(J2, 2, Jp2, -J2, 0, J2)
        red = ci2.one_body_reduced(t, kap, b1, J2, b2, Jp2, 1)
        assert np.max(np.abs(U1.T @ M @ U2 - we * red)) < 1e-12


def test_compute_gives_levels_lines_and_lifetimes():
    """The one-call engine on a small Ca basis: ground 4s2 1S0, the 4s4p triplet below the singlet,
    E1 lines with RPA, lifetimes from them (3P0, 3P2 have no E1 decay to the computed levels), and
    a cache that reproduces the run."""
    kw = dict(lmax=1, per_kappa=4, mbpt_lmax=2, n_int=30, sigma2_per_kappa=2, sigma2_lmax=1, J_max=2, nroots=2)
    cache: dict = {}
    r = ci2.compute(20, cache=cache, **kw)
    lab = {lv.label: lv for lv in r.levels}
    assert r.levels[0].label == "4s² 1S0" and r.levels[0].energy_cm == 0.0
    assert lab["4s4p 3P0"].lifetime_s is None and lab["4s4p 3P2"].lifetime_s is None
    assert lab["4s4p 3P1"].energy_cm < lab["4s4p 1P1"].energy_cm
    res = {(ln.upper, ln.lower): ln for ln in r.lines}
    strong, weak = res[("4s4p 1P1", "4s² 1S0")], res[("4s4p 3P1", "4s² 1S0")]
    assert 4.0 < strong.d_au < 6.0 and strong.d_au < strong.d_bare_au            # the core screens the dipole
    assert 0.0 < weak.d_au < 0.2 * strong.d_au
    assert lab["4s4p 3P1"].lifetime_s > 100 * lab["4s4p 1P1"].lifetime_s
    c = r.clock                                                           # 1S0 and 3P0 polarisabilities
    assert (c.ground, c.excited) == ("4s² 1S0", "4s4p 3P0") and c.energies == "CI"
    assert c.alpha0_ground > 50 and c.alpha0_excited > 50 and c.alpha_core > 0     # no d orbitals here: 3P0 lacks 3d4s
    assert c.bbr_shift_hz == pytest.approx(-8.611e-3 * (c.alpha0_excited - c.alpha0_ground), rel=1e-3)
    i = int(np.argmin(np.abs(np.array(c.curve_nm) - 1500.0)))
    assert c.curve_ground[i] > c.alpha0_ground                             # alpha rises towards the resonance
    sp = next(s for s in r.spectra if s.level == 0)                    # the ground level's whole spectrum
    om = np.array([row[2] for row in sp.states]) / ci2.HARTREE_TO_CM1
    d2 = np.array([row[3] for row in sp.states]) ** 2
    assert all(row[0] == 1 and row[1] == -1 for row in sp.states)
    assert float(2 / 3 * np.sum(d2 / om)) + c.alpha_core == pytest.approx(c.alpha0_ground, rel=1e-3)
    assert any(row[4] == "4s4p 1P1" for row in sp.states)
    again = ci2.compute(20, cache=cache, **kw)
    assert again.removal_cm == pytest.approx(r.removal_cm, abs=1e-6)
