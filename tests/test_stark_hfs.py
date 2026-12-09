"""Stark maps of the odd isotopes' hyperfine states (qali.physics.rydberg_stark.stark_hfs)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from qali.core.paths import reference_path
from qali.physics.atomic_structure.angular import threej2
from qali.physics.rydberg_hfs import DN_MAX, overlap
from qali.physics.rydberg_stark import stark_hfs as sh
from qali.physics.rydberg_stark import stark_two as st
from qali.physics.rydberg_stark.stark import CM1_GHZ, StarkBasis, polarizability, scalar_tensor
from qali.physics.rydberg_two import TwoElectronSeries
from qali.pipelines.cimbpt import neutral_levels


@pytest.fixture(scope="module")
def sr():
    return TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels")), unnumbered=True))


def _cg(j2a, m2a, j2b, m2b, J2, M2):
    if m2a + m2b != M2 or abs(m2a) > j2a or abs(m2b) > j2b or abs(M2) > J2:
        return 0.0
    ph = -1 if ((j2a - j2b + M2) // 2) % 2 else 1
    return ph * np.sqrt(J2 + 1) * threej2(j2a, j2b, J2, m2a, m2b, -M2)


def test_matrices_match_the_uncoupled_space(sr):
    """H0 + a_s I·s1 and z over |(((s1 s2)S, l)J, I)F M_F> equal the same operators built in |l m_l>|s1>|s2>|I>
    (MQDT-mixed 5snd J = 2 levels included): the hyperfine and dipole phase conventions agree."""
    ctx = sh.context(sr, "87Sr", 20, 2, 0, 2, 9, 19, 21, 2)
    I2, MF2 = ctx.I2, 1
    states = sh._product_states(ctx, MF2)
    idx = {}
    for ll in range(3):
        for ml in range(-ll, ll + 1):
            for m1 in (-1, 1):
                for m2 in (-1, 1):
                    for mi in range(-I2, I2 + 1, 2):
                        idx[(ll, ml, m1, m2, mi)] = len(idx)
    D = len(idx)

    def vec(lv, F2):
        v = np.zeros(D)
        for S, c in lv.comps.items():
            for (ll, ml, m1, m2, mi), k in idx.items():
                if ll == lv.l:
                    MS = m1 + m2
                    v[k] += c * (_cg(1, m1, 1, m2, 2 * S, MS) * _cg(2 * S, MS, 2 * ll, 2 * ml, 2 * lv.J, MS + 2 * ml)
                                 * _cg(2 * lv.J, MS + 2 * ml, I2, mi, F2, MF2))
        return v
    V = np.array([vec(ctx.levels[i], F2) for i, F2 in states])
    Is, Cz = np.zeros((D, D)), np.zeros((D, D))
    i_ = I2 / 2
    for (ll, ml, m1, m2, mi), a in idx.items():
        for (lp, mlp, m1p, m2p, mip), b in idx.items():
            if ll == lp and ml == mlp and m2 == m2p:
                if m1 == m1p and mi == mip:
                    Is[a, b] += (mi / 2) * (m1 / 2)
                for d in (1, -1):
                    if m1 == m1p - 2 * d and mi == mip + 2 * d:
                        ms, mm = m1p / 2, mip / 2
                        Is[a, b] += 0.5 * np.sqrt(0.75 - ms * (ms - d)) * np.sqrt(i_ * (i_ + 1) - mm * (mm + d))
            if abs(ll - lp) == 1 and ml == mlp and (m1, m2, mi) == (m1p, m2p, mip):
                ph = -1 if (ll - ml) % 2 else 1
                Cz[a, b] = ph * threej2(2 * ll, 2, 2 * lp, -2 * ml, 0, 2 * mlp) * st.reduced_c1_l(ll, lp)
    lv = ctx.levels
    N = len(states)
    H, Z = np.zeros((N, N)), np.zeros((N, N))
    for p, (i, _f) in enumerate(states):
        H[p, p] = -lv[i].binding_cm * CM1_GHZ
        for q, (k, _g) in enumerate(states):
            if lv[i].l == lv[k].l and abs(lv[i].n_star - lv[k].n_star) <= DN_MAX + 0.5:
                H[p, q] += ctx.a_MHz * 1e-3 * overlap(lv[i].n_star, lv[k].n_star) * V[p] @ Is @ V[q]
            Z[p, q] = ctx.R[i, k] * V[p] @ Cz @ V[q]
    assert np.abs(H - sh.product_h0(ctx, states)).max() < 1e-9
    assert np.abs(Z - sh.product_z(ctx, states, MF2)).max() < 1e-9 * np.abs(Z).max()


def test_without_hyperfine_the_f_states_average_the_mj_states(sr):
    """a_s = 0: α(F, M_F) = Σ_M_J <J M_J I M_I|F M_F>² α(J, M_J) (Sr 30d 1D2, mixed with 3D2)."""
    ctx = sh.context(sr, "87Sr", 30, 2, 0, 2, 9, 27, 33, 3)
    ctx.a_MHz = 0.0
    lv = ctx.levels
    t = next(i for i, x in enumerate(lv) if (x.n, x.l, x.S, x.J) == (30, 2, 0, 2))
    E = np.array([-x.binding_cm for x in lv]) * CM1_GHZ

    def a_ls(M):
        keep = [i for i, x in enumerate(lv) if x.J >= abs(M)]
        Z = st.z_matrix([lv[i] for i in keep], ctx.R[np.ix_(keep, keep)], M)
        return polarizability(StarkBasis([lv[i] for i in keep], 2 * M, keep.index(t), E[keep] - E[t], Z))
    al = {M: a_ls(M) for M in range(-2, 3)}
    for F2 in (5, 9, 13):
        ctx.F2 = F2
        for MF2 in (1, F2):
            want = sum(_cg(4, 2 * M, 9, MF2 - 2 * M, F2, MF2) ** 2 * al[M] for M in range(-2, 3))
            assert polarizability(sh.basis_at(ctx, MF2)) == pytest.approx(want, rel=1e-9)


def test_pure_triplet_f_states_keep_the_even_isotope_polarisability(sr):
    """5s30s 3S1 F = 11/2 is pure triplet: its α0 stays within 2 % of 88Sr 3S1; F = 9/2 at n = 50 is 11 % singlet
    and its α0 moves towards the singlet's."""
    ctx = sh.context(sr, "87Sr", 30, 0, 1, 1, 11, 27, 33, 2)
    al = {m: polarizability(sh.basis_at(ctx, m)) for m in (1, 3, 5, 7, 9, 11)}
    a0, _a2 = scalar_tensor(al, 11)
    even = polarizability(st.build_basis(sr, 30, 0, 1, 1, 0, 27, 33, 2, mixing=True))
    assert a0 == pytest.approx(even, rel=0.02)
    ctx = sh.context(sr, "87Sr", 50, 0, 1, 1, 9, 47, 53, 2)
    b = sh.basis_at(ctx, 1)
    assert b.meta["target"][0][1] == pytest.approx(0.89, abs=0.01)
    a_t = polarizability(b)
    a1 = polarizability(st.build_basis(sr, 50, 0, 0, 0, 0, 47, 53, 2, mixing=True))
    a3 = polarizability(st.build_basis(sr, 50, 0, 1, 1, 0, 47, 53, 2, mixing=True))
    assert a1 < a_t < a3


def test_sr87_sns_f92_polarisability_crosses_zero_near_n65(sr):
    """Robicheaux, J. Phys. B 52, 244001 (2019): the scalar polarisability of one 5sns F_T = 9/2 series changes
    sign near n = 65 (smallest at n = 64.91), from the hyperfine-split thresholds; Qali: the 3S1-labelled state,
    between n = 69 and 71 (69.9 with Qali's own 5snp levels: Brienza et al.'s measured 1P1, 3P2 extrapolated above
    n = 41; with Robicheaux's defects at 64.9, below)."""
    def a0(n, S=1):
        ctx = sh.context(sr, "87Sr", n, 0, S, S, 9, n - 3, n + 3, 2)
        return scalar_tensor({m: polarizability(sh.basis_at(ctx, m)) for m in (1, 3, 5, 7, 9)}, 9)
    lo, hi = a0(69), a0(71)
    assert lo[0] > 0 > hi[0]
    singlet = a0(64, 0)
    assert abs(singlet[0]) > 50 * abs(singlet[1])          # scalar ~100 x tensor away from the zero (Robicheaux)


def test_labels_are_one_to_one(sr):
    """At n ~ 110 the two 5sns F = 9/2 states are near 50/50 singlet-triplet; each still gets its own label."""
    ctx = sh.context(sr, "87Sr", 110, 0, 0, 0, 9, 109, 111, 1)
    b0 = sh.basis_at(ctx, 9)
    ctx.target = (110, 0, 1, 1)
    b1 = sh.basis_at(ctx, 9)
    assert b0.target != b1.target
    labels = [lv.label for lv in b0.levels]
    assert len(labels) == len(set(labels))


def test_stage_writes_the_hyperfine_map(tmp_path):
    from qali.pipelines import stark
    rc = stark.main(["Sr", "--state", "30s 1S0", "--isotope", "87", "--l-max", "2", "--n-range", "2", "--points",
                     "4", "--data-dir", str(tmp_path / "d"), "--output-dir", str(tmp_path / "p")])
    assert rc == 0
    d = json.loads((tmp_path / "d" / "Sr_stark.json").read_text(encoding="utf-8"))
    hf = d["hyperfine"]
    assert hf["isotope"] == "87Sr" and hf["F"] == 4.5 and d["mj"] == 0.5 and d["j"] == 4.5
    assert d["state"] == "5s30s 1S0 F=9/2" and hf["composition"][0][1] > 0.99
    assert sorted(d["polarizability"]["by_mj"]) == ["1/2", "3/2", "5/2", "7/2", "9/2"]
    assert list((tmp_path / "d").glob("Sr_stark__87Sr_5s30s1S0F9-2_mF1-2.json"))


@pytest.mark.parametrize("extra, msg", [(["--F", "9/2"], "--F is for an odd isotope"),
                                        (["--isotope", "87", "--b-field", "10", "--b-angle", "90", "--ionisation"],
                                         "B along the field only"),
                                        (["--isotope", "87", "--F", "13/2"], "is not in"),
                                        (["--isotope", "88"], "No hyperfine data")])
def test_stage_refuses_what_it_cannot_do(tmp_path, capsys, extra, msg):
    from qali.pipelines import stark
    with pytest.raises(SystemExit):
        stark.main(["Sr", "--state", "30s 1S0", "--l-max", "1", "--n-range", "1", "--points", "2",
                    "--data-dir", str(tmp_path), "--output-dir", str(tmp_path)] + extra)
    assert msg in capsys.readouterr().err


# Robicheaux (2019) table I: the S and P quantum defects his figure 2 is computed with (3S1 from Ding et al. 2018)
ROBICHEAUX_QD = {"1S0": (3.26896, -0.138, 0.9), "3S1": (3.37065, 0.443, -0.553), "1P1": (2.7295, -4.67, -157.0),
                 "3P0": (2.8866, 0.44, -1.9), "3P1": (2.8824, 0.407, -1.3), "3P2": (2.8719, 0.446, -1.9)}
AU_MHZ = 2.48832e-10                      # 1 a.u. of polarisability in MHz/(V/cm)^2


def _with_robicheaux_defects(series):
    """The series with Robicheaux's S and P levels from n = 30 (single channel, no MQDT composition)."""
    import dataclasses
    lev0, comps0, model0 = series.level, series.mqdt_comps, series.mqdt_model

    def level(n, l, term):
        lv = lev0(n, l, term)
        if term in ROBICHEAUX_QD and lv is not None and n >= 30:
            m0, m2, m4 = ROBICHEAUX_QD[term]
            x = n - m0
            mu = m0 + m2 / x ** 2 + m4 / x ** 4
            b = series.r_cm / (n - mu) ** 2
            lv = dataclasses.replace(lv, energy_cm=series.ip_cm - b, binding_cm=b, n_star=n - mu, defect=mu)
        return lv
    series.level = level
    series.mqdt_comps = lambda n, term, e=None: None if term in ROBICHEAUX_QD else comps0(n, term, e)
    series.mqdt_model = lambda term: None if term in ROBICHEAUX_QD else model0(term)
    return series


def test_sr87_polarisability_matches_robicheaux_with_his_quantum_defects():
    """With the S and P quantum defects of Robicheaux's table I, the 3S-labelled 5s50s F = 9/2 state has
    α0 = 0.190 ν⁷ a.u. (his 9.13e10 a.u. at n = 50) to 2 %, and its α0 crosses zero between n = 64 and 65
    (his smallest |α0| at n = 64.91).  His MQDT frame transformation and this diagonalisation then agree; the
    0.24 ν⁷ of Qali's own levels comes from its 5snp defects (1P1 -0.005, 3P2 +0.009 at n = 50)."""
    sr = _with_robicheaux_defects(
        TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels")), unnumbered=True)))

    def a0_nu7(n):
        ctx = sh.context(sr, "87Sr", n, 0, 1, 1, 9, n - 3, n + 3, 2)
        a0, _ = scalar_tensor({m: polarizability(sh.basis_at(ctx, m)) for m in (1, 3, 5, 7, 9)}, 9)
        b = sh.basis_at(ctx, 1)
        return a0 / AU_MHZ / b.levels[b.target].n_star ** 7
    assert a0_nu7(50) == pytest.approx(9.13e10 / 46.629 ** 7, rel=0.02)
    assert a0_nu7(64) > 0 > a0_nu7(65)


def _hfs_c6(sr, n, S, J, F2=9, n_range=6, a_off=False):
    """The C6 dispersion of a pair of identical 5sns F states (stretched M_F = F) and the state."""
    from qali.physics.rydberg_stark.pair import dispersion, single_states
    ctx = sh.context(sr, "87Sr", n, 0, S, J, F2, n - n_range, n + n_range, 1)
    if a_off:
        ctx.a_MHz = 0.0
    levels, Rk, index = sh.hfs_levels(ctx)
    ss = single_states(levels, Rk, reduced=lambda a, b: 1.0)
    k = index[(n, 0, S, J, F2)]
    return dispersion(ss, k, k, F2, F2), levels[k]


def test_hfs_dipoles_match_the_stark_basis(sr):
    """The reduced dipoles of ``hfs_levels`` give the same <k M_F|z|k' M_F> as ``basis_at``."""
    from qali.physics.rydberg_stark.pair import single_states
    ctx = sh.context(sr, "87Sr", 30, 0, 0, 0, 9, 28, 32, 2)
    levels, Rk, _index = sh.hfs_levels(ctx)
    ss = single_states(levels, Rk, reduced=lambda a, b: 1.0)
    b = sh.basis_at(ctx, 1)
    rows = [s for s, (_k, m2) in enumerate(ss.states) if m2 == 1]
    assert len(rows) == len(b.levels)
    assert np.abs(ss.D[0][np.ix_(rows, rows)] - b.Z_au).max() < 1e-9 * np.abs(b.Z_au).max()


def test_sr87_c6_matches_robicheaux_with_his_quantum_defects():
    """Robicheaux, J. Phys. B 52, 244001 (2019), fig. 4 and text, with his table I quantum defects:
    no hyperfine splitting, 5s50s 1S C6 = -6.792e19 a.u.; with it, 5s50s 1S F = 9/2 pairs C6/ν¹¹ = -32.47 to
    -32.45 (≈ -10.9 GHz µm⁶) and 3S pairs 91 to 95 (ν from the averaged threshold: 46.744429, 46.623502).
    5s63s 3S M_T = 9: 4.23e22 a.u.; Qali 3.55e22 (converged in n and in the radial-overlap range): its largest
    channels are 5snp pairs 12-80 MHz from the pair, so a few MHz in their hyperfine energies move it by tens
    of %; he calls that value "probably not very accurate"."""
    from qali.pipelines.pair import C6_AU_PER_GHZ_UM6 as AU
    sr = _with_robicheaux_defects(
        TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels")), unnumbered=True)))
    d, _lv = _hfs_c6(sr, 50, 0, 0, a_off=True)
    assert d.c6_chosen * AU == pytest.approx(-6.792e19, rel=1e-3)
    assert np.ptp(d.c6_ghz_um6) < 1e-9 * abs(d.c6_chosen)                  # isotropic without the splitting
    d, _lv = _hfs_c6(sr, 50, 0, 0)
    e = d.c6_ghz_um6 * AU / 46.744429 ** 11
    assert -32.47 * 1.003 < e.min() and e.max() < -32.45 * 0.997
    assert d.c6_chosen == pytest.approx(-10.9, abs=0.1)
    d, _lv = _hfs_c6(sr, 50, 1, 1)
    e = d.c6_ghz_um6 * AU / 46.623502 ** 11
    assert 89.0 < e.min() and e.max() < 96.0
    d, _lv = _hfs_c6(sr, 63, 1, 1)
    assert d.c6_chosen * AU == pytest.approx(4.23e22, rel=0.2)


def test_pair_stage_writes_the_hyperfine_pair(tmp_path):
    from qali.pipelines import pair
    rc = pair.main(["Sr", "--state", "30s 1S0", "--isotope", "87", "--mj", "9/2", "--n-range", "2", "--l-max", "1",
                    "--points", "4", "--data-dir", str(tmp_path / "d"), "--output-dir", str(tmp_path / "p")])
    assert rc == 0
    d = json.loads((tmp_path / "d" / "Sr_pair.json").read_text(encoding="utf-8"))
    hf = d["two_electron"]["hyperfine"]
    assert hf["isotope"] == "87Sr" and hf["F1"] == 4.5 and d["mj1"] == 4.5
    assert d["state1"] == "5s30s 1S0 F=9/2" and d["c6"]["chosen"] < 0
    assert list((tmp_path / "d").glob("Sr_pair__87Sr_*_mF9-2_9-2.json"))


@pytest.mark.parametrize("extra, msg", [(["--isotope", "87", "--forster-max", "1", "--forster-b-max", "10"],
                                         "one Förster map at a time"),
                                        (["--F", "9/2"], "are for an odd isotope"),
                                        (["--isotope", "87", "--mj", "11/2"], "is above F")])
def test_pair_stage_refuses_what_it_cannot_do(tmp_path, capsys, extra, msg):
    from qali.pipelines import pair
    with pytest.raises(SystemExit):
        pair.main(["Sr", "--state", "30s 1S0", "--n-range", "1", "--l-max", "1", "--points", "2",
                   "--data-dir", str(tmp_path), "--output-dir", str(tmp_path)] + extra)
    assert msg in capsys.readouterr().err


# ---------------------------------------------------------------- magnetic fields and Förster maps (F basis)

def test_magnetic_terms_match_the_uncoupled_space(sr):
    """The electron's Zeeman (g_L l_z + g_S S_z) and diamagnetic (B²/8 r² sin²θ) terms over |(J I) F M_F>, from the
    M_J sum, equal the same operators in |l m_l>|s1>|s2>|I M_I> (MQDT-mixed 5snd J = 2 levels, their g_J replaced
    by the channel sum so both sides use one model); the nuclear term -g_I μ_N B I_z acts within each level."""
    import dataclasses

    from qali.physics.rydberg_stark import zeeman as zm
    ctx = sh.context(sr, "87Sr", 20, 2, 0, 2, 9, 19, 21, 2)
    ctx.levels = [dataclasses.replace(lv, g=0.0) for lv in ctx.levels]
    B = 300.0
    atom, _ = sh.hfs_atom(ctx, B, sr.r_cm)
    I2, gl, gs = ctx.I2, zm.g_l(sr.r_cm), zm.G_S
    nuc = -(atom.mu_I / (I2 / 2)) * sh.MU_N_GHZ_PER_G * B
    idx = {}
    for ll in range(3):
        for ml in range(-ll, ll + 1):
            for m1 in (-1, 1):
                for m2 in (-1, 1):
                    for mi in range(-I2, I2 + 1, 2):
                        idx[(ll, ml, m1, m2, mi)] = len(idx)
    D = len(idx)
    Ze, Zn, C2 = np.zeros(D), np.zeros(D), np.zeros((D, D))
    for (ll, ml, m1, m2, mi), a in idx.items():
        Ze[a] = zm.MU_B_GHZ_PER_G * B * (gl * ml + gs * (m1 + m2) / 2)
        Zn[a] = nuc * mi / 2
        for (lp, mlp, m1p, m2p, mip), b in idx.items():
            if (ml, m1, m2, mi) == (mlp, m1p, m2p, mip) and abs(ll - lp) in (0, 2):
                red = (-1) ** ll * np.sqrt((2 * ll + 1) * (2 * lp + 1)) * threej2(2 * ll, 4, 2 * lp, 0, 0, 0)
                C2[a, b] = (-1) ** (ll - ml) * threej2(2 * ll, 4, 2 * lp, -2 * ml, 0, 2 * mlp) * red
    lv = ctx.levels
    dia = zm._dia_ghz(B)
    for MF2 in (1, 5):
        states = [x for x in atom.states if x[1] >= MF2]

        def vec(level, F2, MF2=MF2):
            v = np.zeros(D)
            for S, c in level.comps.items():
                for (ll, ml, m1, m2, mi), k in idx.items():
                    if ll == level.l:
                        MS = m1 + m2
                        v[k] += c * (_cg(1, m1, 1, m2, 2 * S, MS) * _cg(2 * S, MS, 2 * ll, 2 * ml, 2 * level.J,
                                                                         MS + 2 * ml)
                                     * _cg(2 * level.J, MS + 2 * ml, I2, mi, F2, MF2))
            return v
        V = np.array([vec(lv[i], F2) for i, F2 in states])
        N = len(states)
        want = np.zeros((N, N))
        for p, (i, _f) in enumerate(states):
            for q, (k, _g) in enumerate(states):
                if (lv[i].n, lv[i].l) == (lv[k].n, lv[k].l):
                    want[p, q] += V[p] @ (Ze * V[q])
                if i == k:
                    want[p, q] += V[p] @ (Zn * V[q]) / (V[p] @ V[p]) ** 0.5 / (V[q] @ V[q]) ** 0.5
                if atom.R2_au[i, k]:
                    same_l = V[p] @ V[q] if lv[i].l == lv[k].l else 0.0
                    want[p, q] += dia * atom.R2_au[i, k] * (2 / 3) * (same_l - V[p] @ C2 @ V[q])
        got = atom.magnetic_product(MF2)
        assert np.abs(got - want).max() < 1e-9 * np.abs(want).max()


def test_stretched_state_moves_by_the_electron_and_nuclear_moments(sr):
    """5s30s 3S1 F = 11/2, M_F = 11/2 (M_J = 1, M_I = 9/2, pure): the linear term is (g_S μ_B - μ_I μ_N) B, the
    87Sr nuclear moment (-1.09316 μ_N) adding 0.83 kHz/G; the hyperfine dipoles are the Stark basis's."""
    from qali.physics.rydberg_stark import zeeman as zm
    ctx = sh.context(sr, "87Sr", 30, 0, 1, 1, 11, 28, 32, 2)
    atom, index = sh.hfs_atom(ctx, 1.0, sr.r_cm)
    k = atom.block(11)
    t = int(np.flatnonzero(k == index[(30, 0, 1, 1, 11)])[0])
    para, _dia = atom._magnetic_unit(11)
    want = zm.MU_B_GHZ_PER_G * zm.G_S + sh.MU_N_GHZ_PER_G * 1.09316
    assert para[t, t] == pytest.approx(want, rel=2e-5)
    b = sh.basis_at(ctx, 3)
    assert np.abs(atom.z(3) - b.Z_au).max() < 1e-9 * np.abs(b.Z_au).max()


def _sr_robicheaux():
    return _with_robicheaux_defects(
        TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels")), unnumbered=True)))


def test_sr87_64s_f92_intrinsic_forster_resonance_with_his_quantum_defects():
    """Hummel et al., PRA 110, 042821 (2024): the 5sns F = 9/2 pairs of 87Sr have an intrinsic Förster resonance
    at n = 64 with (n-1)p + np, from the hyperfine-split thresholds (with Robicheaux's 88Sr quantum defects, as
    theirs).  Here the 3S1-labelled 5s64s F = 9/2 pair is within 2 MHz of 5s63p 3P2 F = 11/2 + 5s64p 3P2 F = 9/2
    (and F = 9/2 + 11/2), and the F = 11/2 + 11/2 defect changes sign between n = 63 and 64."""
    sr = _sr_robicheaux()

    def defects(n):
        ctx = sh.context(sr, "87Sr", n, 0, 1, 1, 9, n - 3, n + 3, 1)
        levels, Rk, index = sh.hfs_levels(ctx)
        E = np.array([-lv.binding_cm for lv in levels]) * CM1_GHZ * 1e3
        s = index[(n, 0, 1, 1, 9)]

        def d(F2a, F2b):
            a, b = index[(n - 1, 1, 1, 2, F2a)], index[(n, 1, 1, 2, F2b)]
            assert abs(Rk[s, a]) > 0.2 * np.abs(Rk[s]).max() and abs(Rk[s, b]) > 0.2 * np.abs(Rk[s]).max()
            return E[a] + E[b] - 2 * E[s]
        return d(11, 9), d(9, 11), d(11, 11)
    d64 = defects(64)
    assert abs(d64[0]) < 2.0 and abs(d64[1]) < 2.0                      # MHz
    assert defects(63)[2] < 0 < d64[2]


def test_sr87_64s_f92_is_field_insensitive_near_50_gauss():
    """Hummel et al. (2024): the 5s64s F = 9/2 pair (M = -9) is insensitive to the magnetic field near B = 50 G,
    where the Zeeman and diamagnetic shifts balance; here the single atom's energy at M_F = -9/2 is lowest
    between 40 and 60 G (48 G with l <= 2, the same with l <= 4)."""
    sr = _sr_robicheaux()
    ctx = sh.context(sr, "87Sr", 64, 0, 1, 1, 9, 61, 67, 2)
    atom, index = sh.hfs_atom(ctx, 0.0, sr.r_cm, r2=True)
    k = atom.block(-9)
    r = int(np.flatnonzero(k == index[(64, 0, 1, 1, 9)])[0])

    def e(B):
        E, V = atom.dress(-9, 0.0, B)
        return E[int(np.argmax(V[r] ** 2))]
    e40, e50, e60 = e(40.0), e(50.0), e(60.0)
    assert e50 < e40 and e50 < e60


def test_sr87_64s_magnetic_forster_map_with_his_quantum_defects():
    """The pair map against B (M_F = -9/2 each): the intrinsic resonance with 5s63p 3P2 F = 11/2 + 5s64p 3P2
    F = 9/2 sits below 2 G, and 3P2 F = 11/2 + 3P1 F = 7/2 p pairs cross the s pair again between 150 and 250 G
    (Hummel et al.: "resonant ... again at B > 150 G")."""
    from qali.physics.rydberg_stark.forster import forster_map
    sr = _sr_robicheaux()
    ctx = sh.context(sr, "87Sr", 64, 0, 1, 1, 9, 61, 67, 1)
    atom, index = sh.hfs_atom(ctx, 0.0, sr.r_cm, r2=True)
    a = index[(64, 0, 1, 1, 9)]
    fm = forster_map(atom, a, -9, atom, a, -9, np.linspace(0.0, 250.0, 26), 0.0, 0.4, axis="B")
    assert fm.axis == "B" and all("field_G" in r for r in fm.resonances)
    low = [r for r in fm.resonances if r["field_G"] < 2.0 and "3P2 F=11/2" in r["pair"] and "3P2 F=9/2" in r["pair"]]
    assert low and max(abs(r["c3_ghz_um3"]) for r in low) > 3.0
    high = [r for r in fm.resonances if 150.0 < r["field_G"] < 250.0 and "3P1 F=7/2" in r["pair"]]
    assert len(high) >= 2


def test_pair_stage_with_fields_for_an_odd_isotope(tmp_path):
    """--b-field and --forster-b-max with --isotope: dressed hyperfine pairs and a magnetic Förster map."""
    from qali.pipelines import pair
    rc = pair.main(["Sr", "--state", "30s 3S1", "--isotope", "87", "--F", "9/2", "--mj=-9/2", "--n-range", "2",
                    "--l-max", "1", "--points", "4", "--b-field", "20", "--forster-b-max", "40",
                    "--forster-points", "5", "--data-dir", str(tmp_path / "d"), "--output-dir", str(tmp_path / "p")])
    assert rc == 0
    d = json.loads((tmp_path / "d" / "Sr_pair.json").read_text(encoding="utf-8"))
    fo = d["forster"]
    assert fo["axis"] == "B" and fo["fields_G"][-1] == 40.0 and "fields_V_cm" not in fo
    assert d["b_gauss"] == 20.0 and d["dressing"]["character"][0] > 0.99
    assert d["two_electron"]["hyperfine"]["mu_I"] == pytest.approx(-1.09316)
    assert list((tmp_path / "d").glob("Sr_pair__87Sr_*_B20G_forster40G.json"))
    page = next((tmp_path / "p" / "Sr").glob("Sr_pair__*.html")).read_text(encoding="utf-8")
    assert "fields_G" in page


def test_stark_stage_with_b_for_an_odd_isotope(tmp_path):
    from qali.pipelines import stark
    rc = stark.main(["Sr", "--state", "30s 3S1", "--isotope", "87", "--F", "11/2", "--mj", "11/2", "--l-max", "2",
                     "--n-range", "2", "--points", "4", "--b-field", "100", "--data-dir", str(tmp_path / "d"),
                     "--output-dir", str(tmp_path / "p")])
    assert rc == 0
    d = json.loads((tmp_path / "d" / "Sr_stark.json").read_text(encoding="utf-8"))
    # (g_S μ_B - μ_I μ_N) B plus the diamagnetic shift of the s state
    assert d["magnetic"]["zeeman_shift_ghz"] * 1e3 == pytest.approx(280.33 + 1.25, abs=0.05)


# ---------------------------------------------------------------- ionisation widths (F basis)

def test_hfs_resonances_match_the_bound_hyperfine_map_below_ionisation(sr):
    """The hyperfine term between the complex-scaled LS Stark resonances (``ionisation_hfs``) gives the bound
    hyperfine Stark map's levels (``stark_hfs``, pure LS) where nothing ionises: 5s20s 3S1 F = 9/2, M_F = 1/2,
    the state and its F = 7/2, 11/2 neighbours, at 0 and 50 V/cm (the singlet 5s20s F = 9/2 pushes the state by
    ~0.6 GHz: it must be in the resonance basis)."""
    from qali.physics.rydberg_stark import ionisation_hfs as ih
    from qali.physics.rydberg_stark.stark import AU_FIELD_V_CM, HARTREE_GHZ
    hs = ih.build(sr, "87Sr", 20, 0, 1, 1, 9, 1, 18, 22, 2)
    ctx = sh.context(sr, "87Sr", 20, 0, 1, 1, 9, 18, 22, 2, 3.0, mixing=False)
    b = sh.basis_at(ctx, 1)
    for f in (0.0, 50.0):
        e, g, c = ih.solve_field(hs, f, 30.0 / HARTREE_GHZ, [24] * len(hs.sectors))
        k = int(np.argmax(c))
        H = np.diag(b.E0_ghz) + f / AU_FIELD_V_CM * HARTREE_GHZ * b.Z_au
        w, v = np.linalg.eigh(H)
        kb = int(np.argmax(v[b.target] ** 2))
        assert c[k] > 0.9 and g[k] < 1e-6
        assert e[k] == pytest.approx(w[kb], abs=2e-3)                      # GHz
        near_m = np.sort(e[np.abs(e - e[k]) < 8.0])
        near_b = np.sort(w[np.abs(w - w[kb]) < 8.0])
        assert len(near_m) == len(near_b) and np.abs(near_m - near_b).max() < 2e-3


def test_hfs_ionisation_without_the_hyperfine_term_is_the_even_isotopes(sr):
    """a_s = 0: the stretched 5s30s 3S1 F = 11/2, M_F = 11/2 state is |M_J = 1>|M_I = 9/2>, so near its ionisation
    field its resonance (position and width) is the even isotope's M_J = 1 one."""
    from qali.physics.rydberg_stark import ionisation_hfs as ih
    from qali.physics.rydberg_stark.ionisation import CORE_ALPHA_D, LSEnergies, build_system, resonance_map
    from qali.physics.rydberg_stark.stark import HARTREE_GHZ
    hs = ih.build(sr, "87Sr", 30, 0, 1, 1, 11, 11, 28, 32, 2)
    hs.a_au = 0.0
    hs._V.clear()
    ih._target(hs)
    f, W = 820.0, 60.0          # width 0.37 GHz; at 700 V/cm it is a numerical floor (0 to 0.6 kHz by platform)
    e, g, c = ih.solve_field(hs, f, W / HARTREE_GHZ, [24] * len(hs.sectors))
    sy = build_system(LSEnergies(sr, 1, CORE_ALPHA_D["Sr"]), "Sr", 30, 0, 2, 2, 28, 32, 2, spin2=2)
    m = resonance_map(sy, [f], W)
    k, k2 = int(np.argmax(c)), int(np.nanargmax(m.character[0]))
    assert e[k] == pytest.approx(m.energies_ghz[0, k2], abs=3e-6)        # GHz: ARPACK's digits (~1e-7)
    assert g[k] == pytest.approx(m.widths_ghz[0, k2], rel=1e-3, abs=1e-6)   # GHz
    assert c[k] == pytest.approx(m.character[0, k2], abs=1e-4)


def test_stage_writes_hyperfine_ionisation(tmp_path):
    from qali.pipelines import stark
    rc = stark.main(["Sr", "--state", "20s 3S1", "--isotope", "87", "--F", "9/2", "--l-max", "2", "--n-range", "1",
                     "--points", "3", "--ionisation", "--workers", "1", "--data-dir", str(tmp_path / "d"),
                     "--output-dir", str(tmp_path / "p")])
    assert rc == 0
    d = json.loads((tmp_path / "d" / "Sr_stark.json").read_text(encoding="utf-8"))
    ion = d["ionisation"]
    assert ion["sectors"] > 4 and "hyperfine term" in ion["method"] and len(ion["state_rate_MHz"]) == 3
    assert d["widths_ghz"] is not None and d["hyperfine"]["isotope"] == "87Sr"


# ---------------------------------------------------------------- crossed fields, and B with ionisation

def test_crossed_b_spectrum_is_rotation_invariant_and_parallel_is_the_zeeman_block(sr):
    """Every M_F in the basis: at zero electric field the spectrum does not depend on B's direction, and at 0°
    the chosen M_F block is ``zeeman_basis``."""
    base, ctx = sh.build_basis(sr, "87Sr", 30, 0, 1, 1, 9, 9, 29, 31, 2)
    par = sh.zeeman_basis(ctx, base, 50.0, sr.r_cm)
    c0 = sh.crossed_basis(ctx, base, 50.0, 0.0, 15, sr.r_cm)
    sel = c0.m2s == 9
    assert np.abs(c0.h0()[np.ix_(sel, sel)] - par.h0()).max() < 1e-12
    w0 = np.linalg.eigvalsh(c0.h0())
    for ang in (60.0, 135.0):
        c = sh.crossed_basis(ctx, base, 50.0, ang, 15, sr.r_cm)
        assert np.abs(np.linalg.eigvalsh(c.h0()) - w0).max() < 1e-9               # GHz
        tv = c.tvec()
        assert tv @ c.h0() @ tv == pytest.approx(par.h0()[par.target, par.target], abs=1e-9)


def test_crossed_e_and_b_without_hyperfine_are_the_even_isotopes_times_the_nuclear_spin(sr):
    """a_s = 0, E and B at 60°: the spectrum is the even isotope's crossed-field map (every M_J) plus
    -g_I μ_N B M_I for each M_I (the nuclear spin along B)."""
    from dataclasses import replace

    from qali.physics.rydberg_stark import stark_two as st
    from qali.physics.rydberg_stark.stark import AU_FIELD_V_CM, HARTREE_GHZ
    from qali.physics.rydberg_stark.zeeman import zeeman_basis
    _, ctx = sh.build_basis(sr, "87Sr", 30, 0, 1, 1, 9, 9, 29, 31, 2)
    ctx0 = replace(ctx, a_MHz=0.0)
    B, ang, F = 50.0, 60.0, 3.0
    c = sh.crossed_basis(ctx0, sh.basis_at(ctx0, 9), B, ang, 15, sr.r_cm)
    zg = HARTREE_GHZ / AU_FIELD_V_CM
    w = np.linalg.eigvalsh(c.h0() + F * zg * c.Z_au)
    b2 = st.build_basis(sr, 30, 0, 1, 1, 0, 29, 31, 2, r_in=1.0, mixing=True, r2=True)
    e = zeeman_basis(b2, 2, B, ang, 6, sr.r_cm)
    we = np.linalg.eigvalsh(e.h0() + F * zg * e.Z_au)
    nuc = -(sh.NUCLEAR_MU["87Sr"] / 4.5) * sh.MU_N_GHZ_PER_G * B
    ref = np.sort(np.concatenate([we + nuc * mi / 2 for mi in range(-9, 10, 2)]))
    assert np.abs(np.sort(w) - ref).max() < 1e-9


def test_hfs_resonances_in_b_match_the_bound_hyperfine_zeeman_map(sr):
    """B = 300 G along the field: the resonances (sectors with the Zeeman and diamagnetic terms on the mesh and the
    nuclear term per M_I) give the bound map's levels near 5s20s 3S1 F = 9/2, M_F = 1/2, and its Stark shift."""
    from qali.physics.rydberg_stark import ionisation_hfs as ih
    from qali.physics.rydberg_stark.stark import AU_FIELD_V_CM, HARTREE_GHZ
    hs = ih.build(sr, "87Sr", 20, 0, 1, 1, 9, 1, 18, 22, 2, B_gauss=300.0)
    ctx = sh.context(sr, "87Sr", 20, 0, 1, 1, 9, 18, 22, 2, 3.0, mixing=False)
    b = sh.zeeman_basis(ctx, sh.basis_at(ctx, 1), 300.0, sr.r_cm)
    shift = []
    for f in (0.0, 50.0):
        e, g, c = ih.solve_field(hs, f, 30.0 / HARTREE_GHZ, [24] * len(hs.sectors))
        k = int(np.argmax(c))
        w, v = np.linalg.eigh(b.h0() + f / AU_FIELD_V_CM * HARTREE_GHZ * b.Z_au)
        kb = int(np.argmax((b.tvec() @ v) ** 2))
        near_m = np.sort(e[np.abs(e - e[k]) < 8.0]) - e[k]
        near_b = np.sort(w[np.abs(w - w[kb]) < 8.0]) - w[kb]
        assert c[k] > 0.99 and len(near_m) == len(near_b) and np.abs(near_m - near_b).max() < 1e-4
        shift.append((e[k], w[kb]))
    assert shift[1][0] - shift[0][0] == pytest.approx(shift[1][1] - shift[0][1], abs=2e-4)   # -68.9 MHz


def test_stage_crossed_fields_and_b_with_ionisation_for_an_odd_isotope(tmp_path):
    from qali.pipelines import stark
    assert stark.main(["Sr", "--state", "30s 3S1", "--isotope", "87", "--F", "11/2", "--mj", "11/2", "--l-max", "1",
                       "--n-range", "1", "--points", "3", "--b-field", "100", "--b-angle", "90", "--m-max", "13/2",
                       "--data-dir", str(tmp_path / "d"), "--output-dir", str(tmp_path / "p")]) == 0
    d = json.loads((tmp_path / "d" / "Sr_stark.json").read_text(encoding="utf-8"))
    assert d["magnetic"]["crossed"] and d["magnetic"]["m_max"] == 6.5
    assert stark.main(["Sr", "--state", "20s 3S1", "--isotope", "87", "--F", "9/2", "--l-max", "1", "--n-range", "1",
                       "--points", "2", "--ionisation", "--workers", "1", "--b-field", "200",
                       "--data-dir", str(tmp_path / "d2"), "--output-dir", str(tmp_path / "p2")]) == 0
    d = json.loads((tmp_path / "d2" / "Sr_stark.json").read_text(encoding="utf-8"))
    assert d["ionisation"]["B_gauss"] == 200.0
    # the map starts from the field-free level, as the bound map: at F = 0 the state sits at its Zeeman shift
    assert d["followed_ghz"][0] == pytest.approx(d["magnetic"]["zeeman_shift_ghz"], abs=1e-4)


def test_mixed_hfs_resonances_match_the_bound_mixed_hyperfine_map(sr):
    """MQDT-mixed sectors (both spins per M_J, every level with its amplitudes): 5s20d 1D2 F = 9/2, M_F = 1/2.
    Its hyperfine neighbours (F = 5/2 .. 13/2, the ion's a_s I·s1 through the mixed 3D2 share) and its Stark
    shift at 30 V/cm are the bound mixed map's (stark_hfs, mixing on)."""
    from qali.physics.rydberg_stark import ionisation_hfs as ih
    from qali.physics.rydberg_stark.stark import AU_FIELD_V_CM, HARTREE_GHZ
    hs = ih.build(sr, "87Sr", 20, 2, 0, 2, 9, 1, 18, 22, 3, mixing=True)
    ctx = sh.context(sr, "87Sr", 20, 2, 0, 2, 9, 15, 25, 3, 3.0, mixing=True)
    b = sh.basis_at(ctx, 1)
    for f in (0.0, 30.0):
        e, g, c = ih.solve_field(hs, f, 30.0 / HARTREE_GHZ, [24] * len(hs.sectors))
        k = int(np.argmax(c))
        w, v = np.linalg.eigh(np.diag(b.E0_ghz) + f / AU_FIELD_V_CM * HARTREE_GHZ * b.Z_au)
        kb = int(np.argmax(v[b.target] ** 2))
        near_m = np.sort(e[np.abs(e - e[k]) < 3.0])
        near_b = np.sort(w[np.abs(w - w[kb]) < 3.0])
        assert c[k] > 0.98 and len(near_m) == len(near_b) == 5
        assert np.abs(near_m - near_b).max() < 0.015                       # GHz: 11 MHz of ~2 GHz
        assert e[k] == pytest.approx(w[kb], abs=1e-3)                      # -294.3 vs -294.1 MHz at 30 V/cm


def test_pair_map_in_worker_processes_is_the_same(tmp_path):
    from qali.pipelines import pair
    out = []
    for w in ("1", "2"):
        assert pair.main(["Sr", "--state", "30s 1S0", "--isotope", "87", "--mj", "9/2", "--n-range", "2", "--l-max", "1",
                          "--points", "6", "--workers", w, "--data-dir", str(tmp_path / w), "--output-dir",
                          str(tmp_path / ("p" + w))]) == 0
        out.append(json.loads((tmp_path / w / "Sr_pair.json").read_text(encoding="utf-8")))
    assert out[0]["energies_ghz"] == out[1]["energies_ghz"]
