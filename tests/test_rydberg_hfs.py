"""Hyperfine structure of odd-isotope Rydberg states (``qali.physics.rydberg_hfs``) against measurements:
87Sr 5sns (Ding et al., PRA 98, 042505 (2018)), 87Sr 5snd 1D2 (Güdde et al., PRA 47, 4725 (1993)) and
43Ca 4snp 1P1, 4snf 1F3 (Müller et al., EPJ D 12, 33 (2000))."""
from __future__ import annotations

import numpy as np
import pytest

from qali.core.paths import reference_path
from qali.physics import rydberg_hfs as H
from qali.physics.rydberg_two import TwoElectronSeries
from qali.pipelines.cimbpt import neutral_levels


@pytest.fixture(scope="module")
def series():
    d = str(reference_path("NIST Levels"))
    return {el: TwoElectronSeries(el, neutral_levels(el, d, unnumbered=True)) for el in ("Sr", "Ca")}


def _state(levels, states, n, term, F2):
    """The F state with the most weight on level (n, term)."""
    tgt = next(i for i, b in enumerate(levels) if b.n == n and b.term == term)
    st = max((s for s in states if s.F2 == F2), key=lambda s: s.weights[tgt])
    return st, levels[tgt]


def _brute(l, I2, E, a):
    """Eigenvalues of Σ E_SJ P_SJ + a I·s1 in the product space s1 ⊗ s2 ⊗ l ⊗ I, at the lowest |M_F|."""
    def jm(j2):
        m = np.arange(j2, -j2 - 1, -2) / 2
        j = j2 / 2
        jp = np.zeros((len(m), len(m)))
        for k in range(1, len(m)):
            jp[k - 1, k] = np.sqrt(j * (j + 1) - m[k] * (m[k] + 1))
        return [(jp + jp.T) / 2, (jp - jp.T) / 2j, np.diag(m)]
    dims, ops = [2, 2, 2 * l + 1, I2 + 1], [jm(1), jm(1), jm(2 * l), jm(I2)]

    def emb(k, c):
        out = np.array([[1.0 + 0j]])
        for q, d in enumerate(dims):
            out = np.kron(out, ops[q][c] if q == k else np.eye(d))
        return out
    s1, s2, L, I = ([emb(k, c) for c in range(3)] for k in range(4))
    S = [s1[c] + s2[c] for c in range(3)]
    J = [S[c] + L[c] for c in range(3)]
    S2, J2 = sum(x @ x for x in S), sum(x @ x for x in J)
    D = S2.shape[0]
    Hm = np.zeros((D, D), complex)
    for (Sv, Jv), e in E.items():
        P = np.eye(D, dtype=complex)
        for s_ in (0, 1):
            if s_ != Sv:
                P = P @ (S2 - s_ * (s_ + 1) * np.eye(D)) / (Sv * (Sv + 1) - s_ * (s_ + 1))
        for j_ in range(abs(l - 1), l + 2):
            if j_ != Jv:
                P = P @ (J2 - j_ * (j_ + 1) * np.eye(D)) / (Jv * (Jv + 1) - j_ * (j_ + 1))
        Hm += e * P
    Hm += a * sum(I[c] @ s1[c] for c in range(3))
    Fz = J[2] + I[2]
    sel = np.where(np.abs(np.diag(Fz).real - (I2 % 2) / 2) < 1e-9)[0]
    return np.sort(np.linalg.eigvalsh(Hm[np.ix_(sel, sel)]))


@pytest.mark.parametrize("l,I2", [(0, 9), (1, 7), (2, 3), (3, 5)])
def test_angular_factors_match_the_product_space(l, I2):
    """<S l J, I; F| I·s1 |S' l J', I; F> (Racah algebra) gives the same spectrum as the operator built in the
    uncoupled product space, with random fine-structure energies (so every off-diagonal sign matters)."""
    rng = np.random.default_rng(l * 10 + I2)
    E = {(S, J): rng.normal() * 3 for S in (0, 1) for J in range(abs(l - S), l + S + 1)}
    a = rng.normal()
    ours = []
    keys = list(E)
    for F2 in range(I2 % 2, 2 * (l + 1) + I2 + 1, 2):
        idx = [k for k, (S, J) in enumerate(keys) if abs(2 * J - I2) <= F2 <= 2 * J + I2]
        if not idx:
            continue
        Hm = np.diag([E[keys[k]] for k in idx])
        for p, i in enumerate(idx):
            for q, j in enumerate(idx):
                Hm[p, q] += a * H.angular(keys[i][0], l, keys[i][1], keys[j][0], keys[j][1], I2, F2)
        ours += list(np.linalg.eigvalsh(Hm))
    assert np.allclose(np.sort(ours), _brute(l, I2, E, a), atol=1e-10)


def test_sr87_ns_splittings_match_ding(series):
    """Ding et al. table I: 5sns 1S0 F = 9/2 and 3S1 F = 9/2 against 3S1 F = 11/2 of the same n (GHz); at n = 98
    the neighbouring n matter (a single-n model gives 0.445 for 0.463)."""
    sr = series["Sr"]
    for n, term, exp, tol in ((40, "1S0", 16.35, 0.12), (50, "3S1", 1.88, 0.05), (72, "3S1", 0.99, 0.05),
                              (98, "1S0", 5.325, 0.01), (98, "3S1", 0.46302, 0.003)):
        lv, st = H.hfs_states(sr, 0, n - 4, n + 4, "87Sr")
        ref, _ = _state(lv, st, n, "3S1", 11)
        s, _ = _state(lv, st, n, term, 9)
        assert (s.energy_cm - ref.energy_cm) * H.CM_MHZ / 1e3 == pytest.approx(exp, abs=tol), (n, term)


def test_sr87_1d2_hyperfine_constant_matches_guedde(series):
    """Güdde et al. table IV: A of 87Sr 5snd 1D2 from the Casimir formula fitted to the F components; it changes
    sign at the n = 15/16 series crossing.  Within 5 MHz from n = 13 (n = 11-12 are off: the J = 2 model's
    mixing is least certain there)."""
    measured = {13: -82.605, 14: -125.217, 15: -194.02, 16: 157.248, 17: 139.542, 18: 115.29, 20: 91.067,
                25: 67.954}
    I, J = 4.5, 2
    for n, A_exp in measured.items():
        lv, st = H.hfs_states(series["Sr"], 2, n - 4, n + 4, "87Sr")
        Fs = [F2 / 2 for F2 in range(5, 14, 2)]
        E = []
        for F in Fs:
            s, b = _state(lv, st, n, "1D2", int(2 * F))
            E.append((s.energy_cm - b.energy_cm) * H.CM_MHZ)
        K = np.array([F * (F + 1) - J * (J + 1) - I * (I + 1) for F in Fs])
        M = np.column_stack([K / 2, (1.5 * K * (K + 1) - 2 * I * (I + 1) * J * (J + 1))
                             / (2 * I * (2 * I - 1) * 2 * J * (2 * J - 1)), np.ones_like(K)])
        A = np.linalg.lstsq(M, np.array(E), rcond=None)[0][0]
        assert A == pytest.approx(A_exp, abs=5.0), n


def test_ca43_1p1_hyperfine_constant_and_shift_match_mueller(series):
    """Müller et al. table 1: A(43Ca 4snp 1P1) = 11.3-13.6 MHz for n = 15-25 (0 in pure LS: the singlet-triplet
    angle ST_ANGLE gives it), and the centre of gravity moves up by 11 MHz at n = 15 to 59 at n = 25 (text)."""
    I, J = 3.5, 1
    for n, A_exp, cg_exp in ((15, 11.3, 11.0), (20, 13.0, None), (25, 13.6, 59.0)):
        lv, st = H.hfs_states(series["Ca"], 1, n - 4, n + 4, "43Ca")
        Fs = [2.5, 3.5, 4.5]
        E = []
        for F in Fs:
            s, b = _state(lv, st, n, "1P1", int(2 * F))
            E.append((s.energy_cm - b.energy_cm) * H.CM_MHZ)
        K = np.array([F * (F + 1) - J * (J + 1) - I * (I + 1) for F in Fs])
        (A, cg), *_ = np.linalg.lstsq(np.column_stack([K / 2, np.ones_like(K)]), np.array(E), rcond=None)
        assert A == pytest.approx(A_exp, abs=1.5), n
        if cg_exp is not None:
            assert cg == pytest.approx(cg_exp, abs=5.0), n


def test_ca43_1f3_anomalous_shift_follows_mueller(series):
    """Müller et al. table 2: the 43Ca 1F3 F = 13/2 level moves up with n by hyperfine-induced mixing with the
    3F levels (its apparent isotope shift grows by 1.4 GHz from n = 13 to 35, on the way to -a_s(2I+1)/2 =
    3.2 GHz).  The change from n = 13 within 25 MHz (the normal isotope shift drifts by ~12 MHz)."""
    lis = {13: 1401.5, 16: 1570.9, 18: 1730.5, 20: 1917.0, 25: 2367.4, 30: 2664.4, 35: 2834.1}
    shift = {}
    for n in lis:
        lv, st = H.hfs_states(series["Ca"], 3, n - 4, n + 4, "43Ca")
        s, b = _state(lv, st, n, "1F3", 13)
        shift[n] = (s.energy_cm - b.energy_cm) * H.CM_MHZ
    for n in lis:
        assert shift[n] - shift[13] == pytest.approx(lis[n] - lis[13], abs=25.0), n


def test_overlap_and_ion_constants():
    assert H.overlap(30.2, 30.2) == 1.0
    assert H.overlap(40.0, 39.9) == pytest.approx(0.984, abs=0.002)     # Ding: ~0.98 for 1S0/3S1 of one n
    assert abs(H.overlap(40.0, 39.0)) < 0.02 and abs(H.overlap(40.3, 39.0)) < 0.25
    assert set(H.isotopes_of("Ba")) == {"135Ba", "137Ba"} and H.ION_HFS["43Ca"][1:3] == (7, -806.40207160)
    assert H.ION_HFS["25Mg"][2] * 3 == pytest.approx(-1788.76275285, abs=1e-6)  # ΔW = 3|A|, Brewer et al.


def test_stage_writes_the_hyperfine_block(series):
    from qali.pipelines import rydberg_two as P
    with pytest.raises(ValueError, match="40Ca"):
        P.isotope_name("Ca", 40)
    assert P.isotope_name("Sr", None) is None
    doc = P.payload(dict(species_id="Ca", symbol="Ca", label="Ca", kind="neutral", charge=0),
                    neutral_levels("Ca", str(reference_path("NIST Levels"))), 14, isotope="43Ca")
    hf = doc["hyperfine"]
    assert hf["isotope"] == "43Ca" and hf["I"] == 3.5 and hf["n_min"] == 10
    rows = [r for r in hf["states"] if r["n"] == 13 and r["term"] == "1F3"]
    assert rows and {r["F"] for r in rows} <= {0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5} and 6.5 in {r["F"] for r in rows}
    assert all(10 <= r["n"] <= 14 for r in hf["states"])


def test_figure_view_draws_the_hyperfine_states(tmp_path):
    """Figures tab, Quantum defects, View: Hyperfine shifts: one panel per l from the Rydberg stage's block; a
    clear error when the stage ran for the even isotope."""
    import json

    from qali.figures import recipe as R
    from qali.figures import templates
    from qali.pipelines import rydberg_two as P
    sp = dict(species_id="Ca", symbol="Ca", label="Ca", kind="neutral", charge=0)
    nist = neutral_levels("Ca", str(reference_path("NIST Levels")))
    (tmp_path / "Ca_rydberg.json").write_text(json.dumps(P.payload(sp, nist, 13, isotope="43Ca")))
    r = R.new_recipe("quantum_defects", "Ca")
    r["params"].update(view="hyperfine", l=["p", "f"])
    spec = R.resolve(r, str(tmp_path))
    assert len(spec.panels) == 2 and spec.table and spec.table[0][:3] == ["level", "n", "F"]
    (tmp_path / "Ca_rydberg.json").write_text(json.dumps(P.payload(sp, nist, 13)))
    with pytest.raises(templates.TemplateError, match="odd isotope"):
        R.resolve(r, str(tmp_path))
