"""Magnetic fields for two-electron (LS) Rydberg states: the Zeeman and diamagnetic terms of
``stark_two``, checked against an uncoupled |L M_L>|S M_S> calculation and by rotational invariance."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from qali.physics.atomic_structure.angular import threej2
from qali.physics.rydberg_stark import stark_two as T
from qali.physics.rydberg_stark import zeeman as zm
from qali.physics.rydberg_stark.forster import F_UNIT

R_CM = 109736.631
DEF = {0: 3.37, 1: 2.88, 2: 2.66, 3: 0.12}
FS = 0.004            # cm-1 per unit J: a made-up fine structure, so the field mixes J


def _levels(S=1):
    out = []
    for n in (29, 30, 31):
        for L in range(4):
            ns = n - DEF[L]
            for J in range(abs(L - S), L + S + 1):
                b = R_CM / ns ** 2 - FS * J
                out.append(T.LSLevel(n, L, S, J, f"{n}{L} {J}", ns, b, "test"))
    return out


def _cg(L, ML2, S, MS2, J2, M2):
    """<L M_L S M_S|J M> straight from the 3j symbol (doubled projections)."""
    ph = -1.0 if ((2 * L - 2 * S + M2) // 2) % 2 else 1.0
    return ph * math.sqrt(J2 + 1) * threej2(2 * L, 2 * S, J2, ML2, MS2, -M2)


def _uncoupled_spectrum(levels, R, M, F, B, gs=zm.G_S):
    S = levels[0].S
    nl = sorted({(lv.n, lv.l) for lv in levels})
    rowR = {(lv.n, lv.l): i for i, lv in enumerate(levels)}         # any J: one n* per (n, L)
    st = [(n, L, ML, M - ML) for n, L in nl for ML in range(-L, L + 1) if abs(M - ML) <= S]
    N = len(st)
    H = np.zeros((N, N))
    for a, (n, L, ML, MS) in enumerate(st):
        for b, (n2, L2, ML2, MS2) in enumerate(st):
            if (n, L) == (n2, L2):                                   # H0: Σ_J E_J |J M><J M|
                for lv in levels:
                    if (lv.n, lv.l) == (n, L) and lv.J >= abs(M):
                        H[a, b] += (-lv.binding_cm * 29.9792458) * _cg(L, 2 * ML, S, 2 * MS, 2 * lv.J, 2 * M) \
                            * _cg(L, 2 * ML2, S, 2 * MS2, 2 * lv.J, 2 * M)
                if a == b:
                    H[a, b] += zm.MU_B_GHZ_PER_G * B * (ML + gs * MS)
            elif abs(L - L2) == 1 and MS == MS2 and ML == ML2:            # z acts on L only
                ang = (-1.0 if (L - ML) % 2 else 1.0) * threej2(2 * L, 2, 2 * L2, -2 * ML, 0, 2 * ML2) \
                    * T.reduced_c1_l(L, L2)
                H[a, b] += F * F_UNIT * ang * R[rowR[(n, L)], rowR[(n2, L2)]]
    return np.sort(np.linalg.eigvalsh(H))


@pytest.mark.parametrize("S,M", [(1, 1), (1, 0), (0, 1)])
def test_e_and_b_together_match_the_uncoupled_calculation(S, M):
    levels = [lv for lv in _levels(S) if lv.J >= abs(M)]
    R = T.radial_matrix(levels)
    F, B = 2.0, 150.0
    m2s = np.full(len(levels), 2 * M)
    H = (np.diag([-lv.binding_cm * 29.9792458 for lv in levels]) + F * F_UNIT * T.z_matrix(levels, R, M)
         + zm.MU_B_GHZ_PER_G * B * zm.magnetic_matrix(levels, m2s, 1.0, 0.0, 1.0))
    ours = np.sort(np.linalg.eigvalsh(H))
    ref = _uncoupled_spectrum(levels, R, M, F, B)
    assert ours.shape == ref.shape and np.allclose(ours, ref, atol=1e-7)


def test_lande_factors_and_mixed_level_g():
    lv = [T.LSLevel(30, 1, 1, 1, "3P1", 27.0, 150.0, "t"), T.LSLevel(30, 2, 0, 2, "1D2", 27.6, 140.0, "t")]
    for x, g in zip(lv, (1.5, 1.0)):
        m = zm.magnetic_matrix([x], np.array([2]), 1.0, 0.0, 1.0, 2.0)
        assert m[0, 0] == pytest.approx(g, rel=1e-12)
    mixed = T.LSLevel(16, 2, 1, 2, "mixed", 13.7, 400.0, "t", ((0, 0.54), (1, 0.79)), 1.117)
    assert zm.magnetic_matrix([mixed], np.array([4]), 1.0, 0.0, 1.0)[0, 0] == pytest.approx(2 * 1.117)


def test_b_along_x_equals_b_along_z_at_zero_field():
    """Rotational invariance: at F = 0 the spectrum of every M together is the same for B along z, at 60° and x
    (paramagnetic and diamagnetic terms, crossed-field code path)."""
    levels = _levels(1)
    R, R2 = T.radial_matrices(levels, r2=True)
    states = [(i, 2 * Mq) for Mq in range(-4, 5) for i, lv in enumerate(levels) if lv.J >= abs(Mq)]
    lv = [levels[i] for i, _ in states]
    m2s = np.array([m for _, m in states])
    E = np.diag([-x.binding_cm * 29.9792458 for x in lv])
    R2s = R2[np.ix_([i for i, _ in states], [i for i, _ in states])]
    B = 3000.0
    spec = []
    for beta in (0.0, math.pi / 3, math.pi / 2):          # 60°: the q = ±1 terms of the rank-2 part
        H = (E + zm.MU_B_GHZ_PER_G * B * zm.magnetic_matrix(lv, m2s, math.cos(beta), math.sin(beta), 1.0)
             + zm._dia_ghz(B) * zm.diamagnetic_matrix(lv, m2s, R2s, beta))
        spec.append(np.sort(np.linalg.eigvalsh(H)))
    assert np.allclose(spec[0], spec[1], atol=1e-6) and np.allclose(spec[0], spec[2], atol=1e-6)


@pytest.fixture(scope="module")
def sr():
    from qali.core.paths import reference_path
    from qali.physics.rydberg_two import TwoElectronSeries
    from qali.pipelines.cimbpt import neutral_levels
    return TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels"))))


def test_sr_zeeman_shifts(sr):
    """5s30p at 200 G, M_J = 1, no diamagnetic term: 1P1 moves g_J μ_B B (as ARC's StarkMap with Bz);
    3P1 is pushed down by 3P2 (1528 MHz above, coupled by 140 MHz), 407.44 MHz instead of ARC's
    diagonal-only 420.21 MHz, as a two-level 3P1/3P2 model gives."""
    B = 200.0
    out = {}
    for S in (0, 1):
        base = T.build_basis(sr, 30, 1, S, 1, 0, 28, 32, 31)
        zb = zm.zeeman_basis(base, 2, B, 0.0, None, sr.r_cm)
        w, v = np.linalg.eigh(zb.h0())
        out[S] = w[int(np.argmax(v[zb.target] ** 2))] * 1e3
    assert out[0] == pytest.approx(zm.MU_B_GHZ_PER_G * B * 1e3, rel=1e-4)
    assert out[1] == pytest.approx(407.44, abs=0.05)


def test_stark_stage_with_b_for_sr(tmp_path):
    from qali.pipelines import stark
    d, o = tmp_path / "data", tmp_path / "plots"
    assert stark.main(["Sr", "--state", "30p 1P1", "--mj", "1", "--points", "8", "--n-range", "1",
                       "--b-field", "100", "--data-dir", str(d), "--output-dir", str(o)]) == 0
    doc = json.loads((d / "Sr_stark.json").read_text(encoding="utf-8"))
    mag = doc["magnetic"]
    assert mag and mag["B_gauss"] == 100.0
    with pytest.raises(SystemExit):
        stark.main(["Sr", "--state", "30p 1P1", "--ionisation", "--b-field", "10", "--b-angle", "90",
                    "--data-dir", str(d)])                             # ionisation: B along the field only


def test_pair_stage_in_fields_for_sr(tmp_path):
    """Field-dressed Sr pair potentials and a Förster map run, with M_J labels; a weak field barely moves C6."""
    from qali.pipelines import pair
    d, o = tmp_path / "data", tmp_path / "plots"
    args = ["Sr", "--state", "35s 3S1", "--mj", "1", "--points", "6", "--n-range", "1", "--l-max", "3",
            "--data-dir", str(d), "--output-dir", str(o)]
    assert pair.main(args) == 0
    zero = json.loads((d / "Sr_pair.json").read_text(encoding="utf-8"))["c6"]["chosen"]
    assert pair.main(args + ["--field", "0.2", "--b-field", "10", "--dress-l-max", "3", "--forster-max", "1",
                             "--forster-points", "6"]) == 0
    doc = json.loads((d / "Sr_pair.json").read_text(encoding="utf-8"))
    assert doc["field_V_cm"] == 0.2 and doc["b_gauss"] == 10.0 and doc["forster"] is not None
    assert doc["dressing"]["character"][0] > 0.99
    assert doc["c6"]["chosen"] == pytest.approx(zero, rel=0.02)
    assert all(not lab.endswith("/2") for lab in doc["c6"]["manifold"][0].split(", "))
