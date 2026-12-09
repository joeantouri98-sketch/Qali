"""The Sr J = 2 MQDT model (Vaillant et al.'s form, refitted to the 87Sr hyperfine mixing): energies, mixing, g_J."""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

from qali.core.paths import reference_path
from qali.physics.mqdt import SR_J2_EVEN as M
from qali.physics.mqdt import SR_J2_EVEN_VJP as VJP
from qali.pipelines.cimbpt import neutral_levels


@pytest.fixture(scope="module")
def roots():
    return M.levels(44100.0, M.ionization_cm - M.rydberg_cm / 19.5 ** 2)


def test_recoupling_is_orthogonal():
    assert np.allclose(M.ls_from_jj @ M.ls_from_jj.T, np.eye(6))


def test_reproduces_nist_5snd_levels(roots):
    nist = neutral_levels("Sr", str(reference_path("NIST Levels")))
    diffs = {}
    for lab, e in nist.items():
        m = re.fullmatch(r"5s(\d+)d ([13]D2)", lab)
        if m and 11 <= int(m.group(1)) <= 19:
            diffs[lab] = min(abs(np.array(roots) - e))
    assert len(diffs) == 18
    assert max(diffs.values()) < 0.1 and np.median(list(diffs.values())) < 0.03       # cm-1 (addendum: 0.23, 0.008)


def test_perturber_and_singlet_triplet_swap(roots):
    st = [M.state(e) for e in roots]
    pert = [s for s in st if s.fractions["4dnd 3P2"] > 0.5]
    assert len(pert) == 1 and pert[0].energy_cm == pytest.approx(44729.627, abs=0.02)   # 4d² 3P2, NIST 44729.627
    # n = 15: the lower level is mostly singlet; n = 16 (ν ≈ 13.7): the lower level is mostly triplet
    s15 = min((s for s in st if 45250 < s.energy_cm < 45300), key=lambda s: s.energy_cm)
    s16 = min((s for s in st if 45340 < s.energy_cm < 45370), key=lambda s: s.energy_cm)
    assert s15.main == "1D2" and s16.main == "3D2"
    assert 1.04 < s15.g_J < 1.08 and 1.10 < s16.g_J < 1.13          # figure 8 of the paper
    assert all(s.residual < 1e-9 for s in st)


def _theta(model, nu_lo, nu_hi):
    E = model.levels(model.ionization_cm - model.rydberg_cm / nu_lo ** 2, model.ionization_cm - model.rydberg_cm / nu_hi ** 2)
    a, b = (model.state(e) for e in E)
    singlet, triplet = (a, b) if a.main == "1D2" else (b, a)
    return math.atan2(singlet.ls[1], singlet.ls[0]), singlet, triplet


def test_high_n_mixing_follows_the_hyperfine_data():
    """Ding et al. 2018: θ -> -0.14 at n = 30-100 (87Sr hyperfine); the addendum's energy-only fit gave 0.03."""
    th, singlet, triplet = _theta(M, 47.2, 47.8)
    assert 0.12 < abs(th) < 0.15
    assert triplet.ls[0] == pytest.approx(-singlet.ls[1], abs=2e-3)     # the two states rotate together
    assert 0.03 < abs(_theta(VJP, 47.2, 47.8)[0]) < 0.04


@pytest.mark.parametrize("n,z2", [(11, -0.0651), (13, -0.2024), (14, -0.3111), (17, 0.44), (18, 0.3361),
                                  (20, 0.2426), (25, 0.1753)])
def test_mixing_matches_guedde_hyperfine_fit(n, z2):
    """Güdde, Klinkmüller, West & Matthias, PRA 47, 4725 (1993), table III(b): z2 of the 5snd 1D2 states."""
    nist = neutral_levels("Sr", str(reference_path("NIST Levels")))
    from qali.physics.rydberg_two import TwoElectronSeries
    ser = TwoElectronSeries("Sr", nist)
    e = nist.get(f"5s{n}d 1D2") or ser.level(n, 2, "1D2").energy_cm
    st = M.state(min(M.levels(e - 0.5, e + 0.5), key=lambda x: abs(x - e)))
    assert st.main == "1D2" and st.ls[1] == pytest.approx(z2, abs=0.06)


def test_series_fills_3d2_gap_and_stage_writes_compositions():
    from qali.physics.rydberg_two import TwoElectronSeries
    from qali.pipelines.rydberg_two import payload
    nist = neutral_levels("Sr", str(reference_path("NIST Levels")))
    ser = TwoElectronSeries("Sr", nist)
    lv = ser.level(24, 2, "3D2")                         # below the 3D2 fit (n >= 28), not in NIST
    assert lv is not None and lv.source == "MQDT"
    fit, mq = ser.level(28, 2, "3D2"), ser._mqdt_level(28, "3D2")
    assert abs(fit.energy_cm - mq.energy_cm) < 0.01      # the model meets the measured fit
    doc = payload(dict(species_id="Sr", symbol="Sr", label="Sr", kind="atom", charge=0), nist, 40)
    j2 = next(m for m in doc["mqdt"]["models"] if "1D2" in m["terms"])
    rows = j2["states"]
    assert j2["channels"][:2] == ["5snd 1D2", "5snd 3D2"] and len(doc["mqdt"]["models"]) == 10
    assert all(abs(sum(a * a for a in r["amplitudes"].values()) - 1) < 1e-4 for r in rows)
    assert sum(r["nist_diff_cm"] is not None for r in rows) >= 20        # n = 11-20 (the model starts at n = 11)


@pytest.fixture(scope="module")
def ser():
    from qali.physics.rydberg_two import TwoElectronSeries
    return TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels"))))


def test_mixed_levels_couple_across_spin(ser):
    from qali.physics.rydberg_stark import stark_two as T
    lv, _ = T.ls_levels(ser, (0, 1), 15, 17, 3, mixing=True)
    d16 = next(x for x in lv if (x.n, x.l, x.J, x.S) == (16, 2, 2, 1))       # 38 % singlet near the swap
    a1, a3 = d16.comps[0], d16.comps[1]
    assert 0.33 < a1 ** 2 < 0.42 and 0.52 < a3 ** 2 < 0.62
    p1 = next(x for x in lv if (x.n, x.l, x.J, x.S) == (16, 1, 1, 0))       # 5s16p 1P1
    p3 = next(x for x in lv if (x.n, x.l, x.J, x.S) == (16, 1, 1, 1))       # 5s16p 3P1
    # the P levels carry their own 5snp amplitude (just below 1: the 4dnp share)
    assert T.reduced_ls(d16, p1) == pytest.approx(a1 * p1.comps[0] * T.reduced_c1(2, 0, 4, 1, 2))
    assert T.reduced_ls(d16, p3) == pytest.approx(a3 * p3.comps[1] * T.reduced_c1(2, 2, 4, 1, 2))
    assert 0.99 < p1.comps[0] < 1 and 0.99 < p3.comps[1] < 1
    pure, _ = T.ls_levels(ser, (0, 1), 15, 17, 3, mixing=False)
    d16p = next(x for x in pure if (x.n, x.l, x.J, x.S) == (16, 2, 2, 1))
    assert T.reduced_ls(d16p, p1) == 0.0


def test_mixed_z_matrix_is_symmetric_and_reduces_to_pure(ser):
    from qali.physics.rydberg_stark import stark_two as T
    b = T.build_basis(ser, 16, 2, 1, 2, 1, 14, 18, 4, mixing=True)
    assert np.allclose(b.Z_au, b.Z_au.T)
    a = T.build_basis(ser, 40, 0, 0, 0, 0, 38, 42, 4, mixing=False)
    c = T.build_basis(ser, 40, 0, 0, 0, 0, 38, 42, 4, mixing=True)
    assert c.meta["mixing"] and len(c.levels) > len(a.levels)
    # the 5s40s 1S0 polarisability barely moves: its D neighbours are 99.9 % LS at n = 40
    from qali.physics.rydberg_stark.stark import polarizability
    assert polarizability(c) == pytest.approx(polarizability(a), rel=5e-3)


def test_ca_mixing_is_local_unlike_sr(ser):
    """Ca's 4snd 1D2/3D2 mixing (CA_J2_EVEN) is localised at n = 15; Sr's 5snd mixing persists at high n."""
    from qali.physics.rydberg_two import TwoElectronSeries
    ca = TwoElectronSeries("Ca", neutral_levels("Ca", str(reference_path("NIST Levels"))))
    a1, a3, _g = ca.mqdt_mix(30, "1D2")
    s1, s3, _g = ser.mqdt_mix(30, "1D2")
    assert ca.has_mqdt and a3 ** 2 < 1e-3 * (a1 ** 2 + a3 ** 2) and s3 ** 2 > 0.01 * (s1 ** 2 + s3 ** 2)


@pytest.mark.parametrize("n,vaillant", [(23, 7.01e14), (24, 1.44e15)])
def test_mixing_brings_1d2_c6_to_vaillant(ser, n, vaillant):
    """Vaillant et al. PRA 92 (2015) table I (MQDT, |M_J| = 2, a.u.): with the mixing within 12 % and below theirs,
    without it 8-13 % above (the 5snd 3D2 part of the state takes weight off the strongest 1P1, 1F3 channels).
    Their model has z2 = 0.09 at n = 23 against 0.19 here (the hyperfine value), so their C6 is the larger.  The
    main channel, 5s(n-2)f 1F3 + 5snp 1P1, is ~190 GHz away: Brienza et al.'s singlet fits (2023) move it by 2 GHz
    from the older ones Vaillant used and C6 by 3 % (n = 23: 6.40e14 -> 6.20e14 with the mixing)."""
    from qali.physics.rydberg_stark import stark_two as T
    from qali.physics.rydberg_stark.pair import dispersion, single_states

    def c6(mixing):
        lv, _ = T.ls_levels(ser, (0, 1) if mixing else (0,), n - 5, n + 5, 5, mixing=mixing)
        i = next(k for k, x in enumerate(lv) if (x.n, x.l, x.J, x.S) == (n, 2, 2, 0))
        ss = single_states(lv, T.radial_matrix(lv, 1.0), reduced=T.reduced_ls)
        return dispersion(ss, i, i, 4, 4).c6_chosen / 1.4448e-19
    assert c6(True) == pytest.approx(vaillant, rel=0.12) and c6(True) < vaillant
    assert c6(False) / vaillant > 1.08


@pytest.mark.parametrize("term,med,worst", [("1S0", 0.005, 0.02), ("3S1", 0.05, 0.5), ("1P1", 0.05, 2.0),
                                            ("3P0", 0.06, 0.15), ("3P1", 0.06, 0.2), ("3P2", 0.06, 0.2),
                                            ("3D1", 0.15, 2.5), ("3D3", 0.08, 0.25), ("1F3", 0.03, 0.08)])
def test_every_sr_model_reproduces_nist(term, med, worst):
    """The addendum's table III, as typed in: NIST levels of each series inside its fitted n range (cm-1).
    Known outliers: 5s10p 1P1 (1.8 cm-1) and 5s16d 3D1 (2.4, left out of the authors' fit)."""
    from qali.physics.mqdt import MODELS_BY_TERM
    m = MODELS_BY_TERM[("Sr", term)]
    nist = neutral_levels("Sr", str(reference_path("NIST Levels")))
    E = np.array(m.levels(30000.0, m.ionization_cm - m.rydberg_cm / 35.0 ** 2))
    d = [min(abs(E - e)) for lab, e in nist.items()
         if (mm := re.fullmatch(rf"5s(\d+){'spdf'['SPDF'.index(term[1])]} {term}", lab))
         and m.fit_n[0] <= int(mm.group(1)) <= m.fit_n[1]]
    assert len(d) >= 8 and np.median(d) < med and max(d) < worst


def test_triplet_d_gaps_filled_and_dipoles_scaled(ser):
    from qali.physics.rydberg_stark import stark_two as T
    assert [ser.level(n, 2, "3D1").source for n in (21, 27)] == ["MQDT", "MQDT"]
    assert ser.level(10, 2, "3D3").source == "MQDT" and ser.level(10, 2, "3D1") is None   # below the 3D1 fit
    lv, _ = T.ls_levels(ser, (1,), 15, 17, 3, mixing=True)
    d16 = next(x for x in lv if (x.n, x.l, x.J) == (16, 2, 1))
    p16 = next(x for x in lv if (x.n, x.l, x.J) == (16, 1, 0))
    a_d, a_p = d16.comps[1], p16.comps[1]
    assert 0.93 < a_d < 0.95 and a_p > 0.999                      # 3D1 n = 16: 12 % in 4dns
    assert T.reduced_ls(d16, p16) == pytest.approx(a_d * a_p * T.reduced_c1(2, 2, 2, 1, 0))


@pytest.mark.parametrize("model,e_peak,peak", [("SR_3D1", 45260.84, 0.14), ("SR_3D3", 45495.02, 0.07)])
def test_triplet_d_perturber_share_matches_beigang_schmidt(model, e_peak, peak):
    """Beigang & Schmidt, Phys. Scr. 27, 172 (1983): two-channel 5snd + 4dns analysis; the 4d6s admixture peaks at
    n = 15 for 3D1 (14 %) and at n = 18 for 3D3 (7 %).  Vaillant et al.'s models: 13.9 % and 9.1 %."""
    from qali.physics import mqdt as Q
    m = getattr(Q, model)
    E = m.levels(44700.0, m.ionization_cm - m.rydberg_cm / 30.0 ** 2)
    share = {e: 1 - m.state(e).ls[0] ** 2 for e in E}
    e_top = max(share, key=share.get)
    assert e_top == pytest.approx(e_peak, abs=0.5)                 # their 5s15d 3D1 and 5s18d 3D3 levels
    assert share[e_top] == pytest.approx(peak, abs=0.025)
