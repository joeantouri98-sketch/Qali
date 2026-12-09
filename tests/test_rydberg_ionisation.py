"""Field ionisation of Rydberg states by complex scaling (qali.physics.rydberg_stark.ionisation).

Hydrogen benchmark: Fernández & Garcia, Appl. Math. Comput. 273, 11 (2016) (arXiv:1506.05797),
Table 4, Riccati-Padé resonances |n1 n2 m> of n = 10 (Kolosov's values agree); Γ = -2 Im E.
"""
import types

import numpy as np
import pytest

from qali.core.paths import reference_path
from qali.physics.extrapolation.exact import MARINESCU
from qali.physics.rydberg_stark import ionisation as ion
from qali.physics.rydberg_stark.defects import Level, RydbergEnergies
from qali.physics.rydberg_stark.stark import (AU_FIELD_V_CM, CM1_GHZ, HARTREE_GHZ, build_basis, follow,
                                              stark_map)


class _Hydrogen:
    """Levels of hydrogen (infinite mass) in the RydbergEnergies interface."""
    alpha_d = 0.0

    def level(self, n, l, j2):
        return Level(n, l, j2, HARTREE_GHZ / CM1_GHZ / (2 * n * n), float(n), "hydrogen")

    def exists(self, n, l):
        return 0 <= l < n

    def defect(self, n, l, j2):
        return 0.0, "hydrogen"


def _rb():
    from qali.pipelines.dhf import nist_inputs
    ip, nist = nist_inputs("Rb", str(reference_path("NIST Levels")))
    return RydbergEnergies("Rb", nist, ip, MARINESCU["Rb"]["alphaC"])


def test_laguerre_mesh_gives_hydrogen_levels():
    x, T = ion.laguerre_mesh(150)
    h = 5.0
    for l in (0, 7):
        w = np.linalg.eigvalsh(0.5 * (T + T.T) / (2 * h * h) + np.diag(l * (l + 1) / (2 * (h * x) ** 2) - 1 / (h * x)))
        n_star = 1 / np.sqrt(-2 * w[w < 0][:20])
        assert n_star == pytest.approx(np.arange(l + 1, l + 21), abs=1e-6)


@pytest.mark.parametrize("F, re, im", [(1.4e-5, -7.212084472616482e-3, -4.007021552503371e-5),
                                       (2.2e-5, -8.660579416493959e-3, -5.329919686471733e-4)])
def test_hydrogen_red_state_matches_the_benchmark(F, re, im):
    # |0, 9, 0> of n = 10 through the whole alkali machinery: (l, j) channels at m_j = 1/2
    s = ion.build_system(_Hydrogen(), None, 10, 0, 1, 1, 8, 12, 24)
    s.E_target_au = re
    m = ion.resonance_map(s, [F * AU_FIELD_V_CM], 1.2 * abs(im) * HARTREE_GHZ)
    E = m.energies_ghz[0] / HARTREE_GHZ + re
    G = m.widths_ghz[0] / HARTREE_GHZ
    ok = ~np.isnan(E)
    j = int(np.argmin(np.abs(E[ok] - re)))
    assert E[ok][j] == pytest.approx(re, rel=1e-8)
    assert G[ok][j] == pytest.approx(-2 * im, rel=1e-6)


def test_rb_30s_resonances_match_the_bound_map_below_ionisation():
    en = _rb()
    s = ion.build_system(en, "Rb", 30, 0, 1, 1, 26, 34, 6)
    b = build_basis(en, "Rb", 30, 0, 1, 1, 26, 34, 6)
    F = [0.0, 12.0, 20.0]
    m = ion.resonance_map(s, F, 3.0)
    ref = follow(stark_map(b, F, 3.0))
    got = m.energies_ghz[np.arange(3), np.argmax(m.character, axis=1)]
    assert got[0] == pytest.approx(0.0, abs=2e-4)                        # field-free level: 0.2 MHz
    assert got[1:] == pytest.approx(ref[1:], rel=2e-3)                   # polarisation shift
    assert np.nanmax(m.widths_ghz) < 1e-3                                # no ionisation at 20 V/cm


def test_ionisation_stage_writes_widths(tmp_path):
    import json

    from helpers import make_workspace, run_pipeline
    root = make_workspace(tmp_path / "ws")
    r = run_pipeline(["stark", "Na", "--state", "12s1/2", "--ionisation", "--n-range", "1", "--points", "3",
                      "--field-min", "8000"], root)
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads((root / ".qali" / "data" / "Na_stark.json").read_text(encoding="utf-8"))
    io = d["ionisation"]
    assert io["classical_field_V_cm"] > 8000 and len(io["saddle_ghz"]) == 3 and io["check"]["levels"] > 0
    assert len(d["widths_ghz"]) == 3 and all(len(w) == len(e) for w, e in zip(d["widths_ghz"], d["energies_ghz"]))
    assert max(max(w) for w in d["widths_ghz"]) > 1e-3                   # something ionises at 1.2 F_class
    html = (root / ".qali" / "plots" / "Na" / "Na_stark.html").read_text(encoding="utf-8")
    assert '"ionisation":{' in html


def test_parallel_fields_match_serial():
    s = ion.build_system(_Hydrogen(), None, 10, 0, 1, 1, 8, 12, 14)
    F = np.array([1.2e-5, 1.4e-5, 1.6e-5]) * AU_FIELD_V_CM
    a = ion.resonance_map(s, F, 500.0)
    b = ion.resonance_map(s, F, 500.0, workers=2)
    assert a.energies_ghz.shape == b.energies_ghz.shape
    assert np.allclose(a.energies_ghz, b.energies_ghz, atol=1e-5, equal_nan=True)     # 0.01 MHz
    assert np.allclose(a.widths_ghz, b.widths_ghz, atol=1e-5, equal_nan=True)


# --- two-valence atoms: LS channels of spin S outside the M+ core ---------------------------------------

class _HydrogenSeries:
    """Hydrogenic levels in the TwoElectronSeries interface (every LS term)."""

    def level(self, n, l, term):
        if l >= n:
            return None
        return types.SimpleNamespace(binding_cm=HARTREE_GHZ / CM1_GHZ / (2 * n * n), n_star=float(n),
                                     source="hydrogen", label=f"{n} l{l} {term}")


@pytest.mark.parametrize("S, j2, m2", [(0, 0, 0), (1, 2, 2), (1, 2, 0)])
def test_ls_channels_give_the_hydrogen_benchmark(S, j2, m2):
    # |0, 9, 0> of n = 10 in LS channels (l, J) of spin S at M_J: S = 1 needs the right 6j factors
    s = ion.build_system(ion.LSEnergies(_HydrogenSeries(), S, 0.0), None, 10, 0, j2, m2, 8, 12, 24, spin2=2 * S)
    F, re, im = 2.2e-5, -8.660579416493959e-3, -5.329919686471733e-4
    s.E_target_au = re
    m = ion.resonance_map(s, [F * AU_FIELD_V_CM], 1.2 * abs(im) * HARTREE_GHZ)
    E = m.energies_ghz[0] / HARTREE_GHZ + re
    G = m.widths_ghz[0] / HARTREE_GHZ
    ok = ~np.isnan(E)
    j = int(np.argmin(np.abs(E[ok] - re)))
    assert E[ok][j] == pytest.approx(re, rel=1e-8)
    assert G[ok][j] == pytest.approx(-2 * im, rel=1e-6)


@pytest.fixture(scope="module")
def sr():
    from qali.physics.rydberg_two import TwoElectronSeries
    from qali.pipelines.cimbpt import neutral_levels
    return TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels"))))


def test_sr_resonances_match_the_bound_ls_map_below_ionisation(sr):
    from qali.physics.rydberg_stark import stark_two
    s = ion.build_system(ion.LSEnergies(sr, 0, ion.CORE_ALPHA_D["Sr"]), "Sr", 30, 0, 0, 0, 27, 33, 6, spin2=0)
    b = stark_two.build_basis(sr, 30, 0, 0, 0, 0, 27, 33, 6, r_in=1.0, mixing=False)
    F = [0.0, 8.0, 14.0]
    m = ion.resonance_map(s, F, 3.0)
    ref = follow(stark_map(b, F, 3.0))
    got = m.energies_ghz[np.arange(3), np.argmax(m.character, axis=1)]
    assert got[0] == pytest.approx(0.0, abs=2e-4)
    assert got[1:] == pytest.approx(ref[1:], rel=1e-2)                   # 0.8 %: Coulomb vs model radials
    assert np.nanmax(m.widths_ghz) < 1e-3


def _mixed_vs_bound(ser, n, l, S, J, F):
    from qali.physics.rydberg_stark import stark_two
    s = ion.build_mixed(ser, n, l, S, J, 0, n - 2, n + 2, 4)
    m = ion.resonance_map(s, F, 3.0)
    got = m.energies_ghz[np.arange(len(F)), np.argmax(m.character, axis=1)]
    out = []
    for mixing in (True, False):
        b = stark_two.build_basis(ser, n, l, S, J, 0, n - 5, n + 5, 4, r_in=1.0, mixing=mixing)
        out.append(follow(stark_map(b, F, 3.0)))
    return s, got, out[0], out[1]


def test_sr_mixed_resonances_match_the_bound_mixed_map(sr):
    s, got, mixed, pure = _mixed_vs_bound(sr, 20, 2, 0, 2, [0.0, 20.0, 60.0])
    assert [d["l"] for d in s.meta["mixed"]] == [2]                       # 5snd J = 2
    assert got[0] == pytest.approx(0.0, abs=2e-4)
    assert got[1:] == pytest.approx(mixed[1:], rel=1e-3)                  # -186.0 vs -186.0, -1669 vs -1669 MHz


@pytest.fixture(scope="module")
def ba():
    from qali.physics.rydberg_two import TwoElectronSeries
    from qali.pipelines.cimbpt import neutral_levels
    return TwoElectronSeries("Ba", neutral_levels("Ba", str(reference_path("NIST Levels"))))


def test_ba_mixed_resonances_match_the_bound_mixed_map(ba):
    """Ba's mixing changes quickly with n (6snp J = 1: 13 % triplet at n = 30, 45 % at 24; the 6snd J = 2 series
    crosses 5d7d 1D2 near n = 26): every level takes its own amplitudes.  30p 1P1 was 6 % off with one mixture per
    series; 25d 1D2 sits next to the perturbation."""
    _, got, mixed, pure = _mixed_vs_bound(ba, 30, 1, 0, 1, [0.0, 5.0])
    assert got[0] == pytest.approx(0.0, abs=2e-4)
    assert got[1] == pytest.approx(mixed[1], rel=5e-3)                    # -24.43 vs -24.49 MHz
    assert abs(got[1] - pure[1]) > 0.5 * abs(pure[1])                     # pure LS: -12.7 MHz
    s, got, mixed, pure = _mixed_vs_bound(ba, 25, 2, 0, 2, [0.0, 5.0])
    assert got[1] == pytest.approx(mixed[1], rel=5e-3)                    # 169.98 vs 170.20 MHz (pure 166.45)
    assert {d["l"] for d in s.meta["mixed"]} == {1, 2, 3}


def test_levels_take_the_radial_phase_of_their_own_defect(ba):
    """Ba 6snd 1D2: the defect falls from 2.654 at n = 30 to 2.637 at 29 and 2.50 at 27.  On one core tuned at
    n = 30 the 30p 1P1 polarisability (a near cancellation of 30s and 29d) came out 30 % large; with each level on
    its own core (and the dark dimensions that keep the levels orthonormal) it is the bound map's to 1 %."""
    from qali.physics.rydberg_stark import stark_two
    en = ion.LSEnergies(ba, 0, ion.CORE_ALPHA_D["Ba"])
    F = [0.0, 5.0]
    b = stark_two.build_basis(ba, 30, 1, 0, 1, 0, 25, 35, 4, r_in=1.0, mixing=False)
    ref = follow(stark_map(b, F, 3.0))[1]                                  # -12.67 MHz
    out = {}
    for local in (False, True):
        s = ion.build_system(en, "Ba", 30, 1, 2, 0, 28, 32, 4, spin2=0, local=local)
        m = ion.resonance_map(s, F, 3.0)
        out[local] = m.energies_ghz[np.arange(2), np.argmax(m.character, axis=1)]
    assert out[True][0] == pytest.approx(0.0, abs=2e-4)
    assert out[True][1] == pytest.approx(ref, rel=0.015)                  # -12.56
    assert out[False][1] == pytest.approx(1.3 * ref, rel=0.05)            # -16.50: one core


def test_two_electron_ionisation_stage(tmp_path):
    import json

    from qali.pipelines import stark
    d, o = tmp_path / "data", tmp_path / "plots"
    assert stark.main(["Sr", "--state", "20s 1S0", "--ionisation", "--n-range", "1", "--points", "4",
                       "--field-min", "3500", "--data-dir", str(d), "--output-dir", str(o)]) == 0
    doc = json.loads((d / "Sr_stark.json").read_text(encoding="utf-8"))
    io = doc["ionisation"]
    assert "LS channels of S = 0" in io["method"] and doc["two_electron"]["mixing"].startswith("none")   # S: one spin
    assert io["onset_V_cm"] == pytest.approx(io["classical_field_V_cm"], rel=0.1)     # 4.2 vs 4.1 kV/cm
    c = io["check"]
    assert c["state_rate_alt_MHz"] == pytest.approx(c["state_rate_MHz"], rel=0.01)     # converged


def test_mixed_two_electron_ionisation_stage(tmp_path):
    import json

    from qali.pipelines import stark
    d, o = tmp_path / "data", tmp_path / "plots"
    assert stark.main(["Sr", "--state", "20d 1D2", "--ionisation", "--n-range", "1", "--points", "2", "--l-max", "4",
                       "--field-min", "3000", "--field-max", "4000", "--data-dir", str(d), "--output-dir", str(o)]) == 0
    doc = json.loads((d / "Sr_stark.json").read_text(encoding="utf-8"))
    io = doc["ionisation"]
    assert "MQDT spin amplitudes" in io["method"] and not doc["two_electron"]["mixing"].startswith("none")
    c = io["check"]
    assert c["state_rate_alt_MHz"] == pytest.approx(c["state_rate_MHz"], rel=0.01)


@pytest.mark.parametrize("l, j2, m2", [(0, 1, 1), (2, 3, 1), (2, 5, 3)])
def test_rb_resonances_in_b_match_the_bound_zeeman_map(l, j2, m2):
    """B = 200 G along the field (Zeeman with j mixing, diamagnetic term) on the mesh: the bound map's levels."""
    from qali.physics.rydberg_stark.zeeman import zeeman_basis
    en = _rb()
    s = ion.with_b(ion.build_system(en, "Rb", 30, l, j2, m2, 26, 34, 6), 200.0, en.rm_cm)
    F = [0.0, 8.0]
    m = ion.resonance_map(s, F, 3.0)
    got = m.energies_ghz[np.arange(2), np.argmax(m.character, axis=1)]
    b = build_basis(en, "Rb", 30, l, j2, m2, 26, 34, 6, r2=True)
    ref = follow(stark_map(zeeman_basis(b, m2, 200.0, 0.0, None, en.rm_cm), F, 3.0))
    assert got[0] == pytest.approx(ref[0], abs=2e-6)                      # 285.4 / 82.7 / 529.7 MHz
    assert got[1] - got[0] == pytest.approx(ref[1] - ref[0], rel=5e-3)     # the Stark shift


def test_sr_triplet_resonances_in_b_match_the_bound_zeeman_map(sr):
    from qali.physics.rydberg_stark import stark_two as st
    from qali.physics.rydberg_stark.zeeman import zeeman_basis
    F = [0.0, 5.0]
    for B in (100.0, 1000.0):
        s = ion.with_b(ion.build_system(ion.LSEnergies(sr, 1, ion.CORE_ALPHA_D["Sr"]), "Sr", 30, 0, 2, 2, 28, 32, 4,
                                        spin2=2), B, sr.r_cm)
        m = ion.resonance_map(s, F, 3.0)
        got = m.energies_ghz[np.arange(2), np.argmax(m.character, axis=1)]
        b = st.build_basis(sr, 30, 0, 1, 1, 0, 25, 35, 4, r_in=1.0, mixing=False, r2=True)
        ref = follow(stark_map(zeeman_basis(st.with_M(b, 1), 2, B, 0.0, None, sr.r_cm), F, 3.0))
        assert got == pytest.approx(ref, abs=5e-5)                         # 2927.3 MHz at 1 kG (diamagnetic 125)
