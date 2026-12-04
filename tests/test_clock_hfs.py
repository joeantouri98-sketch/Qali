"""The hyperfine-mixed ³P₀ clock state of odd two-valence isotopes (physics/clock_hfs.py, Hyperfine stage)."""
from __future__ import annotations

import dataclasses
import json
import shutil

import pytest

from qali.core.paths import reference_path
from qali.physics.clock_hfs import clock_state
from qali.pipelines import hyperfine
from qali.pipelines.cimbpt import neutral_levels

A_SR = {"3P1": -260.084, "3P2": -212.765, "1P1": -3.4}
MU_SR, TAU_1P1, TAU_3P1 = -1.09247, 5.216e-9, 21.3e-6


@pytest.fixture(scope="module")
def E_sr():
    nist = neutral_levels("Sr", str(reference_path("NIST Levels")))
    E = {k: nist[f"5s5p {k}"] for k in ("3P0", "3P1", "3P2", "1P1")}
    E["1S0"] = 0.0
    return E


@pytest.fixture(scope="module")
def sr(E_sr):
    return clock_state(E_sr, A_SR, 9, MU_SR, TAU_1P1, TAU_3P1, "Sr-87", 0.00345, 108.4, Z=38)


def test_sr87_against_boyd_and_the_measured_lifetimes(sr):
    for k in ("3P1", "3P2"):                                      # the fitted constants give back the A values
        assert sr.check_A[k] == pytest.approx(A_SR[k], abs=1e-6)
    assert sr.check_A["1P1"] == pytest.approx(-32.7, rel=0.15)    # predicted, as Boyd's Breit-Wills (measured -3.4)
    assert sr.zeeman_hz_per_g == pytest.approx(108.4, rel=0.01)   # not fitted: Boyd et al. measured 108.4(4) Hz/G
    assert sr.a_sd_MHz == pytest.approx(sr.a_l_MHz, rel=2e-3)     # one <r^-3> for the p electron
    assert sr.alpha == pytest.approx(0.9996, abs=1e-4)            # Boyd et al. eq. 15
    assert sr.beta == pytest.approx(-0.0286, abs=2e-4)
    assert sr.alpha0 == pytest.approx(2.371e-4, rel=0.02)         # Breit-Wills (relativistic) 2.37e-4
    assert sr.beta0 == pytest.approx(-4.121e-6, rel=0.05)         # Breit-Wills -4.12e-6
    assert sr.lifetime_s == pytest.approx(151.4, abs=4.8)         # Lu et al. 2024: 151.4(48) s
    c = sr.calibrated
    assert c["zeeman_hz_per_g"] == 108.4
    assert c["alpha0"] == pytest.approx(2.351e-4, rel=0.01)       # Boyd's model II, from the same measured shift
    assert 127 < c["lifetime_s"] < 246                            # Dolde et al. 2025: 167 +79/-40 s
    assert c["lifetime_s"] == pytest.approx(145, abs=40)          # Boyd's adopted value
    assert c["lifetime_s"] == pytest.approx(151.4, abs=4.8)       # Lu et al. 2024


def test_relativistic_p_factors():
    """Dirac/Schrödinger zero-energy Coulomb integrals: F against Casimir's closed form; all -> 1 as Z -> 0."""
    from qali.physics.clock_hfs import C_AU, p_relativistic_factors

    def casimir(Z, j):
        rho = ((j + 0.5) ** 2 - (Z / C_AU) ** 2) ** 0.5
        return 4 * j * (j + 0.5) * (j + 1) / (rho * (4 * rho ** 2 - 1))
    for Z in (8.0, 34.0, 52.0):
        f12, f32, g = p_relativistic_factors(Z)
        assert f12 == pytest.approx(casimir(Z, 0.5), rel=2e-3) and f32 == pytest.approx(casimir(Z, 1.5), rel=2e-3)
        assert f32 < g < f12
    assert p_relativistic_factors(1.0) == pytest.approx((1, 1, 1), abs=1e-3)
    assert p_relativistic_factors(0.0) == (1.0, 1.0, 1.0)


def test_relativity_moves_sr_by_five_percent(E_sr, sr):
    nonrel = clock_state(E_sr, A_SR, 9, MU_SR, TAU_1P1, TAU_3P1, "Sr-87", 0.00345, 108.4)
    assert nonrel.rel_factors == (1.0, 1.0, 1.0) and sr.rel_factors[0] == pytest.approx(1.124, abs=1e-3)
    assert nonrel.lifetime_s / sr.lifetime_s == pytest.approx(1.054, abs=0.01)


def test_a_1p1_is_not_an_input(E_sr, sr):
    """A(1P1) is a small difference of large terms; fitting it made alpha0 15-20 % too large (before 2026-12)."""
    other = clock_state(E_sr, {**A_SR, "1P1": +30.0}, 9, MU_SR, TAU_1P1, TAU_3P1, Z=38)
    assert other.lifetime_s == pytest.approx(sr.lifetime_s, rel=1e-9)
    assert clock_state(E_sr, {"3P1": A_SR["3P1"], "3P2": A_SR["3P2"]}, 9, MU_SR, TAU_1P1, TAU_3P1, Z=38).lifetime_s \
        == pytest.approx(sr.lifetime_s, rel=1e-9)


def test_sign_and_scale(E_sr, sr):
    flip = clock_state(E_sr, {k: -a for k, a in A_SR.items()}, 9, -MU_SR, TAU_1P1, TAU_3P1, Z=38)
    assert flip.zeeman_hz_per_g == pytest.approx(-sr.zeeman_hz_per_g, rel=1e-3)    # up to third order
    assert flip.lifetime_s == pytest.approx(sr.lifetime_s, rel=1e-3)
    double = clock_state(E_sr, {k: 2 * a for k, a in A_SR.items()}, 9, MU_SR, TAU_1P1, TAU_3P1, Z=38)
    assert double.rate_per_s == pytest.approx(4 * sr.rate_per_s, rel=0.01)       # second order in the hyperfine
    assert double.zeeman_hz_per_g == pytest.approx(2 * sr.zeeman_hz_per_g, rel=0.01)


@pytest.fixture()
def data(tmp_path):
    src = reference_path("data_json")
    for f in ("nuclear_data.json", "Sr_hf_constants.json", "Ba_hf_constants.json", "Ca_hf_constants.json",
              "Mg_hf_constants.json"):
        shutil.copy(src / f, tmp_path / f)
    return tmp_path


def test_hyperfine_stage_reports_the_clock_state(data):
    nuc = hyperfine.load_nuclear_index(str(data / "nuclear_data.json"))
    sr = hyperfine.run_element("Sr", nuc, data_dir=str(data), B_points=20).clock_3P0
    assert sr is not None and sr.calibrated and len(sr.references) >= 3
    ca = hyperfine.run_element("Ca", nuc, data_dir=str(data), B_points=20).clock_3P0
    assert ca is not None and ca.calibrated is None                # no measured Zeeman shift
    assert ca.lifetime_s == pytest.approx(455, rel=0.05)           # Porsev & Derevianko 2004
    assert hyperfine.run_element("Ba", nuc, data_dir=str(data), B_points=20).clock_3P0 is None   # no 3P2 A
    mg = hyperfine.run_element("Mg", nuc, data_dir=str(data), B_points=20).clock_3P0     # 1P1 lifetime since 2026-12
    assert mg is not None and mg.calibrated is None
    assert mg.lifetime_s == pytest.approx(2270, rel=0.1)           # Porsev & Derevianko 2004: Γ = 0.44 mHz
    assert hyperfine.run_element("Sr", nuc, isotope_A=86, data_dir=str(data), B_points=20) is None   # I = 0


def test_json_and_page(data, tmp_path):
    assert hyperfine.main(["Sr", "--data-dir", str(data), "--output-dir", str(tmp_path / "p"), "--B-points", "30"]) == 0
    out = json.loads((data / "Sr_hyperfine.json").read_text(encoding="utf-8"))
    c3 = out["special"]["clock_3P0"]
    assert c3["calibrated"]["lifetime_s"] == pytest.approx(150.5, abs=1)
    html = (tmp_path / "p" / "Sr_hyperfine.html").read_text(encoding="utf-8")
    assert '"c3":{' in html and "c3card" in html
    from qali.pipelines.hyperfine_report import _clock_3p0
    assert _clock_3p0(None) is None
    cr = hyperfine.run_element("Sr", hyperfine.load_nuclear_index(str(data / "nuclear_data.json")),
                               data_dir=str(data), B_points=10).clock_3P0
    p = _clock_3p0(dataclasses.replace(cr, calibrated=None))
    assert p["cal"] is None and p["model"]["a0"] == pytest.approx(cr.alpha0, rel=1e-4)
