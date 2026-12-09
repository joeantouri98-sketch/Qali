"""Pair potentials of Sr and Ca Rydberg atoms in the LS basis, checked against ARC."""
from __future__ import annotations

import json

import pytest

from qali.core import species_data as sd
from qali.core.paths import reference_path
from qali.physics.rydberg_stark import stark_two as T
from qali.physics import rydberg_two
from qali.physics.rydberg_two import TwoElectronSeries
from qali.pipelines import pair
from qali.pipelines.cimbpt import neutral_levels


def _series(el):
    return TwoElectronSeries(el, neutral_levels(el, str(reference_path("NIST Levels"))))


def _c6(el, n, L, S, J):
    p = pair.compute(el, (n, L, 2 * J), 0, (n, L, 2 * J), 0,
                     energies=None, n_range=5, c6_cut=25.0, points=8, two=(_series(el), S, S), progress=lambda *a: None)
    return p


@pytest.mark.parametrize("n,L,S,J,arc", [(60, 0, 0, 0, 71.202), (50, 0, 1, 1, -16.902), (40, 2, 0, 2, -0.6034)])
def test_sr_c6_matches_arc(monkeypatch, n, L, S, J, arc):
    """ARC 3.10 Strontium88 PairStateInteractions.getC6perturbatively(0, 0, 5, 25 GHz), M_J = 0, with ARC's
    singlet fits (Qali's are Brienza et al. 2023's). ARC quotes -C6 (dE = -C6/R^6); here dE = C6/R^6."""
    for term, row in rydberg_two.ARC_SR_SINGLETS.items():
        monkeypatch.setitem(rydberg_two.TWO_ELECTRON_DEFECTS["Sr"], term, row)
    p = _c6("Sr", n, L, S, J)
    assert p["c6"]["chosen"] == pytest.approx(-arc, rel=2e-3)
    assert p["two_electron"]["spins"] == [S]


def test_ca_singlet_c6_matches_arc(monkeypatch):
    """ARC 3.10 Calcium40, 60s 1S0: repulsive, unlike Sr (ARC has no Ca 3P0 defects, so no triplet C6).
    ARC's 1P1 δ2 is -0.324 where Gentile 1990 has -3.240869; with ARC's value the C6 is ARC's, with
    Gentile's it is 1.8 % larger (the 60p 1P1 Förster defect moves)."""
    assert _c6("Ca", 60, 0, 0, 0)["c6"]["chosen"] == pytest.approx(62.08, rel=2e-3)
    ca = rydberg_two.TWO_ELECTRON_DEFECTS["Ca"]
    monkeypatch.setitem(ca, "1P1", {**ca["1P1"], "d2": -0.324})
    assert _c6("Ca", 60, 0, 0, 0)["c6"]["chosen"] == pytest.approx(60.983, rel=2e-3)   # ARC: -60.983


def test_ls_angular_factor_keeps_spin():
    a = T.LSLevel(50, 0, 1, 1, "x", 46.0, 50.0, "fit")
    b = T.LSLevel(50, 1, 1, 2, "y", 46.5, 49.0, "fit")
    c = T.LSLevel(50, 1, 0, 1, "z", 46.5, 49.0, "fit")
    assert T.reduced_ls(a, b) != 0 and T.reduced_ls(a, c) == 0


def test_stage_runs_for_sr(tmp_path):
    d, o = tmp_path / "data", tmp_path / "plots"
    assert pair.main(["Sr", "--state", "40s 1S0", "--points", "10", "--n-range", "2",
                      "--data-dir", str(d), "--output-dir", str(o)]) == 0
    doc = json.loads((d / "Sr_pair.json").read_text(encoding="utf-8"))
    assert doc["state1"] == "5s40s 1S0" and doc["mj1"] == 0 and doc["c6"]["chosen"] < 0
    assert doc["two_electron"]["spins"] == [0, 1] and doc["two_electron"]["mixing"]     # Sr: MQDT by default
    assert doc["blockade"]["R_perturbative_um"] > 0
    c6_mixed = doc["c6"]["chosen"]
    assert pair.main(["Sr", "--state", "40s 1S0", "--points", "10", "--n-range", "2", "--no-mixing",
                      "--data-dir", str(d), "--output-dir", str(o)]) == 0
    pure = json.loads((d / "Sr_pair.json").read_text(encoding="utf-8"))
    assert pure["two_electron"]["spins"] == [0] and not pure["two_electron"]["mixing"]
    assert pure["c6"]["chosen"] == pytest.approx(c6_mixed, rel=0.05)      # 40s: its D neighbours are nearly pure
    assert (o / "Sr" / "Sr_pair.html").is_file() and "mj0_0" in next((d).glob("Sr_pair__*.json")).name
    for bad in (["--field", "-1"], ["--mj", "1/2"], ["--state", "40s 1S0", "--mj", "1"]):
        with pytest.raises(SystemExit):
            pair.main(["Sr", *bad, "--data-dir", str(d)])
    assert not sd.stage_unavailable("pair", "Sr") and not sd.stage_unavailable("pair", "Mg")
    assert not sd.stage_unavailable("pair", "Rb")


def test_figures_pair_view_for_sr(tmp_path):
    from qali.figures import templates
    d = tmp_path / "data"
    assert pair.main(["Sr", "--state", "40s 3S1", "--mj", "1", "--points", "10", "--n-range", "2",
                      "--data-dir", str(d), "--output-dir", str(tmp_path / "plots")]) == 0
    assert templates.inputs_of("pair", {}, "Sr") == ["pair"] and templates.inputs_of("pair", {}, "Mg") == ["pair"]
    res = templates.pair({}, "Sr", str(d), {})
    assert "40s\\,^{3}S_{1}" in res.panels[0].colorbar and "5s40s 3S1" in res.notes[0]
    assert templates._pair_tex("60s1/2") == "60S_{1/2}"
