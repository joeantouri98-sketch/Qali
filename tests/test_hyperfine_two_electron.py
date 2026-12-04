"""Hyperfine / Zeeman for the odd isotopes of Mg, Ca, Sr, Ba: LS labels, the odd isotope by default."""
from __future__ import annotations

import json
import shutil

import pytest

from qali.core.paths import reference_path
from qali.physics import hyperfine_core as H
from qali.pipelines import hyperfine


def test_ls_labels_and_their_lande_factors():
    assert H.parse_state_label("5s5p 3P1") == (5, "p", 1.0)
    assert H.parse_state_label("5s² 1S0") == (5, "s", 0.0)
    assert H.state_spin("5s5p 3P1") == 1.0 and H.state_spin("5s5p 1P1") == 0.0 and H.state_spin("5p3/2") is None
    assert H.lande_gJ(1, 1.0, 1.0) == pytest.approx(1.50116, abs=1e-5)       # 3P1: (g_L + g_S)/2
    assert H.lande_gJ(1, 0.0, 1.0) == pytest.approx(1.0)                      # 1P1


@pytest.fixture()
def data(tmp_path):
    src = reference_path("data_json")
    for f in ("nuclear_data.json", "Sr_hf_constants.json", "Ba_hf_constants.json", "Ca_hf_constants.json",
              "Mg_hf_constants.json"):
        shutil.copy(src / f, tmp_path / f)
    return tmp_path


def _out(d, el):
    return json.loads((d / f"{el}_hyperfine.json").read_text(encoding="utf-8"))


def test_sr87_by_default_with_its_measured_3p1_structure(data):
    assert hyperfine.main(["Sr", "--data-dir", str(data), "--no-plot", "--B-points", "50"]) == 0
    res = hyperfine.run_element("Sr", hyperfine.load_nuclear_index(str(data / "nuclear_data.json")),
                                data_dir=str(data), B_points=50)
    assert res.nucleus.A == 87 and res.nucleus.I == 4.5
    p1 = next(s for s in res.states if s.label == "5s5p 3P1")
    E = {lv.F: lv.E_MHz for lv in p1.levels}
    assert E[4.5] - E[5.5] == pytest.approx(1463.15, abs=0.05)               # F = 9/2 - 11/2 interval
    assert res.clock is None and not res.microwave                            # 1S0: a single F
    assert res.cycling.upper == "5s5p 1P1" and (res.cycling.F_lower, res.cycling.F_upper) == (4.5, 5.5)
    assert res.optical[0].upper == "5s5p 1P1"
    assert all(ol.upper != "5s5p 3P0" for ol in res.optical)                  # J = 0 -> 0: no E1
    assert _out(data, "Sr")["states"]


def test_ba135_from_its_own_block(data):
    nuc = hyperfine.load_nuclear_index(str(data / "nuclear_data.json"))
    r137 = hyperfine.run_element("Ba", nuc, data_dir=str(data), B_points=20)
    r135 = hyperfine.run_element("Ba", nuc, isotope_A=135, data_dir=str(data), B_points=20)
    a = {s.label: s.A_MHz for s in r137.states}
    b = {s.label: s.A_MHz for s in r135.states}
    assert r137.nucleus.A == 137 and a["6s6p 3P1"] == 1149.9 and b["6s6p 3P1"] == 1028.0
    assert hyperfine.constants_isotope_A("Mg", str(data)) == 25
    assert hyperfine.constants_isotope_A("Ca", str(data)) == 43
