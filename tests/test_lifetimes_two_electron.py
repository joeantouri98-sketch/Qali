"""Lifetimes stage, two-electron mode: A, branching and tau of the CI+MBPT levels."""
from __future__ import annotations

import json

import pytest

from qali.core import level_labels
from qali.core.constants import EINSTEIN_PREFACTOR
from qali.pipelines import lifetimes, lifetimes_ci


def _level(label, J, parity, e):
    return dict(label=label, J=J, parity=parity, energy_cm=e, composition=[], lifetime_s=None)


def _line(up, lo, d, d_bare=None):
    return dict(upper=up, lower=lo, wavelength_nm=0.0, d_au=d, d_bare_au=d if d_bare is None else d_bare, A_s=0.0)


DOC = dict(
    levels=[_level("5s² 1S0", 0, 1, 0.0), _level("5s5p 3P0", 0, -1, 14600.0), _level("5s5p 3P1", 1, -1, 14800.0),
            _level("4d5s 3D1", 1, 1, 18200.0), _level("5s5p 1P1", 1, -1, 21800.0)],
    lines=[_line("5s5p 3P1", "5s² 1S0", 0.15), _line("5s5p 1P1", "5s² 1S0", 5.25, 5.5),
           _line("4d5s 3D1", "5s5p 3P0", 2.7), _line("4d5s 3D1", "5s5p 3P1", 2.3),
           _line("5s5p 1P1", "4d5s 3D1", 0.01)],
    removal_cm=0.0, terms="CI+Sigma1+Sigma2")
NIST = {"5s² 1S0": 0.0, "5s5p 3P0": 14317.5, "5s5p 3P1": 14504.3, "4d5s 3D1": 18159.0, "5s5p 1P1": 21698.5}


def test_a_and_f_come_from_the_dipole_and_the_measured_energy():
    rows, used = lifetimes_ci.transitions(DOC, NIST)
    t = next(r for r in rows if r.upper_label == "5s5p 1P1" and r.lower_label == "5s² 1S0")
    lam_A = 1e8 / 21698.5
    assert t.A_s == pytest.approx(2.02613e18 * 5.25 ** 2 / (3 * lam_A ** 3))
    assert t.wavelength_nm == pytest.approx(lam_A / 10)
    assert t.fosc == pytest.approx(t.A_s * t.wavelength_nm ** 2 / EINSTEIN_PREFACTOR * 3)   # f_lu, g_u/g_l = 3
    assert used[("5s5p 1P1", "5s² 1S0")] == "NIST" and t.fosc_source == "CI+MBPT"
    ci, used_ci = lifetimes_ci.transitions(DOC, NIST, ci_energies=True)
    t_ci = next(r for r in ci if r.upper_label == "5s5p 1P1" and r.lower_label == "5s² 1S0")
    assert t_ci.A_s / t.A_s == pytest.approx((21800.0 / 21698.5) ** 3) and set(used_ci.values()) == {"CI"}
    # an unknown level takes the CI energies for both ends of the line
    rows2, used2 = lifetimes_ci.transitions(DOC, {k: v for k, v in NIST.items() if k != "4d5s 3D1"})
    assert used2[("4d5s 3D1", "5s5p 3P0")] == "CI"


def test_f_uncertainty_is_wider_for_intercombination_lines():
    assert lifetimes_ci.f_delta(5.25, 5.25, "5s5p 1P1", "5s² 1S0") == pytest.approx(0.06)
    assert lifetimes_ci.f_delta(0.15, 0.15, "5s5p 3P1", "5s² 1S0") == pytest.approx(0.20)
    assert lifetimes_ci.f_delta(5.0, 5.5, "5s5p 1P1", "5s² 1S0") == pytest.approx(0.10)    # half the RPA change
    assert lifetimes_ci.f_delta(1.0, 3.0, "5s5p 1P1", "5s² 1S0") == 0.5


def test_completeness_follows_the_roots_and_the_nist_levels():
    # 1P1 decays to J = 0, 1, 2 even: J = 2 is not in the run (J_max 1)
    assert lifetimes_ci.channels_complete(DOC)["5s5p 1P1"] is False
    assert lifetimes_ci.channels_complete(DOC, NIST)["5s5p 1P1"] is True       # NIST has no J = 2 even below
    with_d2 = dict(NIST, **{"4d5s 1D2": 20149.7})
    assert lifetimes_ci.channels_complete(DOC, with_d2)["5s5p 1P1"] is False
    assert lifetimes_ci.channels_complete(DOC, with_d2)["5s5p 3P1"] is True


def test_levels_are_matched_to_nist_by_their_order_in_each_symmetry():
    # the run's third J = 1 odd level carries the label of the next level of the series
    doc = dict(levels=DOC["levels"] + [_level("5s7p 3P1", 1, -1, 34000.0)], lines=[])
    nist = dict(NIST, **{"5s6p 3P1": 33868.3, "5s7p 3P1": 38906.9})
    m = lifetimes_ci.matched_nist(doc, nist)
    assert m["5s7p 3P1"] == (33868.3, "5s6p 3P1") and m["5s5p 1P1"] == (21698.5, "5s5p 1P1")
    far = lifetimes_ci.matched_nist(dict(levels=DOC["levels"] + [_level("5s7p 3P1", 1, -1, 40000.0)], lines=[]),
                                    {k: v for k, v in nist.items() if k != "5s7p 3P1"})
    assert "5s7p 3P1" not in far                                 # more than 8 % away: keeps its CI energy
    rows = [{"state": "5s7p 3P1", "lifetime_ns": 50.0}, {"state": "5s6p 3P1", "lifetime_ns": 60.0}]
    used = lifetimes.apply_lifetime_overrides(rows, {"5s6p 3P1": 70.0}, lambda r: m.get(r["state"], (0, ""))[1])
    assert used == ["5s6p 3P1"] and rows[0]["lifetime_ns"] == 70.0 and rows[1]["lifetime_ns"] == 60.0


def test_repeated_labels_get_a_root_suffix():
    assert level_labels.unique(["a", "b", "a", "a"]) == ["a", "b", "a #2", "a #3"]
    p = level_labels.parse("5s6p 3P1 #2")
    assert p is not None and (p.root, p.J, p.group) == (2, 1.0, "5s6p 3P")
    assert level_labels.tex("5s6p 3P1 #2").endswith(" #2")


def test_stage_writes_the_lifetimes_schema_for_a_two_electron_atom(tmp_path):
    from qali.core.workspace import Workspace, set_active
    ws = Workspace(root=tmp_path)
    ws.data_json_dir.mkdir(parents=True)
    set_active(ws)
    try:
        with pytest.raises(Exception, match="CI\\+MBPT"):
            lifetimes.main(["Sr"])
        (ws.data_json_dir / "Sr_cimbpt.json").write_text(json.dumps(DOC), encoding="utf-8")
        assert lifetimes.main(["Sr", "--n-max", "9"]) == 0
        out = json.loads((ws.data_json_dir / "Sr_lifetimes.json").read_text(encoding="utf-8"))
    finally:
        set_active(None)
    assert out["mode"] == "two-electron" and out["inputs"] == {"cimbpt": "Sr_cimbpt.json"}
    assert out["ionization_energy_eV"] == pytest.approx(5.6949, abs=1e-3)      # the bundled NIST limit
    rows = {r["state"]: r for r in out["lifetimes"]}
    assert set(rows) == {"5s5p 3P1", "4d5s 3D1", "5s5p 1P1"} and out["metastable"] == ["5s5p 3P0"]
    p1 = rows["5s5p 1P1"]
    assert p1["lifetime_s"] == pytest.approx(1 / p1["A_total_s"])
    assert sum(c["branching_ratio"] for c in p1["channels"]) == pytest.approx(1, abs=1e-5)
    assert p1["dominant_decay"] == "5s² 1S0" and p1["lifetime_ns"] == pytest.approx(5.26, rel=0.01)
    assert not p1["channels_complete"]                      # NIST has 4d5s 3D2, 1D2 below; the run stops at J = 1
    assert p1["energy_cm"] == pytest.approx(21698.45, abs=0.1)
    assert all(t["energies"] == "NIST" for t in out["transitions"])
    assert "ground_model" not in out and out["numerov_calibration"] is None
    from qali.figures import templates                      # the branching view reads it as it is
    r = templates.branching({"state": "4d5s 3D1"}, "Sr", str(ws.data_json_dir), {})
    assert r.panels and "4d5s 3D1" in r.notes[0]


def test_known_lifetimes_of_the_mg_resonance_lines():
    known = lifetimes.KNOWN_LIFETIMES["Mg"]
    assert known["3s3p 1P1"] == pytest.approx(2.00)          # Morton, ApJS 149, 205 (2003): ten measurements
    assert known["3s4p 1P1"] > known["3s3p 1P1"]
