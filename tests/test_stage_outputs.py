"""The stage panel's Produces block, and CI+MBPT pages drawn again from saved runs."""
from __future__ import annotations

import json

from qali.figures import templates as T
from qali.gui import stage_outputs as O
from qali.gui.stages import STAGE_BY_ID


def _kinds(lines):
    return {ln.kind: ln for ln in lines}


def test_every_page_lists_its_tabs():
    for stage_id in O.PAGE_TEMPLATE:
        assert O.page_tabs(stage_id, False), stage_id
    assert O.page_tabs("cimbpt", True) == ("Levels", "Level table", "Lines", "Clock", "vs NIST")
    assert O.page_tabs("blackbody", True) == ("Shifts vs T", "Depopulation")
    assert "Rydberg shifts" in O.page_tabs("blackbody", False)


def test_ci_mbpt_produces_follow_the_two_electron_mode(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "Ca_cimbpt.json").write_text("{}", encoding="utf-8")
    k = _kinds(O.produces(STAGE_BY_ID["cimbpt"], "Ca", tmp_path))
    assert k["data"].exists and not k["page"].exists and "Clock" in k["page"].detail
    assert k["read"].text == "Lifetimes, Polarizability, Blackbody (BBR), Optical tweezer"
    assert "Grotrian diagram" in k["figures"].text and "replot" in k
    html = O.produces_html(O.produces(STAGE_BY_ID["cimbpt"], "Ca", tmp_path))
    assert 'href="json:' in html and "Ca_cimbpt.html (not yet)" in html
    life = _kinds(O.produces(STAGE_BY_ID["lifetimes"], "Sr", tmp_path))
    assert "Grotrian diagram" not in life["read"].text            # a one-electron page: not for Sr
    na = _kinds(O.produces(STAGE_BY_ID["lifetimes"], "Na", tmp_path))
    assert "Grotrian diagram" in na["read"].text
    assert O.produces(STAGE_BY_ID["tweezer"], "Sr", tmp_path)[-1].kind == "shown"


def test_figures_inputs_of_a_two_valence_atom():
    assert T.inputs_of("grotrian", {}, "Sr") == ["cimbpt"] and T.inputs_of("grotrian", {}) == ["rydberg", "lifetimes"]
    assert T.inputs_of("cascade", {}, "Ca") == ["cimbpt", "lifetimes"] and T.inputs_of("radial", {}, "Sr") == []


def test_ci_mbpt_page_from_a_saved_run(tmp_path):
    from qali.pipelines import cimbpt

    doc = dict(element="Sr", label="Sr", levels=[dict(label="5s² 1S0", J=0, parity=1, energy_cm=0.0)], lines=[],
               spectra=[], terms="CI")
    src = tmp_path / "Sr_cimbpt.json"
    src.write_text(json.dumps(doc), encoding="utf-8")
    assert cimbpt.main(["--from-json", str(src), "--output-dir", str(tmp_path / "plots")]) == 0
    assert (tmp_path / "plots" / "Sr" / "Sr_cimbpt.html").is_file()
    assert cimbpt.main(["--from-json", str(src), "--name", "mine", "--output-dir", str(tmp_path / "plots")]) == 0
    assert (tmp_path / "plots" / "Sr" / "mine.html").is_file()
    bad = tmp_path / "Sr_x.json"
    bad.write_text("{}", encoding="utf-8")
    assert cimbpt.main(["--from-json", str(bad), "--output-dir", str(tmp_path / "plots")]) == 1
