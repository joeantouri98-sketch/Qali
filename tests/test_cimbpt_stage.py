"""The cimbpt pipeline: CLI run on a small Ca basis, NIST parsing of a neutral two-electron atom."""
from __future__ import annotations

import json

import pytest

from qali.core.paths import reference_path
from qali.pipelines import cimbpt


def test_neutral_levels_are_read_by_configuration_and_term(tmp_path):
    rows = [("4p6.5s2", "1S", "0", "0.000000"), ("5s.5p", "3P*", "1", "1.7983"),
            ("5s.4d", "3D", "1", "2.2514"), ("5p2", "3P", "0", "4.3"), ("5s.5p", "3P*", "1", "[9.9]")]
    lines = ["Configuration,Term,J,Prefix,Level (eV),Suffix,Uncertainty (eV),Reference"]
    lines += [",".join(f'"=""{v}"""' for v in (c, t, j, "", e, "", "", "")) for c, t, j, e in rows]
    (tmp_path / "two_valence").mkdir()
    (tmp_path / "two_valence" / "Sr.csv").write_text("\n".join(lines), encoding="utf-8")
    got = cimbpt.neutral_levels("Sr", str(tmp_path))
    assert set(got) == {"5s² 1S0", "5s5p 3P1", "4d5s 3D1", "5p² 3P0"}
    assert got["5s5p 3P1"] == pytest.approx(1.7983 * cimbpt.EV_TO_CM)


def test_scaling_targets_come_from_the_ion_table():
    t = cimbpt.ion_targets("Sr", str(reference_path("NIST Levels")))
    assert t[-1] == pytest.approx(-88964, abs=5)                   # Sr+ ionization energy
    assert t[2] == pytest.approx(14555.9 - 88964, abs=5)           # 4d3/2


def test_pipeline_writes_levels_lines_and_a_cache(tmp_path):
    args = ["Ca", "--per-kappa", "3", "--lmax", "1", "--mbpt-lmax", "2", "--sigma2-per-kappa", "2",
            "--j-max", "1", "--nroots", "2", "--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "plots")]
    assert cimbpt.main(args) == 0
    out = json.loads((tmp_path / "Ca_cimbpt.json").read_text(encoding="utf-8"))
    assert out["model"] == "cimbpt" and out["terms"] == "CI+Sigma1+Sigma2"
    labels = [lv["label"] for lv in out["levels"]]
    assert labels[0] == "4s² 1S0" and "4s4p 3P1" in labels and "4s4p 1P1" in labels
    assert any(ln["upper"] == "4s4p 1P1" and ln["lower"] == "4s² 1S0" for ln in out["lines"])
    assert (tmp_path / "Ca_cimbpt_cache.npz").is_file()
    page = (tmp_path / "plots" / "Ca" / "Ca_cimbpt.html").read_text(encoding="utf-8")
    assert "4s4p 1P1" in page and "$!" not in page
    from qali.figures import templates                      # the Figures tab's three views of the run
    for view in templates.CIMBPT_VIEWS:
        r = templates.cimbpt({"view": view}, "Ca", str(tmp_path), {})
        assert r.panels and r.notes and r.table[1]
    with pytest.raises(Exception, match="two s electrons"):
        cimbpt.run_element("Sr_c1", str(reference_path("NIST Levels")), str(tmp_path))


def test_bundled_neutral_tables_are_found_and_kept_apart():
    nist = str(reference_path("NIST Levels"))
    for el, label, cm in (("Sr", "5s5p 3P0", 14317.5), ("Mg", "3s3p 1P1", 35051.3), ("Ca", "4s4p 3P1", 15210.1),
                          ("Ba", "5d6s 3D1", 9034.0)):
        assert cimbpt.neutral_levels(el, nist)[label] == pytest.approx(cm, abs=0.5)
        assert cimbpt.find_nist_levels_file(el, data_dir=nist) is None      # not a one-valence table
