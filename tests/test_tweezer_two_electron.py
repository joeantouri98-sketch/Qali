"""Optical tweezer stage and Figures templates, two-electron mode (Mg, Ca, Sr, Ba)."""
from __future__ import annotations

import json

import pytest

from qali.core.species_data import TWO_ELECTRON_PENDING, mode_note
from qali.pipelines import blackbody, lifetimes, polarizability, tweezer


def _doc():
    lv = [("5s² 1S0", 0, 1, 0.0), ("5s5p 3P0", 0, -1, 14662.0), ("5s5p 3P1", 1, -1, 14851.6),
          ("4d5s 3D1", 1, 1, 18186.1), ("5s5p 1P1", 1, -1, 21840.6)]
    levels = [dict(label=a, J=J, parity=p, energy_cm=e, composition=[], lifetime_s=None) for a, J, p, e in lv]
    spectra = [dict(level=0, states=[[1.0, -1, 14851.6, 0.16, "5s5p 3P1"], [1.0, -1, 21840.6, 5.25, "5s5p 1P1"]]),
               dict(level=1, states=[[1.0, 1, 18186.1, 2.7, "4d5s 3D1"]]),
               dict(level=3, states=[[0.0, -1, 14662.0, 2.7, "5s5p 3P0"], [1.0, -1, 14851.6, 2.3, "5s5p 3P1"],
                                     [1.0, -1, 21840.6, 0.03, "5s5p 1P1"]])]
    line = lambda up, lo, d: dict(upper=up, lower=lo, wavelength_nm=0.0, d_au=d, d_bare_au=d, A_s=0.0)  # noqa: E731
    lines = [line("5s5p 3P1", "5s² 1S0", 0.16), line("5s5p 1P1", "5s² 1S0", 5.25),
             line("4d5s 3D1", "5s5p 3P0", 2.7), line("4d5s 3D1", "5s5p 3P1", 2.3), line("5s5p 1P1", "4d5s 3D1", 0.03)]
    return dict(element="Sr", Z=38, levels=levels, lines=lines, spectra=spectra, clock=None, terms="CI+Sigma1+Sigma2")


@pytest.fixture()
def ws(tmp_path):
    from qali.core.workspace import Workspace, set_active
    w = Workspace(root=tmp_path)
    w.data_json_dir.mkdir(parents=True)
    (w.data_json_dir / "Sr_cimbpt.json").write_text(json.dumps(_doc()), encoding="utf-8")
    set_active(w)
    yield w
    set_active(None)


def _tw(w):
    return json.loads((w.data_json_dir / "Sr_tweezer.json").read_text(encoding="utf-8"))


def test_no_stage_is_waiting_for_a_two_electron_mode():
    assert TWO_ELECTRON_PENDING == ()
    assert mode_note("tweezer", "Sr") == ""


def test_tweezer_reads_the_ci_lines_with_or_without_the_polarizability_file(ws):
    d = str(ws.data_json_dir)
    assert lifetimes.main(["Sr"]) == 0
    assert tweezer.main(["Sr", "--data-dir", d, "--wl", "1064", "--n-grid", "100"]) == 0
    direct = _tw(ws)                                        # no polarizability file: built from Sr_cimbpt.json
    assert polarizability.main(["Sr", "--data-dir", d, "--n-grid", "200"]) == 0
    assert tweezer.main(["Sr", "--data-dir", d, "--wl", "1064", "--n-grid", "100"]) == 0
    cached = _tw(ws)
    assert direct["mode"] == cached["mode"] == "two-electron"
    assert direct["gs_label"] == "5s² 1S0" and direct["mass_amu"] == pytest.approx(87.905612)
    assert direct["n_with_gamma"] == 2                      # 3P1 and 1P1 have lifetimes
    a, b = direct["point"], cached["point"]
    assert a["alpha_re_au"] == pytest.approx(b["alpha_re_au"], rel=1e-9)
    assert a["R_sc_Hz"] == pytest.approx(b["R_sc_Hz"], rel=1e-9) and a["R_sc_Hz"] > 0
    assert a["top_channels"][0]["label"] == "5s5p 1P1"
    assert tweezer.main(["Sr", "--data-dir", d, "--wl", "1064", "--n-grid", "100", "--ci-energies"]) == 0
    assert _tw(ws)["point"]["alpha_re_au"] != pytest.approx(b["alpha_re_au"], rel=1e-6)   # CI, not NIST energies


def test_figures_for_a_two_electron_atom(ws, tmp_path):
    from qali.figures import templates as T

    d = str(ws.data_json_dir)
    assert lifetimes.main(["Sr"]) == 0
    assert polarizability.main(["Sr", "--data-dir", d, "--n-grid", "200"]) == 0
    assert blackbody.main(["Sr", "--data-dir", d, "--output-dir", str(tmp_path / "plots")]) == 0
    r = T.grotrian({}, "Sr", d, {})                          # the CI+MBPT level diagram
    assert "two valence electrons" in r.notes[0]
    r = T.cascade({"state": "5s5p 1P1"}, "Sr", d, {})
    assert r.panels[0].xticklabels == ["$^1$S", "$^1$P"]   # LS columns of the levels shown
    r = T.blackbody({"view": "shifts"}, "Sr", d, {})
    head, rows = r.table
    assert head[-1] == "shift_clock_hz" and rows
    bb = json.loads((ws.data_json_dir / "Sr_blackbody.json").read_text(encoding="utf-8"))
    i = bb["shift_curve"]["T_K"].index(min(bb["shift_curve"]["T_K"], key=lambda t: abs(t - 300.0)))
    assert rows[i][3] == pytest.approx(bb["shift_curve"]["dyn_ex_hz"][i] - bb["shift_curve"]["dyn_gs_hz"][i])
    r = T.blackbody({"view": "rates"}, "Sr", d, {})
    assert r.table[1][0][0] == "5s² 1S0"                     # lowest level first
    for name in ("scaling", "radial"):
        with pytest.raises(T.TemplateError, match="two valence electrons"):
            T.TEMPLATES[name][1]({}, "Sr", d, {})
    with pytest.raises(T.TemplateError, match="run the Rydberg stage"):     # Sr has its LS series
        T.TEMPLATES["quantum_defects"][1]({}, "Sr", d, {})
