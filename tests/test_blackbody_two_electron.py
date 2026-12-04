"""Blackbody stage, two-electron mode: shifts from the CI+MBPT spectra, rates between the CI levels."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qali.core import level_labels
from qali.physics import blackbody_core as B
from qali.pipelines import blackbody, lifetimes, polarizability


def test_two_electron_labels_in_the_rate_graph():
    assert B.label_degeneracy("5s5p 3P1") == 3 and B.label_degeneracy("4d5s 1D2") == 5
    assert B.label_degeneracy("3p3/2") == 4 and B.label_degeneracy("4s") == 2
    assert level_labels.excited_electron("4d5s 3D1") == (4, "d")
    assert level_labels.excited_electron("5s6s 3S1") == (6, "s")
    assert level_labels.excited_electron("5p3/2") is None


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


def test_stage_writes_shifts_and_rates(tmp_path):
    from qali.core.workspace import Workspace, set_active
    ws = Workspace(root=tmp_path)
    ws.data_json_dir.mkdir(parents=True)
    (ws.data_json_dir / "Sr_cimbpt.json").write_text(json.dumps(_doc()), encoding="utf-8")
    d = str(ws.data_json_dir)
    set_active(ws)
    try:
        assert lifetimes.main(["Sr"]) == 0
        assert polarizability.main(["Sr", "--data-dir", d, "--n-grid", "200"]) == 0
        assert blackbody.main(["Sr", "--data-dir", d, "--output-dir", str(tmp_path / "plots")]) == 0
        bb = json.loads((ws.data_json_dir / "Sr_blackbody.json").read_text(encoding="utf-8"))
        pol = json.loads((ws.data_json_dir / "Sr_polarizability.json").read_text(encoding="utf-8"))
        life = json.loads((ws.data_json_dir / "Sr_lifetimes.json").read_text(encoding="utf-8"))
    finally:
        set_active(None)
    assert bb["mode"] == "two-electron" and bb["excited_label"] == "5s5p 3P0"
    assert bb["alpha0_gs_au"] == pytest.approx(pol["alpha0_au"], rel=1e-6)
    d_alpha = bb["alpha0_ex_au"] - bb["alpha0_gs_au"]
    assert bb["shift_diff_hz_at_T"] == pytest.approx(B.bbr_static_shift_hz(d_alpha, 300.0), rel=1e-4)
    assert bb["dyn_diff_hz_at_T"] < bb["shift_diff_hz_at_T"] < 0             # the 3D1 line adds a negative part
    assert bb["transition_nu_hz"] == pytest.approx(bb["level_energies_cm"]["5s5p 3P0"] * 2.99792458e10)
    rates = {r["state"]: r for r in bb["rates"]["states"]}
    p0 = rates["5s5p 3P0"]                                                    # metastable: absorption only
    ch = next(c for c in life["lifetimes"] if c["state"] == "4d5s 3D1")["channels"]
    a = next(c for c in ch if c["lower_label"] == "5s5p 3P0")
    nbar = B.nbar_photon(B.omega_from_nm(a["wavelength_nm"]), 300.0)
    assert p0["Gamma_rad_s"] == 0 and p0["Gamma_BBR_s"] == pytest.approx(a["A_s"] * 3 * nbar, rel=1e-3)
    page = (tmp_path / "plots" / "Sr" / "Sr_blackbody.html").read_text(encoding="utf-8")
    assert '"ci":' in page and "5s5p 3P0" in page


def test_clock_lifetime_adds_the_hyperfine_decay_to_the_bbr_quench(tmp_path):
    """87Sr 3P0: Lifetimes reports the hyperfine-induced decay apart; Blackbody adds the level's BBR quench."""
    import shutil

    from qali.core.workspace import Workspace, set_active
    from qali.pipelines import hyperfine
    ws = Workspace(root=tmp_path)
    ws.data_json_dir.mkdir(parents=True)
    (ws.data_json_dir / "Sr_cimbpt.json").write_text(json.dumps(_doc()), encoding="utf-8")
    res = Path(hyperfine.__file__).parents[1] / "resources" / "data_json"
    for name in ("nuclear_data.json", "Sr_hf_constants.json"):
        shutil.copy(res / name, ws.data_json_dir / name)
    d = str(ws.data_json_dir)
    set_active(ws)
    try:
        assert lifetimes.main(["Sr"]) == 0
        assert blackbody.main(["Sr", "--data-dir", d, "--output-dir", str(tmp_path / "plots")]) == 0
        life = json.loads((ws.data_json_dir / "Sr_lifetimes.json").read_text(encoding="utf-8"))
        bb = json.loads((ws.data_json_dir / "Sr_blackbody.json").read_text(encoding="utf-8"))
    finally:
        set_active(None)
    h = life["hyperfine_induced"]
    assert h["state"] == "5s5p 3P0" and h["isotope"] == "Sr-87" and h["basis"].startswith("calibrated")
    assert h["lifetime_s"] == pytest.approx(150.5, abs=1) and h["A_s"] == pytest.approx(1 / h["lifetime_s"])
    assert "5s5p 3P0" not in {r["state"] for r in life["lifetimes"]}         # not the lab isotope's (88Sr)
    c = bb["clock_3P0"]
    p0 = next(r for r in bb["rates"]["states"] if r["state"] == "5s5p 3P0")
    assert c["Gamma_BBR_s"] == pytest.approx(p0["Gamma_BBR_s"], rel=1e-9)
    d1 = next(r for r in life["lifetimes"] if r["state"] == "4d5s 3D1")       # the only partner: 3D1
    br0 = next(ch["branching_ratio"] for ch in d1["channels"] if ch["lower_label"] == "5s5p 3P0")
    assert c["returns"]["4d5s 3D1"] == pytest.approx(br0, abs=1e-6) and 0.3 < br0 < 0.9
    assert c["Gamma_quench_E1_s"] == pytest.approx(p0["Gamma_BBR_s"] * (1 - br0), rel=1e-5)
    m1 = c["m1"]                                       # M1 3P0 -> 3P1: S = 2 (g_s - 1)^2 alpha^2 mu_B^2
    E = bb["level_energies_cm"]
    lam_A = 1e8 / (E["5s5p 3P1"] - E["5s5p 3P0"])
    assert m1["partner"] == "5s5p 3P1" and m1["wavelength_nm"] == pytest.approx(lam_A / 10)
    assert m1["A_s"] == pytest.approx(2.6973e13 * 2 * 1.0023193 ** 2 * h["alpha_3P1"] ** 2 / (3 * lam_A ** 3))
    assert c["Gamma_M1_s"] == pytest.approx(3 * m1["A_s"] * B.nbar_photon(B.omega_from_nm(m1["wavelength_nm"]), 300.0))
    assert c["Gamma_quench_s"] == pytest.approx(c["Gamma_quench_E1_s"] + c["Gamma_M1_s"], rel=1e-12)
    assert c["tau_s"] == pytest.approx(1 / (h["A_s"] + c["Gamma_quench_s"]), rel=1e-9)
    i300 = min(range(len(c["T_sweep_K"])), key=lambda i: abs(c["T_sweep_K"][i] - 300))
    assert c["tau_sweep_s"][0] > c["tau_sweep_s"][i300] > c["tau_sweep_s"][-1]   # hotter: more quench
    assert c["tau_sweep_s"][0] == pytest.approx(h["lifetime_s"], rel=0.01)         # 50 K: about hyperfine alone
    page = (tmp_path / "plots" / "Sr" / "Sr_blackbody.html").read_text(encoding="utf-8")
    assert '"hfs":{"s":"5s5p 3P0","iso":"Sr-87"' in page and '"ret":{' in page and '"m1":[' in page


def test_no_clock_lifetime_without_the_hyperfine_files(tmp_path):
    from qali.pipelines.lifetimes_ci import hyperfine_induced
    assert hyperfine_induced("Sr", str(tmp_path), _doc(), {}) is None
