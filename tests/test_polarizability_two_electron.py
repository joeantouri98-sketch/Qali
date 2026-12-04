"""Polarizability stage, two-electron mode: the CI+MBPT dipole spectra as transition lists."""
from __future__ import annotations

import json
import math

import pytest

from qali.core.paths import reference_path
from qali.pipelines import cimbpt, polarizability, polarizability_ci

H = 219474.6313702


def _alpha_zz(J, M, Jn, D, de_cm):
    """alpha_zz of |J M> through one level Jn (explicit 3j sum), a.u.  The 3j route is independent of
    alpha2, which is built from a 6j symbol."""
    from qali.physics.atomic_structure.angular import threej2
    w = threej2(2 * J, 2, 2 * Jn, -2 * M, 0, 2 * M)
    return 2.0 * (w * D) ** 2 / (de_cm / H)


@pytest.mark.parametrize("J,Jn", [(1, 0), (1, 1), (1, 2), (2, 1), (2, 3)])
def test_tensor_polarizability_matches_the_explicit_sums(J, Jn):
    D, de = 2.0, 20000.0
    t = [dict(_J=float(Jn), _d=D, _de_cm=de)]
    a0 = 2.0 / (3 * (2 * J + 1)) * D * D / (de / H)
    a2 = float(polarizability_ci.alpha2(t, float(J))[0])
    for M in range(J + 1):
        assert a0 + a2 * (3 * M * M - J * (J + 1)) / (J * (2 * J - 1)) == pytest.approx(_alpha_zz(J, M, Jn, D, de))
    assert float(polarizability_ci.alpha2(t, 0.0)[0]) == 0.0


def _doc():
    lv = [("5s² 1S0", 0, 1, 0.0), ("5s5p 3P0", 0, -1, 14662.0), ("5s5p 3P1", 1, -1, 14851.6),
          ("4d5s 3D1", 1, 1, 18186.1), ("5s5p 1P1", 1, -1, 21840.6)]
    levels = [dict(label=a, J=J, parity=p, energy_cm=e, composition=[], lifetime_s=None) for a, J, p, e in lv]
    spectra = [dict(level=0, states=[[1.0, -1, 14851.6, 0.16, "5s5p 3P1"], [1.0, -1, 21840.6, 5.25, "5s5p 1P1"],
                                     [1.0, -1, 50000.0, 0.5, ""]]),
               dict(level=1, states=[[1.0, 1, 18186.1, 2.7, "4d5s 3D1"], [1.0, 1, 52000.0, 1.0, ""]]),
               dict(level=2, states=[[0.0, 1, 0.0, 0.16, "5s² 1S0"], [1.0, 1, 18186.1, 2.3, "4d5s 3D1"]])]
    return dict(Z=38, levels=levels, lines=[], spectra=spectra, clock=None, terms="CI+Sigma1+Sigma2")


def test_stage_sums_the_spectra_with_nist_energies(tmp_path):
    from qali.core.workspace import Workspace, set_active
    ws = Workspace(root=tmp_path)
    ws.data_json_dir.mkdir(parents=True)
    (ws.data_json_dir / "Sr_cimbpt.json").write_text(json.dumps(_doc()), encoding="utf-8")
    set_active(ws)
    try:
        d = str(ws.data_json_dir)
        assert polarizability.main(["Sr", "--data-dir", d, "--n-grid", "200"]) == 0
        out = json.loads((ws.data_json_dir / "Sr_polarizability.json").read_text(encoding="utf-8"))
        assert polarizability.main(["Sr", "--data-dir", d, "--n-grid", "200", "--excited", "5s5p 3P1"]) == 0
        tens = json.loads((ws.data_json_dir / "Sr_polarizability.json").read_text(encoding="utf-8"))
    finally:
        set_active(None)
    nist = cimbpt.neutral_levels("Sr", str(reference_path("NIST Levels")))
    core = 5.748                                                    # Sr2+ from the ion-core table (no clock here)
    expect = core + sum(2 / 3 * D * D / (e / H) for e, D in ((nist["5s5p 3P1"], 0.16), (nist["5s5p 1P1"], 5.25)))
    expect += 2 / 3 * 0.25 / (50000.0 / H)                          # above the ionization limit: CI energy
    assert out["mode"] == "two-electron" and out["excited_label"] == "5s5p 3P0"
    assert out["alpha0_au"] == pytest.approx(expect, rel=1e-4)
    srcs = {t["other_label"]: t["source"] for t in out["transitions_gs"]}
    assert srcs["continuum"] == "continuum" and srcs["core"] == "core" and srcs["5s5p 1P1"] == "CI+MBPT"
    assert any(abs(t["wl_nm"] - 1e7 / nist["5s5p 1P1"]) < 1e-3 for t in out["transitions_gs"])
    assert out["tune_out_nm"] and out["C6_au"] > 0 and out.get("published_lines") is None
    t = tens["tensor"]["excited"]
    assert t["state"] == "5s5p 3P1" and t["J"] == 1.0 and math.isfinite(t["alpha2_static_au"])
