"""Rydberg series of Mg (Rafiq et al. 2007 + NIST triplets) and Ba (MQDT of Aymar & Robaux 1979, Armstrong,
Wynne & Esherick 1979, Aymar & Camus 1983): the series, the Lu-Fano models against the papers, the stages."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from qali.core import species_data as sd
from qali.core.paths import reference_path
from qali.physics import mqdt as M
from qali.physics.rydberg_two import TWO_ELECTRON_DEFECTS, TwoElectronSeries, ritz
from qali.pipelines.cimbpt import neutral_levels


@pytest.fixture(scope="module")
def mg():
    return TwoElectronSeries("Mg", neutral_levels("Mg", str(reference_path("NIST Levels"))))


@pytest.fixture(scope="module")
def ba():
    return TwoElectronSeries("Ba", neutral_levels("Ba", str(reference_path("NIST Levels"))))


def test_mg_series_against_nist(mg):
    chk = mg.check_against_nist()
    assert set(chk) >= {"1P1", "1D2", "3S1", "3P1", "3D2", "3F3"}
    assert all(rms < 0.35 for _k, rms in chk.values())
    assert chk["1P1"][0] == 40 and chk["1P1"][1] < 0.15                  # Rafiq's constant 1.046, n = 20-59
    lv = mg.level(30, 2, "1D2")
    assert lv.source == "quantum defect" and lv.defect == pytest.approx(0.602)
    assert mg.level(10, 0, "1S0").source == "NIST" and mg.level(11, 0, "1S0").source == "quantum defect"
    assert mg.mqdt_model("1D2") is None and not mg.has_mqdt                 # Mg: no MQDT


def _paper(model, shift_from):
    """The model with its limits back at the paper's own values (to compare with the paper's numbers)."""
    d = shift_from - M.BA_IS
    return dataclasses.replace(model, limits_cm=tuple(x + d for x in model.limits_cm),
                               ionization_cm=model.ionization_cm + d)


def _near(levels, e):
    return min(levels, key=lambda x: abs(x - e)) - e


@pytest.mark.parametrize("model", M.BA_MODELS, ids=lambda m: m.name)
def test_ba_models_are_orthogonal(model):
    U = model.U(41900.0)
    assert np.abs(U @ U.T - np.eye(len(U))).max() < 2e-3


def test_ba_models_give_the_papers_calculated_energies():
    j2 = _paper(M.BA_J2_EVEN, 42035.02)                                     # Aymar & Robaux table 3
    lv = j2.levels(41100, 42006)
    for e in (41164.593, 41204.665, 41956.183, 42005.809):                  # 14d 3D2, 5d7d 3F2, 40d, 64d 1D2
        assert abs(_near(lv, e)) < 0.03
    lv = M.BA_J1_ODD.levels(40800, 41993)                                   # Armstrong table IV (8 channels)
    for e in (40893.76, 41618.32, 41951.14, 41992.38):                      # 5d8p 3D, 20p 1P, 40p 3P, 55p 1P
        assert abs(_near(lv, e)) < 0.04
    rev = dataclasses.replace(M.BA_J1_ODD, rotations=M.BA_J1_ODD.rotations[::-1])
    assert abs(_near(rev.levels(40800, 41000), 40893.76)) > 1.0             # the rotation order matters
    s0 = _paper(M.BA_1S0, 42035.04)                                          # Aymar et al. 1978, table I
    lv = s0.levels(41300, 41960)
    for e in (41363.089, 41466.193, 41441.276, 41781.321, 41949.357):     # 17s, 18s, 5d7d 3P0, 25s, 40s
        assert abs(_near(lv, e)) < 0.01
    lv = M.BA_3P0.levels(40900, 41980)                                      # Post et al. 1985, tables 1, 3-5
    for e in (41615.901, 41874.832, 41978.695):
        assert abs(_near(lv, e)) < 0.01
    lv = M.BA_3P2.levels(41500, 41981)
    for e in (41755.488, 41759.919, 41875.262, 41951.246, 41980.274):     # 20f 3F2, 5d8p, 30p, 40p 3P2, 45f
        assert abs(_near(lv, e)) < 0.02
    lv = M.BA_J3_ODD.levels(41700, 41950)
    for e in (41756.145, 41769.363, 41912.942):                            # 20f 3F3, 20f 1F3, 30f 1F3
        assert abs(_near(lv, e)) < 0.1
    lv = M.BA_3F4.levels(41700, 41920)
    assert abs(_near(lv, 41911.852)) < 0.01


def test_ba_1s0_admixtures_as_aymar_1978():
    """Channel admixtures Z² of table IV (6sns 1S0, 5dnd 1S0, 5dnd 3P0): the amplitude formula and Ū."""
    m = _paper(M.BA_1S0, 42035.04)
    lv = m.levels(37000, 41500)
    for e, z in ((38663.746, (0.624, 0.369, 0.006)), (38923.900, (0.417, 0.577, 0.003)),
                 (41441.221, (0.347, 0.069, 0.583))):
        f = m.state(min(lv, key=lambda x: abs(x - e))).fractions
        assert [f["6sns 1S0"], f["5dnd 1S0"], f["5dnd 3P0"]] == pytest.approx(z, abs=0.002)


def test_ba_names_pass_over_the_5d7d_perturber(ba):
    st = {(n, t): s for n, t, s in ba.model_states(M.BA_J2_EVEN, 40) if n is not None}
    sh = M.BA_IS - 42035.02
    assert st[(26, "1D2")].energy_cm == pytest.approx(41831.906 + sh, abs=0.2)    # 6s26d 1D2 (AR table 3)
    assert st[(27, "1D2")].energy_cm == pytest.approx(41852.055 + sh, abs=0.2)
    named = [s.energy_cm for (_n, _t), s in st.items()]
    assert all(abs(e - (41841.66 + sh)) > 1 for e in named)               # 5d7d 1D2: no 6snd name
    assert st[(30, "3D2")].fractions["6snd 1D2"] > 0.1                     # strong 1D2/3D2 mixing


def test_ba_levels_and_fits_join_the_mqdt(ba):
    tab = TWO_ELECTRON_DEFECTS["Ba"]
    for term in ("1S0", "3S1", "1P1", "3P0", "3P1", "3P2", "1D2", "3D1", "3D2", "3D3", "3F2", "1F3", "3F3", "3F4"):
        c = tab[term]
        model = ba.mqdt_model(term)
        st = {n: s for n, t, s in ba.model_states(model, 62) if t == term}
        for n in (c["n_min"], c["n_min"] + 12):
            e_fit = ba.ip_cm - ba.r_cm / (n - ritz(c, n)) ** 2
            assert e_fit == pytest.approx(st[n].energy_cm, abs=0.01), (term, n)
        below = ba.level(c["n_min"] - 1, "spdf".index(term[1].lower()), term)
        assert below.source.startswith("MQDT")
    assert ba.level(20, 1, "1P1").source == "NIST" and ba.level(30, 1, "1P1").source == "MQDT"
    assert ba.level(48, 0, "3S1").source == "quantum defect, extrapolated"
    assert ba.level(8, 3, "1F3") is None                                   # below Post et al.'s model, not in NIST


def test_stages_run_for_mg_and_ba(tmp_path):
    from qali.pipelines import pair, rydberg, stark
    d, o = tmp_path / "data", tmp_path / "plots"
    assert not any(sd.stage_unavailable(s, el) for s in ("rydberg", "stark", "pair") for el in ("Mg", "Ba"))
    from qali.core.workspace import Workspace, set_active
    ws = Workspace(root=tmp_path / "ws")
    set_active(ws)
    try:
        assert rydberg.main(["Ba", "--n-max", "40"]) == 0
        doc = json.loads((ws.data_json_dir / "Ba_rydberg.json").read_text(encoding="utf-8"))
    finally:
        set_active(None)
    assert doc["core"] == "6s" and len(doc["mqdt"]["models"]) == len(M.BA_MODELS)
    assert {lv["source"] for lv in doc["levels"]} >= {"NIST", "MQDT", "quantum defect"}
    assert pair.main(["Ba", "--state", "40p 1P1", "--points", "6", "--n-range", "1",
                      "--data-dir", str(d), "--output-dir", str(o)]) == 0
    p = json.loads((d / "Ba_pair.json").read_text(encoding="utf-8"))
    assert p["two_electron"]["mixing"] and "Aymar" in p["two_electron"]["mixing_text"]
    assert stark.main(["Mg", "--state", "30s 1S0", "--points", "6", "--n-range", "1",
                       "--data-dir", str(d), "--output-dir", str(o)]) == 0
    s = json.loads((d / "Mg_stark.json").read_text(encoding="utf-8"))
    assert s["polarizability"]["alpha0"] > 0


def test_ba_channel_amplitudes(ba):
    """High members are almost pure 6snl; the 5d7d 1D2 perturber is mostly 5dnd (Aymar & Robaux)."""
    for model in M.BA_MODELS:
        for _n, t, st in ba.model_states(model, 62):
            if _n == 60:
                assert st.rydberg_weight > 0.97, (model.name, t)
                assert st.residual < 1e-6
    e = M.BA_J2_EVEN.levels(41838, 41845)
    pert = M.BA_J2_EVEN.state(e[0])
    assert pert.rydberg_weight < 0.7 and sum(v for k, v in pert.fractions.items() if k.startswith("5d")) > 0.3


# Amemiya et al., Spectrochim. Acta B 136, 45 (2017), tables 1 and 2 (0.3 cm-1 laser linewidth; J unresolved)
AMEMIYA_3P01 = (21, [61393.89, 61419.77, 61442.05, 61461.39, 61478.46, 61493.55, 61506.74, 61519.14, 61530.21,
                     61539.72, 61548.16, 61556.06, 61562.72, 61569.59, 61575.41, 61581.01, 61585.74, 61590.33,
                     61594.91, 61598.34, 61602.50, 61605.39, 61608.76, 61611.42, 61613.78, 61616.56, 61618.80,
                     61621.11, 61623.38, 61625.39, 61627.26])
AMEMIYA_3F23 = (26, [61508.77, 61519.89, 61530.66, 61539.96, 61548.63, 61556.80, 61563.49, 61570.14, 61575.94,
                     61581.66, 61586.12, 61590.52, 61594.72, 61598.59, 61602.50, 61605.53, 61608.66, 61611.73,
                     61614.13, 61616.71, 61618.99, 61621.76, 61623.09, 61625.56, 61627.10, 61628.61, 61630.37,
                     61631.94, 61633.38, 61635.06])


@pytest.mark.parametrize("data, l, terms", [(AMEMIYA_3P01, 1, ("3P0", "3P1")), (AMEMIYA_3F23, 3, ("3F2", "3F3"))])
def test_mg_triplet_fits_meet_the_measured_high_n_levels(mg, data, l, terms):
    """Qali's Mg triplet P and F fits (NIST n <= 9 and <= 15, extrapolated) against Amemiya et al.'s levels at
    n = 21-55: within their resolution (offset 0.13 and 0.08 cm-1, scatter 0.25 and 0.22, as their own fit's)."""
    n0, E = data
    E = np.asarray(E)
    for t in terms:
        q = np.array([mg.level(n0 + k, l, t).energy_cm for k in range(len(E))])
        r = E - q
        assert abs(r.mean()) < 0.2 and r.std() < 0.3
