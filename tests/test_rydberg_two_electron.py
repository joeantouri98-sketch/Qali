"""Rydberg series of Sr and Ca: LS quantum-defect fits, NIST below their range, checked against NIST."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from qali.core import species_data as sd
from qali.core.paths import reference_path
from qali.physics import rydberg_two as R
from qali.pipelines.cimbpt import neutral_levels


@pytest.fixture(scope="module")
def series():
    nist_dir = str(reference_path("NIST Levels"))
    return {el: R.TwoElectronSeries(el, neutral_levels(el, nist_dir)) for el in ("Sr", "Ca")}


def test_terms_and_ritz():
    assert R.parse_term("3P1") == (1, 1, 1) and R.parse_term("1S0") == (0, 0, 0)
    assert R.ritz({"d0": 3.0, "d2": 0.5}, 23) == pytest.approx(3.0 + 0.5 / 400)


def test_every_fit_matches_nist_in_its_range(series):
    for el, ser in series.items():
        chk = ser.check_against_nist()
        assert chk, el
        for term, (k, rms) in chk.items():
            assert rms < 0.3, (el, term, rms)                                # cm-1
    assert series["Ca"].check_against_nist()["3P2"][0] >= 40              # n = 12-60 against NIST


def test_level_sources_and_labels(series):
    sr = series["Sr"]
    lv = sr.level(30, 0, "3S1")
    assert lv.label == "5s30s 3S1" and lv.source == "quantum defect"
    assert lv.binding_cm == pytest.approx(109736.631 / (30 - R.ritz(R.TWO_ELECTRON_DEFECTS["Sr"]["3S1"], 30)) ** 2)
    assert sr.level(6, 0, "1S0").source == "NIST" and sr.level(6, 0, "1S0").label == "5s6s 1S0"
    assert sr.level(60, 0, "1S0").source == "quantum defect"                # Brienza et al. measured to n = 62
    assert sr.level(70, 0, "1S0").source == "quantum defect, extrapolated"
    assert sr.level(24, 2, "3D1").source == "MQDT"      # below the fit, not in NIST: the MQDT model (fitted n 12-50)
    assert sr.level(10, 2, "3D1") is None             # below the model's fitted range too
    assert sr.level(20, 4, "1G4").source == "hydrogenic"
    assert [lv.n for lv in sr.series("1P1", 12)][:2] == [5, 6]           # 5s5p, 5s6p


def test_stage_writes_the_two_electron_json(tmp_path):
    from qali.core.workspace import Workspace, set_active
    from qali.pipelines import rydberg
    ws = Workspace(root=tmp_path)
    set_active(ws)
    try:
        assert rydberg.main(["Sr", "--n-max", "40"]) == 0
        doc = json.loads((ws.data_json_dir / "Sr_rydberg.json").read_text(encoding="utf-8"))
    finally:
        set_active(None)
    assert doc["mode"] == "two-electron" and doc["core"] == "5s" and doc["ground_state"] == "5s² 1S0"
    assert doc["nist_check"]["3P1"]["rms_cm"] < 0.3 and max(lv["n"] for lv in doc["levels"]) == 40
    assert not any(sd.stage_unavailable("rydberg", el) for el in ("Mg", "Ca", "Sr", "Ba"))

    from qali.figures import templates as T
    r = T.quantum_defects({}, "Sr", str(ws.data_json_dir), {})
    assert len(r.panels) == 4 and r.table[1]
    with pytest.raises(T.TemplateError, match="two valence"):
        T.scaling_laws({}, "Sr", str(ws.data_json_dir), {})


def test_ca_series_follow_gentile_1990(series):
    """Gentile, Hughey, Kleppner & Ducas, PRA 42, 440 (1990): 1P1 δ2 = -3.240869 (ARC has -0.324), the 3d5s
    perturber term of 3D1/3D2 (eq. 6), and fits valid for n >= 12 (so 3P1 fills NIST's n = 15-21 gap)."""
    ca = series["Ca"]
    tab = R.TWO_ELECTRON_DEFECTS["Ca"]
    c = tab["3D2"]
    x = 1.0 / (30 - c["d0"]) ** 2
    assert R.ritz(c, 30) == pytest.approx(c["d0"] + c["d2"] * x + c["alpha"] / (x - c["eps_p"]))
    chk = ca.check_against_nist()
    assert "3D1" not in chk                                              # NIST 3D1 ends at n = 20; the fit starts at 21
    for term in ("1P1", "3D2"):
        assert chk[term][0] >= 30 and chk[term][1] < 0.1, (term, chk[term])   # cm-1, n = 22-55
    for n in range(15, 22):
        lv = ca.level(n, 1, "3P1")
        assert lv is not None and lv.source == "quantum defect", n
    assert ca.level(14, 1, "3P1").source == "NIST"
    for term, l, n in (("1P1", 1, 14), ("3D1", 2, 13), ("3D2", 2, 14)):   # below the fit range, still close
        hit = ca.nist[(n, l, term)][1]
        assert abs(ca.ip_cm - ca.r_cm / (n - R.ritz(tab[term], n)) ** 2 - hit) < 0.2, (term, n)


def test_ca_3p0_follows_the_interval_rule(series):
    """Ca 4snp 3P0 has no measured levels above n = 8: built from 3P1 and 3P2 with Armstrong, Wynne & Esherick's
    interval ratio 2.07 (JOSA 69, 211 (1979)); δ0 = 1.97 as measured by Esherick et al. (Opt. Lett. 1, 19 (1977))."""
    ca = series["Ca"]
    assert ca.level(8, 1, "3P0").source == "NIST"
    for n in (9, 10, 11):                         # below the fit, no NIST level: the ratio on NIST 3P1 and 3P2
        e = {t: ca.level(n, 1, t) for t in ("3P0", "3P1", "3P2")}
        assert e["3P0"].source == "interval rule" and e["3P1"].source == e["3P2"].source == "NIST"
        assert e["3P1"].energy_cm - e["3P0"].energy_cm == pytest.approx(
            (e["3P2"].energy_cm - e["3P1"].energy_cm) / 2.07, abs=1e-9)
    defects = [ca.level(n, 1, "3P0").defect for n in range(7, 14)]       # smooth through n = 9-11 (1.977 -> 1.968)
    assert all(a > b for a, b in itertools.pairwise(defects)) and defects[0] - defects[-1] < 0.011
    assert R.TWO_ELECTRON_DEFECTS["Ca"]["3P0"]["d0"] == pytest.approx(1.97, abs=0.005)
    assert ca.level(12, 1, "3P0").source == "quantum defect"
    for n in (15, 20, 40, 60):                                          # 3P1 and 3P2 from their fits too
        e = {t: ca.level(n, 1, t).energy_cm for t in ("3P0", "3P1", "3P2")}
        assert e["3P0"] < e["3P1"] < e["3P2"]
        assert e["3P1"] - e["3P0"] == pytest.approx((e["3P2"] - e["3P1"]) / 2.07, abs=1e-3)


def test_ca_1d2_comes_from_nist_and_matches_gentile(series):
    """No Ritz form for the perturbed Ca 4snd 1D2; NIST to n = 62, within 0.15 cm-1 of Gentile's table III."""
    ca = series["Ca"]
    assert "1D2" not in R.TWO_ELECTRON_DEFECTS["Ca"]
    assert ca.level(62, 2, "1D2").source == "NIST" and ca.level(63, 2, "1D2") is None
    for n, d in ((25, 1.1213494), (40, 1.2400193), (55, 1.2713727)):      # Gentile et al. (1990), table III
        assert ca.level(n, 2, "1D2").energy_cm == pytest.approx(ca.ip_cm - ca.r_cm / (n - d) ** 2, abs=0.15)


def _armstrong_1d2(I_s=49305.99):
    """Armstrong, Esherick & Wynne, PRA 15, 180 (1977): their 1D2 model (table IV(b)), κ = 0, their I_s."""
    from qali.physics import mqdt as Q
    p = {"mu0": [0.801, 0.3375, 0.1840, 0.2130, 0.8696, 0.3390], "mu1_s": 0.439, "mu1_t": 0.176,
         "theta": [0.47684, 0.35245, 0.24216, 0.26923], "kappa": 0.0}
    m = Q.ca_j2_model(p)
    shift = I_s - Q.CA_IS
    import dataclasses
    return dataclasses.replace(m, ionization_cm=I_s, limits_cm=tuple(x + shift for x in m.limits_cm), mu_scale=I_s)


def test_ca_j2_reproduces_armstrong_table_ii():
    """Their calculated 4snd 1D2 term values (table II), which come out only with the Ca+ 3d5/2 limit."""
    m = _armstrong_1d2()
    calc = {7: 46199.73, 8: 46948.37, 10: 48083.22, 12: 48451.82, 15: 48760.43, 20: 49001.79, 30: 49173.87,
            40: 49232.96, 60: 49274.17}
    lv = m.levels(46100.0, m.ionization_cm - 0.1)
    for n, e in calc.items():
        d = min(lv, key=lambda x: abs(x - e)) - e
        assert abs(d) < (0.15 if n < 10 else 0.02), (n, d)


@pytest.mark.parametrize("n,lo,hi", [(15, 0.18, 0.26), (14, 0.01, 0.03), (16, 0.01, 0.03), (13, 0.0, 0.006),
                                     (17, 0.0, 0.007), (8, 0.0, 0.006), (9, 0.0, 0.003), (30, 0.0, 0.001)])
def test_ca_4snd_j2_mixing_is_localised_at_n15(series, n, lo, hi):
    """Weber, Lawrenz & Niemax, Phys. Scr. 34, 14 (1986): 22(4) % triplet in 4s15d 1D2 (fitted) and 1-2 % at
    n = 14, 16 (not fitted); Beigang et al. PRA 27, 587 (1983): weak at the n = 8/9 crossing, pure LS at high n."""
    ca = series["Ca"]
    a1, a3, g = ca.mqdt_mix(n, "1D2")
    b1, b3, _ = ca.mqdt_mix(n, "3D2")
    t = a3 ** 2 / (a1 ** 2 + a3 ** 2)
    assert lo <= t <= hi and b1 ** 2 / (b1 ** 2 + b3 ** 2) == pytest.approx(t, abs=0.02)
    assert a1 > 0 and b3 > 0 and 0.85 < a1 ** 2 + a3 ** 2 <= 1.0          # the rest: 3dns, 3dnd, 4pnp
    assert 1.0 <= g < 1.0 + t / 6 + 0.002


def test_ca_j2_model_fits_nist_and_armstrongs_perturbers():
    from qali.physics import mqdt as Q
    from qali.core.paths import reference_path as rp
    from qali.pipelines.cimbpt import neutral_levels as nl
    raw = nl("Ca", str(rp("NIST Levels")))
    m = Q.CA_J2_EVEN
    lv = m.levels(48000.0, m.ionization_cm - 0.5)
    dev = [min(lv, key=lambda x: abs(x - e)) - e for n in range(10, 63) for t in ("1D2", "3D2")
           if (e := raw.get(f"4s{n}d {t}")) is not None and e < m.ionization_cm - 0.6]
    assert len(dev) > 90 and float(np.median(np.abs(dev))) < 0.08 and max(map(abs, dev)) < 0.3
    # Armstrong et al. fig. 9(b): the state at 47449 cm-1 (NIST 3d5s 1D2) has the most 3d5s, ~12 %
    E = min(m.levels(47440.0, 47460.0), key=lambda x: abs(x - 47449.08))
    assert m.state(E).fractions["3dns 1D2"] == pytest.approx(0.12, abs=0.03)


def test_ca_mixing_only_where_it_matters(series):
    ca, sr = series["Ca"], series["Sr"]
    assert [sp for sp, _a in ca.mqdt_comps(15, "1P1")[0]] == [0]       # 1P1: a 3dnp share, no triplet
    assert ca.mqdt_comps(15, "3P0") is None                             # no published model
    assert ca.has_mqdt and ca.mixes(13, 17) and not ca.mixes(25, 35) and sr.mixes(40, 44)


def test_ca_stark_basis_mixes_only_near_the_crossing():
    from qali.physics.rydberg_stark import stark_two as T
    from qali.physics.rydberg_stark.stark import polarizability
    ca = R.TwoElectronSeries("Ca", neutral_levels("Ca", str(reference_path("NIST Levels"))))
    b = T.build_basis(ca, 15, 2, 0, 2, 0, 14, 16, 4, mixing=True)
    assert b.meta["mixing"] and {lv.S for lv in b.levels} == {0, 1}
    assert dict(b.levels[b.target].comps)[1] ** 2 == pytest.approx(0.22, abs=0.04)
    # outside the window: one spin, but the level keeps its MQDT Rydberg weight (no jump at the edge)
    one = T.build_basis(ca, 22, 2, 0, 2, 0, 22, 26, 25, mixing=True)
    two = T.build_basis(ca, 22, 2, 0, 2, 0, 20, 24, 25, mixing=True)
    pure = T.build_basis(ca, 22, 2, 0, 2, 0, 22, 26, 25, mixing=False)
    assert not one.meta["mixing"] and two.meta["mixing"] and {lv.S for lv in one.levels} == {0}
    assert polarizability(one) / polarizability(pure) == pytest.approx(0.975, abs=0.01)


def test_ca_1s0_reproduces_armstrong_table_i_and_fits_nist():
    """Armstrong et al. table III(b) gives their table I to 0.01 cm-1 from 4s7s (their I_s, the average 4p limit);
    the refit CA_1S0 also places 4s6s and 4p² (2.5 cm-1 off as printed)."""
    import dataclasses
    import math
    from qali.physics import mqdt as Q
    m = Q.ca_1s0_model({"mu0": [0.3486, 0.171899], "mu1": 0.073, "theta": math.atan2(0.2324, 0.97263)})
    m = dataclasses.replace(m, ionization_cm=49305.99, limits_cm=(49305.99, 49305.99 + 25303.01), mu_scale=49305.99)
    lv = m.levels(44000.0, 49305.9)
    for e in (44276.62, 45886.95, 47437.59, 48621.70, 48954.27, 49162.60, 49228.63):
        assert min(abs(x - e) for x in lv) < 0.01, e
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    c = Q.CA_1S0
    for lab, tol in (("4s6s 1S0", 0.05), ("4p² 1S0", 0.05), ("4s20s 1S0", 0.1), ("4s30s 1S0", 0.1)):
        E = min(c.levels(raw[lab] - 30, min(raw[lab] + 30, c.ionization_cm - 1)), key=lambda x: abs(x - raw[lab]))
        assert abs(E - raw[lab]) < tol, lab
        if lab == "4s6s 1S0":
            assert c.state(E).fractions["4pnp 1S0"] == pytest.approx(0.32, abs=0.03)


def test_ca_1s0_states_named_as_nist(series):
    from qali.pipelines.rydberg_two import mqdt_block
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    st = next(m for m in mqdt_block(series["Ca"], raw, 32)["models"] if m["terms"] == ["1S0"])["states"]
    named = [s for s in st if s["n"] is not None]
    assert all(s["nist_label"] in (None, f"4s{s['n']}s 1S0") for s in named)
    assert next(s for s in st if s.get("nist_label") == "4p² 1S0")["n"] is None       # the interloper: no n
    a = series["Ca"].mqdt_comps(6, "1S0", raw["4s6s 1S0"])
    assert a is not None and a[0][0][1] ** 2 == pytest.approx(0.68, abs=0.03)


def test_ca_3d1_model_fits_nist_and_gentile(series):
    """CA_3D1 (Armstrong et al.'s 4snd + 3dns parameters, refitted): NIST from n = 9 within 0.2 cm-1, Gentile's
    fit to 0.02, the 3dns share largest at 4s9d (~21 %); states named as NIST, 3d5s 3D1 unnamed."""
    from qali.physics import mqdt as Q
    from qali.pipelines.rydberg_two import mqdt_block
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    m, ca = Q.CA_3D1, series["Ca"]
    lv = m.levels(47500.0, m.ionization_cm - 0.5)
    for n in range(9, 21):
        e = raw[f"4s{n}d 3D1"]
        assert min(abs(x - e) for x in lv) < 0.2, n
    for n in (21, 33, 55):
        e = ca.level(n, 2, "3D1").energy_cm
        assert min(abs(x - e) for x in lv) < 0.02, n
    E9 = min(lv, key=lambda x: abs(x - raw["4s9d 3D1"]))
    assert m.state(E9).fractions["3dns 3D1"] == pytest.approx(0.21, abs=0.03)
    st = next(b for b in mqdt_block(ca, raw, 32)["models"] if b["terms"] == ["3D1"])["states"]
    assert all(s["nist_label"] in (None, f"4s{s['n']}d 3D1") for s in st if s["n"] is not None)
    assert next(s for s in st if s.get("nist_label") == "3d5s 3D1")["n"] is None


@pytest.mark.parametrize("term,share6", [("1P1", 0.24), ("3P1", 0.017), ("3P2", 0.018)])
def test_ca_4snp_models_fit_nist(series, term, share6):
    """CA_1P1/3P1/3P2 (Armstrong, Wynne & Esherick 1979, table VIII, refitted): NIST 4snp from n = 6 within
    0.25 cm-1, 3dnp share of 4s6p, and states named as NIST."""
    from qali.physics import mqdt as Q
    from qali.pipelines.rydberg_two import mqdt_block
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    m = Q.MODELS_BY_TERM[("Ca", term)]
    lv = m.levels(41000.0, m.ionization_cm - 0.5)
    for n in range(6, 63):
        e = raw.get(f"4s{n}p {term}")
        if e is not None and e < m.ionization_cm - 0.6:
            assert min(abs(x - e) for x in lv) < 0.25, n
    E6 = min(lv, key=lambda x: abs(x - raw[f"4s6p {term}"]))
    assert m.state(E6).fractions[f"3dnp {term}"] == pytest.approx(share6, abs=0.01 if term != "1P1" else 0.03)
    st = next(b for b in mqdt_block(series["Ca"], raw, 32)["models"] if b["terms"] == [term])["states"]
    assert all(s["nist_label"] in (None, f"4s{s['n']}p {term}") for s in st if s["n"] is not None)


def test_ca_1p1_places_the_unnumbered_43933_level():
    """NIST's Ca I "4s.np w 1P1" (43933.48 cm-1) shares the 3d4p perturber with 4s6p 1P1: the model has a state
    there (Armstrong et al.'s parameters as printed: 0.04 cm-1 off), with no n."""
    import math
    from qali.physics import mqdt as Q
    e_w = 5.4470569 * 8065.543937
    printed = Q.ca_4snp_model("1P1", {"mu0": [0.9659, 0.56613], "mu1": 0.213, "theta": math.asin(0.55769)})
    for m, tol in ((printed, 0.06), (Q.CA_1P1, 0.06)):
        E = min(m.levels(43800.0, 44100.0), key=lambda x: abs(x - e_w))
        assert abs(E - e_w) < tol and m.state(E).fractions["3dnp 1P1"] == pytest.approx(0.27, abs=0.03)


def test_unnumbered_nist_levels_are_read_on_request():
    """NIST gives Ca's 43933 cm-1 1P1 level as configuration '3p6.4s.np', term 'w 1P*' (no n): read only with
    unnumbered=True, as '4snp w 1P1'; the other three atoms have none."""
    d = str(reference_path("NIST Levels"))
    extra = {el: {k: v for k, v in neutral_levels(el, d, unnumbered=True).items() if k not in neutral_levels(el, d)}
             for el in ("Mg", "Ca", "Sr", "Ba")}
    assert list(extra["Ca"]) == ["4snp w 1P1"] and extra["Ca"]["4snp w 1P1"] == pytest.approx(43933.48, abs=0.01)
    assert not extra["Mg"] and not extra["Sr"] and not extra["Ba"]


def _with_unnumbered(el):
    return R.TwoElectronSeries(el, neutral_levels(el, str(reference_path("NIST Levels")), unnumbered=True))


def test_ca_perturber_levels_enter_the_ls_basis():
    """The NIST perturber states of the Ca models (4p² 1S0, 4snp w 1P1, 3d5s 1D2) join a basis that spans
    them, with n < 0 and their Rydberg share; the series members are unchanged."""
    from qali.physics.rydberg_stark import stark_two as T
    ca = _with_unnumbered("Ca")
    lv, _ = T.ls_levels(ca, (0,), 4, 9, 3)
    pert = {x.label: x for x in lv if x.n < 0}
    assert set(pert) == {"4p² 1S0", "4snp w 1P1", "3d5s 1D2"}
    w = pert["4snp w 1P1"]
    assert w.source == "NIST, perturber" and (w.l, w.S, w.J) == (1, 0, 1)
    assert w.comps[0] ** 2 == pytest.approx(0.73, abs=0.03)              # 27 % 3dnp
    assert w.binding_cm == pytest.approx(ca.ip_cm - 43933.48, abs=0.01)
    assert len({x.n for x in pert.values()}) == 3
    ca0 = _with_unnumbered("Ca")
    ca0.perturber_levels = lambda term: []                                 # type: ignore[method-assign]
    assert [x for x in lv if x.n > 0] == T.ls_levels(ca0, (0,), 4, 9, 3)[0]
    assert not [x for x in T.ls_levels(ca, (0,), 12, 18, 3)[0] if x.n < 0]   # none above n = 9


def test_perturbers_must_share_the_series_parity():
    """Ba 5d7d 3F3 (even, 41726.6 cm-1) is no perturber of the odd 6snf series: the model state there is
    6s19f 3F3 and keeps its n."""
    ba = _with_unnumbered("Ba")
    assert R._parity("5d7d 3F3") == 0 and R._parity("4snp w 1P1") == 1 and R._parity("4p² 1S0") == 0
    st = ba.model_states(ba.mqdt_model("3F3"), 25)
    assert any(n == 19 and t == "3F3" and abs(s.energy_cm - 41725.9) < 0.5 for n, t, s in st)
    assert ba.level(19, 3, "3F3") is not None
    assert not ba.perturber_levels("3F3")


def test_ca_3d3_fit_matches_beigang(series):
    """Ca 4snd 3D3 (Beigang et al., Phys. Scr. 26, 183 (1982)): NIST n = 10-20 (their levels) within their
    ±0.15 cm-1; their unresolved n >= 21 lines within 0.2; the high-n limit on the Landé interval rule from
    Gentile's 3D1/3D2 fits; 3D3 above 3D2 above 3D1."""
    ca = series["Ca"]
    t = R.TWO_ELECTRON_DEFECTS["Ca"]
    c = dict(t["3D3"])
    for n in range(10, 21):
        e = ca.ip_cm - ca.r_cm / (n - R.ritz(c, n)) ** 2
        assert abs(e - ca.nist[(n, 2, "3D3")][1]) < 0.2, n
    for n, e in {25: 49118.24, 30: 49177.13, 40: 49234.47, 50: 49260.64, 60: 49274.52}.items():
        lv = ca.level(n, 2, "3D3")
        assert lv.source.startswith("quantum defect") and abs(lv.energy_cm - e) < 0.2, n
    lim = {k: t[k]["d0"] - t[k]["alpha"] / t[k]["eps_p"] for k in ("3D1", "3D2", "3D3")}
    assert lim["3D3"] == pytest.approx(lim["3D2"] - 1.5 * (lim["3D1"] - lim["3D2"]), abs=1e-3)
    for n in (25, 40, 60):
        e1, e2, e3 = (ca.level(n, 2, k).energy_cm for k in ("3D1", "3D2", "3D3"))
        assert e1 < e2 < e3


def test_ca_triplet_f_fits_match_mueller(series):
    """Ca 4snf 3F2,3,4 = Müller et al.'s 1F3 levels plus their fine-structure splittings (EPJ D 12, 33 (2000),
    table 3) to 0.01 cm-1; NIST n = 6-11 to 0.035; 3F2 < 3F3 < 3F4 < 1F3 at every n."""
    ca = series["Ca"]
    f1 = {15: 48812.065, 20: 49028.934, 30: 49183.199}
    fs = {15: (-0.3899, -0.3762, -0.3577), 20: (-0.1342, -0.1280, -0.1198), 30: (-0.0338, -0.0319, -0.0295)}
    for n in f1:
        for j, term in enumerate(("3F2", "3F3", "3F4")):
            assert ca.level(n, 3, term).energy_cm == pytest.approx(f1[n] + fs[n][j], abs=0.01), (n, term)
    for term in ("3F2", "3F3", "3F4"):
        for n in range(6, 12):
            c = R.TWO_ELECTRON_DEFECTS["Ca"][term]
            if (n, 3, term) in ca.nist:
                assert abs(ca.ip_cm - ca.r_cm / (n - R.ritz(c, n)) ** 2 - ca.nist[(n, 3, term)][1]) < 0.035
    for n in (12, 20, 40, 80):
        e = [ca.level(n, 3, k).energy_cm for k in ("3F2", "3F3", "3F4", "1F3")]
        assert e == sorted(e), n


def test_ca_triplet_stark_basis_is_complete_above_n_20(series):
    """With 3D3 and 3F, a Ca triplet basis at n = 26-34 misses no series (before: 9 levels of each)."""
    from qali.physics.rydberg_stark import stark_two as T
    _lv, missing = T.ls_levels(series["Ca"], (1,), 26, 34, 5)
    assert not missing


def test_sr_singlets_follow_brienza_2023_and_meet_nist_and_the_mqdt(series):
    """Sr singlet fits of Brienza et al., PRA 108, 022815 (2023) (microwave, n = 50-73): their 1P1 defect at n = 60
    is 2.7299 (ARC's fit, n = 10-29, extrapolated to 2.7231: 0.4 GHz off at n = 50).  They meet NIST where the fits
    start (1P1 n = 17-20 within 0.03 cm-1, 1S0 n = 13-20 within 0.005) and Vaillant's 2024 MQDT models of 1P1
    and 1F3 (fitted to older data) within 0.03 and 0.016 cm-1 over n = 20-28 and 14-28."""
    sr = series["Sr"]
    assert 60 - sr.level(60, 1, "1P1").n_star == pytest.approx(2.72990, abs=2e-5)
    for term, l, ns, tol in (("1P1", 1, range(17, 21), 0.03), ("1S0", 0, range(13, 21), 0.005)):
        for n in ns:
            hit = sr.nist.get((n, l, term))
            if hit is not None:
                assert sr.level(n, l, term).energy_cm == pytest.approx(sr._nist_level(n, l, term, hit).energy_cm,
                                                                       abs=tol), (term, n)
    for term, l, ns, tol in (("1P1", 1, range(20, 29), 0.03), ("1F3", 3, range(14, 29), 0.016)):
        for n in ns:
            m = sr._mqdt_level(n, term)
            assert m is not None and abs(m.energy_cm - sr.level(n, l, term).energy_cm) < tol, (term, n)
