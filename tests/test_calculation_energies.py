"""One energy per level in every calculation (qdt_radial.energy_shift_eV, core/rydberg_defects.json) and s-p model
states solved at those energies (sp_model.matched_state)."""
import json
import math

import pytest

from qali.core.paths import reference_path
from qali.physics.qdt_radial import energy_shift_eV, level_defect, level_defects_from_rydberg, precision_defect

CM = 8065.544   # cm-1 per eV


def _qd(el):
    with reference_path("data_json", f"{el}_rydberg.json").open(encoding="utf-8") as fh:
        return level_defects_from_rydberg(json.load(fh))


def test_scattered_nist_levels_take_the_series_energy():
    """Li NIST 11p sits 3.3 cm-1 off the series (quoted +-0.97); Rb NIST np from 12p run 0.1-0.27 cm-1 above Li et al.
    (2003). Precise NIST levels below the published series' n_min keep their energy."""
    li, rb, na = _qd("Li"), _qd("Rb"), _qd("Na")
    assert energy_shift_eV(li, 11, "p") * CM == pytest.approx(3.34, abs=0.05)
    assert energy_shift_eV(rb, 30, "p", "1/2") * CM == pytest.approx(-0.21, abs=0.02)
    assert energy_shift_eV(na, 15, "s") == 0.0


def test_published_series_give_the_defect_from_n_min():
    """Rb 30p1/2 at Li, Mourachko, Noel & Gallagher, PRA 67, 052502 (2003): d0 2.6548849, d2 0.2900."""
    rb = _qd("Rb")
    assert precision_defect([2.6548849, 0.29], 30) == pytest.approx(2.6548849 + 0.29 / (30 - 2.6548849) ** 2)
    assert rb.precision[0] == 11 and level_defect(rb, 10, "p") == rb.levels[(10, "p")]
    c = (2 * (30 - precision_defect(rb.precision[1]["p1/2"], 30)) ** -2
         + 4 * (30 - precision_defect(rb.precision[1]["p3/2"], 30)) ** -2) / 6
    assert level_defect(rb, 30, "p") == pytest.approx(30 - c ** -0.5, abs=1e-12)


def test_model_states_sit_at_their_level_energies():
    """The model potential's own eigenvalue is off by 4.4e-4 in n* at Na 30s; low levels need no change."""
    from qali.physics.extrapolation.sp_model import calculation_model, matched_state

    m = calculation_model("Na")
    for n, l, j in ((3, 0, 0.5), (30, 0, 0.5), (30, 1, 1.5)):
        E = matched_state(m, n, l, j)[0]
        assert E == pytest.approx(m.energy_ha(n, l, j), rel=1e-12)
    eig = m.bound_state(30, 0, 0.5)[0]
    assert abs(1 / math.sqrt(-2 * eig) - 1 / math.sqrt(-2 * m.energy_ha(30, 0, 0.5))) > 2e-4


@pytest.mark.parametrize("el", ["Li", "Na", "K", "Rb", "Cs"])
def test_blackbody_shift_with_the_model_follows_numerov(el):
    """The dynamic shift takes its continuum part from the TRK remainder, which needs the f-values of a state to sum
    to 1 to ~1e-4. With the model's states at other energies than its line energies the shift zig-zagged (Na 33s
    -1.2 %, Li 29s -19 %); now it stays within 0.2 % of the self-consistent Numerov network and falls with n."""
    from qali.physics import blackbody_core as bc
    from qali.physics.polarizability_core import load_element

    data = load_element(el, str(reference_path("data_json")), verbose=False)
    model = [bc.rydberg_shift_for_state(f"{n}s", data, 300.0).shift_dyn_hz for n in (26, 27, 28)]
    data["sp_model"] = None
    numerov = [bc.rydberg_shift_for_state(f"{n}s", data, 300.0).shift_dyn_hz for n in (26, 27, 28)]
    assert model[0] > model[1] > model[2]
    for a, b in zip(model, numerov):
        assert a == pytest.approx(b, rel=0.002)


def test_a_one_j_nist_doublet_gets_its_partner():
    """NIST lists K 19p-21p3/2 only (Lorenzen & Niemax measured p1/2 to 18): the Rydberg stage adds p1/2 at the
    18p splitting scaled as n*^-3. Without it K 20s summed its f-values to 0.49 and its blackbody shift read
    1488 Hz against 2640 Hz."""
    with reference_path("data_json", "K_rydberg.json").open(encoding="utf-8") as fh:
        lv = {x["label"]: x for x in json.load(fh)["excitations"]}
    p1, p3 = lv["20p1/2"], lv["20p3/2"]
    assert p1["source"] == "QDT model" and p3["source"] == "NIST"
    ns = 20 - 1.7118                                          # K np: fine structure A/n*^3, A = 662.8 cm-1
    assert (p3["energy_eV"] - p1["energy_eV"]) * CM == pytest.approx(662.8 / ns ** 3, abs=0.01)   # 1e-6 eV rounding


def _defects(el):
    with reference_path("core", "rydberg_defects.json").open(encoding="utf-8") as fh:
        return json.load(fh)[el]["series"]


def test_na_series_reproduce_the_microwave_lines():
    """Na p, d from Dyubko et al., PRA 52, 514 (1995), s from Fabre (1982) as they quote it: with their R_Na they give
    the measured 22S-22P3/2, 32S-32P1/2 and 24D5/2-25P3/2 frequencies (Table I) to 0.1 MHz. The nd doublet is
    inverted: 24d5/2 lies 6.98 MHz below 24d3/2 (their Table III)."""
    s = _defects("Na")
    r_na = 3289763408.0   # MHz

    def e(key, n):
        return -r_na / (n - precision_defect(s[key], n)) ** 2

    assert e("p3/2", 22) - e("s1/2", 22) == pytest.approx(355650.72, abs=0.1)
    assert e("p1/2", 32) - e("s1/2", 32) == pytest.approx(109858.45, abs=0.1)
    assert e("p3/2", 25) - e("d5/2", 24) == pytest.approx(75551.33, abs=0.1)
    assert e("d3/2", 24) - e("d5/2", 24) == pytest.approx(6.98, abs=0.05)


def test_li_d_series_is_stevens_fit_a():
    """Li nd from Stevens et al., PRA 53, 1349 (1996), Table II fit A: their 15d term energy, -487.80850 cm-1 with
    R(7Li) 109728.73535 cm-1."""
    d = _defects("Li")["d5/2"]
    assert -109728.73535 / (15 - precision_defect(d, 15)) ** 2 == pytest.approx(-487.80850, abs=1e-4)


def test_k_series_reproduce_the_millimetre_wave_lines():
    """K from Peper et al., PRA 100, 012501 (2019): with their R_K they give the measured 32d3/2 <- 34p3/2
    (113 369.342 MHz) and 32d5/2 <- 34p3/2 (113 405.206 MHz) lines to their 0.011 MHz."""
    s = _defects("K")
    r_k = 109735.7706656 * 29979.2458   # MHz

    def e(key, n):
        return -r_k / (n - precision_defect(s[key], n)) ** 2

    assert e("p3/2", 34) - e("d3/2", 32) == pytest.approx(113369.342, abs=0.011)
    assert e("p3/2", 34) - e("d5/2", 32) == pytest.approx(113405.206, abs=0.011)


def test_li_f_series_is_stevens_fit_a_from_4f():
    """Li nf from Stevens et al. (1996), fit A, from n = 4 (their fit includes the optical 4f-7f levels): their 15f
    term energy, -487.70305 cm-1."""
    from qali.physics.qdt_radial import precision_n_min, precision_series

    prec = precision_series("Li")
    assert precision_n_min(prec, "f") == 4 and precision_n_min(prec, "d") == 7
    assert -109728.73535 / (15 - precision_defect(prec[1]["f7/2"], 15)) ** 2 == pytest.approx(-487.70305, abs=1e-4)


def test_rb_levels_sit_below_the_natural_rb_limit():
    """NIST Rb levels are natural Rb; they are placed below the natural-abundance limit of 85Rb (33690.79847) and
    87Rb (Mack et al. 2011), 33690.8000 cm-1, not NIST's 33690.81(1). With it the laser-measured 11s level falls on
    the Li et al. (2003) series to 1e-3 cm-1."""
    from qali.pipelines.dhf import nist_inputs
    from qali.physics.qdt_radial import limit_override_cm, precision_series
    from qali.physics.rydberg_stark.defects import RYDBERG_DEFECTS, rydberg_cm

    ip, nist = nist_inputs("Rb", str(reference_path("NIST Levels")))
    assert ip == limit_override_cm("Rb") == pytest.approx(33690.8000)
    r = rydberg_cm(RYDBERG_DEFECTS["Rb"]["mass_amu"])
    s = precision_series("Rb")[1]["s1/2"]
    assert ip - nist[(11, "s", "1/2")] == pytest.approx(r / (11 - precision_defect(s, 11)) ** 2, abs=1e-3)
    assert limit_override_cm("Na") is None


def test_k_f_g_and_rb_g_series_reproduce_their_lines():
    """K f, g from Peper et al. (2019), Tables VI-VIII: 31f <- 32d5/2 (156 520.393 MHz) and 30g <- 31f
    (230 525.74 MHz) to their fit residuals; Rb g from Moore et al., PRA 102, 062817 (2020): 39g -> 41g
    (205 932.5351 MHz) with R(85Rb)."""
    from qali.physics.qdt_radial import precision_n_min, precision_series

    k = _defects("K")
    r_k = 109735.7706656 * 29979.2458

    def e(c, n, r):
        return -r / (n - precision_defect(c, n)) ** 2

    assert e(k["d5/2"], 32, r_k) - e(k["f7/2"], 31, r_k) == pytest.approx(156520.393, abs=0.05)
    assert e(k["f5/2"], 31, r_k) - e(k["g9/2"], 30, r_k) == pytest.approx(230525.74, abs=0.05)
    assert precision_n_min(precision_series("K"), "f") == 12
    r_rb = 109737.31568160 / (1 + 5.48579909065e-4 / 84.9117897379) * 29979.2458
    g = _defects("Rb")["g7/2"]
    assert e(g, 41, r_rb) - e(g, 39, r_rb) == pytest.approx(205932.5351, abs=0.01)


def test_rb_f_and_cs_g_series_reproduce_their_papers():
    """Rb f from Han et al., PRA 74, 054502 (2006), Table II: with Li et al.'s d5/2 and R_Rb 109 736.605 cm-1 they give
    the 32d5/2 - 30f5/2 and 32d5/2 - 30f7/2 lines of their Table I (158 353.81(5), 158 359.53(3) MHz). Cs g7/2 from
    Weber & Sansonetti, PRA 35, 4650 (1987), Table V: their 7g7/2 level, 29 163.07206 cm-1."""
    rb = _defects("Rb")
    r = 109736.605 * 29979.2458

    def e(c, n):
        return -r / (n - precision_defect(c, n)) ** 2

    assert e(rb["d5/2"], 32) - e(rb["f5/2"], 30) == pytest.approx(158353.81, abs=0.05)
    assert e(rb["d5/2"], 32) - e(rb["f7/2"], 30) == pytest.approx(158359.53, abs=0.05)
    g = _defects("Cs")["g7/2"]
    assert 31406.46766 - 109736.86224 / (7 - precision_defect(g, 7)) ** 2 == pytest.approx(29163.07206, abs=3e-4)


def test_cs_f_series_give_both_j_of_the_measured_levels():
    """Cs f5/2 from Weber & Sansonetti (1987), Table V; f7/2 from it plus the fine structure of Sansonetti &
    Lorenzen, PRA 30, 1805 (1984). f5/2 gives their 7f5/2 level (29 147.98188 cm-1); the f7/2 - f5/2 interval
    gives their measured 20f interval (-119.0(1.4) MHz, Table II)."""
    cs = _defects("Cs")
    r, ei = 109736.86224, 31406.46766

    def e(c, n):
        return ei - r / (n - precision_defect(c, n)) ** 2

    assert e(cs["f5/2"], 7) == pytest.approx(29147.98188, abs=2e-4)
    assert (e(cs["f7/2"], 20) - e(cs["f5/2"], 20)) * 29979.2458 == pytest.approx(-119.0, abs=1.5)
