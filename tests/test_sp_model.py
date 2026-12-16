"""J-resolved s <-> p and p <-> d dipoles of the alkalis (physics/extrapolation/sp_model.py) against published values
the model was not fitted to, and how the stages use them."""

import json

import pytest

from qali.core.paths import reference_path
from qali.physics.extrapolation.params import params_hash
from qali.physics.extrapolation.sp_model import (PD_SOURCE, PD_UNCERTAINTY, SP_SOURCE, SP_SPECIES, SP_UNCERTAINTY,
                                                  sp_model)

# Cs: Safronova, Safronova & Clark, PRA 94, 012505 (2016), Table I (all-order, recommended |D|, a.u.)
CS = {(7, 8, 1): (0.914, 0.027), (7, 8, 3): (1.620, 0.035), (7, 9, 1): (0.349, 0.010), (7, 9, 3): (0.680, 0.014),
      (7, 10, 1): (0.191, 0.006), (7, 10, 3): (0.396, 0.009), (7, 11, 1): (0.125, 0.004), (7, 11, 3): (0.270, 0.007),
      (8, 8, 1): (17.78, 0.06), (8, 8, 3): (24.56, 0.09), (9, 7, 1): (1.96, 0.02), (10, 7, 1): (0.999, 0.009),
      (10, 8, 1): (3.15, 0.03), (10, 9, 3): (36.69, 0.08)}
# Rb: Safronova & Safronova, PRA 83, 052508 (2011), Table II
RB = {(6, 6, 1): (9.721, 0.024), (6, 6, 3): (13.647, 0.034), (7, 8, 1): (1.858, 0.018), (7, 8, 3): (2.819, 0.025),
      (8, 6, 1): (1.851, 0.011), (8, 6, 3): (2.597, 0.016)}
# Fr: Lassègues et al., arXiv:2604.12467 (2026), Table 5 (RCCSDT branching x measured lifetime), and 7s-8p of Roberts,
# Fairhall & Ginges, PRA 107, 052812 (2023): the 7s rows fix lam (0.962); the 8s and 9s rows are a check
FR_FIT = {(7, 8, 1): 0.3041, (7, 8, 3): 0.916, (7, 9, 1): 0.103, (7, 9, 3): 0.44, (7, 10, 1): 0.054, (7, 10, 3): 0.256}
FR_CHECK = {(8, 9, 1): 0.947, (8, 9, 3): 2.285, (8, 10, 1): 0.445, (8, 10, 3): 1.077, (9, 10, 1): 2.242,
            (9, 10, 3): 4.318}


@pytest.mark.parametrize("el", SP_SPECIES)
def test_tables_are_packaged_for_the_shipped_model_settings(el):
    with reference_path("extrapolation", "tables", f"sp_table_{el}.json").open(encoding="utf-8") as fh:
        assert json.load(fh)["hash"] == params_hash(el)
    assert sp_model(el) is not None


@pytest.mark.parametrize(("el", "ref", "tol"), [("Cs", CS, 0.04), ("Rb", RB, 0.02)])
def test_dipoles_match_all_order_values(el, ref, tol):
    """Not fitted: Cs 7s -> np1/2 from Numerov is 1.25-1.55x these values."""
    m = sp_model(el)
    for (ns, n_p, j2), (D, _) in ref.items():
        assert m.dipole(ns, n_p, j2) == pytest.approx(D, rel=tol), (ns, n_p, j2)


def test_fr_dipoles_match_lassegues():
    m = sp_model("Fr")
    for (ns, n_p, j2), D in FR_FIT.items():
        assert m.dipole(ns, n_p, j2) == pytest.approx(D, rel=0.10), (ns, n_p, j2)     # worst: 10p1/2, 0.91
    for (ns, n_p, j2), D in FR_CHECK.items():                      # not in the fit: 0.83-1.05
        assert m.dipole(ns, n_p, j2) == pytest.approx(D, rel=0.18), (ns, n_p, j2)


def test_which_lines_give_way_to_the_model():
    rb, fr = sp_model("Rb"), sp_model("Fr")
    assert rb.covers("7s", "12p1/2", "Numerov") and rb.covers("6p3/2", "20s", "NIST-extrap")
    assert not rb.covers("7s", "12p1/2", "NIST") and not rb.covers("7s", "12p1/2", "literature")
    assert not rb.covers("5s", "30p1/2", "Numerov")            # the ground series stays with the ground model
    assert rb.covers("5p1/2", "5d3/2", "Numerov") and rb.source_of("5p1/2", "5d3/2") == "p-d model"
    assert fr.covers("7s", "12p1/2", "NIST") and fr.covers("8s", "11p3/2", "NIST") and fr.covers("7p1/2", "9s", "NIST")
    assert not fr.covers("7p1/2", "8s", "NIST") and fr.covers("6d3/2", "12p1/2", "NIST")     # 6d -> np from 9p


def test_uncertainty_tables_agree():
    from qali.physics import polarizability_core as P

    assert P.SP_SOURCE == SP_SOURCE and P.SP_UNCERTAINTY == SP_UNCERTAINTY
    assert P.PD_SOURCE == PD_SOURCE and P.PD_UNCERTAINTY == PD_UNCERTAINTY


def _lifetimes(el):
    with reference_path("data_json", f"{el}_lifetimes.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def test_cs_np_fine_structure_ratio_of_lifetimes():
    """tau(np1/2)/tau(np3/2), Safronova, Safronova & Clark 2016, Table II (recommended): with Numerov's 1 : 2
    split it came out 4-6 % low."""
    ref = {8: 376 / 320, 9: 695 / 606, 10: 1132 / 1006, 11: 1702 / 1538, 12: 2430 / 2218}
    st = {s["state"]: s["lifetime_ns"] for s in _lifetimes("Cs")["lifetimes"]}
    for n, r in ref.items():
        assert st[f"{n}p1/2"] / st[f"{n}p3/2"] == pytest.approx(r, rel=0.04), n


def test_stages_take_the_model_for_excited_s_p_lines():
    lt = _lifetimes("Fr")
    src = {(t["lower_label"], t["upper_label"]): t["fosc_source"] for t in lt["transitions"]}
    assert src[("9s", "12p1/2")] == SP_SOURCE and src[("7s", "12p1/2")] == SP_SOURCE
    assert src[("8s", "9p1/2")] == "literature"                    # a published value stays first
    assert lt["sp_model"]["n_lines"] > 1000


# p <-> d: Cs, Safronova, Safronova & Clark 2016, Table I; Rb, Safronova & Safronova 2011, Table II ((n_d, n_p, 2j_d, 2J_p): |D|)
CS_PD = {(5, 8, 3, 1): 0.63, (5, 8, 3, 3): 0.26, (5, 8, 5, 3): 0.80, (5, 9, 3, 1): 0.34, (5, 9, 5, 3): 0.43,
         (5, 10, 3, 1): 0.22, (5, 10, 5, 3): 0.28, (6, 8, 3, 1): 5.0, (6, 8, 5, 3): 6.2, (6, 9, 3, 1): 1.56,
         (6, 10, 5, 3): 1.07, (7, 8, 3, 1): 32.0, (7, 8, 5, 3): 43.2, (7, 9, 5, 3): 11.1, (8, 9, 5, 3): 66.6,
         (9, 10, 5, 3): 94.5, (5, 6, 3, 1): 7.1, (5, 6, 5, 3): 9.7, (6, 6, 3, 1): 4.23, (7, 6, 5, 3): 2.89,
         (10, 6, 5, 3): 0.979}
RB_PD = {(4, 7, 3, 1): 1.091, (4, 7, 5, 3): 1.466, (4, 8, 3, 1): 0.555, (4, 8, 5, 3): 0.748, (5, 8, 3, 1): 2.463,
         (5, 8, 5, 3): 3.292, (4, 5, 3, 1): 8.037, (4, 5, 5, 3): 10.889, (7, 5, 3, 1): 0.798, (8, 5, 5, 3): 0.855,
         (5, 6, 3, 1): 18.195, (5, 6, 5, 3): 24.621}


@pytest.mark.parametrize(("el", "ref", "tol"), [("Cs", CS_PD, 0.10), ("Rb", RB_PD, 0.02)])
def test_pd_dipoles_match_all_order_values(el, ref, tol):
    """Numerov's lowest d (Cs 5d, Rb 4d) to np is 1.5-1.9x and 1.2x these values; the model 0.97-1.10 and 1.00-1.01.

    The tolerance adds half a unit of each reference's last printed digit: Cs 5d3/2-10p1/2 is printed 0.22
    (0.215-0.225), and the model gives 0.242, 1.10x the printed value."""
    m = sp_model(el)
    for (nd, n_p, jd2, jp2), D in ref.items():
        digits = len(repr(D).split(".")[1]) if "." in repr(D) else 0
        rounding = 0.5 * 10.0 ** -digits / D
        assert m.dipole_pd(nd, n_p, jd2, jp2) == pytest.approx(D, rel=tol + rounding), (nd, n_p, jd2, jp2)


# Fr p-d (none fitted; the d channel is fitted to the NIST 6d-14d levels only): Roberts, Fairhall & Ginges, PRA 107, 052812
# (2023), Table X, and Lassègues et al., arXiv:2604.12467 (2026), Table 5. Keys (nd, n'p, 2j_d, 2J_p).
FR_PD_RFG = {(6, 7, 3, 1): 7.204, (6, 7, 3, 3): 3.314, (6, 7, 5, 3): 10.18, (6, 8, 3, 1): 2.514, (6, 8, 3, 3): 0.777,
             (6, 8, 5, 3): 2.54}
FR_PD_LAS = {(6, 9, 3, 1): 0.747, (7, 9, 3, 1): 6.054, (6, 9, 5, 3): 0.821, (7, 9, 5, 3): 6.593, (6, 10, 3, 1): 0.441,
             (7, 10, 3, 1): 1.785, (8, 10, 3, 1): 9.242, (6, 10, 5, 3): 0.428, (7, 10, 5, 3): 1.821, (8, 10, 5, 3): 9.349}


def test_fr_pd_dipoles_match_published_values():
    """1.00-1.02 of Roberts et al.; 0.96-1.10 of Lassègues et al. apart from 7d5/2-10p3/2 (1.14) and 8d-10p (1.23).
    With Cs's d parameters (before the Fr d fit) they were 0.03-0.68."""
    fr = sp_model("Fr")
    for k, D in FR_PD_RFG.items():
        assert fr.dipole_pd(*k) == pytest.approx(D, rel=0.025), k
    for k, D in FR_PD_LAS.items():
        assert 0.95 < fr.dipole_pd(*k) / D < 1.25, k


def test_pd_lines_give_way_to_the_model():
    cs, fr = sp_model("Cs"), sp_model("Fr")
    assert cs.covers("5d3/2", "15p1/2", "Numerov") and cs.source_of("5d3/2", "15p1/2") == "p-d model"
    assert not cs.covers("6p1/2", "20d3/2", "NIST")
    assert fr.covers("7d3/2", "15p1/2", "Numerov") and fr.source_of("7d3/2", "15p1/2") == "p-d model"


def test_fr_nist_rows_the_model_is_listed_ahead_of():
    """Fr sp_model_over_nist: 6d -> np from 9p (NIST's HFR 6d3/2 -> np1/2 is half the model and Lassègues et al.),
    four 7p3/2 -> nd5/2 rows off their own series, and the s <-> p series; an entry names its upper series."""
    fr = sp_model("Fr")
    assert fr.covers("6d3/2", "11p1/2", "NIST") and fr.covers("6d5/2", "9p3/2", "NIST")
    assert not fr.covers("6d3/2", "8p1/2", "NIST")                       # below n_min
    for n in (10, 13, 14, 18):
        assert fr.covers("7p3/2", f"{n}d5/2", "NIST"), n
    assert not fr.covers("7p3/2", "13d3/2", "NIST") and not fr.covers("7p3/2", "12d5/2", "NIST")
    assert fr.covers("7p1/2", "9s", "NIST") and not fr.covers("7p1/2", "9d3/2", "NIST")   # 7p1/2: the s series only
    assert not fr.covers("6d3/2", "11p1/2", "literature")                 # published rows stay ahead


# lifetimes (ns): Rb, Safronova & Safronova 2011, Table IV; Cs, Safronova, Safronova & Clark 2016, Table II
RB_TAU = {"6p1/2": 122.5, "6p3/2": 112.4, "7p1/2": 277.8, "7p3/2": 255.2, "8p1/2": 501.0, "8p3/2": 464.2,
          "9p1/2": 809.3, "9p3/2": 753.8}
CS_TAU = {"8p1/2": 376, "8p3/2": 320, "9p1/2": 695, "9p3/2": 606, "10p1/2": 1132,
          "10p3/2": 1006, "11p1/2": 1702, "11p3/2": 1538, "12p1/2": 2430, "12p3/2": 2218}


@pytest.mark.parametrize(("el", "ref", "tol"), [("Rb", RB_TAU, 0.03), ("Cs", CS_TAU, 0.05)])
def test_np_lifetimes_match_all_order_theory(el, ref, tol):
    """With Numerov's lowest-d channel they were 5-9 % (Rb) and 8-25 % (Cs) short."""
    st = {s["state"]: s["lifetime_ns"] for s in _lifetimes(el)["lifetimes"]}
    for s, tau in ref.items():
        assert st[s] == pytest.approx(tau, rel=tol), s


def test_cs_7p_lifetimes_match_the_measured_ones():
    """Toh et al., PRA 100, 052507 (2019): 165.21(19) and 137.54(16) ns. Their 5d-7p matrix elements, derived from these,
    are the Published rows; Safronova 2016's (13 % higher) gave 154.6 and 129.9 ns."""
    st = {s["state"]: s["lifetime_ns"] for s in _lifetimes("Cs")["lifetimes"]}
    assert st["7p1/2"] == pytest.approx(165.21, rel=0.02) and st["7p3/2"] == pytest.approx(137.54, rel=0.02)


# Li, Na, K: excited lines (both levels in Numerov's domain, n* > 2.5) of the all-order tables ((lower, upper): |D|).
# Li: Safronova, Safronova & Clark, PRA 86, 042505 (2012), Table I. Na: Arora, Safronova & Clark, PRA 76, 052509
# (2007), Table III, and Safronova, Johnson & Derevianko, PRA 60, 4476 (1999). K: Safronova, Safronova & Clark,
# PRA 87, 052504 (2013), Table I. Calibrated Numerov is off by up to 11 % (Li 3s-4p), 14 % (K 5s-10p1/2) and 22 %
# (K 5p3/2-6d) on these lines.
LNK_SP = {
    "Li": {("3s", "4p1/2"): 0.0320, ("3s", "5p3/2"): 0.2184, ("3s", "7p1/2"): 0.1136, ("4s", "3p1/2"): 5.997,
           ("6s", "3p3/2"): 1.1347},
    "Na": {("4s", "4p1/2"): 8.376, ("4s", "5p3/2"): 1.341, ("4s", "6p1/2"): 0.377},
    "K": {("5s", "6p1/2"): 0.90, ("5s", "8p3/2"): 0.271, ("5s", "10p1/2"): 0.087, ("6s", "5p3/2"): 12.50,
          ("9s", "5p1/2"): 0.592, ("11s", "5p3/2"): 0.471},
}
LNK_PD = {   # (n_d, n_p, 2j_d, 2J_p): |D|
    "Li": {(3, 3, 3, 1): 11.701, (5, 3, 5, 3): 4.341, (3, 5, 3, 1): 0.7029, (3, 7, 5, 3): 0.3612},
    "K": {(3, 5, 3, 1): 7.2, (4, 5, 5, 3): 22.93, (6, 5, 5, 3): 0.119, (9, 5, 3, 1): 0.222, (3, 8, 3, 1): 0.317,
          (3, 10, 5, 3): 0.238},
}


@pytest.mark.parametrize("el", ["Li", "Na", "K"])
def test_light_alkali_dipoles_match_all_order_values(el):
    """rms 0.6 % (Li), 0.2 % (Na), 0.5 % (K) for s-p; 0.1 % (Li), 1.4 % (K) for p-d over all such lines."""
    m = sp_model(el)
    for (a, p), D in LNK_SP[el].items():
        assert m.line_strength(a, p) ** 0.5 == pytest.approx(D, rel=0.025), (a, p)
    for k, D in LNK_PD.get(el, {}).items():
        assert m.dipole_pd(*k) == pytest.approx(D, rel=0.035), k


def test_light_alkali_lines_that_give_way():
    li, na, k = sp_model("Li"), sp_model("Na"), sp_model("K")
    assert k.covers("5s", "20p1/2", "Numerov") and k.covers("5p3/2", "20s", "NIST-extrap")
    assert not k.covers("5s", "10p1/2", "NIST") and not k.covers("4s", "20p1/2", "Numerov")   # NIST, ground: kept
    assert k.covers("5s", "11p1/2", "NIST")              # NIST's 5s->np from 11p (C, E) give way (sp_model_over_nist)
    assert li.covers("3d3/2", "20p1/2", "Numerov") and li.source_of("3d3/2", "20p1/2") == "p-d model"
    assert na.covers("4s", "20p1/2", "Numerov")
    assert not na.covers("3d3/2", "20p1/2", "Numerov")                    # Na p <-> d stays with Numerov
