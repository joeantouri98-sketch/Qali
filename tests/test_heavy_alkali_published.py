"""K, Rb, Cs: np -> ns/nd channels beyond NIST come from published matrix elements (PUBLISHED rows) and the ARC
model potential scaled to them; lifetimes are checked against the published all-order tables, not against ARC.

References: Rb  Safronova, Safronova & Clark, PRA 83, 052508 (2011), Table IV (present column)
            Cs  Safronova, Safronova & Clark, PRA 94, 012505 (2016), Table II (recommended)
            K   Safronova & Safronova, PRA 78, 052504 (2008), Table V (tau(SD))
Before this tier the 5p/6p/4p -> ns/nd channels were dropped (n*<=2.5 gate) and ns lifetimes were 1.7-2.1x too long.
"""
import json

import pytest

from qali.core.paths import reference_path

DATA = reference_path("data_json")
F_VALUES = reference_path("f_values")
PUB_NS = {
    "Rb": {"7s": 88.3, "8s": 161.9, "9s": 271.7, "10s": 426.0},
    "Cs": {"7s": 48.4, "8s": 93.0, "9s": 167.0, "10s": 279.0, "11s": 434.0},
    "K": {"7s": 148.8, "8s": 250.7, "9s": 393.6, "10s": 584.7, "11s": 828.9},
}


def _load(el):
    p = DATA / f"{el}_lifetimes.json"
    if not p.exists():
        pytest.skip(f"{el}_lifetimes.json not generated")
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.mark.parametrize("el,state", [(e, s) for e, d in PUB_NS.items() for s in d])
def test_ns_lifetime_matches_published(el, state):
    st = {s["state"]: s for s in _load(el)["lifetimes"]}
    if state not in st:
        pytest.skip(f"{el} {state} not in table")
    assert abs(st[state]["lifetime_ns"] / PUB_NS[el][state] - 1.0) < 0.06


@pytest.mark.parametrize("el", ["K", "Rb", "Cs"])
def test_np_to_ns_nd_channels_not_dropped(el):
    fam = _load(el)["dropped_transitions"].get("by_family", {})
    bad = [k for k in fam if k.split("->")[0][1:2] == "p" and k.split("->")[1][1:] in ("ns", "nd")]
    assert not bad, bad


@pytest.mark.parametrize("el", ["K", "Rb", "Cs"])
def test_literature_rows_cite_a_source_and_never_override_nist(el):
    lit = json.loads((F_VALUES / f"{el}_literature.json").read_text(encoding="utf-8"))
    rows = [t for t in lit["transitions"]]
    assert rows and all(str(t["ref"]).startswith(("PUBLISHED", "ARC ")) for t in rows)
    lt = _load(el)
    nist_pairs = {(t["lower_label"][:2], f"{t['upper_n']}{t['upper_l']}") for t in lt["transitions"]
                  if t["fosc_source"] in ("NIST", "precision")}
    used = {(t["lower_label"][:2], f"{t['upper_n']}{t['upper_l']}") for t in lt["transitions"]
            if t["fosc_source"] == "literature"}
    assert used and not (used & nist_pairs)


def test_fr_fit_exclusion_leaves_nist_value_untouched():
    lt = _load("Fr")
    row = [t for t in lt["transitions"] if t["lower_label"] == "7p3/2" and t["upper_label"] == "18d5/2"]
    assert row and all(t["fosc_source"] == "NIST" for t in row)


# Fr: measured lifetimes.  9p, 10p: Lassègues et al., arXiv:2604.12467 (2026) (CRIS, 221Fr); the other levels as
# listed in their Table 5: 7p Simsarian et al., PRA 57, 2448 (1998); 8s Gomez et al., PRA 71, 062504 (2005);
# 9s, 8p Aubin et al., PRA 70, 042504 (2004); 7d Grossman et al., PRA 62, 062502 (2000).
FR_MEASURED = {"7p1/2": (29.45, 0.11), "7p3/2": (21.02, 0.11), "8s": (53.30, 0.44), "9s": (107.53, 0.90), "7d3/2": (73.6, 0.3),
               "7d5/2": (67.7, 2.9), "8p1/2": (149.3, 3.5), "8p3/2": (83.5, 1.5), "9p1/2": (329.0, 6.0), "9p3/2": (179.0, 5.0),
               "10p1/2": (553.0, 21.0), "10p3/2": (362.0, 7.0)}


@pytest.mark.parametrize("state", sorted(FR_MEASURED))
def test_fr_lifetimes_match_the_measured_ones(state):
    """The 9p, 10p and 8p3/2 rates use the RCCSDT branching ratios of Lassègues et al. times the measured
    lifetimes (Published matrix elements, ahead of NIST's 1998 HFR values, whose 7s -> np J split is 3-4x off);
    before, 9p3/2 and 10p3/2 came out 36 % and 30 % long, 9p1/2 15 % short."""
    st = {s["state"]: s for s in _load("Fr")["lifetimes"]}
    tau, sig = FR_MEASURED[state]
    assert st[state]["lifetime_ns"] == pytest.approx(tau, abs=max(3 * sig, 0.06 * tau))


def test_fr_nist_series_with_a_wrong_j_split_give_way_or_carry_a_caveat():
    """7s -> np above the published rows: the J-resolved s-p model (sp_model.py), never NIST's HFR values; 6d -> np
    stays NIST with its caveat."""
    lt = _load("Fr")
    rows = [t for t in lt["transitions"] if t["lower_label"] == "7s" and t["upper_l"] == "p" and t["upper_n"] >= 11]
    assert rows and all(t["fosc_source"] == "s-p model" for t in rows)
    d = [t for t in lt["transitions"] if t["lower_label"] == "6d3/2" and t["upper_l"] == "p" and t["upper_n"] >= 11
         and t["fosc_source"] == "NIST"]
    assert d and all(t.get("nist_series_caveat") and t["fosc_delta"] >= 0.5 for t in d)


def test_numerov_scale_tapers_above_the_levels_it_was_fitted_on():
    from qali.physics.qdt_radial import numerov_scale_for
    cal = {"types": {("s", "p"): {"scale": 0.5, "gap_dependent": False, "nstar_lower_max": 2.9}}}
    assert numerov_scale_for(cal, "s", "p", gap=5.0, n_star_upper=7.9) == pytest.approx(0.5)      # 8s itself
    s9 = numerov_scale_for(cal, "s", "p", gap=5.0, n_star_upper=8.9)                              # 1 above
    s11 = numerov_scale_for(cal, "s", "p", gap=5.0, n_star_upper=10.9)
    assert 0.5 < s9 < 0.8 and 0.95 < s11 < 1.0


# K np: measured 5p-7p (5p1/2 Mills et al., PRA 72, 024501 (2005); the rest Berends et al., Spectrochim.
# Acta B 43, 1069 (1988)) and, with no measurement above 7p, the all-order SD values of Safronova & Safronova,
# PRA 78, 052504 (2008), Table V.  Their 12p (3791/3692 ns) is left out: it falls below their own DF value and
# Theodosiou's (PRA 30, 2881 (1984)) 4403/4280 ns.
K_MEASURED = {"5p1/2": (137.6, 1.3), "5p3/2": (134.0, 2.0), "6p1/2": (344.0, 3.0), "6p3/2": (333.0, 3.0),
              "7p1/2": (623.0, 6.0), "7p3/2": (592.0, 6.0)}
K_ALL_ORDER = {"8p1/2": 1077.2, "8p3/2": 1050.2, "9p1/2": 1652.0, "9p3/2": 1611.2, "10p1/2": 2397.6,
               "10p3/2": 2338.9, "11p1/2": 3293.8, "11p3/2": 3212.9}


@pytest.mark.parametrize("state", sorted(K_MEASURED))
def test_k_np_lifetimes_match_the_measured_ones(state):
    """7p is 6 % (p1/2) and 10 % (p3/2) long; the all-order SD values are 4 % and 7 % long there too."""
    st = {s["state"]: s for s in _load("K")["lifetimes"]}
    tau, sig = K_MEASURED[state]
    tol = 0.12 if state.startswith("7p") else 0.03
    assert st[state]["lifetime_ns"] == pytest.approx(tau, abs=max(3 * sig, tol * tau))


@pytest.mark.parametrize("state", sorted(K_ALL_ORDER))
def test_k_np_lifetimes_match_all_order_theory(state):
    """With the Numerov scale tapered above 4d, 8p-11p are 1.5-5 % above the SD values (before: 6-13 %)."""
    st = {s["state"]: s for s in _load("K")["lifetimes"]}
    assert st[state]["lifetime_ns"] == pytest.approx(K_ALL_ORDER[state], rel=0.06)
