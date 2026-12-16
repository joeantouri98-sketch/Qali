# -*- coding: utf-8 -*-
"""NIST rows that break their own NIST series ("nist_series_outliers" in f_values/<El>_literature.json).

The row stays (its NIST f is kept as fosc_model) but its A comes from the series through its neighbours.
References: ARC 3.10.2 (model potential, T = 0), lifetimes in ns; before the change Qali/ARC was
Li 10p-13p 0.78-0.82, Na 10s 0.59, 9s 0.89, 8d 0.83, 8f 0.85, 9p 0.91, K 12s, 13s 1.13-1.14.
"""
from __future__ import annotations

import json

import pytest

from qali.core.paths import reference_path

ARC_TAU_NS = {
    "Li": {"10p1/2": 3314.6, "11p3/2": 4296.1, "12p1/2": 5460.9, "13p3/2": 6828.3},
    "Na": {"9s": 615.7, "10s": 884.5, "8d3/2": 459.4, "8d5/2": 460.9, "8f5/2": 540.7, "8f7/2": 540.7,
           "9p1/2": 5037.2, "9p3/2": 4966.5},
    "K": {"12s": 1131.5, "13s": 1507.2},
}


def _lifetimes(el: str) -> dict:
    with open(reference_path("data_json", f"{el}_lifetimes.json"), encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.parametrize("el,state", [(el, st) for el, d in ARC_TAU_NS.items() for st in d])
def test_outlier_levels_match_arc(el, state):
    tau = {r["state"]: r["lifetime_ns"] for r in _lifetimes(el)["lifetimes"]}
    assert tau[state] / ARC_TAU_NS[el][state] == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("el", ["Li", "Na", "K"])
def test_every_listed_row_is_put_on_its_series_and_keeps_its_nist_f(el):
    d = _lifetimes(el)
    applied = d["nist_series_outliers"]
    assert applied and not [a for a in applied if a.get("kept_nist")]
    rows = {(t["lower_label"], t["upper_label"]): t for t in d["transitions"]}
    for a in applied:
        t = rows[(a["lower"], a["upper"])]
        assert t["fosc_source"] == "NIST-extrap" and t["fosc_model_source"] == "NIST"
        assert t["fosc_model"] == a["nist_f"] and t["fosc"] == pytest.approx(a["series_f"])


def test_li_2s_np_nist_value_is_kept_as_the_replaced_value():
    """NIST ASD 2s-10p1/2 (T117, B): f = 1.74e-4; the AA series n <= 9 gives 1.19e-4 there."""
    t = next(t for t in _lifetimes("Li")["transitions"]
             if t["lower_label"] == "2s" and t["upper_label"] == "10p1/2")
    assert t["fosc_model"] == pytest.approx(1.74e-4)
    assert t["fosc"] == pytest.approx(1.19e-4, rel=0.05)


def test_k_10d_11d_join_their_neighbours():
    """NIST 4p->10d,11d (T817) sat 20-25 % below the T9168 series; tau/ARC stepped 0.90 -> 1.06-1.09 -> 0.90."""
    tau = {r["state"]: r["lifetime_ns"] for r in _lifetimes("K")["lifetimes"]}
    arc = {"9d5/2": 2318.2, "10d5/2": 2994.9, "11d5/2": 3815.6, "12d5/2": 4794.5}
    r = {k: tau[k] / v for k, v in arc.items()}
    assert max(r.values()) / min(r.values()) < 1.04, r


# ---- Numerov above the last NIST point, anchored to its own series ------------------------------------------------


def test_k_3d_np_numerov_is_anchored_to_its_nist_series():
    """NIST 3d -> np (T9168, A/A+) is 1.00-1.04 of ARC to 10p; the calibrated Numerov above it was 0.87
    (the d->p scale is an average over every lower level). It now takes the series' own NIST/Numerov ratio; the
    p-d model (1.01-1.02 of the all-order 3d-np values to 10p) then takes the line, 1.05-1.10 of the anchored value."""
    d = _lifetimes("K")
    a = d["numerov_anchors"]["3d5/2->p3/2"]
    assert a["ratio_to_calibrated"] == pytest.approx(1.16, abs=0.03) and a["nist_n"] == [8, 9, 10]
    t = next(t for t in d["transitions"] if t["lower_label"] == "3d5/2" and t["upper_label"] == "20p3/2")
    assert t["fosc_source"] == "p-d model" and t["fosc_model_source"] == "Numerov"
    assert 1.0 < t["fosc"] / t["fosc_model"] < 1.12


@pytest.mark.parametrize("state,arc", [("14p1/2", 7383.4), ("14p3/2", 7191.7), ("20p3/2", 23463.3)])
def test_k_rydberg_np_against_arc(state, arc):
    """5-6.5 % long before the anchoring; what is left (3 %) is 4s -> np, where Qali uses the published
    central-potential values (Theodosiou 2022) that sit far below ARC near the Cooper minimum."""
    tau = {r["state"]: r["lifetime_ns"] for r in _lifetimes("K")["lifetimes"]}
    assert tau[state] / arc == pytest.approx(1.0, abs=0.055)


def test_na_4p_nd_extrapolation_gives_way_to_the_anchored_numerov():
    """The NIST-series fit through 4p -> 9d..13d drifted with n (0.97 of ARC at 14d, 0.88 at 30d); the
    anchored Numerov follows ARC (Na 5p -> nd Numerov is 1.01 of ARC)."""
    d = _lifetimes("Na")
    for up in ("20d5/2", "30d"):
        t = next(t for t in d["transitions"] if t["lower_label"] == "4p3/2" and t["upper_label"] == up)
        assert t["fosc_source"] == "Numerov" and t["fosc_model_source"] == "NIST-extrap"
