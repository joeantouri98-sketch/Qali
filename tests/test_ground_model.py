"""Ground ns->np beyond the measured values: the Extrapolator's calibrated model replaces QDT Numerov
(extrapolation.stage.GroundModel), in Lifetimes and Polarizability alike."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qali.physics.extrapolation.stage import GROUND_MODEL_SOURCE, apply_to_stage, ground_model
from qali.physics.polarizability_core import load_nist_fvalues


def _load(data_dir, el, stage):
    return json.loads(Path(data_dir, f"{el}_{stage}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def models(data_dir):
    out = {}
    for el in ("Li", "Na", "K", "Rb", "Cs"):
        ryd = _load(data_dir, el, "rydberg")
        nist = load_nist_fvalues(el, verbose=False, max_ek_eV=ryd["ionization_energy_eV"])
        out[el] = ground_model(el, ryd, nist)
    return out


def test_label_without_j_is_the_sum_of_both_components(models):
    m = models["Cs"]
    assert m.f("30p") == pytest.approx(m.f_j("30p", 0.5) + m.f_j("30p", 1.5), rel=1e-12)
    assert m.f("6s") is None and m.f("nonsense") is None
    assert ground_model("Mg_c1", {"excitations": []}) is None          # no model for ions


def test_uncertainty_follows_the_distance_to_nist(models):
    # Rb sits within 25 % of NIST at the top of the series (floor); K's p1/2 is about 40 % off there
    assert models["Rb"].sigma("30p1/2") == pytest.approx(0.25)
    assert 0.3 < models["K"].sigma("30p1/2") < 0.5
    assert models["K"].sigma("30p") == max(models["K"].sigma("30p1/2"), models["K"].sigma("30p3/2"))


def test_no_ground_line_is_left_to_numerov(data_dir):
    for el in ("Li", "Na", "K", "Rb", "Cs", "Fr"):
        gs = _load(data_dir, el, "polarizability")
        srcs = {t["source"] for t in gs["transitions_gs"] if t["other_label"].endswith(("p", "p1/2", "p3/2"))}
        assert not srcs & {"Numerov", "Coulomb"}, (el, srcs)


def test_nist_values_are_kept(data_dir):
    rb = {t["other_label"]: t for t in _load(data_dir, "Rb", "polarizability")["transitions_gs"]}
    assert rb["20p1/2"]["source"] == "NIST"                            # the D+ line NIST gives stays
    assert rb["20p3/2"]["source"] != "NIST"                            # NIST has no 5s-20p3/2 line
    cs = {t["other_label"]: t for t in _load(data_dir, "Cs", "polarizability")["transitions_gs"]}
    assert cs["21p1/2"]["source"] == "NIST" and cs["25p3/2"]["source"] == "NIST"
    assert cs["22p1/2"]["source"] == GROUND_MODEL_SOURCE                # NIST lists 6s-22p..25p for p3/2 only
    assert cs["26p"]["source"] == GROUND_MODEL_SOURCE


@pytest.mark.parametrize("el,gs,cont_hi", [("K", "4s", 3.0), ("Cs", "6s", 3.0)])
def test_bound_series_meets_the_continuum(data_dir, el, gs, cont_hi):
    """f n*^3 of the highest np sits within x3 of df/de of the continuum at threshold (Numerov was 10-17x)."""
    from qali.figures import recipe as R

    r = R.new_recipe("oscillator_density", el)
    r["params"].update(merge_j=True, energy_unit="au")
    _h, rows = R.resolve(r, str(data_dir)).table
    bound = max((x for x in rows if x[0] != "continuum"), key=lambda x: x[1])
    cont = min((x for x in rows if x[0] == "continuum"), key=lambda x: x[1])
    assert 1 / cont_hi < bound[2] / cont[2] < cont_hi


def test_cs_high_np_keep_their_ground_decay(data_dir):
    lt = _load(data_dir, "Cs", "lifetimes")
    rows = [t for t in lt["transitions"] if t["lower_label"] == "6s" and t["upper_label"] == "30p"]
    assert len(rows) == 1 and rows[0]["fosc_source"] == GROUND_MODEL_SOURCE
    t = rows[0]
    assert t["A_s"] == pytest.approx(6.6703e13 / t["wavelength_nm"] ** 2 * 2 / 6 * t["fosc"], rel=1e-6)
    assert lt["ground_model"]["n_lines"] == 29                     # 26p-50p and 22p1/2-25p1/2


def test_off_and_missing_config(tmp_path, data_dir):
    ryd = _load(data_dir, "K", "rydberg")
    nist = load_nist_fvalues("K", verbose=False, max_ek_eV=ryd["ionization_energy_eV"])
    assert apply_to_stage("K", tmp_path / "none.json", nist, {}, ryd)[0] is None
    # the user's model parameters next to the config change the raw model
    (tmp_path / "model_settings.json").write_text(json.dumps({"model": {"K": {"lam": 0.2}}}), encoding="utf-8")
    mine = ground_model("K", ryd, nist, tmp_path / "K_extrapolation.json")
    base = ground_model("K", ryd, nist)
    assert not base.custom
    try:
        import arc  # noqa: F401
    except ImportError:                       # without ARC (and no rebuilt table): the shipped model, said so
        assert not mine.custom and "shipped" in mine.note and mine.f("20p3/2") == base.f("20p3/2")
        return
    assert mine.custom and mine.f("20p3/2") != pytest.approx(base.f("20p3/2"), rel=1e-3)


def test_active_config_path_passes_model_edits_when_off(tmp_path):
    pytest.importorskip("PySide6")
    from qali.gui.extrapolation_dialog import active_config_path, config_path

    path = config_path(tmp_path, "K")
    assert active_config_path(tmp_path, "K") == ""
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "model_settings.json").write_text(json.dumps({"model": {"K": {"lam": 0.2}}}), encoding="utf-8")
    assert active_config_path(tmp_path, "K") == str(path)
    assert active_config_path(tmp_path, "Cs") == ""


# --------------------------------------------------------------- Na 3s -> np from 11p: the model ahead of NIST
def _na_np_rows(lt):
    return {t["upper_label"]: t for t in lt["transitions"] if t["lower_label"] == "3s" and t["upper_l"] == "p"}


def test_na_model_ahead_of_nist_from_11p(data_dir, models):
    """NIST 3s->np from 11p (T817, C+) is 1.7-2.0x the model; the model takes 11p up, NIST stays as fosc_model."""
    m = models["Na"]
    assert m.over_nist("11p1/2") and m.over_nist("40p") and not m.over_nist("10p3/2")
    assert not models["K"].over_nist("20p3/2")                         # listed for Na only
    rows = _na_np_rows(_load(data_dir, "Na", "lifetimes"))
    for n in range(4, 11):
        assert rows[f"{n}p3/2"]["fosc_source"] == "NIST", n
    for n in (11, 15, 18):
        r = rows[f"{n}p1/2"]
        assert r["fosc_source"] == GROUND_MODEL_SOURCE and r["fosc_model_source"] == "NIST", n
        assert 1.5 < r["fosc_model"] / r["fosc"] < 2.2, n                # the NIST value, kept
        assert r["fosc"] == pytest.approx(m.f_j(f"{n}p1/2", 0.5), rel=1e-9)
    for n in (19, 30, 50):                                             # no ARC rows left above NIST
        lab = next(k for k in rows if k.split("p")[0] == str(n))
        assert rows[lab]["fosc_source"] == GROUND_MODEL_SOURCE, n


def test_na_model_error_ignores_the_replaced_rows(models):
    # set by 8p-10p (within 5-25 % of the model), not by the T817 rows it replaces (~70 %)
    assert models["Na"].sigma("15p1/2") == pytest.approx(0.25)
    assert models["Na"].sigma("15p3/2") == pytest.approx(0.25)


def test_na_np_lifetimes_have_no_step(data_dir):
    """tau(np)/n*^3 rises toward its limit with ever smaller steps across 10p/11p and 18p/19p.

    With NIST 11p-18p and ARC from 19p it dipped at 10p -> 11p (0.98) and jumped at 18p -> 19p (1.07)."""
    lt = {x["state"]: x["lifetime_ns"] for x in _load(data_dir, "Na", "lifetimes")["lifetimes"]}
    for J in ("1/2", "3/2"):
        tau = {n: lt[f"{n}p{J}"] / (n - 0.855) ** 3 for n in range(10, 21)}
        steps = [tau[n + 1] / tau[n] for n in range(10, 20)]
        assert all(1.0 < x for x in steps), (J, steps)
        assert all(x < 1.04 for x in steps[1:]), (J, steps)


def test_na_polarizability_takes_the_model_too(data_dir):
    gs = {t["other_label"]: t for t in _load(data_dir, "Na", "polarizability")["transitions_gs"]}
    up = [k for k in gs if k.startswith(("11p", "15p", "25p"))]
    assert up and all(gs[k]["source"] == GROUND_MODEL_SOURCE for k in up)
    below = [k for k in gs if k.startswith("10p")]
    assert below and all(gs[k]["source"] == "NIST" for k in below)


def test_over_nist_rule_skips_user_published_and_extrapolator_fills():
    """Only NIST, NIST-series, Numerov and curated literature rows give way; the Extrapolator's own gap fills
    (literature tagged 'extrapolated') and published or user values do not."""
    from qali.physics.lifetimes_core import TransitionA, apply_ground_model

    class Model:
        def f(self, label):
            return 1e-6

        def sigma(self, label):
            return 0.25

        def over_nist(self, label):
            return int(label.split("p")[0]) >= 11

    def row(n, src, acc):
        return TransitionA(f"{n}p1/2", "3s", n, 3, "p", "s", 240.0, 5.1, "UV", 2e-6, src, acc, 0.1,
                           2.0, 2.0, 1.0, 0.1)

    rows = [row(10, "NIST", "D+"), row(12, "NIST", "C+"), row(20, "literature", "C+"),
            row(21, "literature", "extrapolated"), row(22, "published", "B"), row(23, "user", "user")]
    out, _drops, n = apply_ground_model(rows, [], "3s", Model())
    src = {r.upper_n: r.fosc_source for r in out}
    assert n == 2 and src[12] == src[20] == GROUND_MODEL_SOURCE
    assert src[10] == "NIST" and src[21] == "literature" and src[22] == "published" and src[23] == "user"
    assert next(r for r in out if r.upper_n == 12).fosc_model == 2e-6


def test_na_extrapolator_fills_stay_ahead_of_the_model(tmp_path):
    """With the Extrapolator on 'use', its Na 3s->np gap fills (n >= 19) are used; 11p-18p stay on the model."""
    from qali.core.paths import reference_path
    from qali.physics.extrapolation import stage as S
    from qali.physics.polarizability_core import build_transitions_for_state, load_element

    cfg = tmp_path / "na.json"
    S.save_config(S.ExtrapolationConfig(mode="use", n_max=30), cfg)
    data_dir = str(reference_path("data_json", "Na_rydberg.json").parent)
    ext = load_element("Na", data_dir, verbose=False, extrapolation=str(cfg))
    gs = {t["other_label"]: t["source"] for t in build_transitions_for_state("3s", ext, ext["transitions"])}
    assert any(v == "extrapolated" for v in gs.values())
    assert all(v == GROUND_MODEL_SOURCE for k, v in gs.items() if k.startswith(("11p", "15p", "18p")))
