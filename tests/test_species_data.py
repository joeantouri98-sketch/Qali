"""What a new species needs, importing its NIST files, and the stages that then run."""
from __future__ import annotations

import json
import shutil

import pytest

from qali.core import paths, species_data as D, user_tables as U
from qali.core.paths import resource_root

CR_LEVELS = resource_root() / "NIST Levels" / "Cr.csv"
CR_LINES = resource_root() / "f_values" / "Cr_lines.csv"


@pytest.fixture()
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.PROJECT_ROOT_ENV, str(tmp_path))
    yield tmp_path
    shutil.rmtree(tmp_path / "tables", ignore_errors=True)
    for t in U.TABLES:
        try:
            U.reload(t.table_id)
        except Exception:
            pass


def test_only_species_without_levels_or_lines_need_setup(ws):
    assert D.needs_setup("Al") and D.needs_setup("al") and D.needs_setup("Mg_c1")
    assert not any(D.needs_setup(s) for s in ("Na", "Cs", "Fr", "Cr", "Fe", "Na_c1", "Xx", ""))
    assert not any(D.needs_setup(s) for s in ("Mg", "Ca", "Sr", "Ba"))     # two-valence levels are bundled


def test_stage_ids_exist_in_the_gui_stage_table():
    from qali.gui.stages import PIPELINE

    ids = {s["id"] for s in PIPELINE if s.get("id")}
    assert {sid for sid, _l, _n in D.STAGES} <= ids


def test_importing_the_two_files_enables_the_nist_stages(ws):
    states = {sid: ok for sid, _l, ok, _w in D.stage_states("Al")}
    assert not states["rydberg"] and not states["lifetimes"] and states["runorca"]
    assert "levels" in D.import_file("levels", "Al", CR_LEVELS)
    states = {sid: ok for sid, _l, ok, _w in D.stage_states("Al")}
    assert states["rydberg"] and states["transitions"] and not states["lifetimes"]
    assert "lines" in D.import_file("lines", "Al", CR_LINES)
    states = {sid: (ok, why) for sid, _l, ok, why in D.stage_states("Al")}
    assert all(states[s][0] for s in ("lifetimes", "polarizability", "blackbody", "tweezer", "spectra"))
    assert not states["grotrian"][0] and "ORCA" in states["grotrian"][1]
    assert not states["hyperfine"][0] and not states["compare"][0]
    assert not D.needs_setup("Al")
    assert paths.reference_path("NIST Levels", "Al.csv").is_file() and paths.reference_path("f_values", "Al_lines.csv").is_file()


def test_a_file_that_is_not_a_nist_export_is_refused(ws, tmp_path):
    bad = tmp_path / "junk.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    for key in ("levels", "lines"):
        with pytest.raises(ValueError):
            D.import_file(key, "Al", bad)
    with pytest.raises(ValueError):
        D.import_file("levels", "Al", tmp_path / "missing.csv")
    assert D.needs_setup("Al")


def test_ground_numbers_count_once_added(ws):
    assert {i.key for i in D.missing_items("Al")} >= {"mass", "alpha_core"}
    U.save_additions({"constants.alkali_mass": {"Al": {"value": 26.982, "source": ""}}})
    U.reload("constants.alkali_mass")
    assert "mass" not in {i.key for i in D.missing_items("Al")}


def test_rydberg_uses_nist_levels_only_for_a_neutral_that_is_not_an_alkali(ws):
    from qali.pipelines import rydberg

    D.import_file("levels", "Al", CR_LEVELS)
    assert rydberg.main(["Al", "--n-max", "10"]) == 0
    out = json.loads((ws / "data" / "Al_rydberg.json").read_text(encoding="utf-8"))
    assert "no QDT" in str(out.get("method"))


def test_hyperfine_constants_are_checked_written_and_read_back(ws):
    with pytest.raises(ValueError, match="not in the nuclear data"):
        D.check_hf("Al", "24", [("3p3/2", "1", "0", "0")])
    for rows, needle in (([("3p", "x", "", "")], "must be a number"), ([("p3/2", "1", "", "")], "looks like"),
                         ([("3p3/2", "1", "", ""), ("3p3/2", "2", "", "")], "twice"), ([("", "", "", "")], "at least one"),
                         ([("3p3/2", "", "", "")], "Fill in A")):
        with pytest.raises(ValueError, match=needle):
            D.check_hf("Al", "25", rows)
    with pytest.raises(ValueError):
        D.check_hf("Al", "abc", [("3p3/2", "1", "", "")])
    mass, rows = D.check_hf("Al", "25", [("3p3/2", "-10,5", "1", ""), ("", "", "", "")])
    assert mass == 25 and rows == [("3p3/2", -10.5, 1.0, 0.0)]
    data = ws / "data"
    assert not D.present(D.BY_KEY["hf"], "Al", "Al", data_dir=data)
    D.write_hf_constants(data, "Al", mass, rows)
    assert D.present(D.BY_KEY["hf"], "Al", "Al", data_dir=data) and D.read_hf_constants(data, "Al") == (25, rows)
    states = {sid: ok for sid, _l, ok, _w in D.stage_states("Al", data)}
    assert states["hyperfine"] is True
    assert not D.read_hf_constants(data, "Na")[1]


def test_two_valence_atoms_need_only_their_bundled_levels_then_ci_mbpt(ws):
    assert not {i.key for i in D.missing_items("Ca")} & D.TWO_VALENCE_UNUSED_ITEMS
    assert not D.item_used(D.BY_KEY["lines"], "Ca") and D.item_used(D.BY_KEY["lines"], "Na")
    assert D.present(D.BY_KEY["levels"], "Ca", "Ca") and D.two_valence_levels("Ca").is_file()
    assert D.table_used("lifetimes.known", "Sr") and not D.table_used("blackbody.qd_diff", "Sr")
    assert D.table_used("blackbody.qd_diff", "Rb")
    states = {sid: (ok, why) for sid, _l, ok, why in D.stage_states("Ca", ws / "data")}
    assert states["cimbpt"][0] and not states["lifetimes"][0] and "CI+MBPT" in states["lifetimes"][1]
    assert states["rydberg"][0] and not states["transitions"][0] and "one-electron" in states["transitions"][1]
    (ws / "data").mkdir(exist_ok=True)
    (ws / "data" / "Ca_cimbpt.json").write_text("{}", encoding="utf-8")
    states = {sid: (ok, why) for sid, _l, ok, why in D.stage_states("Ca", ws / "data")}
    assert states["lifetimes"][0] and states["polarizability"][0] and "Lifetimes" in states["blackbody"][1]
    assert "Ca_c1" in D.mode_note("dhf", "Ca") and D.mode_note("dhf", "Ca_c1") == ""
    assert D.mode_note("feshbach", "Sr") and D.mode_note("grotrian", "Sr") and not D.mode_note("hyperfine", "Sr")
    assert "hyperfine constants" in states["hyperfine"][1] and D.item_used(D.BY_KEY["hf"], "Sr")   # none seeded here


def test_a_two_valence_levels_import_goes_where_ci_mbpt_reads_it(ws):
    from qali.pipelines.cimbpt import neutral_levels_path

    src = D.two_valence_levels("Ca")
    D.import_file("levels", "Ca", src)
    path = neutral_levels_path("Ca", str(paths.reference_path("NIST Levels")))
    assert path == str(U.override_file_path(("NIST Levels", "two_valence", "Ca.csv")))
