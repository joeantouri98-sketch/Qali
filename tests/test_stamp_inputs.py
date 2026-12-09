"""The inputs recorded in a stage output's stamp, and the outdated check that walks them."""

from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path

import pytest

from qali.core import paths, stamps, user_tables as U
from qali.core.fileio import write_json


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _run(stage: str, out: Path, *reads: Path, payload: dict | None = None) -> dict:
    """A stage run that reads *reads* and writes *out*; returns the stamp."""
    with stamps.stamping(stage, ["Cs"]):
        for r in reads:
            _read(r)
        write_json(out, payload or {"x": 1})
    return stamps.read_stamp(out)


@pytest.fixture()
def ws(tmp_path, monkeypatch):
    """Preferences tables under tmp_path/tables; the module dicts are put back afterwards."""
    monkeypatch.setenv(paths.PROJECT_ROOT_ENV, str(tmp_path))
    yield tmp_path / "tables"
    shutil.rmtree(tmp_path / "tables", ignore_errors=True)
    for t in U.TABLES:
        try:
            U.reload(t.table_id)
        except Exception:
            pass


def test_each_output_gets_its_own_run_id_and_inputs(tmp_path):
    src = tmp_path / "Cs_feshbach.json"
    src.write_text('{"resonances": []}', encoding="utf-8")
    a = _run("feshbach", tmp_path / "Cs_feshbach_out.json", src)
    b = _run("feshbach", tmp_path / "Cs_feshbach_out1.json", src)
    assert a["run_id"] and a["run_id"] != b["run_id"]
    assert a["inputs"] == [{"at": "out", "p": "Cs_feshbach.json", "n": src.stat().st_size, "h": stamps.file_hash(src)}]


def test_renamed_and_named_outputs_see_a_hand_edit_to_their_input(tmp_path):
    src = tmp_path / "Cs_feshbach.json"
    src.write_text('{"a_bg": 1}', encoding="utf-8")
    outs = [tmp_path / "Cs_feshbach_out1.json", tmp_path / "Cs_feshbach_out__cold.json"]
    for out in outs:
        _run("feshbach", out, src)
        assert stamps.status(out) == ("current", [])
    src.write_text('{"a_bg": 2}', encoding="utf-8")
    for out in outs:
        assert stamps.status(out) == ("outdated", ["Cs_feshbach.json changed since this run."])


def test_an_upstream_output_edited_by_hand_or_rerun(tmp_path):
    ryd, life = tmp_path / "Cs_rydberg.json", tmp_path / "Cs_lifetimes.json"
    _run("rydberg", ryd)
    st = _run("lifetimes", life, ryd)
    assert st["inputs"][0]["id"] == stamps.read_stamp(ryd)["run_id"]
    ryd.write_text(_read(ryd).replace('"x": 1', '"x": 2'), encoding="utf-8")       # same run id, new content
    assert stamps.status(life) == ("outdated", ["Cs_rydberg.json changed since this run."])
    _run("rydberg", ryd)
    assert stamps.status(life) == ("outdated", ["Cs_rydberg.json was rerun since this run."])


def test_the_file_a_run_chose_is_the_one_checked(tmp_path):
    from qali.core.data_inputs import resolve_data_file

    usual, alt = tmp_path / "Cs_rydberg.json", tmp_path / "Cs_rydberg__alt.json"
    elsewhere = tmp_path / "far" / "Cs_rydberg__far.json"
    elsewhere.parent.mkdir()
    for f in (usual, alt, elsewhere):
        f.write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "out"
    with stamps.stamping("lifetimes", ["Cs"]):
        for spec in ("rydberg__alt", str(elsewhere)):
            _read(Path(resolve_data_file(spec, "Cs", tmp_path, "Rydberg")))
        write_json(out_dir / "Cs_lifetimes.json", {})
    out = out_dir / "Cs_lifetimes.json"
    assert [e["p"] for e in stamps.read_stamp(out)["inputs"]] == ["../Cs_rydberg__alt.json", "../far/Cs_rydberg__far.json"]
    usual.write_text('{"changed": 1}', encoding="utf-8")
    assert stamps.status(out)[0] == "current"
    elsewhere.write_text('{"changed": 1}', encoding="utf-8")
    assert stamps.status(out) == ("outdated", ["Cs_rydberg__far.json changed since this run."])


def test_a_renamed_input_is_found_by_its_id_and_a_deleted_one_cannot_be_checked(tmp_path):
    ryd, life = tmp_path / "Cs_rydberg.json", tmp_path / "Cs_lifetimes.json"
    _run("rydberg", ryd)
    _run("lifetimes", life, ryd)
    moved = ryd.rename(tmp_path / "Cs_rydberg__old.json")
    assert stamps.status(life) == ("current", [])
    assert stamps.input_report(life)[0]["note"] == "now Cs_rydberg__old.json"
    moved.unlink()
    assert stamps.status(life) == ("unknown", ["Cs_rydberg.json is gone; can't check it."])


def test_a_run_never_lists_its_own_outputs(tmp_path):
    out, side = tmp_path / "Cs_stark.json", tmp_path / "Cs_stark_side.json"
    out.write_text("{}", encoding="utf-8")
    with stamps.stamping("stark", ["Cs"]):
        _read(out)                              # the previous output, read before it is replaced
        write_json(side, {"a": 1})
        _read(side)                             # written earlier by this same run
        write_json(out, {"b": 2})
    assert stamps.read_stamp(out)["inputs"] == []
    assert stamps.status(out) == ("current", [])


def test_code_and_bookkeeping_files_are_not_inputs(tmp_path):
    for name in (".qali_seeded.json", "helper.py"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    st = _run("lifetimes", tmp_path / "Cs_lifetimes.json", tmp_path / ".qali_seeded.json", tmp_path / "helper.py")
    assert st["inputs"] == []


def test_a_bundled_table_edited_or_reverted_in_preferences(ws, tmp_path):
    parts = ("NIST Levels", "Cs.csv")
    out = tmp_path / "out" / "Cs_rydberg.json"
    st = _run("rydberg", out, paths.reference_path(*parts))
    assert st["inputs"][0]["at"] == "res" and st["inputs"][0]["p"] == "NIST Levels/Cs.csv"
    mine = U.override_file_path(parts)
    mine.parent.mkdir(parents=True)
    shutil.copyfile(paths.resource_root().joinpath(*parts), mine)
    assert stamps.status(out) == ("outdated", ["Edited NIST Levels/Cs.csv now in use."])
    st = _run("rydberg", out, paths.reference_path(*parts))
    assert st["inputs"][0]["at"] == "tab" and stamps.status(out)[0] == "current"
    mine.write_text(_read(mine) + "\n", encoding="utf-8")
    assert stamps.status(out) == ("outdated", ["NIST Levels/Cs.csv changed since this run."])
    mine.unlink()
    assert stamps.status(out) == ("outdated", ["Edited NIST Levels/Cs.csv removed."])


def test_a_preferences_table_row_edit_reaches_only_the_runs_that_read_it(ws, tmp_path):
    from qali.physics import polarizability_core as P

    def run(out, element):
        with stamps.stamping("polarizability", [element]):
            P.ALPHA_CORE_AU[element]
            write_json(out, {})

    cs, na = tmp_path / "Cs_polarizability.json", tmp_path / "Na_polarizability.json"
    run(cs, "Cs")
    run(na, "Na")
    assert stamps.read_stamp(cs)["inputs"][0]["table"] == "polarizability.alpha_core"
    U.save_overrides({"constants.alpha0_expt": {"Cs": 1.0}})          # a table neither run read
    U.reload("constants.alpha0_expt")
    assert stamps.status(cs)[0] == "current"
    U.save_overrides({"polarizability.alpha_core": {"Cs": 16.0}})
    U.reload("polarizability.alpha_core")
    assert stamps.status(cs) == ("outdated", ["Preferences: Ionic core polarizability (Cs) changed since this run."])
    assert stamps.status(na)[0] == "current"


def test_ticking_a_row_counts_as_a_table_change(ws, tmp_path):
    from qali.physics import polarizability_core as P

    out = tmp_path / "Cs_lifetimes.json"
    with stamps.stamping("lifetimes", ["Cs"]):
        U.ticked_values("published.lines", P.PUBLISHED_LINES, "Cs")
        write_json(out, {})
    assert stamps.status(out)[0] == "current"
    flags = U.load_flags()
    flags["published.lines"].pop(next(k for k in flags["published.lines"] if k.startswith("Cs / ")))
    U.save_flags(flags)
    assert stamps.status(out) == ("outdated", ["Preferences: Published matrix elements (Cs) changed since this run."])


def test_an_element_scan_is_one_input_for_that_element(tmp_path):
    from qali.core.constants import default_isotope_A

    with stamps.stamping("rydberg", ["Cs"]):
        default_isotope_A("Cs")
        write_json(tmp_path / "Cs_rydberg.json", {})
    keys = [e["key"] for e in stamps.read_stamp(tmp_path / "Cs_rydberg.json")["inputs"]]
    assert keys == ["Cs-*"]


def test_a_cached_loader_still_lists_its_file_in_a_later_run(tmp_path):
    data = tmp_path / "params.json"
    data.write_text("{}", encoding="utf-8")

    @stamps.remember_reads
    @functools.lru_cache(maxsize=1)
    def load():
        return json.loads(_read(data))

    load()                                      # cached before any run, as at import
    for name in ("a.json", "b.json"):
        with stamps.stamping("lifetimes", ["Cs"]):
            load()
            write_json(tmp_path / name, {})
        assert [e["p"] for e in stamps.read_stamp(tmp_path / name)["inputs"]] == ["params.json"]
    load.cache_clear()


def test_files_made_before_input_lists_keep_the_name_check(tmp_path):
    _run("rydberg", tmp_path / "Cs_rydberg.json")
    life = tmp_path / "Cs_feshbach_out.json"
    _run("feshbach", life)
    d = json.loads(_read(life))
    del d["_qali"]["inputs"]
    d["_qali"]["generated_utc"] = "2000-01-01T00:00:00+00:00"
    life.write_text(json.dumps(d), encoding="utf-8")
    _run("polarizability", tmp_path / "Cs_polarizability.json")
    assert stamps.status(life) == ("outdated", ["Cs_polarizability.json is newer: rerun feshbach."])


def test_nested_stamps_are_reproducible_and_strippable(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "Cs_feshbach.json").write_text("{}", encoding="utf-8")
    a = _run("feshbach", tmp_path / "a" / "o.json", tmp_path / "a" / "Cs_feshbach.json")
    b = _run("feshbach", tmp_path / "b" / "o.json", tmp_path / "b" / "Cs_feshbach.json")
    assert a["inputs"] == b["inputs"]
    assert a["run_id"] == b["run_id"] and a["inputs"]
    write_json(tmp_path / "plain.json", {"x": 1})
    assert stamps.strip_stamp((tmp_path / "a" / "o.json").read_bytes()) == (tmp_path / "plain.json").read_bytes()


def test_an_html_stamp_with_a_quote_in_a_path_round_trips(tmp_path):
    folder = tmp_path / "it's & more"
    folder.mkdir()
    src = folder / "Cs_rydberg.json"
    src.write_text("{}", encoding="utf-8")
    page = folder / "Cs.html"
    with stamps.stamping("plotinteractive", ["Cs"]):
        _read(src)
        page.write_text(stamps.stamp_html("<html><head></head></html>", page), encoding="utf-8")
    assert stamps.read_stamp(page)["inputs"][0]["p"] == "Cs_rydberg.json"
    assert stamps.strip_stamp(page.read_bytes()) == b"<html><head></head></html>"
    assert stamps.status(page)[0] == "current"


def test_a_long_input_list_is_read_back_whole(tmp_path):
    files = []
    for i in range(400):
        f = tmp_path / f"Cs_part_{i:03d}.json"
        f.write_text("{}", encoding="utf-8")
        files.append(f)
    out = tmp_path / "Cs_compare.json"
    st = _run("compare_elements", out, *files)
    assert len(st["inputs"]) == 400 and len(json.dumps(st)) > 8192
    assert stamps.status(out)[0] == "current"


def test_unchanged_inputs_are_not_hashed_again(tmp_path, monkeypatch):
    src = tmp_path / "Cs_feshbach.json"
    src.write_text("{}", encoding="utf-8")
    out = tmp_path / "Cs_feshbach_out.json"
    _run("feshbach", out, src)
    calls = []
    real = stamps._digest
    monkeypatch.setattr(stamps, "_digest", lambda p: calls.append(p) or real(p))
    stamps.status(out)
    assert calls == []
    src.write_text('{"a": 1}', encoding="utf-8")
    stamps.status(out)
    stamps.status(out)
    assert len(calls) == 1


def test_feshbach_records_its_parameter_file(feshbach_run, workspace, tmp_path):
    out = next(workspace.rglob("Na_feshbach_out.json"))
    names = [e.get("p") for e in stamps.read_stamp(out)["inputs"]]
    assert "Na_feshbach.json" in names and "Na_polarizability.json" in names
    copy = tmp_path / "data"
    shutil.copytree(out.parent, copy)
    params = copy / "Na_feshbach.json"
    params.write_text(_read(params).replace("{", '{"edited": true, ', 1), encoding="utf-8")
    assert "Na_feshbach.json changed since this run." in stamps.status(copy / "Na_feshbach_out.json")[1]


def test_a_bundled_page_finds_its_inputs_under_the_bundled_folder_names(tmp_path, monkeypatch):
    """At run time a page in plots/<El>/ reads ../../data/X.json; in the bundle that file is in data_json/."""
    data, page = tmp_path / "data", tmp_path / "plots" / "Cs" / "Cs_page.html"
    data.mkdir()
    page.parent.mkdir(parents=True)
    src = data / "Cs_lifetimes.json"
    src.write_text("{}", encoding="utf-8")
    with stamps.stamping("plotinteractive", ["Cs"]):
        stamps.note_input(src)                      # as a run reads <runtime>/data/Cs_lifetimes.json
        page.write_text(stamps.stamp_html("<html><head></head></html>", page), encoding="utf-8")
    assert [e["p"] for e in stamps.read_stamp(page)["inputs"]] == ["../../data/Cs_lifetimes.json"]
    (tmp_path / "data_json").mkdir()                # the bundle's name for data/
    src.rename(tmp_path / "data_json" / "Cs_lifetimes.json")
    data.rmdir()
    monkeypatch.setattr(paths, "resource_root", lambda: tmp_path)
    assert stamps.status(page) == ("current", [])
    (tmp_path / "data_json" / "Cs_lifetimes.json").write_text('{"a": 1}', encoding="utf-8")
    state, reasons = stamps.status(page)
    assert state == "outdated" and "Cs_lifetimes.json changed" in reasons[0]
