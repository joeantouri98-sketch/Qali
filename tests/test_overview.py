"""The Overview tab: header, stage states, and a card per stage with results, read from the bundled outputs."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QFrame, QLabel  # noqa: E402

from qali.core.workspace import Workspace  # noqa: E402
from qali.gui import overview as O  # noqa: E402
from qali.gui import units as U  # noqa: E402

BUNDLE = Path(__file__).resolve().parents[1] / "src" / "qali" / "resources"


@pytest.fixture(scope="module", autouse=True)
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def default_units():
    U.set_current(U.DEFAULTS)
    yield
    U.set_current(U.DEFAULTS)


def _workspace(tmp_path, species=("Rb",)) -> Path:
    ws = Workspace(root=tmp_path / "ws")
    ws.data_json_dir.mkdir(parents=True)
    for sp in species:
        for f in (BUNDLE / "data_json").glob(f"{sp}*.json"):
            shutil.copy2(f, ws.data_json_dir / f.name)
        if (BUNDLE / "plots" / sp).is_dir():
            shutil.copytree(BUNDLE / "plots" / sp, ws.plots_dir / sp)
    return ws.root


def _view(root, species):
    view = O.SpeciesOverviewWidget()
    view.resize(1200, 900)
    view.refresh(root, species)
    return view


def _rows(card) -> dict[str, str]:
    """'Section / label' (and '/ column' in a small table) -> value, as plain text."""
    return dict(card.rows)


def _card(view, key):
    return next(c for c in view._cards if c.key == key)


def test_rb_cards_read_the_current_files(tmp_path):
    view = _view(_workspace(tmp_path), "Rb")
    keys = [c.key for c in view._cards]
    assert keys == ["rydberg", "dhf", "brueckner", "transitions", "lifetimes", "cooling", "blackbody", "polarizability",
                    "tweezer", "stark", "pair", "hyperfine", "feshbach"]
    pol = _rows(_card(view, "polarizability"))
    assert pol["α₀ (5s) / Qali"] == "318.774 ± 0.6905 a.u." and pol["α₀ (5s) / Experiment"] == "318.8 a.u."
    assert pol["C₆ / Qali"] == "4702.56 ± 19.76 a.u."
    assert pol["Magic wavelengths, 5s–5p1/2 (92 found) / 617.683 nm / Window"] == "45.62 GHz"
    tw = _rows(_card(view, "tweezer"))
    assert tw["Beam power"] == "0.785398 mW" and tw["α at this wavelength (5s)"] == "688.116 a.u."
    assert tw["Trap / Depth"] == "-77.3946 µK" and tw["Trap / Radial frequency"].endswith("kHz")
    bb = _rows(_card(view, "blackbody"))
    assert not any("State" in k for k in bb) and bb["Shifts / 5s / Static"] == "-2.74473 Hz"
    tr = _rows(_card(view, "transitions"))
    assert tr["Rydberg excitation / 50 / 5p3/2 → ns"] == "480.207 nm" and tr["Rydberg excitation / 30 / 5s → np"] == "298.113 nm"
    ryd = _rows(_card(view, "rydberg"))
    assert ryd["Quantum defects (published series) / s1/2 / δ₀"] == "3.13118"
    assert ryd["Quantum defects (published series) / g9/2 / From n"] == "6"
    assert not any("Theoretical" in k or "Method" in k for k in ryd)
    lt = _rows(_card(view, "lifetimes"))
    assert lt["Lowest excited levels / 4d5/2 / Main decay"] == "5p3/2 (100 %)"
    assert lt["Rydberg levels / 30s / 0 K"].endswith("µs") and lt["Rydberg levels / 30s / 300 K (blackbody)"] == "15.56 µs"
    assert "published value" in view.header.text() and "5s ²S₁/₂" in view.header.text()


def test_cooling_lines_are_the_strong_lines_to_the_ground_level(tmp_path):
    view = _view(_workspace(tmp_path), "Rb")
    rows = _rows(_card(view, "cooling"))
    assert rows["Wavelength / 5p1/2"] == "794.978 nm" and rows["Wavelength / 5p3/2"] == "780.24 nm"
    assert rows["Lifetime / 5p3/2"].endswith("ns") and rows["Γ/2π / 5p3/2"].endswith("MHz")
    assert not _card(view, "cooling").property("wide")                # a small table: it keeps its grid place


def test_stages_not_run_have_no_card_and_are_listed(tmp_path):
    root = _workspace(tmp_path)
    data = Workspace(root=root).data_json_dir
    for name in ("Rb_dhf.json", "Rb_pair.json"):
        (data / name).unlink()
    view = _view(root, "Rb")
    assert "dhf" not in [c.key for c in view._cards]
    status = view.status.text()
    assert "Not run:" in status and "DHF + core polarisation" in status and "Pair potential" in status
    assert "Brueckner" not in status.split("Not run:")[1]
    assert "CI+MBPT" not in status                  # a one-electron atom: the stage does not apply


def test_one_electron_stages_are_left_out_for_a_two_electron_atom(tmp_path):
    view = _view(_workspace(tmp_path, ("Sr",)), "Sr")
    status = view.status.text()
    assert "CI+MBPT" in status and "DHF + core polarisation" not in status and "Transitions" not in status
    assert "Grotrian" not in status                                    # no two-electron mode yet
    assert [c.key for c in view._cards] == ["rydberg", "cimbpt", "lifetimes", "cooling", "blackbody", "polarizability",
                                            "tweezer", "stark", "pair", "hyperfine"]
    cooling = _rows(_card(view, "cooling"))
    assert cooling["Wavelength / 5s5p 3P1"].startswith("689.") and cooling["Wavelength / 5s5p 1P1"].startswith("460.")


def test_a_stage_name_opens_its_page_or_data(tmp_path):
    view = _view(_workspace(tmp_path), "Rb")
    opened = []
    view.open_output.connect(lambda path, kind: opened.append((Path(path).name, kind)))
    view._open_link("stage:blackbody")
    view._open_link("stage:polarizability")
    assert opened == [("Rb_blackbody.html", "PLOT"), ("Rb_polarizability.json", "JSON")]
    assert 'href="stage:blackbody"' in view.status.text()


def test_an_outdated_output_is_listed_as_outdated(tmp_path, monkeypatch):
    from qali.core import stamps

    monkeypatch.setattr(stamps, "status", lambda p: ("outdated", ["x"]) if "tweezer" in str(p) else ("current", []))
    view = _view(_workspace(tmp_path), "Rb")
    outdated = next(line for line in view._status_lines if line.startswith("Outdated"))
    assert outdated == "Outdated: Optical tweezer"


def test_cards_fold_and_stay_folded(tmp_path):
    root = _workspace(tmp_path)
    view = _view(root, "Rb")
    card = _card(view, "hyperfine")
    assert card.is_open() and not card.body.isHidden()           # open by default, table included
    card.toggle.click()
    assert not card.is_open() and card.body.isHidden()
    view.refresh(root, "Rb")
    assert not _card(view, "hyperfine").is_open() and _card(view, "lifetimes").is_open()
    view._fold_all()
    assert not any(c.is_open() for c in view._cards) and view.fold_btn.text() == "Open all"
    view._fold_all()
    assert all(c.is_open() for c in view._cards)


def test_copy_summary_is_plain_text(tmp_path):
    view = _view(_workspace(tmp_path), "Rb")
    text = view.summary_text()
    assert not re.search(r"<[a-z/]", text) and "Results:" in text and "α₀ (5s)" in text
    assert "5p3/2\t3/2\t25.0354" in text                          # the tables come along


def test_an_ion_shows_no_series_of_the_neutral_atom(tmp_path):
    view = _view(_workspace(tmp_path, ("Na_c1",)), "Na_c1")
    assert not any("Published series" in k for k in _rows(_card(view, "rydberg")))


def test_a_species_without_results_says_so(tmp_path):
    view = _view(_workspace(tmp_path, ()), "Rb")
    assert [c.key for c in view._cards] == ["none"]
    assert "Results:" not in view.status.text()


def test_ab_initio_pair_and_ci_cards(tmp_path):
    root = _workspace(tmp_path, ())
    data = Workspace(root=root).data_json_dir
    level = {"state": "6s1/2", "dhf_cm": 20130.0, "nist_cm": 20132.0, "diff_cm": -2.0, "rel_percent": -0.00993,
             "fitted": False}
    dhf = {"Z": 37, "valence": "5s1/2", "alpha0_au": 318.2, "alpha_core_au": 9.076,
           "levels": [{"label": "5s1/2"}], "nist_comparison": [level, {**level, "state": "5p1/2", "fitted": True}],
           "transitions": [{"lower": "5s1/2", "upper": "5p1/2", "wavelength_nm_vac": 794.979,
                            "reduced_dipole_au": 4.2293}],
           "lifetimes": [{"state": "5p1/2", "tau_ns": 27.73}]}
    (data / "Rb_dhf.json").write_text(json.dumps(dhf), encoding="utf-8")
    pair = {"state1": "60s1/2", "state2": "60s1/2", "mj1": 0.5, "mj2": 0.5, "theta_deg": 0.0,
            "c6": {"chosen": 137.77, "unit": "GHz µm^6"}, "c3": {"resonant": False, "chosen": 0.0},
            "blockade": {"rabi_MHz": 1.0, "R_diagonalised_um": 7.196}, "leroy_um": 1.08,
            "channels": [{"pair": "59p3/2 + 60p3/2", "forster_ghz": -1.2258, "share": 0.499}],
            "field_V_cm": 0.0, "b_gauss": 0.0}
    (data / "Rb_pair.json").write_text(json.dumps(pair), encoding="utf-8")
    view = _view(root, "Rb")
    d = _rows(_card(view, "dhf"))
    assert d["Compared with NIST"] == "1 levels (1 more fitted)"
    assert d["Largest difference"] == "-0.00993 % (6s1/2)"
    assert d["Resonance lines from 5s1/2 / Dipole d / 5p1/2"] == "4.2293 a.u."
    assert d["Resonance lines from 5s1/2 / Lifetime / 5p1/2"] == "27.73 ns"
    p = _rows(_card(view, "pair"))
    assert p["C₆"] == "137.77 GHz µm⁶" and "C₃" not in p and p["Blockade radius"].startswith("7.196 µm")
    assert p["m_j"] == "1/2, 1/2" and p["Main Förster channel / Pair"] == "59p3/2 + 60p3/2"
    assert "Electric field" not in p
    assert "Z = 37" in view.header.text()

    sr = _workspace(tmp_path / "sr", ())
    ci = {"Z": 38, "terms": "CI+Sigma1+Sigma2", "inputs": {"scaling": "ab initio"}, "removal_cm": 134897.0,
          "levels": [{"label": "5s2 1S0"}, {"label": "5s5p 3P0"}], "lines": [{}],
          "nist_comparison": [{"state": "5s5p 3P0", "rel_percent": 0.42}],
          "clock": {"ground": "5s2 1S0", "excited": "5s5p 3P0", "alpha0_ground": 197.2, "alpha0_excited": 458.3,
                    "bbr_shift_hz": -2.1, "magic_nm": [813.4]}}
    (Workspace(root=sr).data_json_dir / "Sr_cimbpt.json").write_text(json.dumps(ci), encoding="utf-8")
    view = _view(sr, "Sr")
    c = _rows(_card(view, "cimbpt"))
    assert c["Model"] == "CI + Σ₁ + Σ₂" and c["Clock line 5s2 1S0–5s5p 3P0 / Magic wavelengths"] == "813.4 nm"
    assert c["Largest difference"] == "+0.42 % (5s5p 3P0)"
    assert "ground level 5s2 <sup>1</sup>S<sub>0</sub>" in view.header.text() and "two valence electrons" in view.header.text()


def test_cards_follow_the_units(tmp_path):
    U.set_current(U.Units(energy="cm-1", time="base"))
    view = _view(_workspace(tmp_path), "Rb")
    assert "cm⁻¹" in view.header.text()
    assert _rows(_card(view, "lifetimes"))["Lowest excited levels / 5p3/2 / Lifetime"].endswith(" s")
    assert all(isinstance(w, QLabel) for w in [view.header, view.status])


def test_cards_share_their_row_and_keep_tables_to_their_width(tmp_path):
    view = O.SpeciesOverviewWidget()
    view.resize(1250, 900)
    view.show()
    view.refresh(_workspace(tmp_path), "Rb")
    QApplication.processEvents()
    first = [_card(view, k) for k in ("transitions", "lifetimes", "cooling")]
    assert len({c.geometry().top() for c in first}) == 1 and len({c.height() for c in first}) == 1
    assert max(c.width() for c in first) - min(c.width() for c in first) <= 1      # rounding of the free pixels
    hyper = _card(view, "hyperfine")
    table = hyper.findChild(O.CopyableTable)
    rows = _rows(hyper)
    assert hyper.property("wide") and table.horizontalScrollBar().maximum() == 0     # every column shows in full
    assert table.height() >= table.verticalHeader().length() + table.horizontalHeader().height()  # and every row
    assert table.width() > hyper.width() // 2                         # it takes the room beside the values
    assert "C (kHz)" not in [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    assert rows["Clock and cycling lines / Clock frequency"] == "3.03573 GHz"
    view.close()


def test_spins_are_written_as_fractions():
    assert O.spin_text(4.5) == "9/2" and O.spin_text(3.0) == "3" and O.spin_text(-0.5) == "-1/2"
    assert O.spin_text(None) == "—" and O.spin_text("x") == "x"


def test_hyperfine_table_gives_intervals_and_zeeman_shifts(tmp_path):
    view = _view(_workspace(tmp_path), "Rb")
    table = _card(view, "hyperfine").findChild(O.CopyableTable)
    heads = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    col = {h: c for c, h in enumerate(heads)}
    last = table.rowCount() - 1                                        # 5p3/2 F = 4
    assert float(table.item(last, col["From F − 1 (MHz)"]).text()) == pytest.approx(120.86, abs=0.01)
    assert float(table.item(1, col["From F − 1 (MHz)"]).text()) == pytest.approx(3035.73, abs=0.01)
    assert float(table.item(1, col["g_F μ_B/h (MHz/G)"]).text()) == pytest.approx(0.333477 * 1.39962449, rel=1e-5)
    header = table.horizontalHeader()
    assert isinstance(header, O.RichHeader) and header.rich[col["g_F"]] == "g<sub>F</sub>"   # drawn as rich text
    assert Qt.AlignmentFlag(table.item(1, col["E (MHz)"]).textAlignment()) == Qt.AlignCenter   # numbers centred
    assert Qt.AlignmentFlag(table.item(1, col["State"]).textAlignment()) == Qt.AlignLeft | Qt.AlignVCenter


def test_feshbach_channels_are_kets_and_sections_are_ruled(tmp_path):
    view = _view(_workspace(tmp_path), "Rb")
    table = _card(view, "feshbach").findChild(O.CopyableTable)
    assert table.item(0, 1).text() == "|1,+1⟩ + |1,+1⟩"
    hyper = _card(view, "hyperfine")
    assert len(hyper.findChildren(QFrame, "overviewRule")) >= 1          # between Nucleus and Clock and cycling lines
    assert O.ket_text("|F=1, m=-1>") == "|F=1, m=-1⟩" and O.is_number("−3 Hz") and O.is_number("3/2")
    assert not O.is_number("5s1/2") and not O.is_number("4d5/2") and O.is_number("1.2e-05 s")
