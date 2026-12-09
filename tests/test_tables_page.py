"""Preferences > Tables and variables: tree, constant-table edits, apply, data-file view."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from qali.core import paths, user_tables as U  # noqa: E402
from qali.gui import tables_page as T  # noqa: E402


@pytest.fixture()
def page(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv(paths.PROJECT_ROOT_ENV, str(tmp_path))
    p = T.TablesPage(tmp_path)
    yield p
    p.reset_all()
    import shutil
    shutil.rmtree(tmp_path / "tables", ignore_errors=True)
    for t in U.TABLES:
        try:
            U.reload(t.table_id)
        except Exception:
            pass
    assert app is not None


def _find(tree, kind, key):
    stack = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    while stack:
        it = stack.pop()
        d = it.data(0, Qt.UserRole)
        if d and d[0] == kind and (d[1] == key or tuple(d[1]) == tuple(key) if kind == "file" else d[1] == key):
            return it
        stack += [it.child(i) for i in range(it.childCount())]


def test_tree_lists_the_tables_and_the_data_files(page):
    assert _find(page.tree, "table", "polarizability.alpha_core") is not None
    assert _find(page.tree, "file", ("f_values", "Cs_lines.csv")) is not None
    assert _find(page.tree, "file", ("extrapolation", "model_params.json")) is None         # its own page
    assert all(parts[1] != "tables" for files in T.data_files().values() for parts in files)


def test_editing_a_value_marks_it_and_apply_puts_it_in_force(page):
    from qali.physics import polarizability_core as P

    page.tree.setCurrentItem(_find(page.tree, "table", "polarizability.alpha_core"))
    row = next(r for r in range(page.grid.rowCount()) if page.grid.item(r, 0).text() == "Cs")
    page.grid.item(row, 2).setText("16.5")
    assert page._overrides == {"polarizability.alpha_core": {"Cs": 16.5}}
    assert "edited" in page.tree.currentItem().text(0)
    assert page.apply() == [] and P.ALPHA_CORE_AU["Cs"] == 16.5
    page.grid.item(row, 2).setText("15.644")                                 # back to the packaged value: no override left
    assert page._overrides == {}
    assert page.apply() == [] and P.ALPHA_CORE_AU["Cs"] == pytest.approx(15.644)


def test_a_bad_entry_is_put_back(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "polarizability.alpha_core"))
    row = next(r for r in range(page.grid.rowCount()) if page.grid.item(r, 0).text() == "Cs")
    page.grid.item(row, 2).setText("abc")
    assert page.grid.item(row, 2).text() == "15.644" and page._overrides == {}


def test_reset_table_discards_edits(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "tweezer.default_wavelength"))
    page.grid.item(0, 2).setText("532")
    assert page._overrides
    page.reset_table()
    assert page._overrides == {} and page.grid.item(0, 2).text() == "1064"


def test_file_view_shows_text_and_edit_is_only_for_json_and_csv(page):
    page.tree.setCurrentItem(_find(page.tree, "file", ("f_values", "Cs_lines.csv")))
    assert "obs_wl" in page.viewer.toPlainText() and page.edit_btn.isEnabled() and not page.revert_btn.isEnabled()
    page.tree.setCurrentItem(_find(page.tree, "file", ("f_values", "Cs_lines.txt")))
    assert not page.edit_btn.isEnabled()


def test_filter_hides_non_matching_items(page):
    page.search.setText("core")
    shown = [it for it in (_find(page.tree, "table", "polarizability.alpha_core"), _find(page.tree, "table", "tweezer.default_wavelength"))]
    assert not shown[0].isHidden() and shown[1].isHidden()


def test_units_are_shown_where_a_number_has_one(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "polarizability.alpha_core"))
    assert {page.grid.item(r, 3).text() for r in range(page.grid.rowCount())} == {"a.u."}
    page.tree.setCurrentItem(_find(page.tree, "table", "spectrum.vapour_pressure"))
    units = {page.grid.item(r, 0).text().rsplit(" / ", 1)[-1]: page.grid.item(r, 3).text() for r in range(page.grid.rowCount())}
    assert units == {"solid_a": "", "liquid_a": "", "solid_b": "K", "liquid_b": "K", "T_melt": "K"}


def test_add_row_is_saved_applied_and_removable(page, monkeypatch):
    from qali.pipelines import lifetimes as L

    page.tree.setCurrentItem(_find(page.tree, "table", "lifetimes.known"))
    assert not page.remove_btn.isEnabled() and page.add_btn.isVisibleTo(page)
    monkeypatch.setattr(T.AddRowDialog, "exec", lambda self: (self.boxes[0].setText("Al"), self.boxes[1].setText("3p"),
                                                               self.value.setText("2.0"), self.source.setText("test"), self.accept())[-1] or 1)
    page._add_row()
    last = page.grid.rowCount() - 1
    assert page.grid.item(last, 0).text() == "Al / 3p" and page.grid.item(last, 1).text() == "added" and page.grid.item(last, 3).text() == "ns"
    assert page.remove_btn.isEnabled()
    page.grid.item(last, 2).setText("2.5")
    assert page._additions["lifetimes.known"]["Al / 3p"]["value"] == 2.5
    assert page.apply() == [] and L.KNOWN_LIFETIMES["Al"]["3p"] == 2.5
    page._remove_row()
    assert not page._additions and page.apply() == [] and "Al" not in L.KNOWN_LIFETIMES


def test_add_dialog_refuses_a_duplicate_and_bad_input(page):
    dlg = T.AddRowDialog("lifetimes.known", {"Na / 3p": 16.23})
    for texts, needle in ((["na", "3P", "1"], "already in this table"), (["Zz", "3p", "1"], "not an element"),
                          (["Mg", "3p", "-4"], "greater than zero"), (["Mg", "3p", ""], "number")):
        for box, t in zip(dlg.boxes + [dlg.value], texts):
            box.setText(t)
        dlg.accept()
        assert needle in dlg.error.text() and dlg.result_row is None
    dlg.value.setText("3")
    dlg.boxes[1].setText("3p")
    dlg.accept()
    assert dlg.result_row == ("Mg / 3p", 3.0, "")


def test_only_open_lists_have_an_add_button(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "uncertainty.accuracy_grade"))
    assert not page.add_btn.isVisibleTo(page)


def test_add_a_whole_element_to_the_dline_table(page, monkeypatch):
    from qali.core import spectroscopy as S
    from tests.test_user_tables import MG

    page.tree.setCurrentItem(_find(page.tree, "table", "spectroscopy.dline"))
    dlg = T.AddRowDialog("spectroscopy.dline", {"Li": None})
    dlg.boxes[0].setText("li")
    dlg.accept()
    assert "already in this table" in dlg.error.text()

    def fill(self):
        self.boxes[0].setText("Mg")
        for n, b in self.fields.items():
            b.setText(MG[n])
        self.accept()
        return 1

    monkeypatch.setattr(T.AddRowDialog, "exec", fill)
    page._add_row()
    names = [page.grid.item(r, 0).text() for r in range(page.grid.rowCount())]
    assert "Mg / D1_nm" in names and "Mg / Z" in names
    row = names.index("Mg / D1_nm")
    page.grid.setCurrentCell(row, 0)
    assert page.remove_btn.isEnabled()
    page.grid.item(row, 2).setText("285.3")
    assert page._additions["spectroscopy.dline"]["Mg"]["record"]["D1_nm"] == 285.3
    assert page.apply() == [] and S.LITERATURE["Mg"]["D1_nm"] == 285.3
    page._remove_row()
    assert not page._additions and page.apply() == [] and "Mg" not in S.LITERATURE


def test_tables_that_cannot_be_added_to_can_still_be_browsed_and_edited(page):
    for tid in ("spectrum.vapour_pressure", "uncertainty.accuracy_grade"):
        page.tree.setCurrentItem(_find(page.tree, "table", tid))
        page.grid.setCurrentCell(0, 0)
        assert not page.remove_btn.isEnabled()
        page.grid.item(0, 2).setText(page.grid.item(0, 2).text())      # an edit without a change must not raise


def test_every_table_can_be_opened_and_a_row_selected(page):
    for info in U.TABLES:
        page.tree.setCurrentItem(_find(page.tree, "table", info.table_id))
        page.grid.setCurrentCell(0, 0)
        assert page.add_btn.isVisibleTo(page) == (info.table_id in U.ADDABLE)


FR = {"Fr / 7d3/2": True, "Fr / 7d5/2": True}       # nist.fscale rows, ticked from the start


def test_fr_7d_scale_rows_start_ticked_and_can_be_unticked(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "nist.fscale"))
    assert not page.grid.isColumnHidden(4)
    assert page._flags["nist.fscale"] == FR
    assert not page._is_edited("nist.fscale"), (
        page._overrides.get("nist.fscale"), page._additions.get("nist.fscale"),
        page._flags.get("nist.fscale"), U.tables_dir())
    page.ovr_none.click()
    assert page.apply() == [] and "nist.fscale" not in U.load_flags()
    page.reset_table()
    assert page._flags["nist.fscale"] == FR


def test_published_lines_start_ticked_and_each_change_is_explained(page, monkeypatch):
    shown: list[str] = []
    monkeypatch.setattr(T.QMessageBox, "open", lambda self: shown.append(self.text()))
    page.tree.setCurrentItem(_find(page.tree, "table", "published.lines"))
    assert not page.grid.isColumnHidden(4) and not page._is_edited("published.lines")
    row = next(r for r in range(page.grid.rowCount()) if page.grid.item(r, 0).text() == "Cs / 6p3/2-5d5/2")
    assert page.override_box(row).isChecked()
    page.override_box(row).setChecked(False)
    assert len(shown) == 1 and "NIST" in shown[0] and "Stark" in shown[0]
    page.override_box(row).setChecked(True)
    assert len(shown) == 2 and "published matrix element" in shown[1]
    page.ovr_none.click()                                     # one note for the whole batch
    assert len(shown) == 3 and shown[2].startswith("These ")
    assert page.apply() == [] and "published.lines" not in U.load_flags()
    page.reset_table()
    assert not page._is_edited("published.lines")


def test_published_lines_note_can_be_switched_off(page, monkeypatch):
    shown: list[str] = []
    monkeypatch.setattr(T.QMessageBox, "open", lambda self: shown.append(self.text()))
    from qali.gui.main_window import open_settings

    open_settings().setValue(T.PUBLISHED_NOTICE_KEY, True)
    page.tree.setCurrentItem(_find(page.tree, "table", "published.lines"))
    page.override_box(0).setChecked(False)
    assert shown == [] and page._is_edited("published.lines")


def test_override_column_only_for_lifetimes_and_its_ticks_are_saved(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "polarizability.alpha_core"))
    assert page.grid.isColumnHidden(4) and not page.ovr_all.isVisibleTo(page)
    page.tree.setCurrentItem(_find(page.tree, "table", "lifetimes.known"))
    assert not page.grid.isColumnHidden(4) and page.ovr_all.isVisibleTo(page)
    page.override_box(0).setChecked(True)
    key = page.grid.item(0, 0).text()
    assert page._flags["lifetimes.known"] == {key: True}
    assert page.apply() == [] and U.load_flags()["lifetimes.known"] == {key: True}
    page.ovr_none.click()
    assert "lifetimes.known" not in page._flags and page._flags["nist.fscale"] == FR
    assert page.apply() == [] and "lifetimes.known" not in U.load_flags() and U.load_flags()["nist.fscale"] == FR


def test_override_all_follows_the_filter_and_reset_clears(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "lifetimes.known"))
    page.row_filter.setText("Na /")
    page.ovr_all.click()
    ticked = set(page._flags["lifetimes.known"])
    assert ticked and all(k.startswith("Na /") for k in ticked)
    page.reset_table()
    assert "lifetimes.known" not in page._flags


def test_add_with_the_override_box_ticked_sets_the_flag(page, monkeypatch):
    page.tree.setCurrentItem(_find(page.tree, "table", "lifetimes.known"))

    def fill(self):
        self.boxes[0].setText("Mg")
        self.boxes[1].setText("3p")
        self.value.setText("2.0")
        self.use.setChecked(True)
        self.accept()
        return 1

    monkeypatch.setattr(T.AddRowDialog, "exec", fill)
    page._add_row()
    assert page._flags["lifetimes.known"] == {"Mg / 3p": True}
    last = page.grid.rowCount() - 1
    assert page.override_box(last).isChecked()
    page._remove_row()
    assert "lifetimes.known" not in page._flags


def test_published_columns_show_nist_and_the_source(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "published.lines"))
    heads = [page.grid.horizontalHeaderItem(c).text() for c in range(3)]
    assert heads == ["Name", "NIST", "Published"]
    rows = {page.grid.item(r, 0).text(): r for r in range(page.grid.rowCount())}
    r = rows["Cs / 6p1/2-5d3/2"]
    assert float(page.grid.item(r, 1).text()) == pytest.approx(7.29, abs=0.01)
    assert "Safronova" in page.grid.item(r, 2).toolTip()
    r = rows["Cs / 6p1/2-7s"]
    assert page.grid.item(r, 1).text() == "\u2014" and "literature" in page.grid.item(r, 1).toolTip()
    page.tree.setCurrentItem(_find(page.tree, "table", "polarizability.alpha_core"))
    assert page.grid.horizontalHeaderItem(1).text() == "Packaged"


def test_add_a_published_line(page, monkeypatch):
    page.tree.setCurrentItem(_find(page.tree, "table", "published.lines"))
    existing = {k: now for k, _pk, now in U.packaged_rows("published.lines")}
    dlg = T.AddRowDialog("published.lines", existing, page)
    assert dlg.use.isChecked() and dlg.sigma is not None
    for box, text in zip(dlg.boxes, ("Cs", "5d3/2", "6p1/2")):       # the 6p1/2-5d3/2 row, written the other way
        box.setText(text)
    dlg.value.setText("7.0")
    dlg.accept()
    assert "already in this table" in dlg.error.text()
    for box, text in zip(dlg.boxes, ("Cs", "7p1/2", "8d3/2")):         # a line not in the table (7p-6d is, since 2026-12)
        box.setText(text)
    dlg.sigma.setText("0.2")
    dlg.accept()
    assert dlg.result_row == ("Cs / 7p1/2-8d3/2", 7.0, "") and dlg.sigma_value == 0.2


def test_published_lines_note_closes_with_ok(page):
    """The real note, OK pressed (a crash once: the check box was read back after PySide6 had freed it)."""
    from PySide6.QtWidgets import QMessageBox

    from qali.gui.main_window import open_settings

    page.tree.setCurrentItem(_find(page.tree, "table", "published.lines"))
    page.override_box(0).setChecked(False)
    page._notice.checkBox().setChecked(True)
    page._notice.button(QMessageBox.Ok).click()
    assert open_settings().value(T.PUBLISHED_NOTICE_KEY, False, type=bool)
    assert page.apply() == [] and len(U.load_flags()["published.lines"]) == len(U.default_flags("published.lines")) - 1


def test_rows_of_one_species(page):
    """Tables keyed by species (Published matrix elements: K, Rb, Cs, Fr) can show one species' rows; Override all then
    ticks only those. Tables keyed by something else have no species choice."""
    page.tree.setCurrentItem(_find(page.tree, "table", "published.lines"))
    box = page.species_filter
    assert not box.isHidden() and box.itemData(0) == ""
    species = [box.itemData(i) for i in range(1, box.count())]
    assert {"K", "Rb", "Cs", "Fr"} <= set(species)
    box.setCurrentIndex(species.index("Cs") + 1)
    shown = [page.grid.item(r, 0).text() for r in range(page.grid.rowCount()) if not page.grid.isRowHidden(r)]
    assert shown and all(k.startswith("Cs / ") for k in shown)
    assert box.currentText() == f"Cs ({len(shown)})"
    page.row_filter.setText("5d")                                   # both filters at once
    assert all(k.startswith("Cs / ") and "5d" in k for r in range(page.grid.rowCount())
               if not page.grid.isRowHidden(r) for k in [page.grid.item(r, 0).text()])
    page.tree.setCurrentItem(_find(page.tree, "table", "uncertainty.source"))
    assert page.species_filter.isHidden()
    assert not any(page.grid.isRowHidden(r) for r in range(page.grid.rowCount()))


def test_published_lines_show_their_source_after_the_name(page):
    page.tree.setCurrentItem(_find(page.tree, "table", "published.lines"))
    hdr = page.grid.horizontalHeader()
    assert page.grid.horizontalHeaderItem(hdr.logicalIndex(1)).text() == "Source" and not page.grid.isColumnHidden(5)
    rows = {page.grid.item(r, 0).text(): r for r in range(page.grid.rowCount())}
    assert "Safronova" in page.grid.item(rows["Cs / 5d3/2-8p1/2"], 5).text()
    assert "Lassègues" in page.grid.item(rows["Fr / 7s-9p1/2"], 5).text()
    page.tree.setCurrentItem(_find(page.tree, "table", "uncertainty.source"))
    assert page.grid.isColumnHidden(5)
