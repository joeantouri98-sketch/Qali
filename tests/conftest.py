# -*- coding: utf-8 -*-
"""Shared fixtures for pipeline regression tests.

All paths stay under tests/ or the package's bundled resources
(src/qali/resources/). Artifacts go to tests/results/ only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from qali.core.paths import PROJECT_ROOT_ENV, reference_path

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
RESULTS = TESTS / "results"
ANCHORS = TESTS / "anchors" / "na_regression.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

# The GUI tests run Qt's offscreen platform. On Windows it reads fonts from PySide6/lib/fonts, which PySide6 no
# longer ships ("QFontDatabase: Cannot find font directory"): with no fonts every text width is wrong and the
# layout tests fail (the Figures controls asked for 206 px at the narrowest column). Point it at the system fonts.
if sys.platform == "win32" and not os.environ.get("QT_QPA_FONTDIR"):
    _fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if _fonts.is_dir():
        os.environ["QT_QPA_FONTDIR"] = str(_fonts)


@pytest.fixture(scope="session", autouse=True)
def isolated_user_data(tmp_path_factory) -> Path:
    """Point Qali's per-user data home at a temp dir for the whole session.

    Unconfigured runs default to the per-user home, so no test may seed or
    write the developer's real one; pipeline subprocesses inherit the
    override through the environment.
    """
    home = tmp_path_factory.mktemp("user_data")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("XDG_DATA_HOME", str(home))
        mp.setenv("LOCALAPPDATA", str(home))
        if sys.platform == "darwin":
            mp.setenv("HOME", str(home))
        mp.delenv(PROJECT_ROOT_ENV, raising=False)
        yield home


@pytest.fixture(autouse=True)
def unpinned_workspace(monkeypatch) -> None:
    """No test starts with a workspace pinned by an earlier one.

    A pinned workspace (a MainWindow test, say) wins over QALI_PROJECT_ROOT, so a later test that points the
    environment at its own folder would silently read the real tables / data instead.
    """
    from qali.core import workspace

    monkeypatch.setattr(workspace, "_ACTIVE", None)


@pytest.fixture(autouse=True)
def isolated_gui_settings(tmp_path, monkeypatch) -> None:
    """Give each test its own settings file.

    Without this the GUI uses the developer's real settings, which on Windows
    are in the registry: the remembered output folder, theme and layout.
    """
    monkeypatch.setenv("QALI_SETTINGS_FILE", str(tmp_path / "gui_settings.ini"))


@pytest.fixture(scope="session")
def root_dir() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """The shipped (bundled, read-only) JSON datasets the anchors validate."""
    return reference_path("data_json")


@pytest.fixture(scope="session")
def results_dir() -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS


@pytest.fixture(scope="session")
def anchors() -> dict:
    with ANCHORS.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def na_polarizability(data_dir: Path) -> dict:
    path = data_dir / "Na_polarizability.json"
    assert path.is_file(), f"missing {path}"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def na_lifetimes(data_dir: Path) -> dict:
    path = data_dir / "Na_lifetimes.json"
    assert path.is_file(), f"missing {path}"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def na_blackbody(data_dir: Path) -> dict:
    path = data_dir / "Na_blackbody.json"
    assert path.is_file(), f"missing {path}"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def na_feshbach_params(data_dir: Path) -> dict:
    path = data_dir / "Na_feshbach.json"
    assert path.is_file(), f"missing {path}"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def lifetime_by_state(na_lifetimes: dict) -> dict:
    return {row["state"]: row for row in na_lifetimes["lifetimes"]}


@pytest.fixture(scope="session")
def workspace(tmp_path_factory) -> Path:
    """An isolated, checkout-shaped project root for end-to-end pipeline runs.

    ``set_active``/``runtime_root_for`` only use ``<root>/.qali`` when *root*
    looks like a checkout, so the two markers they check are created here. This
    keeps every pipeline write inside the temporary directory.
    """
    root = tmp_path_factory.mktemp("workspace")
    (root / "pyproject.toml").write_text("# isolated test workspace\n", encoding="utf-8")
    (root / "src" / "qali").mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture(scope="session")
def feshbach_run(workspace) -> object:
    """One shared end-to-end ``feshbach Na`` run, reused by every suite.

    The subprocess keeps file writes inside *workspace*; the single run keeps
    the prepared-suites' cost to one pipeline execution per session.
    """
    from helpers import run_pipeline

    result = run_pipeline(["feshbach", "Na"], workspace)
    assert result.returncode == 0, f"feshbach Na failed:\n{result.stderr}"
    return result


# ---------------------------------------------------------------- the exit status on Windows
#
# On Windows the test process could end with exit code 1 after pytest had reported every test passed
# (CI on 2026-11-24: "1493 passed", then exit code 1 with nothing printed): something in the Qt /
# Qt WebEngine teardown at interpreter exit ends the process.  Once pytest has written its report,
# end the process with pytest's own status and skip that teardown.  A real failure still gives 1.
# QALI_TEST_NO_HARD_EXIT=1 turns this off.

def pytest_sessionfinish(session, exitstatus) -> None:
    session.config._qali_exitstatus = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config) -> None:
    if sys.platform != "win32" or hasattr(config, "workerinput") or os.environ.get("QALI_TEST_NO_HARD_EXIT"):
        return
    status = getattr(config, "_qali_exitstatus", None)
    if status is None:
        return
    print(f"pytest exit status {status} (the process ends here; Qt teardown skipped on Windows)", flush=True)
    sys.stderr.flush()
    os._exit(status)
