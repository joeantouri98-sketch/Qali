"""Help > Check for updates: the newest release tag against the running version."""

from __future__ import annotations

import pytest

from qali.gui import updates as U


def test_versions_and_the_newest_tag():
    assert U.parse_version("v3.4.0") == (3, 4, 0) and U.parse_version("3.10.2") == (3, 10, 2)
    assert U.parse_version("v3.4.0-rc1") is None and U.parse_version("main") is None
    assert U.newest_tag(["v3.3.0", "v3.10.0", "v3.4.0", "nightly"]) == "3.10.0"     # by number, not by text
    assert U.newest_tag(["nightly"]) is None


def test_check_compares_and_reports_errors():
    newer = U.check("3.4.0", fetch=lambda: ["v3.3.0", "v3.5.0"])
    assert newer.latest == "3.5.0" and newer.newer and not newer.error
    same = U.check("3.4.0", fetch=lambda: ["v3.4.0", "v3.3.0"])
    assert same.latest == "3.4.0" and not same.newer

    def offline():
        raise OSError("no network")

    failed = U.check("3.4.0", fetch=offline)
    assert failed.latest is None and not failed.newer and "no network" in failed.error


def test_how_qali_runs(monkeypatch, tmp_path):
    launcher = tmp_path / "Qali.exe"
    launcher.write_text("", encoding="utf-8")
    monkeypatch.setenv("QALI_LAUNCHER", str(launcher))
    assert U.how_qali_runs() == "launcher" and "Update now" in U.update_steps("launcher")
    monkeypatch.setenv("QALI_LAUNCHER", str(tmp_path / "gone.exe"))
    assert U.how_qali_runs() in ("checkout", "package")
    assert "git pull" in U.update_steps("checkout") and "uv tool upgrade" in U.update_steps("package")


def test_the_check_runs_off_the_gui_thread():
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

    app = QCoreApplication.instance() or QCoreApplication([])
    got = []
    checker = U.UpdateChecker("3.4.0", fetch=lambda: ["v3.4.1"])
    loop = QEventLoop()
    checker.finished.connect(lambda r: (got.append(r), loop.quit()))
    QTimer.singleShot(5000, loop.quit)
    checker.start()
    loop.exec()
    assert app is not None and got and got[0].latest == "3.4.1" and got[0].newer


def test_qt_timer_noise_is_dropped(capsys):
    from qali.gui.main_window import _qt_message

    _qt_message(None, None, "QEventDispatcherWin32Private::registerTimer: Failed to create a precise timer "
                            "with interval 20 ms, downgrading to a coarse one...")
    _qt_message(None, None, "something else")
    assert capsys.readouterr().err == "something else\n"
