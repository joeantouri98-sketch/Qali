"""Help > Check for updates: the newest Qali release on GitHub against the version running.

Releases are the repository's tags ``v<major>.<minor>.<patch>``; the newest is the highest version among them.
The check reads GitHub's public API (no account, nothing sent but the request) in a background thread, so
the window never waits on the network. How to update depends on how this Qali was started:

- by the Qali launcher (``QALI_LAUNCHER`` names it): the launcher can update and restart it;
- from a git checkout: ``git pull``, then the launcher or ``uv sync`` brings the packages up to date;
- from an installed package: ``uv tool upgrade qali`` (or pip).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

REPO = "joeantouri98-sketch/Qali"
TAGS_API = f"https://api.github.com/repos/{REPO}/tags?per_page=100"
RELEASE_PAGE = f"https://github.com/{REPO}/tree/v{{version}}"
CHANGELOG_PAGE = f"https://github.com/{REPO}/blob/v{{version}}/CHANGELOG.md"
TIMEOUT_S = 10
_TAG = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def parse_version(text: str) -> tuple[int, int, int] | None:
    """'v3.4.0' or '3.4.0' -> (3, 4, 0); anything else (a pre-release, a branch name) -> None."""
    m = _TAG.match(str(text).strip())
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def newest_tag(names: list[str]) -> str | None:
    """The highest release version among tag names, as 'X.Y.Z', or None."""
    versions = [v for v in (parse_version(n) for n in names) if v]
    return ".".join(map(str, max(versions))) if versions else None


def fetch_tag_names(timeout: float = TIMEOUT_S) -> list[str]:
    """The repository's tag names, from GitHub's API."""
    request = urllib.request.Request(TAGS_API, headers={"Accept": "application/vnd.github+json",
                                                        "User-Agent": "Qali-update-check"})
    with urllib.request.urlopen(request, timeout=timeout) as response:     # noqa: S310 - a fixed https URL
        data = json.load(response)
    return [str(item.get("name", "")) for item in data if isinstance(item, dict)]


@dataclass
class UpdateResult:
    current: str
    latest: str | None = None
    error: str = ""

    @property
    def newer(self) -> bool:
        cur, new = parse_version(self.current), parse_version(self.latest or "")
        return bool(cur and new and new > cur)


def check(current: str, fetch=fetch_tag_names) -> UpdateResult:
    """Compare *current* with the newest release; network errors are reported, not raised."""
    try:
        return UpdateResult(current, newest_tag(fetch()))
    except Exception as exc:                                    # noqa: BLE001 - offline, rate limit, bad answer
        return UpdateResult(current, error=f"{type(exc).__name__}: {exc}")


def how_qali_runs() -> str:
    """'launcher', 'checkout' or 'package'."""
    if os.environ.get("QALI_LAUNCHER") and Path(os.environ["QALI_LAUNCHER"]).exists():
        return "launcher"
    root = Path(__file__).resolve().parents[3]
    if (root / ".git").exists() and (root / "pyproject.toml").exists():
        return "checkout"
    return "package"


def update_steps(mode: str) -> str:
    """How to update, for the dialog (rich text)."""
    if mode == "launcher":
        return "Update now installs it and starts Qali again."
    if mode == "checkout":
        return ("This Qali runs from a git checkout: run <code>git pull</code> there, then start Qali with the "
                "launcher (or run <code>uv sync</code>) to bring the packages up to date.")
    return "Update with <code>uv tool upgrade qali</code> (or <code>pip install --upgrade qali</code>)."


def run_launcher_update() -> bool:
    """Start the launcher with --update (it reinstalls and starts Qali again); True if it started."""
    launcher = os.environ.get("QALI_LAUNCHER", "")
    if not launcher or not Path(launcher).exists():
        return False
    flags = 0
    if os.name == "nt":
        flags = 0x00000008 | 0x00000200            # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([launcher, "--update"], creationflags=flags, start_new_session=os.name != "nt",  # noqa: S603
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


class UpdateChecker(QObject):
    """Runs :func:`check` in a thread and emits ``finished`` with the result in the GUI thread."""

    finished = Signal(object)

    def __init__(self, current: str, fetch=fetch_tag_names, parent=None):
        super().__init__(parent)
        self.current, self.fetch = current, fetch

    def start(self) -> None:
        threading.Thread(target=lambda: self.finished.emit(check(self.current, self.fetch)), daemon=True).start()
