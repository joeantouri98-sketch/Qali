"""The documentation that is generated from the code stays in step with it."""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "src" / "qali" / "resources" / "HTMLs" / "Pipeline Overview.html"


def test_cli_reference_is_up_to_date():
    """The option tables of the Pipeline Overview match the pipelines' parsers (tools/gen_cli_reference.py)."""
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "gen_cli_reference.py"), "--check"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def test_overview_links_resolve():
    """Every in-page link of the Pipeline Overview points at an id the page has."""
    s = PAGE.read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', s))
    targets = set(re.findall(r'href="#([^"]+)"', s))
    assert targets <= ids, sorted(targets - ids)


def test_reference_keys_unique():
    """REFERENCES.bib and paper.bib have no duplicate keys, and paper.md cites only keys paper.bib has."""
    for name in ("REFERENCES.bib", "paper.bib"):
        keys = re.findall(r"^@\w+\{([^,]+),", (ROOT / name).read_text(encoding="utf-8"), re.M)
        assert len(keys) == len(set(keys)), name
    paper_keys = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "paper.bib").read_text(encoding="utf-8"), re.M))
    cited = set(re.findall(r"\[?@([A-Za-z][A-Za-z0-9_]+)", (ROOT / "paper.md").read_text(encoding="utf-8")))
    assert cited <= paper_keys, sorted(cited - paper_keys)
