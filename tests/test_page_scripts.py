"""The scripts of the bundled HTML pages must parse: one syntax error leaves a page blank."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PLOTS = Path(__file__).resolve().parents[1] / "src" / "qali" / "resources" / "plots"
SCRIPT = re.compile(r"<script(?:\s[^>]*)?>(.*?)</script>", re.S)
NODE = shutil.which("node")


def _pages():
    return sorted(p for p in PLOTS.rglob("*.html") if not p.name.startswith("plotly"))


def test_no_doubled_plus_before_a_bracket():
    """`x++(` is the slip that blanked the Grotrian pages; it is never wanted in a page."""
    for page in _pages():
        for script in SCRIPT.findall(page.read_text(encoding="utf-8")):
            assert ")++(" not in script, page.name


@pytest.mark.skipif(NODE is None, reason="needs Node.js to parse JavaScript")
@pytest.mark.parametrize("page", _pages(), ids=lambda p: p.name)
def test_page_scripts_parse(page, tmp_path):
    for i, script in enumerate(SCRIPT.findall(page.read_text(encoding="utf-8"))):
        if not script.strip():
            continue
        js = tmp_path / f"s{i}.js"
        js.write_text(script, encoding="utf-8")
        result = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True)
        assert result.returncode == 0, f"{page.name} script {i}: {result.stderr[:400]}"
