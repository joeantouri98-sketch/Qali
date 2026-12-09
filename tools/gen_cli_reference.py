"""Write the command-line reference of the Pipeline Overview from the pipelines' own parsers.

Run:  python tools/gen_cli_reference.py          (rewrites the blocks between the CLI-OPTIONS and TOOLS markers)
      python tools/gen_cli_reference.py --check  (exit 1 if the page is out of date; writes nothing)

Every pipeline in ``qali.pipelines.runner.IMPLEMENTATIONS`` gets a table of its arguments (option, default,
meaning) taken from ``build_parser()``, so the page cannot drift from the code; ``tools/*.py`` get one row each
from their docstrings.  The hand-written parts of the section (the recommended sequences, ions, 3d metals,
libraries, regeneration order) are left alone.
"""
from __future__ import annotations

import argparse
import ast
import html
import importlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "src" / "qali" / "resources" / "HTMLs" / "Pipeline Overview.html"
MARKS = {"cli": ("<!-- CLI-OPTIONS:BEGIN (tools/gen_cli_reference.py) -->", "<!-- CLI-OPTIONS:END -->"),
         "tools": ("<!-- TOOLS:BEGIN (tools/gen_cli_reference.py) -->", "<!-- TOOLS:END -->")}


def _default(a: argparse.Action) -> str:
    if a.default in (None, False, argparse.SUPPRESS) or a.required or not a.option_strings:
        return ""
    if a.default is True and a.nargs == 0:
        return "on"
    if isinstance(a.default, (list, tuple)):
        return " ".join(map(str, a.default))
    return str(a.default)


def _flag(a: argparse.Action) -> str:
    if not a.option_strings:
        return html.escape(a.metavar or a.dest)
    name = " / ".join(a.option_strings)
    if a.nargs == 0:
        return html.escape(name)
    if a.choices:
        return html.escape(f"{name} {{{','.join(map(str, a.choices))}}}")
    meta = a.metavar or a.dest.upper()
    if isinstance(meta, tuple):
        meta = " ".join(meta)
    more = " …" if a.nargs in ("+", "*") else ""
    return html.escape(f"{name} {meta}{more}")


def _portable(text: str, roots: list[tuple[str, str]]) -> str:
    """Machine-specific paths in defaults and help text, written as the folder they stand for."""
    for path, label in roots:
        if path in text:
            # the rest of the path in / form, so the page is the same on Windows
            return text.replace(path, label).replace("\\", "/")
    return text


def cli_block() -> str:
    from qali.core.paths import resource_root
    from qali.core.workspace import Workspace
    from qali.pipelines.runner import IMPLEMENTATIONS
    places = ((resource_root(), "<Qali resources>"), (Workspace.current().runtime_root, "<output folder>"))
    roots = sorted({(p, label) for r, label in places for p in (str(r), r.as_posix())},
                   key=lambda x: len(x[0]), reverse=True)
    out = ['  <p style="font-size:13px;color:var(--text2)">Every option of every pipeline, from its parser '
           '(<code>tools/gen_cli_reference.py</code>). <code>qali --pipeline &lt;name&gt; --help</code> prints the '
           'same. The GUI stage panels set these flags.</p>']
    for name, mod in IMPLEMENTATIONS.items():
        parser = importlib.import_module(mod).build_parser()
        fmt = parser._get_formatter()
        desc = html.escape((parser.description or "").strip())
        rows = []
        for a in parser._actions:
            if a.dest == "help" or a.help == argparse.SUPPRESS:
                continue
            text = fmt._expand_help(a) if a.help else ""
            rows.append(f"      <tr><td><code>{_flag(a)}</code></td><td>{html.escape(_portable(_default(a), roots))}</td>"
                        f"<td>{html.escape(_portable(text, roots))}</td></tr>")
        out.append(f'  <div class="subsection" id="cli-{name}">\n    <h3><code>qali --pipeline {name}</code></h3>\n'
                   + (f"    <p>{desc}</p>\n" if desc else "")
                   + '    <table class="def-table">\n      <tr><th>Argument</th><th>Default</th><th>Meaning</th></tr>\n'
                   + "\n".join(rows) + "\n    </table>\n  </div>")
    return "\n".join(out)


def tools_block() -> str:
    rows = []
    for f in sorted((ROOT / "tools").glob("*.py")):
        doc = ast.get_docstring(ast.parse(f.read_text(encoding="utf-8"))) or ""
        first = " ".join(doc.strip().split("\n\n")[0].split()) if doc else ""
        rows.append(f"      <tr><td><code>tools/{f.name}</code></td><td>{html.escape(first)}</td></tr>")
    return ('    <table class="def-table">\n      <tr><th>Script</th><th>Purpose</th></tr>\n' + "\n".join(rows)
            + "\n    </table>")


def render(page: str) -> str:
    for key, block in (("cli", cli_block()), ("tools", tools_block())):
        begin, end = MARKS[key]
        i, j = page.index(begin) + len(begin), page.index(end)
        page = page[:i] + "\n" + block + "\n" + page[j:]
    return page


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the page is out of date; write nothing")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    old = PAGE.read_text(encoding="utf-8")
    new = render(old)
    if args.check:
        print("up to date" if new == old else "out of date: run python tools/gen_cli_reference.py")
        return 0 if new == old else 1
    if new != old:
        PAGE.write_text(new, encoding="utf-8")
    print(f"wrote {PAGE.name}" if new != old else "already up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
