"""Level labels of one- and two-electron atoms, read and written in one place (no Qt, no files).

One-electron (alkali atoms, one-valence ions):  '5s1/2', '40p3/2'            n, l, j
Two-electron (CI+MBPT, Mg Ca Sr Ba):             '5s5p 3P1', '5s² 1S0'       configuration, 2S+1, L, J
                                                 '5s6p 3P1 #2'               the 2nd level of that label

The stages and pages used to parse these with their own regular expressions; new code goes through
``parse`` and the formatters here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

L_LETTERS = "spdfghik"
TERM_LETTERS = "SPDFGHIK"
_ONE = re.compile(r"^(\d+)([spdfghik])(\d+)/2$")
_TWO = re.compile(r"^((?:\d+[spdfghik]²?)+) ([13])([SPDFGHIK])(\d+)(?: #(\d+))?$")
_SHELL = re.compile(r"(\d+)([spdfghik])(²?)")


@dataclass(frozen=True)
class Label:
    text: str
    kind: str                       # 'one' or 'two'
    J: float
    parity: int                     # +1 even, -1 odd
    n: int = 0                      # one-electron
    l: int = -1
    config: str = ""                # two-electron: '5s5p', '5s²'
    multiplicity: int = 0           # 2S + 1
    L: int = -1
    root: int = 1                   # two-electron: k of a '#k' suffix (two levels with one leading term)

    @property
    def term(self) -> str:
        """'3P' (two-electron) or 'p' (one-electron): what the level's series is drawn by."""
        return f"{self.multiplicity}{TERM_LETTERS[self.L]}" if self.kind == "two" else L_LETTERS[self.l]

    @property
    def group(self) -> str:
        """The label without J: one multiplet ('5s5p 3P') or one nl ('5p')."""
        return f"{self.config} {self.term}" if self.kind == "two" else f"{self.n}{L_LETTERS[self.l]}"


def parse(text: str) -> Label | None:
    """The label's parts, or None if it is neither form."""
    t = text.strip()
    m = _ONE.match(t)
    if m:
        l = L_LETTERS.index(m.group(2))
        return Label(t, "one", int(m.group(3)) / 2, -1 if l % 2 else 1, n=int(m.group(1)), l=l)
    m = _TWO.match(t)
    if m:
        ls = sum(L_LETTERS.index(s[1]) * (2 if s[2] else 1) for s in _SHELL.findall(m.group(1)))
        return Label(t, "two", float(m.group(4)), -1 if ls % 2 else 1, config=m.group(1),
                     multiplicity=int(m.group(2)), L=TERM_LETTERS.index(m.group(3)), root=int(m.group(5) or 1))
    return None


_SUP_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def tex(text: str) -> str:
    """Matplotlib mathtext: '5s5p $^3$P$_1$', '5p$_{3/2}$'; unknown labels unchanged."""
    p = parse(text)
    if p is None:
        return text
    if p.kind == "two":                   # '5s²' as '5s$^2$': the mathtext and LaTeX fonts lack the glyph
        config = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "$^{" + m.group(0).translate(_SUP_DIGITS) + "}$", p.config)
        return f"{config} $^{p.multiplicity}${TERM_LETTERS[p.L]}$_{{{int(p.J)}}}$" + _root(p)
    return f"{p.n}{L_LETTERS[p.l]}$_{{{int(2 * p.J)}/2}}$"


def html(text: str) -> str:
    """HTML: '5s5p <sup>3</sup>P<sub>1</sub>'."""
    p = parse(text)
    if p is None:
        return text
    if p.kind == "two":
        return f"{p.config} <sup>{p.multiplicity}</sup>{TERM_LETTERS[p.L]}<sub>{int(p.J)}</sub>" + _root(p)
    return f"{p.n}{L_LETTERS[p.l]}<sub>{int(2 * p.J)}/2</sub>"


def _root(p: Label) -> str:
    return f" #{p.root}" if p.root > 1 else ""


def unique(labels: list[str]) -> list[str]:
    """The labels with ' #2', ' #3', ... on the later repeats of a label (lowest level first)."""
    seen: dict[str, int] = {}
    out = []
    for lab in labels:
        seen[lab] = seen.get(lab, 0) + 1
        out.append(lab if seen[lab] == 1 else f"{lab} #{seen[lab]}")
    return out


def match_by_order(levels, measured: dict[str, float], tol: float = 0.08) -> dict:
    """{key: (measured energy, measured label)} for computed *levels* ``(key, J, parity, energy)``.

    The k-th computed level of a (J, parity) is paired with the k-th measured one of it, and the pair is kept
    when that measured level is also the one nearest to the computed energy (after the run's median shift
    against the pairs kept on a first pass) and within *tol* (relative).
    A computed label is the leading term of the state in the run's basis, and for the higher levels it can
    name the next level of the series (Mg: the level near 49300 cm-1 comes out as 3s5p 1P1 but is 3s4p 1P1),
    so the order is matched, not the label.  Where the basis drops a level of a series (Sr above 40000
    cm-1: no 5s8s 3S1), the order goes wrong from there on and the nearest-level test stops the pairing.
    *measured*: {label: energy}, energies from the same origin (the ground level at 0).
    """
    levels = list(levels)
    by_ref: dict[tuple[float, int], list[tuple[float, str]]] = {}
    for lab, e in measured.items():
        p = parse(lab)
        if p is not None:
            by_ref.setdefault((p.J, p.parity), []).append((e, lab))
    for rows in by_ref.values():
        rows.sort()
    by_run: dict[tuple[float, int], list[tuple[float, object]]] = {}
    for key, J, parity, e in levels:
        by_run.setdefault((float(J), int(parity)), []).append((float(e), key))

    def pairs(shift: float) -> dict:
        out: dict = {}
        for sym, rows in by_run.items():
            ref = by_ref.get(sym, [])
            for k, (e, key) in enumerate(sorted(rows, key=lambda r: r[0])):
                if k >= len(ref):
                    break
                e_ref, lab = ref[k]
                if e_ref == 0.0:
                    if abs(e) < 1e-9:
                        out[key] = (e_ref, lab)
                    continue
                guess = e / (1.0 + shift)
                nearest = min(ref, key=lambda r: abs(r[0] - guess))
                if nearest[1] == lab and abs(e - e_ref) <= tol * e_ref:
                    out[key] = (e_ref, lab)
        return out

    first = pairs(0.0)
    rel = sorted(e / ref - 1.0 for (key, J, parity, e) in levels
                 if key in first and (ref := first[key][0]) > 0) if first else []
    return pairs(rel[len(rel) // 2]) if rel else first


def excited_electron(text: str) -> tuple[int, str] | None:
    """(n, l letter) of the excited electron of a two-electron label: the shell of highest l, then highest n
    ('5s5p 3P1' -> (5, 'p'), '4d5s 3D1' -> (4, 'd'), '5s6s 3S1' -> (6, 's'), '5s² 1S0' -> (5, 's')); None for
    any other label."""
    p = parse(text)
    if p is None or p.kind != "two":
        return None
    shells = [(L_LETTERS.index(l), int(n)) for n, l, _sq in _SHELL.findall(p.config)]
    if not shells:
        return None
    li, n = max(shells)
    return n, L_LETTERS[li]
