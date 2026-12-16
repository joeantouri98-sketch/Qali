"""An s -> p pair that NIST lists for one upper J only is not a multiplet: the other J must not be made
from it (Cs 6s-22p..25p list only p3/2, Rb 5s-20p only p1/2)."""
import pytest

from qali.physics.polarizability_core import load_nist_fvalues


@pytest.mark.parametrize("element, pairs", [
    ("Cs", [("6s", "22p"), ("6s", "23p"), ("6s", "24p"), ("6s", "25p")]),
    ("Rb", [("5s", "20p")]),
])
def test_one_J_line_is_not_a_multiplet(element, pairs):
    nist = load_nist_fvalues(element, verbose=False)
    for lo, up in pairs:
        assert (lo, up) not in nist["fosc"]
        listed = {j for (a, b, j) in nist["fosc_j"] if (a, b) == (lo, up)}
        assert len(listed) == 1                       # the one line NIST gives is still there


@pytest.mark.parametrize("element, pair", [("Cs", ("6s", "21p")), ("Rb", ("5s", "19p"))])
def test_complete_doublets_keep_their_multiplet(element, pair):
    nist = load_nist_fvalues(element, verbose=False)
    f_j = [v for (a, b, _j), v in nist["fosc_j"].items() if (a, b) == pair]
    assert len(f_j) == 2
    assert nist["fosc"][pair] == pytest.approx(sum(f_j), rel=1e-9)
