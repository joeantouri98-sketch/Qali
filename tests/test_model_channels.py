"""Channels of the model potential with one Marinescu set per J (physics/extrapolation/exact.py, LJ_SETS).

One set per l with a one-electron spin-orbit term cannot give the levels: Na, K nd and Rb 4d, Rb and Cs nf are inverted
in nature (core polarisation and exchange), Cs 5d came out 1.86x and Fr 7d-14d 0.62-0.76x, and p fine structure above
the lowest level 1-3 % small. Each set is fitted to its own J of the NIST levels from the lowest of the series up 8
(tools/fit_lj_sets.py). Fr p is left as one set: the Marinescu form cannot follow it (per-J sets leave 8p at +4 cm-1
and 9p-12p at -2 to -3); the DHF stage is the tool for Fr levels.
"""

import numpy as np
import pytest

from qali.physics import orbital_radial as O
from qali.physics.extrapolation import exact
from qali.physics.extrapolation.sp_model import QaliLevels, sp_model

CM = 219474.63
TOL = {"Li": 0.7}          # Li p above 4p scatters by up to 0.62 cm-1 whatever the parameters (NIST level noise)


@pytest.fixture(scope="module", params=sorted(exact.LJ_SETS))
def model(request):
    m = exact.ExactModel(request.param, cache_dir=None)
    m._atom = QaliLevels(request.param)               # Qali's levels (no ARC needed)
    return request.param, m


def _miss(m, n, l, j):
    try:
        e = m.bound_state(n, l, j, 1 / np.sqrt(-2 * m.energy_ha(n, l, j)))[0]
    except RuntimeError:
        e = m.bound_state(n, l, j, None)[0]
    return (e - m.energy_ha(n, l, j)) * CM


def test_listed_channels_match_nist_for_each_j(model):
    el, m = model
    for (l, j) in exact.LJ_SETS[el]:
        ns = sorted({n for (n, ll, jj) in m._atom.levels if ll == l and jj == j})[:9]
        for n in ns:
            err = _miss(m, n, l, j)
            assert abs(err) < TOL.get(el, 0.3), (el, n, l, j, err)


@pytest.mark.parametrize(("el", "n", "l", "ref"), [("Na", 3, 2, -0.048), ("K", 3, 2, -2.307), ("Rb", 4, 2, -0.444),
                                                   ("Rb", 4, 3, -0.024), ("Cs", 4, 3, -0.186)])
def test_inverted_fine_structure(el, n, l, ref):
    m = exact.ExactModel(el, cache_dir=None)
    m._atom = QaliLevels(el)
    fs = (m.bound_state(n, l, l + 0.5, None)[0] - m.bound_state(n, l, l - 0.5, None)[0]) * CM
    assert fs == pytest.approx(ref, abs=0.03)


def test_fr_p_is_left_as_one_set():
    assert not any(l == 1 for l, _ in exact.LJ_SETS["Fr"])


def test_orbital_viewer_uses_the_same_potential():
    m = exact.ExactModel("Rb", cache_dir=None)
    m._atom = QaliLevels("Rb")
    for n, l, j in ((4, 2, 1.5), (5, 1, 0.5), (4, 3, 3.5)):
        assert O.model_state("Rb", n, l, j)[0] == pytest.approx(m.bound_state(n, l, j, None)[0], abs=1e-12)
    assert O.model_supported("Fr", 2) and not O.model_supported("Fr", 3)       # Fr d is fitted now, f is not


def test_g_states_keep_the_f_set():
    """l > 3 takes the per-l f parameters (ARC convention), not a per-J f set with the same J."""
    mp = exact.MARINESCU["Cs"]
    r = np.array([1.0, 3.0])
    assert np.allclose(exact.marinescu_vc("Cs", mp, 4, r, 3.5), exact.marinescu_vc("Cs", mp, 3, r))
    assert not np.allclose(exact.marinescu_vc("Cs", mp, 3, r, 3.5), exact.marinescu_vc("Cs", mp, 3, r))


# |R(nd3/2, n'p_J)| from ARC 3.10.2 (getRadialMatrixElement, useLiterature=False: Numerov at the measured energies)
RB_ARC = {(30, 30, 3, 3): 2.2689, (28, 28, 3, 3): 1.1699, (18, 18, 3, 1): 0.9643, (40, 40, 3, 3): 9.8757,
          (10, 10, 3, 1): 1.5157, (18, 18, 3, 3): 2.2108, (30, 30, 5, 3): 3.4290}


def test_rb_rydberg_nd32_np_integrals_match_arc():
    """With one d set they were 0.13, 0.90, 0.11, 5.53, 1.72, 3.02, 3.61 (up to 20x off)."""
    rd = sp_model("Rb")._rd
    for k, ref in RB_ARC.items():
        assert abs(rd[k]) == pytest.approx(ref, rel=0.08), k
