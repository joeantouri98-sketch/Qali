"""The d channel of the model potential (physics/extrapolation/exact.py, D_BY_J): one Marinescu set per J.

A single d set with a one-electron spin-orbit term cannot give the d levels: K nd and Rb 4d are inverted in nature
(core polarisation and exchange), Cs 5d came out 1.86x wide and Fr 7d-14d 0.62-0.76x. Rb nd3/2 levels were off by up
to 22 cm-1, which threw the near-cancelling Rydberg nd3/2 - np integrals off by up to 20x against ARC.
"""

import numpy as np
import pytest

from qali.physics import orbital_radial as O
from qali.physics.extrapolation import exact
from qali.physics.extrapolation.sp_model import QaliLevels, sp_model

CM = 219474.63
LOWEST_D = {"K": 3, "Rb": 4, "Cs": 5, "Fr": 6}


@pytest.fixture(scope="module", params=sorted(LOWEST_D))
def model(request):
    m = exact.ExactModel(request.param, cache_dir=None)
    m._atom = QaliLevels(request.param)               # Qali's levels (no ARC needed)
    return request.param, m


def test_d_levels_match_nist_for_both_j(model):
    el, m = model
    n0 = LOWEST_D[el]
    for n in range(n0, n0 + 9):
        for j in (1.5, 2.5):
            err = (m.bound_state(n, 2, j, 1 / np.sqrt(-2 * m.energy_ha(n, 2, j)))[0] - m.energy_ha(n, 2, j)) * CM
            assert abs(err) < 0.3, (el, n, j, err)


def test_lowest_d_fine_structure_including_the_inverted_ones(model):
    el, m = model
    n0 = LOWEST_D[el]
    fs = (m.bound_state(n0, 2, 2.5, None)[0] - m.bound_state(n0, 2, 1.5, None)[0]) * CM
    ref = (m.energy_ha(n0, 2, 2.5) - m.energy_ha(n0, 2, 1.5)) * CM          # K 3d -2.31, Rb 4d -0.44 (inverted)
    assert fs == pytest.approx(ref, abs=0.1)


def test_orbital_viewer_uses_the_same_d_potential():
    m = exact.ExactModel("Rb", cache_dir=None)
    m._atom = QaliLevels("Rb")
    assert O.model_state("Rb", 4, 2, 1.5)[0] == pytest.approx(m.bound_state(4, 2, 1.5, None)[0], abs=1e-12)
    assert O.model_supported("Fr", 2) and not O.model_supported("Fr", 3)       # Fr d is fitted now, f is not


# |R(nd3/2, n'p_J)| from ARC 3.10.2 (getRadialMatrixElement, useLiterature=False: Numerov at the measured energies)
RB_ARC = {(30, 30, 3, 3): 2.2689, (28, 28, 3, 3): 1.1699, (18, 18, 3, 1): 0.9643, (40, 40, 3, 3): 9.8757,
          (10, 10, 3, 1): 1.5157, (18, 18, 3, 3): 2.2108, (30, 30, 5, 3): 3.4290}


def test_rb_rydberg_nd32_np_integrals_match_arc():
    """With the single d set they were 0.13, 0.90, 0.11, 5.53, 1.72, 3.02, 3.61 (up to 20x off)."""
    rd = sp_model("Rb")._rd
    for k, ref in RB_ARC.items():
        assert abs(rd[k]) == pytest.approx(ref, rel=0.08), k
