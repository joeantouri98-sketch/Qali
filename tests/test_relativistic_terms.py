"""Mass–velocity and Darwin terms of the model potential (exact.relativistic_terms, Cowan–Griffin form).

Both are off in the shipped model: the potentials were fitted without them, and the tables keep their hashes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from qali.physics.extrapolation import exact
from qali.physics.extrapolation import model_settings as ms
from qali.physics.extrapolation.params import model_overrides, params_hash, species_params

A = exact.ALPHA
CM = 219474.6313705


def _dirac(Z, n, j):
    k = j + 0.5
    d = k - math.sqrt(k * k - (Z * A) ** 2)
    return (1 / math.sqrt(1 + (Z * A / (n - d)) ** 2) - 1) / (A * A)


def _hydrogenic(Z, n, l, j, mv=True, dw=True):
    """Level of −Z/r with the Cowan–Griffin terms and the Wood–Boring spin–orbit term (same B factor)."""
    x = np.arange(math.log(1e-6 / Z), math.log((2 * n * n + 30 * n + 40) / Z), 0.001)
    r = np.exp(x)
    V, dV = -Z / r, Z / r**2
    ls = (j * (j + 1) - l * (l + 1) - 0.75) / 2

    def tail(E):
        X, _ = exact.relativistic_terms(V, dV, r, E, mv, dw)
        so = A * A / 2 * ls * dV / r / (1 + A * A * (E - V) / 2) if l else 0.0
        y = exact._numerov(2 * r * r * (V + so - E) + (l + 0.5) ** 2 + r * r * X, 0.001,
                           math.exp((l + 0.5) * x[0]), math.exp((l + 0.5) * x[1]))
        s = np.sign(y)
        return int(np.sum(s[1:] * s[:-1] < 0)), y[-1]

    e0, prev = -Z * Z / (2 * n * n), None
    for E in np.linspace(e0 * 1.4, e0 * 0.95, 800):
        nd = tail(E)[0]
        if prev is not None and prev[0] == n - l - 1 and nd == n - l:
            return brentq(lambda e: tail(e)[1], prev[1], E, xtol=1e-14)
        prev = (nd, E)
    raise AssertionError("no level")


@pytest.mark.parametrize("Z", [10, 55, 87])
@pytest.mark.parametrize("n,l,j", [(2, 0, 0.5), (3, 0, 0.5), (2, 1, 0.5), (2, 1, 1.5), (3, 2, 2.5)])
def test_hydrogenic_levels_match_dirac(Z, n, l, j):
    """Measured: the relativistic shift is reproduced to ≤ 2.1e-5 of itself (Z = 10 2s; 2.6e-6 for 2s of Z = 87,
    87 cm⁻¹ of 3.4e7 cm⁻¹); the rest is the α⁴ order and the grid."""
    e, ed = _hydrogenic(Z, n, l, j), _dirac(Z, n, j)
    assert abs(e - ed) < 5e-5 * abs(ed + Z * Z / (2 * n * n))


def test_each_term_alone_is_not_dirac():
    """Mass–velocity alone over-binds s, Darwin alone under-binds it; together they give Dirac (Z = 10, 2s)."""
    ed = _dirac(10, 2, 0.5)
    assert (_hydrogenic(10, 2, 0, 0.5, True, False) - ed) * CM < -5000
    assert (_hydrogenic(10, 2, 0, 0.5, False, True) - ed) * CM > 5000


def test_off_by_default_and_hashes_unchanged():
    for el in ms.supported_species():
        sp = species_params(el)
        assert exact.relativistic_flags(sp) == (False, False)
        assert ms.defaults(el)["mass_velocity"] == 0.0 and ms.defaults(el)["darwin"] == 0.0
    assert params_hash("Cs") == "10047cd40463"
    with model_overrides({"Cs": {"darwin": 1.0}}):
        assert params_hash("Cs") != "10047cd40463"


def test_settings_rows_and_klein_gordon_limit():
    keys = [f["key"] for f in ms.FIELDS]
    assert "mass_velocity" in keys and "darwin" in keys
    clean, problems = ms.validate({"Fr": {"mass_velocity": 1}})
    assert clean == {} and "Darwin" in problems[0]
    assert ms.validate({"Fr": {"mass_velocity": 1, "darwin": 1}})[0] == {"Fr": {"mass_velocity": 1.0, "darwin": 1.0}}
    assert ms.validate({"Cs": {"mass_velocity": 1}})[0] == {"Cs": {"mass_velocity": 1.0}}
    assert "Darwin term = on" in ms.describe({"Cs": {"darwin": 1.0}})


def test_switching_on_moves_the_unrefitted_levels():
    """The shipped potentials were fitted without the terms: Cs 6s moves by about −2700 cm⁻¹ with both on."""
    from qali.physics.extrapolation.sp_model import QaliLevels
    with model_overrides({"Cs": {"mass_velocity": 1.0, "darwin": 1.0}}):
        m = exact.ExactModel("Cs", cache_dir=None)
        m._atom = QaliLevels("Cs")
        en = m.energy_ha(6, 0, 0.5)
        e = m.bound_state(6, 0, 0.5, 1 / np.sqrt(-2 * en))[0]
    assert -3200 < (e - en) * CM < -2200
