"""
Regression tests for the QDT radial wavefunction normalisation (qdt_radial.py).

Bug these guard against: for non-integer n* the decaying (inward-integrated)
Coulomb solution is irregular at the origin (u ~ r^-l). Normalising over the
whole grid let that unphysical inner part swallow the norm for l >= 2 with
small quantum defects (Na 6d: 39 % of the norm, 6f: ~100 %), shrinking the
physical outer lobes and the d->f / f->g oscillator strengths by orders of
magnitude. The Coulomb function must be used only outside the core radius.

References are the closed-form hydrogenic functions (scipy Laguerre), so no
extra dependency (e.g. mpmath) is needed.
"""
import math

import numpy as np
import pytest
from scipy.special import eval_genlaguerre

from qali.physics.qdt_radial import radial_wavefunction, radial_dipole

_trapz = getattr(np, "trapezoid", None) or np.trapz


def hydrogen_u(n, l, r, Z=1.0):
    """Closed-form hydrogenic reduced radial function u = r R_nl(r), nuclear charge Z
    (hydrogenic scaling: u_Z(r) = sqrt(Z) u_1(Z r))."""
    x = Z * r
    rho = 2.0 * x / n
    norm = math.sqrt((2.0 / n) ** 3 * math.factorial(n - l - 1)
                     / (2.0 * n * math.factorial(n + l)))
    return math.sqrt(Z) * x * norm * np.exp(-rho / 2) * rho ** l * eval_genlaguerre(n - l - 1, 2 * l + 1, rho)


def core_radius(ns, l, Z=1.0):
    disc = 1.0 - l * (l + 1) / ns ** 2
    return max((ns ** 2 / Z) * (1.0 - math.sqrt(disc)) if disc > 0 else ns ** 2 / Z, 1.0 / Z)


@pytest.mark.parametrize("Z", [1.0, 2.0])
@pytest.mark.parametrize("n,l", [(6, 1), (6, 2), (6, 3), (8, 2), (8, 4)])
def test_integer_nstar_matches_hydrogen(n, l, Z):
    """delta = 0 must reproduce the exact hydrogenic function outside the core."""
    r, u = radial_wavefunction(n, l, 0.0, z_core=Z)
    m = r > core_radius(n, l, Z)
    ref = hydrogen_u(n, l, r[m], Z)
    sign = np.sign(np.dot(u[m], ref))            # overall sign is a free convention
    assert np.max(np.abs(sign * u[m] - ref)) < 0.02 * np.max(np.abs(ref))


@pytest.mark.parametrize("Z", [1.0, 2.0])
@pytest.mark.parametrize("n,l,delta", [(6, 2, 0.015), (8, 2, 0.015), (6, 3, 0.0016), (7, 3, 0.0016),
                                       (6, 3, -0.07), (6, 4, -0.03)])
def test_small_defect_outer_lobes_not_suppressed(n, l, delta, Z):
    """A tiny quantum defect must barely change the outer wavefunction.

    Old code: 6d outer lobes ~0.78x, 6f ~0.001x of the hydrogenic ones."""
    r, u = radial_wavefunction(n, l, delta, z_core=Z)
    ns = n - delta
    m = r > 0.5 * ns ** 2 / Z                   # outer region, well outside the core
    peak = np.max(np.abs(u[m]))
    ref = np.max(np.abs(hydrogen_u(n, l, r[m], Z)))
    assert peak == pytest.approx(ref, rel=0.05)


@pytest.mark.parametrize("n,l,delta", [(6, 2, 0.015), (6, 3, 0.0016), (6, 1, 0.855), (5, 0, 1.348)])
def test_norm_lives_in_the_physical_region(n, l, delta):
    """Almost no probability may sit inside the core (unphysical region)."""
    r, u = radial_wavefunction(n, l, delta)
    rc = core_radius(n - delta, l)
    inner = _trapz(u[r < rc] ** 2, r[r < rc]) if np.any(r < rc) else 0.0
    assert inner < 0.01 * _trapz(u ** 2, r)
    assert _trapz(u ** 2, r) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("lo,up", [((6, 2), (7, 3)), ((5, 2), (8, 3)), ((6, 3), (7, 4))])
def test_df_fg_radial_dipole_matches_hydrogen(lo, up):
    """d->f and f->g radial dipoles with Na-like (tiny) defects vs hydrogen.

    Old code was low by factors of 10^2..10^5 here."""
    (n1, l1), (n2, l2) = lo, up
    d = {2: 0.015, 3: 0.0016, 4: 0.0}
    R_num = radial_dipole(n1, l1, d[l1], n2, l2, d[l2])
    r = np.linspace(1e-4, 800.0, 160000)
    R_ref = _trapz(hydrogen_u(n1, l1, r) * hydrogen_u(n2, l2, r) * r, r)
    assert abs(R_num) == pytest.approx(abs(R_ref), rel=0.10)


# The cut at the inner turning point (radial_dipole before keep_tail) removed the overlap of a
# high-n wave with a compact lower level: hydrogen 20f-3d 0.915, 10p-3d 0.854, 20g-4f 0.881,
# 20d-4f 0.31 of the exact integral; Li, Na, K nf lifetimes came out 6-7 % long against ARC.
@pytest.mark.parametrize("lo,up", [((3, 2), (20, 3)), ((3, 2), (10, 3)), ((3, 2), (6, 3)), ((4, 2), (20, 3)),
                                   ((2, 1), (20, 2)), ((3, 2), (10, 1)), ((4, 3), (20, 4)),
                                   ((4, 3), (20, 2)), ((3, 1), (20, 2))])
def test_dipole_to_a_compact_lower_level_matches_hydrogen(lo, up):
    (n1, l1), (n2, l2) = lo, up
    R_num = radial_dipole(n1, l1, 0.0, n2, l2, 0.0)
    r = np.linspace(1e-6, 2000.0, 2_000_001)
    R_ref = _trapz(hydrogen_u(n1, l1, r) * hydrogen_u(n2, l2, r) * r, r)
    assert abs(R_num) == pytest.approx(abs(R_ref), rel=0.005)


@pytest.mark.parametrize("n,l", [(20, 3), (10, 2), (20, 4)])
def test_the_tail_inside_the_turning_point_is_hydrogenic(n, l):
    """keep_tail: the decaying part inside r_in is kept (it was zero) and follows hydrogen."""
    r, u = radial_wavefunction(n, l, 0.0, keep_tail=True)
    r_in = core_radius(n, l)
    m = (r > 0.5 * r_in) & (r < r_in)
    ref = hydrogen_u(n, l, r[m])
    sign = np.sign(np.dot(u[m], ref))
    assert np.max(np.abs(sign * u[m] - ref)) < 0.02 * np.max(np.abs(ref))
    r0, u0 = radial_wavefunction(n, l, 0.0)
    assert not np.any(u0[r0 < r_in])                  # the default cut stays as it was


def test_a_core_penetrating_lower_level_keeps_the_cut():
    """Cs 5d (delta 2.46) -> nf: the Coulomb tail does not hold inside a penetrating level.

    Against ARC 3.10.2: 1.02 with the cut, 1.17 with the tails."""
    def overlap(tail):
        r1, u1 = radial_wavefunction(5, 2, 2.4637, keep_tail=tail)
        r2, u2 = radial_wavefunction(20, 3, 0.0334, keep_tail=tail)
        m = r1 <= r2[-1]
        return abs(_trapz(u1[m] * np.interp(r1[m], r2, u2) * r1[m], r1[m]))
    R = abs(radial_dipole(5, 2, 2.4637, 20, 3, 0.0334))
    assert R == pytest.approx(overlap(False), rel=1e-9)
    assert overlap(True) > 1.1 * R                    # the choice matters here


def test_an_integer_defect_keeps_the_tail():
    """Fr nf has no measured level: delta = 1 counts the 4f core shell (5f at n* = 4). Outside the core it is
    hydrogenic, so ng -> 5f must give hydrogen 4f-ng (the cut left it 12 % short; Fr g lifetimes 6-9 % long)."""
    r = np.linspace(1e-6, 2000.0, 2_000_001)
    for n in (6, 10, 20):
        ref = _trapz(hydrogen_u(4, 3, r) * hydrogen_u(n, 4, r) * r, r)
        assert abs(radial_dipole(5, 3, 1.0, n, 4, 0.0)) == pytest.approx(abs(ref), rel=0.002)


def test_fr_5f_core_shell_defect_against_all_order_6d_5f():
    """The Fr f defect of 1 (5f at n* = 4) against Safronova, Johnson & Safronova (Fr-like ions, 2007):
    SD <6d3/2||r||5f5/2> = 6.96, <6d5/2||r||5f7/2> = 8.73 (DF 11.45, 13.49). With delta = 1 Numerov gives
    7.69 and 9.19; with delta = 0 (5f at n* = 5) it would give 4.1 and 4.9."""
    import json
    from qali.core.paths import reference_path
    with open(reference_path("data_json", "Fr_rydberg.json"), encoding="utf-8") as fh:
        qd = json.load(fh)["quantum_defects"]
    assert qd["f"] == 1.0
    R = abs(radial_dipole(6, 2, qd["d"], 5, 3, qd["f"]))
    ang_32_52 = (4 * 6) ** 0.5 * (1.0 / 10.0) ** 0.5      # |<d3/2||C1||f5/2>| = sqrt(24) * |3j| = sqrt(12/5)
    assert R * ang_32_52 == pytest.approx(6.96, rel=0.15)
