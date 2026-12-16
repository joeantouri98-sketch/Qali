"""Fit a per-J set of the model potential (physics/extrapolation/exact.py, LJ_SETS).

    python tools/fit_lj_sets.py Cs 3 2.5        # species, l, J (2-20 min each)
    python tools/fit_lj_sets.py Cs 1 0.5 --mass-velocity --darwin


(a1, a2, a3, a4, rc) of one Marinescu set for (l, J), with the screened spin-orbit term at the shipped scale of that l,
fitted by least squares to the NIST energies of that J from the lowest level of the series up 8 (Qali's Rydberg data),
with a weak prior toward the per-l set it starts from. Prints the set and the misses (cm-1); paste it into LJ_SETS.
One set per l cannot give some levels: Na, K nd and Rb 4d, Rb and Cs nf are inverted in nature.
--mass-velocity and --darwin fit with those quasi-relativistic terms on (exact.relativistic_terms): a set fitted so is
only right for a species whose model settings ship with the same terms on.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qali.physics.extrapolation import exact  # noqa: E402
from qali.physics.extrapolation.params import species_params  # noqa: E402
from qali.physics.extrapolation.sp_model import QaliLevels  # noqa: E402

CM = 219474.63


def fit(element: str, l: int, J: float, n_levels: int = 9, mass_velocity: bool = False, darwin: bool = False):
    params = {**species_params(element), "mass_velocity": float(mass_velocity), "darwin": float(darwin)}
    m = exact.ExactModel(element, params=params, cache_dir=None)
    m._atom = QaliLevels(element)                   # type: ignore[assignment]
    m._tune()                                       # the start: the per-l set as used at run time
    ns = sorted({n for (n, ll, j) in m._atom.levels if ll == l and j == J})[:n_levels]
    mp, i = m.mp, min(l, 3)
    p0 = np.array([mp[k][i] for k in ("a1", "a2", "a3", "a4", "rc")], float)
    sd = np.array([0.5 * abs(p0[0]) + 0.3, 0.5 * abs(p0[1]) + 0.3, 0.5 * abs(p0[2]) + 2, 1.0, 0.5 * abs(p0[4]) + 0.2])
    sets = exact.LJ_SETS.setdefault(element, {})
    saved = sets.get((l, J))

    def level(n):
        try:
            return m.bound_state(n, l, J, 1 / np.sqrt(-2 * m.energy_ha(n, l, J)))[0]
        except RuntimeError:
            return m.bound_state(n, l, J, None)[0]

    def res(x):
        sets[(l, J)] = tuple(float(v) for v in x)
        m._bs.clear()
        out = []
        for n in ns:
            try:
                out.append((level(n) - m.energy_ha(n, l, J)) * CM)
            except RuntimeError:
                out.append(1e5)                     # above any real miss, so the fit never walks into failures
        return np.concatenate([out, 0.3 * (x - p0) / sd])

    try:
        r = least_squares(res, p0, diff_step=1e-4, x_scale=np.maximum(np.abs(p0), 0.3), max_nfev=120)
        misses = res(r.x)[:len(ns)]
    finally:
        if saved is None:
            sets.pop((l, J), None)
        else:
            sets[(l, J)] = saved
    return ns, [float(v) for v in r.x], [float(v) for v in misses]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    el, l, j = args[0], int(args[1]), float(args[2])
    t = time.time()
    ns, x, miss = fit(el, l, j, mass_velocity="--mass-velocity" in sys.argv, darwin="--darwin" in sys.argv)
    print(f"{el} l={l} J={j} n={ns[0]}-{ns[-1]}: {tuple(round(v, 8) for v in x)}  misses (cm-1) {np.round(miss, 2).tolist()}  "
          f"{time.time() - t:.0f} s", flush=True)
