"""Refit the Sr J = 2 even MQDT model (qali.physics.mqdt.SR_J2_EVEN) to the levels and the 87Sr hyperfine mixing.

Start: Vaillant, Jones & Potvliege's six-channel model (addendum, J. Phys. B 57, 199401 (2024), table III;
SR_J2_EVEN_VJP).  Free: its 16 non-zero K(0) entries and the 6 K(1) entries.  Residuals:

* the 5snd 1D2 and 3D2 levels from n = 11 to 50, every level in that range: NIST (n <= 20, σ 0.05 cm-1),
  the measured quantum-defect fits of rydberg_two (1D2 n >= 21, 3D2 n >= 28, σ 0.01), the 3D2 levels of
  Güdde et al.'s table II (n = 21-25) and Esherick's table IV (n = 26, 27; σ 0.1), and NIST's 4d² 3P2;
* the 3D2 amplitude z2 of the 1D2 states that Güdde, Klinkmüller, West & Matthias fitted to the 87Sr
  hyperfine structure (PRA 47, 4725 (1993), table III(b), n = 11-25; σ 0.02, 0.05 at n = 15-17), and
  |z2| = 0.14(3) at n = 45 (Ding et al., PRA 98, 042505 (2018): θ -> -0.14 at high n);
* a weak pull (σ 0.05) of every parameter towards the addendum's value.

Each level is found as the root of the model's determinant inside ±0.45 of the gap to its neighbours, so
the levels keep their order and every target has its own root.  Takes a few minutes:

    python tools/fit_sr_j2_mqdt.py
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import brentq, least_squares

from qali.core.paths import reference_path
from qali.physics import mqdt as Q
from qali.physics import rydberg_two as RT
from qali.pipelines.cimbpt import neutral_levels

M0 = Q.SR_J2_EVEN_VJP
IS, RY = M0.ionization_cm, M0.rydberg_cm
NIST = neutral_levels("Sr", str(reference_path("NIST Levels")))
FITS = RT.TWO_ELECTRON_DEFECTS["Sr"]
GUEDDE_3D2 = {21: 45610.07, 22: 45641.68, 23: 45669.06, 24: 45692.90, 25: 45713.50}      # table II
ESHERICK_3D2 = {26: 45731.80, 27: 45747.81}                                              # table IV
GUEDDE_Z2 = {11: -0.0651, 12: -0.1658, 13: -0.2024, 14: -0.3111, 15: -0.509, 16: 0.6174, 17: 0.44, 18: 0.3361,
             20: 0.2426, 25: 0.1753}                                                     # table III(b)
DING = (45, 0.14, 0.03)                   # n, |z2|, σ


def fit_energy(term: str, n: int) -> float:
    return IS - RY / (n - RT.ritz(FITS[term], n)) ** 2


def targets() -> tuple[np.ndarray, np.ndarray]:
    t = []
    for n in range(11, 51):
        for term in ("1D2", "3D2"):
            key = f"5s{n}d {term}"
            if key in NIST:
                t.append((NIST[key], 0.05))
            elif (term == "1D2" and n >= 21) or (term == "3D2" and n >= 28):
                t.append((fit_energy(term, n), 0.01))
    t += [(e, 0.1) for e in (*GUEDDE_3D2.values(), *ESHERICK_3D2.values())]
    t.append((NIST["4d² 3P2"], 0.05))
    t.sort()
    return np.array([x[0] for x in t]), np.array([x[1] for x in t])


ET, SIG = targets()
_G = np.diff(ET)
WIN = np.minimum(np.r_[_G, _G[-1]], np.r_[_G[0], _G]) * 0.45
IU = np.triu_indices(6)
MASK = M0.K0[IU] != 0
P0 = np.concatenate([M0.K0[IU][MASK], M0.K1])
E1D2 = {n: NIST.get(f"5s{n}d 1D2") or fit_energy("1D2", n) for n in (*GUEDDE_Z2, DING[0])}


def model(p: np.ndarray) -> Q.MQDTModel:
    vals = np.zeros(len(IU[0]))
    vals[MASK] = p[:MASK.sum()]
    K = np.zeros((6, 6))
    K[IU] = vals
    return dataclasses.replace(M0, K0=K + K.T - np.diag(np.diag(K)), K1=np.array(p[MASK.sum():]))


def roots(m: Q.MQDTModel) -> np.ndarray:
    out = []
    for e, w in zip(ET, WIN):
        a, b = e - w, e + w
        out.append(brentq(m.det, a, b, xtol=1e-7) if m.det(a) * m.det(b) < 0 else np.nan)
    return np.array(out)


def residuals(p: np.ndarray) -> np.ndarray:
    m = model(p)
    r = roots(m)
    res_e = np.where(np.isnan(r), 50.0, (r - ET) / SIG)

    def z2(n):
        j = int(np.argmin(abs(ET - E1D2[n])))
        return m.state(ET[j] if np.isnan(r[j]) else r[j]).ls[1]
    res_z = [(z2(n) - z) / (0.05 if 15 <= n <= 17 else 0.02) for n, z in GUEDDE_Z2.items()]
    res_z.append((abs(z2(DING[0])) - DING[1]) / DING[2])
    return np.concatenate([res_e, res_z, (p - P0) / 0.05])


def main() -> None:
    n_e = len(ET)
    r0 = residuals(P0)
    sol = least_squares(residuals, P0, x_scale=0.05, diff_step=1e-4, max_nfev=400)
    r1 = sol.fun
    for name, r in (("addendum", r0), ("refit", r1)):
        print(f"{name:9s} chi² levels {np.sum(r[:n_e] ** 2):7.1f} ({n_e})   mixing {np.sum(r[n_e:n_e + 11] ** 2):6.1f} (11)")
    m = model(sol.x)
    np.set_printoptions(precision=8, suppress=False)
    print("K0 =", repr(m.K0))
    print("K1 =", repr(m.K1))
    print("largest change from the addendum:", float(np.max(np.abs(sol.x - P0))))


if __name__ == "__main__":
    main()
