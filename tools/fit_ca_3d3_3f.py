"""Quantum-defect fits of the Ca 4snd 3D3 and 4snf 3F2, 3F3, 3F4 series (``TWO_ELECTRON_DEFECTS["Ca"]``).

Run:  python tools/fit_ca_3d3_3f.py        (prints the parameters and the checks; a few seconds)

4snd 3D3.  Beigang, Lücke, Schmidt, Timmermann & West, Phys. Scr. 26, 183 (1982), table II: Ca 4snd 3D1,2,3
resolved for n = 11-20 (the NIST levels; ±0.15 cm-1) and one line per n for n = 21-60, where the fine structure
is below their resolution.  Those lines sit 0.05-0.17 cm-1 above Gentile et al.'s precise 3D1 and 3D2 levels
(a calibration offset within their ±0.15), and at n = 50 a 0.1 cm-1 offset moves the defect by 0.06: they cannot
fix the 3D3 defect at high n.  The high-n limit comes instead from Gentile's 3D1 and 3D2 fits with the Landé
interval rule (3D3 - 3D2 = 1.5 (3D2 - 3D1)): δ(∞) = δ2(∞) - 1.5 (δ1(∞) - δ2(∞)) = 0.8300 ± 0.0008 (the resolved
n = 17-20 splittings give 0.8293).  Form: Gentile's eq. 6, δ = d0 + d2 x + alpha / (x - eps_p), x = (n - d0)⁻²,
eps_p of the 3d5s 3D3 perturber (NIST 47475.915 cm-1).  Fitted: d0, d2, alpha to NIST 3D3 n = 10-20 (σ 0.15)
and δ(∞).  Beigang's n ≥ 21 lines are a check (within ±0.14).

4snf 3F2, 3F3, 3F4.  Müller, Bushaw, Nörtershäuser & Wendt, EPJ D 12, 33 (2000), table 3: 4snf 1F3 term energies
(n = 13-40, ±0.005 cm-1) and the 3F2, 3F3 - 1F3 splittings measured on 40Ca (3F4 from their 43Ca hyperfine
mixing analysis; all < 1e-4 cm-1), n = 13, 15-22, 24, 26, 28, 30.  3F_J = 1F3 + splitting.  With NIST n = 6-11
(σ 0.02); NIST's n = 12 3F3/3F4 (one value for both) and n = 13 3F4 are 0.24-0.30 cm-1 below these and are left
out.  Fitted: d0, d2, d4 (σ 0.005 for Müller's levels).  Their table's 4s35f 1F3 (49214.840) is 1.00 cm-1 below
the series (a misprint for 49215.840); their other 1F3 levels agree with Qali's 1F3 fit to 0.005 from n = 15.
"""
from __future__ import annotations

from scipy.optimize import least_squares

from qali.core.paths import reference_path
from qali.physics.rydberg_two import TWO_ELECTRON_DEFECTS, TwoElectronSeries, ritz
from qali.pipelines.cimbpt import neutral_levels

# Beigang et al. 1982, table II: one line per n, fine structure unresolved (n >= 21)
BEIGANG_3D_BLEND = {
    21: 49036.40, 22: 49061.23, 23: 49082.83, 24: 49101.51, 25: 49118.24, 26: 49132.77, 27: 49145.66,
    28: 49157.39, 29: 49167.55, 30: 49177.13, 31: 49185.24, 32: 49193.06, 33: 49199.93, 34: 49206.17,
    35: 49212.01, 36: 49217.18, 37: 49222.06, 38: 49226.56, 39: 49230.54, 40: 49234.47, 41: 49237.82,
    42: 49241.09, 43: 49244.26, 44: 49247.04, 45: 49249.56, 46: 49252.10, 47: 49254.43, 48: 49256.55,
    49: 49258.65, 50: 49260.64, 51: 49262.42, 52: 49264.19, 53: 49265.60, 54: 49267.18, 55: 49268.57,
    56: 49270.01, 57: 49271.25, 58: 49272.49, 59: 49273.53, 60: 49274.52}

# Müller et al. 2000, table 3: 4snf 1F3 (cm-1) and 3F2, 3F3, 3F4 - 1F3 (cm-1; None: not given)
MUELLER_1F3 = {
    13: 48647.318, 14: 48738.551, 15: 48812.065, 16: 48872.178, 17: 48921.948, 18: 48963.625, 19: 48998.866,
    20: 49028.934, 21: 49054.793, 22: 49077.195, 23: 49096.734, 24: 49113.869, 25: 49128.981, 26: 49142.375,
    27: 49154.307, 28: 49164.977, 29: 49174.561, 30: 49183.199, 31: 49191.012, 32: 49198.104, 33: 49204.556,
    34: 49210.447, 35: 49214.840, 36: 49220.788, 37: 49225.338, 38: 49229.534, 39: 49233.411, 40: 49236.999}
MUELLER_FS = {
    13: (-0.6799, -0.6596, -0.6324), 15: (-0.3899, -0.3762, -0.3577), 16: (-0.3052, -0.2938, -0.2783),
    17: (-0.2433, -0.2336, -0.2205), 18: (-0.1967, -0.1885, -0.1774), 19: (-0.1615, -0.1544, -0.1450),
    20: (-0.1342, -0.1280, -0.1198), 21: (-0.1127, -0.1075, -0.1004), 22: (-0.0955, -0.0907, -0.0843),
    23: (-0.0822, -0.0781, None), 24: (-0.0708, -0.0671, -0.0621), 26: (-0.0538, -0.0508, -0.0468),
    28: (-0.0420, -0.0396, -0.0364), 30: (-0.0338, -0.0319, -0.0295)}


def _series() -> TwoElectronSeries:
    return TwoElectronSeries("Ca", neutral_levels("Ca", str(reference_path("NIST Levels"))))


def _limit(c) -> float:
    """δ(n -> ∞) of a fit."""
    return float(c["d0"]) - (float(c["alpha"]) / float(c["eps_p"]) if c.get("alpha") else 0.0)


def fit_3d3(s: TwoElectronSeries | None = None) -> dict:
    s = s or _series()
    ip, r = s.ip_cm, s.r_cm
    tab = TWO_ELECTRON_DEFECTS["Ca"]
    d1, d2 = _limit(tab["3D1"]), _limit(tab["3D2"])
    target = d2 - 1.5 * (d1 - d2)                                   # Landé: 3D3 - 3D2 = 1.5 (3D2 - 3D1)
    eps =(ip - next(e for lab, e in s.perturbers["3D3"] if lab == "3d5s 3D3")) / r
    data = [(n, s.nist[(n, 2, "3D3")][1]) for n in range(10, 21)]

    def energy(c, n):
        return ip - r / (n - ritz(c, n)) ** 2

    def res(p):
        c = dict(d0=p[0], d2=p[1], alpha=p[2], eps_p=eps)
        return [(energy(c, n) - e) / 0.15 for n, e in data] + [(_limit(c) - target) / 8e-4]

    sol = least_squares(res, [0.88, 0.0, 8.5e-4])
    c = dict(d0=float(sol.x[0]), d2=float(sol.x[1]), alpha=float(sol.x[2]), eps_p=eps)
    print(f"3D3: d0 {c['d0']:.7f}  d2 {c['d2']:.6f}  alpha {c['alpha']:.7e}  eps_p {eps:.7f}  "
          f"δ(∞) {_limit(c):.5f} (Landé {target:.5f})")
    print("  NIST n 10-20, fit - NIST:", [round(energy(c, n) - e, 3) for n, e in data])
    print("  Beigang n >= 21, line - fit:", [round(e - energy(c, n), 2) for n, e in BEIGANG_3D_BLEND.items()])
    return c


def fit_3f(s: TwoElectronSeries | None = None) -> dict:
    s = s or _series()
    ip, r = s.ip_cm, s.r_cm
    out = {}
    for j, term in enumerate(("3F2", "3F3", "3F4")):
        data = [(n, s.nist[(n, 3, term)][1], 0.02) for n in range(6, 12) if (n, 3, term) in s.nist]
        data += [(n, MUELLER_1F3[n] + v[j], 0.005) for n, v in MUELLER_FS.items() if v[j] is not None]

        def res(p, data=data):
            c = dict(d0=p[0], d2=p[1], d4=p[2])
            return [(ip - r / (n - ritz(c, n)) ** 2 - e) / sg for n, e, sg in data]

        sol = least_squares(res, [0.1, -1.0, 10.0])
        c = dict(d0=float(sol.x[0]), d2=float(sol.x[1]), d4=float(sol.x[2]))
        print(f"{term}: d0 {c['d0']:.7f}  d2 {c['d2']:.6f}  d4 {c['d4']:.5f};  fit - data (n: cm-1):",
              [(n, round(ip - r / (n - ritz(c, n)) ** 2 - e, 4)) for n, e, _ in data])
        out[term] = c
    return out


if __name__ == "__main__":
    ser = _series()
    fit_3d3(ser)
    fit_3f(ser)
