"""Refits of the Ca MQDT models (``qali.physics.mqdt.CA_J2_EVEN``, ``CA_1S0``, ``CA_3D1``, ``CA_1P1``,
``CA_3P1``, ``CA_3P2``).

J = 2 even (``CA_J2_EVEN``): Armstrong, Esherick & Wynne's
4snd 1D2 (table IV(b)) and 3D2 (table V) models, PRA 15, 180 (1977), joined by one singlet-triplet coupling
κ (K_15) and refitted.

Run:  python tools/fit_ca_j2_mqdt.py          (prints the parameters and the checks of each; about a minute)

Armstrong et al. fitted the singlets and triplets separately: the energies show no recoupling.  The measured
mixing (22(4) % triplet in 4s15d 1D2: Weber, Lawrenz & Niemax, Phys. Scr. 34, 14 (1986); van Leeuwen &
Hogervorst, J. Phys. B 16, 3873 (1983)) needs κ.  Their models reproduce their table II only with the Ca+ 3d5/2
limit (63016.93 cm-1, 13710.94 above their I_s), not the 62987 of their text; the 4p limit is 25303.01 above
I_s.  U(1D2) is rebuilt from three rotations (as the paper generated it; the printed matrix is orthogonal to
4e-4 only).  μ_α = μ⁰_α + μ¹_α (I_s - E)/I_s.

Fitted (prior pulls to Armstrong's values in brackets): κ (free); μ⁰ ×6 (0.01); μ¹ of the two 4snd channels
(0.05); the four rotation angles (0.02).
Targets: NIST 4snd 1D2 n = 7-62 and 3D2 n = 7-55 (σ 0.05 cm-1; 0.3 for n ≤ 9), the 3d5s 1D2 and 3D2 levels
(σ 0.3), and the 4s15d triplet share 0.22 (σ 0.04) of the 4snd channels.  Held back: n = 14 and 16 (Weber:
1-2 %).

J = 0 even (``CA_1S0``): their two-channel 4sns + 4pnp model (table III(b); the average 4p limit), which puts
4p² 1S0 2.5 cm-1 and 4s6s 0.7 cm-1 off NIST as printed.  Fitted: μ⁰ ×2 (prior 0.01), μ¹ (0.05), θ (0.02) to
the NIST 4sns 1S0 levels n = 6-32 (σ 0.05; 0.3 for n ≤ 9) and 4p² 1S0 (0.3).

4snd 3D1 (``CA_3D1``): their two-channel 4snd + 3dns parameters (end of sec. III D; fitted to Camus's unpublished
levels; 3d5/2 limit), 3-6 cm-1 off NIST below n = 12 as printed.  Fitted: μ⁰ ×2 (0.01), μ¹ (0.05), θ (0.02) to
NIST 4snd 3D1 n = 5-20 (σ 0.05; 0.3 for n ≤ 9), 3d5s 3D1 (0.3) and Gentile et al.'s quantum-defect fit at
n = 21, 23, ..., 55 (0.02).

4snp 1P1, 3P1, 3P2 (``CA_1P1`` ...): Armstrong, Wynne & Esherick's two-channel 4snp + 3dnp models (JOSA 69, 211
(1979), table VIII; 3d5/2 limit).  Fitted: μ⁰ ×2 (0.01), μ¹ (0.05), θ = asin(U21) (0.02) to NIST 4snp n ≥ 6
(σ 0.05; 4s4p and 4s5p left out, as by them; for 1P1 also NIST's unnumbered "4s.np w" level at 43933.48,
which their model places to 0.04 cm-1 and Qali's level parser leaves out) and Qali's quantum-defect fit at odd n
above NIST's range up to 55 (0.02).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qali.core.paths import reference_path  # noqa: E402
from qali.physics.mqdt import CA_IS, CA_R, ca_1s0_model, ca_3d1_model, ca_4snp_model, ca_j2_model  # noqa: E402
from qali.physics.rydberg_two import TwoElectronSeries  # noqa: E402
from qali.pipelines.cimbpt import neutral_levels  # noqa: E402

# Armstrong et al.: table IV(b) (1D2) and table V (3D2); rotation angles of U(1D2) rebuilt from the printed U
ARMSTRONG = {"mu0": [0.801, 0.3375, 0.1840, 0.2130, 0.8696, 0.3390], "mu1_s": 0.439, "mu1_t": 0.176,
             "theta": [0.47684, 0.35245, 0.24216, 0.26923], "kappa": 0.0}
PRIOR = {"mu0": 0.01, "mu1": 0.05, "theta": 0.02}
WEBER = (15, 0.22, 0.04)


def unpack(p):
    return {"mu0": list(p[0:6]), "mu1_s": p[6], "mu1_t": p[7], "theta": list(p[8:12]), "kappa": p[12]}


def pack(d) -> np.ndarray:
    return np.array(d["mu0"] + [d["mu1_s"], d["mu1_t"]] + d["theta"] + [d["kappa"]], float)


def nearest_root(model, E: float) -> float:
    """The model level nearest to E: sign changes of det on a fine grid over ±0.3 of the local spacing."""
    nu = math.sqrt(model.rydberg_cm / (model.ionization_cm - E))
    half = min(0.3 * 2 * model.rydberg_cm / nu ** 3, 0.45 * (model.ionization_cm - E))
    xs = np.linspace(E - half, E + half, 121)
    fs = np.array([model.det(x) for x in xs])
    roots = []
    for a, b, fa, fb in zip(xs[:-1], xs[1:], fs[:-1], fs[1:]):
        if fa == 0:
            roots.append(a)
        elif fa * fb < 0:
            from scipy.optimize import brentq
            roots.append(brentq(model.det, a, b, xtol=1e-9))
    return min(roots, key=lambda r: abs(r - E)) if roots else E + 10 * half


def triplet_share(model, E: float) -> float:
    ls = model.state(E).ls
    return float(ls[4] ** 2 / (ls[0] ** 2 + ls[4] ** 2))


def targets():
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    out = []
    for term, n_hi in (("1D2", 62), ("3D2", 55)):
        for n in range(7, n_hi + 1):
            e = raw.get(f"4s{n}d {term}")
            if e is not None:
                out.append((f"4s{n}d {term}", float(e), 0.3 if n <= 9 else 0.05))
    for lab in ("3d5s 1D2", "3d5s 3D2"):
        out.append((lab, float(raw[lab]), 0.3))
    return out


def residuals(p, tg, with_prior=True):
    d = unpack(p)
    m = ca_j2_model(d)
    r = [(nearest_root(m, e) - e) / s for _lab, e, s in tg]
    e15 = next(e for lab, e, _s in tg if lab == f"4s{WEBER[0]}d 1D2")
    r.append((triplet_share(m, nearest_root(m, e15)) - WEBER[1]) / WEBER[2])
    if with_prior:
        a = pack(ARMSTRONG)
        r += list((p[0:6] - a[0:6]) / PRIOR["mu0"]) + list((p[6:8] - a[6:8]) / PRIOR["mu1"])
        r += list((p[8:12] - a[8:12]) / PRIOR["theta"])
    return np.array(r)


def report(d, tg):
    m = ca_j2_model(d)
    print("parameters:", {k: (np.round(v, 7).tolist() if isinstance(v, list) else round(float(v), 7)) for k, v in d.items()})
    dev = {lab: nearest_root(m, e) - e for lab, e, _s in tg}
    for term in ("1D2", "3D2"):
        x = [abs(v) for k, v in dev.items() if k.endswith(term) and k.startswith("4s") and int(k[2:k.index("d")]) >= 10]
        print(f"  4snd {term} n >= 10: max {max(x):.3f}, median {float(np.median(x)):.3f} cm-1 ({len(x)} levels)")
    print("  low n / perturbers:", {k: round(v, 2) for k, v in dev.items()
                                     if k.startswith("3d") or int(k[2:k.index("d")]) <= 9})
    for n in (12, 13, 14, 15, 16, 17, 18, 20, 30, 50):
        e = next(e for lab, e, _s in tg if lab == f"4s{n}d 1D2")
        print(f"  4s{n}d 1D2 triplet share {100 * triplet_share(m, nearest_root(m, e)):.2f} %")


ARMSTRONG_1S0 = np.array([0.3486, 0.171899, 0.073, math.atan2(0.2324, 0.97263)])     # table III(b)
PRIOR_1S0 = np.array([0.01, 0.01, 0.05, 0.02])


def model_1s0(p):
    return ca_1s0_model({"mu0": [p[0], p[1]], "mu1": p[2], "theta": p[3]})


def targets_1s0():
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    out = [(f"4s{n}s 1S0", float(raw[f"4s{n}s 1S0"]), 0.3 if n <= 9 else 0.05) for n in range(6, 80)
           if f"4s{n}s 1S0" in raw and raw[f"4s{n}s 1S0"] < CA_IS - 0.5]
    return out + [("4p² 1S0", float(raw["4p² 1S0"]), 0.3)]


def residuals_1s0(p, tg, with_prior=True):
    m = model_1s0(p)
    r = [(nearest_root(m, e) - e) / s for _lab, e, s in tg]
    return np.array(r + (list((p - ARMSTRONG_1S0) / PRIOR_1S0) if with_prior else []))


def fit_1s0():
    tg = targets_1s0()
    dev0 = {lab: round(nearest_root(model_1s0(ARMSTRONG_1S0), e) - e, 3) for lab, e, _s in tg}
    print("\n1S0, Armstrong et al.: 4s6s", dev0["4s6s 1S0"], " 4p²", dev0["4p² 1S0"])
    f = least_squares(residuals_1s0, ARMSTRONG_1S0, args=(tg,), x_scale=PRIOR_1S0, diff_step=1e-6, xtol=1e-12, ftol=1e-12)
    f = least_squares(residuals_1s0, f.x, args=(tg,), x_scale=PRIOR_1S0, diff_step=1e-7, xtol=1e-12, ftol=1e-12,
                      gtol=1e-12)
    m = model_1s0(f.x)
    dev = {lab: nearest_root(m, e) - e for lab, e, _s in tg}
    hi = [abs(v) for k, v in dev.items() if k.startswith("4s") and int(k[2:k.index("s", 2)]) >= 10]
    print("1S0 refit: mu0", np.round(f.x[:2], 7).tolist(), "mu1", round(float(f.x[2]), 7), "theta", round(float(f.x[3]), 7))
    print(f"  n >= 10: median {float(np.median(hi)):.3f}, max {max(hi):.3f} cm-1; 4s6s {dev['4s6s 1S0']:+.3f}, "
          f"4p² {dev['4p² 1S0']:+.3f}; prior χ² {float(np.sum(((f.x - ARMSTRONG_1S0) / PRIOR_1S0) ** 2)):.2f}")
    energy = {x[0]: x[1] for x in tg}
    for lab in ("4s6s 1S0", "4p² 1S0", "4s7s 1S0", "4s8s 1S0"):
        e = energy[lab]
        print(f"  {lab} 4pnp share {100 * m.state(nearest_root(m, e)).ls[1] ** 2:.1f} %")


ARMSTRONG_3D1 = np.array([0.8691, 0.34102, 0.183, math.atan2(0.2765, math.sqrt(1 - 0.2765 ** 2))])
PRIOR_3D1 = np.array([0.01, 0.01, 0.05, 0.02])


def model_3d1(p):
    return ca_3d1_model({"mu0": [p[0], p[1]], "mu1": p[2], "theta": p[3]})


def targets_3d1():
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    out = [(f"4s{n}d 3D1", float(raw[f"4s{n}d 3D1"]), 0.3 if n <= 9 else 0.05) for n in range(5, 80)
           if f"4s{n}d 3D1" in raw and raw[f"4s{n}d 3D1"] < CA_IS - 0.5]
    ser = TwoElectronSeries("Ca", raw)
    out.append(("3d5s 3D1", float(raw["3d5s 3D1"]), 0.3))
    return out + [(f"fit {n}", ser.level(n, 2, "3D1").energy_cm, 0.02) for n in range(21, 56, 2)]


def residuals_3d1(p, tg, with_prior=True):
    m = model_3d1(p)
    r = [(nearest_root(m, e) - e) / s for _lab, e, s in tg]
    return np.array(r + (list((p - ARMSTRONG_3D1) / PRIOR_3D1) if with_prior else []))


def fit_3d1():
    tg = targets_3d1()
    d0 = {lab: round(nearest_root(model_3d1(ARMSTRONG_3D1), e) - e, 2) for lab, e, _s in tg}
    print("\n3D1, Armstrong et al.: 4s6d", d0["4s6d 3D1"], " 4s9d", d0["4s9d 3D1"], " 4s12d", d0["4s12d 3D1"])
    f = least_squares(residuals_3d1, ARMSTRONG_3D1, args=(tg,), x_scale=PRIOR_3D1, diff_step=1e-6, xtol=1e-12, ftol=1e-12)
    f = least_squares(residuals_3d1, f.x, args=(tg,), x_scale=PRIOR_3D1, diff_step=1e-7, xtol=1e-12, ftol=1e-12,
                      gtol=1e-12)
    m = model_3d1(f.x)
    dev = {lab: nearest_root(m, e) - e for lab, e, _s in tg}
    nist9 = [abs(v) for k, v in dev.items() if k.startswith("4s") and int(k[2:k.index("d")]) >= 9]
    print("3D1 refit: mu0", np.round(f.x[:2], 7).tolist(), "mu1", round(float(f.x[2]), 7), "theta", round(float(f.x[3]), 7))
    print(f"  NIST n >= 9 max {max(nist9):.3f}; quantum-defect fit max "
          f"{max(abs(v) for k, v in dev.items() if k.startswith('fit')):.3f} cm-1; prior χ² "
          f"{float(np.sum(((f.x - ARMSTRONG_3D1) / PRIOR_3D1) ** 2)):.2f}")
    energy = {x[0]: x[1] for x in tg}
    for lab in ("4s8d 3D1", "4s9d 3D1", "3d5s 3D1", "4s12d 3D1"):
        print(f"  {lab} 3dns share {100 * m.state(nearest_root(m, energy[lab])).ls[1] ** 2:.1f} %")


ARMSTRONG_4SNP = {"1P1": [0.9659, 0.56613, 0.213, math.asin(0.55769)],          # JOSA 69, 211, table VIII
                  "3P1": [0.9725, 0.8380, 0.24, math.asin(0.31)],
                  "3P2": [0.971, 0.838, 0.24, math.asin(0.31)]}
PRIOR_4SNP = np.array([0.01, 0.01, 0.05, 0.02])
NIST_CA_W_1P1 = 5.4470569 * 8065.543937   # cm-1: the unnumbered 1P1 level at 43933.48 (3d4p shared with 4s6p)


def model_4snp(term, p):
    return ca_4snp_model(term, {"mu0": [p[0], p[1]], "mu1": p[2], "theta": p[3]})


def targets_4snp(term):
    raw = neutral_levels("Ca", str(reference_path("NIST Levels")))
    out = [(f"4s{n}p {term}", float(raw[f"4s{n}p {term}"]), 0.05) for n in range(6, 80)
           if f"4s{n}p {term}" in raw and raw[f"4s{n}p {term}"] < CA_IS - 0.5]
    if term == "1P1":                     # NIST "3p6.4s.np  w 1P*" (no n; Qali's level parser leaves it out)
        out.append(("4snp w 1P1", NIST_CA_W_1P1, 0.05))
    ser = TwoElectronSeries("Ca", raw)
    n_top = max(int(lab[2:lab.index("p")]) for lab, _e, _s in out if lab[2].isdigit())
    n_min = int(ser.table[term].get("n_min", 0))
    return out + [(f"fit {n}", ser.level(n, 1, term).energy_cm, 0.02) for n in range(max(n_min, n_top + 1), 56, 2)]


def fit_4snp(term):
    tg = targets_4snp(term)
    a0 = np.array(ARMSTRONG_4SNP[term])

    def res(p, with_prior=True):
        m = model_4snp(term, p)
        r = [(nearest_root(m, e) - e) / s for _lab, e, s in tg]
        return np.array(r + (list((p - a0) / PRIOR_4SNP) if with_prior else []))
    f = least_squares(res, a0, x_scale=PRIOR_4SNP, diff_step=1e-6, xtol=1e-12, ftol=1e-12)
    f = least_squares(res, f.x, x_scale=PRIOR_4SNP, diff_step=1e-7, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    m = model_4snp(term, f.x)
    dev = {lab: nearest_root(m, e) - e for lab, e, _s in tg}
    nist = [abs(v) for k, v in dev.items() if k.startswith("4s") and k[2].isdigit() and int(k[2:k.index("p")]) >= 10]
    print(f"\n{term} refit: mu0", np.round(f.x[:2], 7).tolist(), "mu1", round(float(f.x[2]), 7), "theta",
          round(float(f.x[3]), 7), f"(max change {np.abs(f.x - a0).max():.4f})")
    print(f"  NIST n >= 10 median {float(np.median(nist)):.3f}, max {max(nist):.3f} cm-1")
    energy = {x[0]: x[1] for x in tg}
    low = {k: round(v, 3) for k, v in dev.items() if k.startswith("4s") and (not k[2].isdigit() or int(k[2:k.index("p")]) <= 9)}
    print("  n <= 9:", low)
    for lab in [f"4s{n}p {term}" for n in (6, 7, 8, 10)] + (["4snp w 1P1"] if term == "1P1" else []):
        print(f"  {lab} 3dnp share {100 * m.state(nearest_root(m, energy[lab])).ls[1] ** 2:.1f} %")


def main():
    tg = targets()
    print(f"I_s {CA_IS}, R {CA_R}; {len(tg)} levels")
    print("Armstrong et al. (κ = 0):")
    report(ARMSTRONG, tg)
    a = pack(ARMSTRONG)
    a[12] = 0.03
    fit = least_squares(residuals, a, args=(tg,), x_scale=np.r_[[0.01] * 6, [0.05] * 2, [0.02] * 4, [0.01]],
                        diff_step=1e-5, xtol=1e-10, ftol=1e-10)
    fit = least_squares(residuals, fit.x, args=(tg,), x_scale=np.r_[[0.01] * 6, [0.05] * 2, [0.02] * 4, [0.01]],
                        diff_step=1e-6, xtol=1e-12, ftol=1e-12, gtol=1e-12)        # restart: converged to 1e-6
    chi_lv = float(np.sum(residuals(fit.x, tg, False)[:-1] ** 2))
    chi_mix = float(residuals(fit.x, tg, False)[-1] ** 2)
    print(f"\nRefit: χ² levels {chi_lv:.1f} ({len(tg)}), mixing {chi_mix:.2f}, prior "
          f"{float(np.sum(residuals(fit.x, tg)[len(tg) + 1:] ** 2)):.2f}")
    report(unpack(fit.x), tg)
    fit_1s0()
    fit_3d1()
    for term in ("1P1", "3P1", "3P2"):
        fit_4snp(term)


if __name__ == "__main__":
    main()
