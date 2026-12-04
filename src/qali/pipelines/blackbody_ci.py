"""
Blackbody stage, two-electron mode (Mg, Ca, Sr, Ba): BBR shifts of the ground and excited (default: clock
3P0) levels against temperature, and the BBR-induced rates between the CI+MBPT levels.
-----------------------------------------------------------------------------
Shifts: the same static (Itano <E^2>_T) and full static + dynamic (principal value of alpha(omega) against
the Planck spectrum) terms as the one-electron mode (blackbody_core.compute_shifts), over the transition
lists of the two-electron Polarizability mode: each level's CI+MBPT dipole spectrum, NIST energies where
paired, the RPA core.  The excited state's network is read from <El>_polarizability.json when that run
was made in the two-electron mode for the same excited level, else built from <El>_cimbpt.json.

Rates: bound-bound BBR stimulated emission and absorption between the CI levels, from the lines of the
two-electron Lifetimes output (blackbody_core.compute_rates on its E1 graph), so the metastable levels
(3P0, 3P2, the lowest 3D, 1D2) get their BBR quench rates through their absorption lines.  Lines to
levels outside the CI run are missing: an absorption rate is a lower bound when the run's highest roots lie
within reach of the thermal spectrum.

Clock lifetime: where the Lifetimes output has the odd isotope's hyperfine-induced 3P0 decay
(``hyperfine_induced``), ``clock_3P0`` adds it to the level's BBR quench rate,
tau = 1 / (A_hfs + Gamma_q(T)), at the run temperature and across the rate sweep (50-500 K).
Gamma_q counts only the excitations that do not come back: each BBR channel to a level u is weighted by
1 - BR(u -> 3P0), from the Lifetimes branching (Sr: 3D1 returns 60 % of the time, so Gamma_q is 40 % of
the level's Gamma_BBR; Dörscher et al., arXiv:1802.02945, eq. 13, count the 3P1 branch alone, leaving
out the 1.8 % to 3P2).  Gamma_q also has the M1 absorption 3P0 -> 3P1 inside the term (3P1 decays to the
ground state, so all of it is lost): A_M1(3P1 -> 3P0) = 2.6973e13 S / (g_u lambda³) (s-1, lambda in
Angstrom; NIST's M1 formula), S = |<3P1||mu||3P0>|² = 2 (g_s - 1)² alpha² mu_B² for the sp ³P term (only
the spin part connects J = 0 and 1; alpha: the 3P1° amplitude of 3P1, from the clock-state model), with
the NIST 3P0-3P1 interval.  87Sr: A_M1 = 1.17e-4 s-1, 2.4e-4 s-1 at 300 K, the 0.24e-3 s-1 by which Dolde
et al. (PRA 112, 023121 (2025)) raise Dörscher et al.'s E1-only 2.23e-3 s-1.  Not included: cascades
that return through a third level.

Not in this mode: the Rydberg-state photoionization and shift blocks (one-electron series).
"""

from __future__ import annotations

import os

from qali.core.data_inputs import resolve_data_file
from qali.core.errors import MissingDataError
from qali.physics.blackbody_core import build_lifetime_graph, compute_rates, compute_shifts

SPEED_OF_LIGHT_CM_HZ = 2.99792458e10


def _cached_networks(element, data_dir, pol_file, excited):
    """(ground, excited label, excited) lists from a two-electron polarizability JSON, or None."""
    import json

    path = pol_file or os.path.join(data_dir, f"{element}_polarizability.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("mode") != "two-electron" or not doc.get("transitions_gs"):
        if pol_file:
            raise MissingDataError(f"{os.path.basename(path)} is not a two-electron polarizability run")
        return None
    if excited and excited not in (doc.get("excited_label"),):
        return None
    return doc["transitions_gs"], doc.get("excited_label"), doc.get("transitions_ex") or []


def _level_energies(element: str, net) -> dict[str, float]:
    """{CI level label: the energy used (NIST where paired), cm-1}."""
    from qali.core.paths import reference_path
    from qali.pipelines.cimbpt import neutral_levels
    from qali.pipelines.polarizability_ci import _key, energy_map

    nist = {} if net.ci_only else neutral_levels(element, str(reference_path("NIST Levels")))
    used, _names = energy_map(net.doc, nist, net.ci_only)
    return {lv["label"]: round(float(used.get(_key(lv["J"], lv["parity"], lv["energy_cm"]), lv["energy_cm"])), 3)
            for lv in net.doc["levels"]}


def run(sp: dict, args, data_dir: str):
    """The two-electron Blackbody stage: a BlackbodyRun (and the payload extras) for output_json."""
    from qali.pipelines.blackbody import BlackbodyRun, _print_rates, _print_shifts, load_lifetimes_json
    from qali.pipelines.polarizability_ci import networks

    element = sp["species_id"]
    T_K = args.T
    print(f"\n{'=' * 65}\n  {element}  -  Blackbody Radiation (two-electron mode)\n{'=' * 65}")
    ignored = [f"--{k.replace('_', '-')}" for k in ("extrapolation", "state", "field", "pi_n_min", "shift_n_min",
                                                     "shift_n_max") if getattr(args, k, None)]
    if ignored:
        print(f"  Not used in two-electron mode: {', '.join(ignored)}")

    pol_file = resolve_data_file(getattr(args, "polarizability_file", None), element, data_dir, "polarizability")
    life_file = resolve_data_file(getattr(args, "lifetimes_file", None), element, data_dir, "lifetimes")
    net = networks(element, data_dir, getattr(args, "cimbpt_file", None), args.excited,
                   bool(getattr(args, "ci_energies", False)))
    cached = None if getattr(args, "ci_energies", False) else _cached_networks(element, data_dir, pol_file,
                                                                               net.ex_label)
    if cached is not None and cached[1] == net.ex_label:
        trans_gs, ex_label, trans_ex = cached
        print(f"  Networks from {os.path.basename(pol_file or element + '_polarizability.json')} "
              f"({len(trans_gs)} + {len(trans_ex)} lines)")
    else:
        trans_gs, ex_label, trans_ex = net.t_gs, net.ex_label, net.t_ex
        print(f"  Networks from {os.path.basename(net.path)} ({len(trans_gs)} + {len(trans_ex)} lines; "
              f"NIST energies for {net.n_paired} of {net.n_states} CI states)")
    trans_gs = [{k: v for k, v in t.items() if not k.startswith("_")} for t in trans_gs]
    trans_ex = [{k: v for k, v in t.items() if not k.startswith("_")} for t in trans_ex]

    print("  Computing the static and dynamic shifts across the T sweep...")
    shifts = compute_shifts(trans_gs, trans_ex, T_K)
    _print_shifts(net.gs_label, ex_label, shifts)

    life = load_lifetimes_json(element, data_dir, life_file)
    if life is not None and life.get("mode") != "two-electron":
        print(f"  {os.path.basename(life_file or element + '_lifetimes.json')} is not a two-electron Lifetimes "
              "run: rates skipped")
        life = None
    rates = clock = None
    if not args.no_rates:
        if life is None:
            print(f"  Rates skipped: no two-electron {element}_lifetimes.json (run Lifetimes first)")
        else:
            graph = build_lifetime_graph(life)
            rates = compute_rates(graph, T_K, n_min=0)
            _print_rates(rates)
            clock = clock_lifetime(life, graph, T_K, _level_energies(element, net))
            if clock is not None:
                print(f"\n  {clock['state']} ({clock['isotope']}) at {T_K:g} K: hyperfine-induced A = {clock['A_hfs_s']:.3e} s⁻¹"
                      f" + BBR quench {clock['Gamma_quench_s']:.3e} s⁻¹ (E1 {clock['Gamma_quench_E1_s']:.3e} of Γ_BBR "
                      f"{clock['Gamma_BBR_s']:.3e}, the rest returns; M1 to 3P1 {clock['Gamma_M1_s']:.3e})"
                      f"  ->  τ = {clock['tau_s']:.4g} s (hyperfine alone {1 / clock['A_hfs_s']:.4g} s)")

    inputs = {k: os.path.basename(v) for k, v in (("polarizability", pol_file), ("lifetimes", life_file)) if v}
    inputs["cimbpt"] = os.path.basename(net.path)
    run_ = BlackbodyRun(gs_label=net.gs_label, excited_label=ex_label, shifts=shifts, rates=rates,
                        continuum=None, rydberg=None, extrapolation=None, inputs=inputs,
                        trans_gs=trans_gs, trans_ex=trans_ex or None, life=life)
    extras = dict(mode="two-electron",
                  method="CI+MBPT dipole spectra (NIST energies where paired) + RPA core; rates from the "
                         "two-electron Lifetimes lines",
                  transition_nu_hz=net.e_ex_cm * SPEED_OF_LIGHT_CM_HZ if net.e_ex_cm else None,
                  level_energies_cm=_level_energies(element, net),
                  clock_3P0=clock)
    return run_, extras


def return_fractions(life: dict, state: str) -> dict[str, float]:
    """{level u: BR(u -> state)}: the share of u's decays that go straight back to *state*."""
    out = {}
    for row in (life or {}).get("lifetimes", []):
        tot = sum(float(c.get("A_s") or 0.0) for c in row.get("channels", []))
        back = sum(float(c.get("A_s") or 0.0) for c in row.get("channels", []) if c.get("lower_label") == state)
        if tot > 0:
            out[row["state"]] = back / tot
    return out


def quench_rate(state: str, graph, T_K: float, back: dict[str, float]) -> float:
    """BBR rate out of *state* that does not return to it (each channel times 1 - BR(partner -> state))."""
    from qali.physics.blackbody_core import bbr_depopulation
    return sum(c.rate_s * (1.0 - back.get(c.partner, 0.0)) for c in bbr_depopulation(state, graph, T_K).channels)


M1_COEF = 2.6973e13          # A_M1 (s-1) = M1_COEF * S (mu_B^2) / (g_u * lambda^3 (Angstrom))
G_S = 2.00231930436


def m1_channel(h: dict, energies: dict[str, float]) -> dict | None:
    """The M1 absorption 3P0 -> 3P1 of the clock level: {partner, wavelength_nm, A_s, weight = A g_u/g_l}."""
    st = h["state"]
    p1 = st.rsplit(" ", 1)[0] + " 3P1"
    if st not in energies or p1 not in energies or energies[p1] <= energies[st]:
        return None
    lam_A = 1e8 / (energies[p1] - energies[st])
    S = 2.0 * (G_S - 1.0) ** 2 * float(h.get("alpha_3P1", 1.0)) ** 2
    A = M1_COEF * S / (3 * lam_A ** 3)
    return dict(partner=p1, wavelength_nm=lam_A / 10, A_s=A, weight=3.0 * A)


def clock_lifetime(life: dict, graph, T_K: float, energies: dict[str, float] | None = None) -> dict | None:
    """The odd isotope's clock 3P0 lifetime: hyperfine-induced decay plus BBR quench (E1 channels that do not
    return, and the M1 channel to 3P1), at T_K and 50-500 K."""
    import numpy as np

    from qali.physics.blackbody_core import bbr_depopulation, nbar_photon, omega_from_nm
    h = (life or {}).get("hyperfine_induced")
    if not h or h.get("state") not in graph.states:
        return None
    a = float(h["A_s"])
    st = h["state"]
    back = return_fractions(life, st)
    m1 = m1_channel(h, energies or {})

    def m1_rate(T):
        return m1["weight"] * nbar_photon(omega_from_nm(m1["wavelength_nm"]), T) if m1 else 0.0
    e1 = quench_rate(st, graph, T_K, back)
    sweep = np.linspace(50, 500, 40)
    qs = [quench_rate(st, graph, float(t), back) + m1_rate(float(t)) for t in sweep]
    q = e1 + m1_rate(T_K)
    return dict(state=st, isotope=h["isotope"], basis=h.get("basis", ""), A_hfs_s=a,
                Gamma_BBR_s=bbr_depopulation(st, graph, T_K).Gamma_BBR_s, Gamma_quench_E1_s=e1,
                Gamma_M1_s=m1_rate(T_K), Gamma_quench_s=q, m1=m1,
                returns={u: round(b, 6) for u, b in back.items() if b > 0},
                tau_s=1.0 / (a + q), T_sweep_K=[float(t) for t in sweep], tau_sweep_s=[1.0 / (a + x) for x in qs])
