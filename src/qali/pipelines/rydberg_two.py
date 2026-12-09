"""The Rydberg series stage for two-valence atoms (Mg, Ca, Sr, Ba): the <core> nl levels of every LS series.

Writes <El>_rydberg.json with ``"mode": "two-electron"``: the series' quantum-defect fits (Preferences >
Rydberg > Two-electron Rydberg quantum defects), each level with its source (NIST below the fitted range,
the fit inside it, an extrapolation outside), and each fit checked against the NIST levels in its range.
The physics is ``qali.physics.rydberg_two``.
"""

from __future__ import annotations

import os

from qali.core.errors import MissingDataError
from qali.core.fileio import write_json
from qali.physics.rydberg_two import CORE, TWO_ELECTRON_DEFECTS, TwoElectronSeries, parse_term

CM_PER_EV = 8065.543937


HFS_N_MIN = 10            # below this the Rydberg electron's own hyperfine interaction is no longer negligible
HFS_MARGIN = 3            # neighbours outside the reported range that are still diagonalised with it


def hfs_block(ser: TwoElectronSeries, isotope: str, n_max: int, l_max: int = 3) -> dict:
    """The hyperfine states of an odd isotope (``qali.physics.rydberg_hfs``) for n = HFS_N_MIN..n_max, every l:
    each F state's energy, its shift from the even-isotope level it comes from and its main components."""
    from qali.physics import rydberg_hfs as H
    el, I2, a_MHz, src = H.ION_HFS[isotope]
    rows = []
    for l in range(l_max + 1):
        levels, states = H.hfs_states(ser, l, max(1, HFS_N_MIN - HFS_MARGIN), n_max + HFS_MARGIN, isotope)
        for st in states:
            b = levels[st.parent]
            if not HFS_N_MIN <= b.n <= n_max:
                continue
            top = sorted(range(len(levels)), key=lambda i: -st.weights[i])[:3]
            rows.append(dict(l=l, n=b.n, term=b.term, parent=b.label, F=st.F2 / 2,
                             energy_cm=round(st.energy_cm, 5), shift_MHz=round(st.shift_MHz, 2),
                             weight=round(float(st.weights[st.parent]), 4),
                             mix=[[levels[i].label, round(float(st.weights[i]), 4)] for i in top
                                  if st.weights[i] >= 0.01]))
    angles = {f"{el} {'SPDF'[k[1]]}": dict(beta_rad=v[0], source=v[1])
              for k, v in H.ST_ANGLE.items() if k[0] == el}
    return dict(isotope=isotope, I=I2 / 2, a_s_MHz=a_MHz, a_s_source=src, n_min=HFS_N_MIN, n_max=n_max,
                singlet_triplet_angles=angles, states=rows,
                method=("H = H0 + a_s I·s1 per F: the even isotope's levels of each l (both spins, all J, n within 2 "
                        "of each other coupled through the radial overlap) and the inner s electron's contact "
                        "interaction with the ion's constant a_s; singlet-triplet amplitudes from the MQDT models. "
                        "Müller et al., EPJ D 12, 33 (2000); Ding et al., PRA 98, 042505 (2018)."),
                note=("shift_MHz: from the even-isotope level the state comes from (its largest component, "
                      "'weight'); no isotope shift. Near the series crossings and at high n a state can be shared "
                      "about equally between levels; then 'parent' is only the larger share."))


def payload(sp: dict, nist: dict[str, float], n_max: int, l_max: int = 3, isotope: str | None = None) -> dict:
    element = sp["species_id"]
    if element not in TWO_ELECTRON_DEFECTS:
        raise MissingDataError(
            f"No two-electron Rydberg quantum defects for {element} yet (have: {', '.join(TWO_ELECTRON_DEFECTS)}).")
    ser = TwoElectronSeries(element, nist)
    levels = ser.all_levels(n_max, l_max)
    tab = TWO_ELECTRON_DEFECTS[element]
    fits = {t: dict(c) for t, c in tab.items() if isinstance(c, dict)}
    check = {t: {"levels": k, "rms_cm": round(r, 4)} for t, (k, r) in ser.check_against_nist().items()}
    ground = min(nist.items(), key=lambda kv: kv[1])[0] if nist else ""
    doc = dict(
        species_id=element, element=sp["symbol"], label=sp["label"], kind=sp["kind"], charge=sp["charge"],
        mode="two-electron",
        method=("LS Rydberg series of the <core> nl configuration: modified Ritz quantum defects inside each "
                "series' fitted range, NIST levels below it, extrapolated defects above (marked)"),
        core=CORE[element], ground_state=ground,
        ionization_cm=ser.ip_cm, ionization_energy_eV=ser.ip_cm / CM_PER_EV, rydberg_cm=ser.r_cm,
        rydberg_constant_eV=ser.r_cm / CM_PER_EV, n_max=n_max, l_max=l_max,
        series=fits, nist_check=check,
        levels=[dict(label=lv.label, n=lv.n, l=lv.l, term=lv.term, S=parse_term(lv.term)[0], J=lv.J,
                     energy_cm=round(lv.energy_cm, 4), binding_cm=round(lv.binding_cm, 4),
                     n_star=round(lv.n_star, 6), defect=round(lv.defect, 6), source=lv.source)
                for lv in levels],
    )
    block = mqdt_block(ser, nist, min(n_max, 80))
    if block:
        doc["mqdt"] = block
    if isotope:
        doc["hyperfine"] = hfs_block(ser, isotope, n_max, l_max)
    return doc


def mqdt_block(ser: TwoElectronSeries, nist: dict[str, float], n_top: int) -> dict | None:
    """Every MQDT model of the species (``qali.physics.mqdt``): its states with their LS channel amplitudes,
    g_J, Rydberg weight and the NIST level they match (one of the model's terms, within 1 cm-1)."""
    from qali.physics.mqdt import MODELS_BY_TERM
    models = []
    for (sp, _t), m in MODELS_BY_TERM.items():
        if sp == ser.species and m not in models:
            models.append(m)
    if not models:
        return None
    out = []
    for model in models:
        same_j = [(lab, e) for lab, e in nist.items() if lab.split()[-1] in model.terms]
        rows = []
        for n, term, st in ser.model_states(model, n_top):
            near = min(same_j, key=lambda kv: abs(kv[1] - st.energy_cm), default=None)
            hit = near if near is not None and abs(near[1] - st.energy_cm) < 1.0 else None
            rows.append(dict(n=n, term=term, energy_cm=round(st.energy_cm, 4), nu=round(st.nu_rydberg, 5),
                             g_J=round(st.g_J, 5), rydberg_weight=round(st.rydberg_weight, 5),
                             amplitudes={k: round(float(a), 5) for k, a in zip(model.ls_labels, st.ls)},
                             nist_label=hit[0] if hit else None,
                             nist_diff_cm=round(st.energy_cm - hit[1], 4) if hit else None))
        out.append(dict(model=model.name, terms=list(model.terms), J=model.J, channels=list(model.ls_labels),
                        limits_cm=list(model.limits_cm), fitted_n=list(model.fit_n), source=model.source,
                        states=rows))
    return dict(source="; ".join(dict.fromkeys(m.source.split(", table")[0] for m in models)), models=out,
                note=("Amplitudes: signed Ā of each LS channel (squares sum to 1; the main ns nl channel is +). "
                      "Rydberg weight: the ns nl channels' share. Levels below a series' quantum-defect fit with no "
                      "NIST value take the MQDT energy inside the model's fitted n range (Ba: up to the fit, whose "
                      "defects come from the same model)."))


def isotope_name(element: str, A: int | None) -> str | None:
    """'87Sr' for an odd isotope with a known ion constant; None for A None; ValueError otherwise."""
    from qali.physics.rydberg_hfs import isotopes_of
    if not A:
        return None
    name = f"{A}{element}"
    have = isotopes_of(element)
    if name not in have:
        raise ValueError(f"No hyperfine data for {name} (have: {', '.join(have) or 'none'}); "
                         "leave the isotope blank for the even isotope.")
    return name


def run(sp: dict, n_max: int, nist_dir: str, data_dir: str, isotope_A: int | None = None) -> str:
    from qali.pipelines.cimbpt import neutral_levels

    element = sp["species_id"]
    nist = neutral_levels(element, nist_dir)
    if not nist:
        raise MissingDataError(f"No NIST levels of neutral {element} in {nist_dir} (two_valence/{element}.csv).")
    iso = isotope_name(element, isotope_A)
    doc = payload(sp, nist, n_max, isotope=iso)
    print(f"\n{'=' * 65}\n  {element}  -  Rydberg series (two-electron mode, {doc['core']} nl, LS)\n{'=' * 65}")
    print(f"  E_I = {doc['ionization_cm']:.4f} cm-1   R = {doc['rydberg_cm']:.3f} cm-1   n <= {n_max}")
    print(f"  {'series':7} {'n range':>9} {'d0':>10}   vs NIST in range")
    for term, c in doc["series"].items():
        chk = doc["nist_check"].get(term)
        txt = f"{chk['levels']:3d} levels, rms {chk['rms_cm']:.3f} cm-1" if chk else "no NIST levels in range"
        lo, hi = c.get('n_min', 0), c.get('n_max', 0)
        rng = f"{lo:>4}-{hi:<4}" if hi >= lo else f"{lo:>4}+    "      # Ba: fitted to MQDT above the data
        print(f"  {term:7} {rng} {c['d0']:10.6f}   {txt}")
    counts: dict[str, int] = {}
    for lv in doc["levels"]:
        counts[lv["source"]] = counts.get(lv["source"], 0) + 1
    print("  Levels: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    mq = doc.get("mqdt")
    if mq:
        print(f"  MQDT ({len(mq['models'])} models; {mq['source']}):")
        for m in mq["models"]:
            hits = [r for r in m["states"] if r["nist_diff_cm"] is not None and r["n"] is not None]
            med = sorted(abs(r["nist_diff_cm"]) for r in hits)[len(hits) // 2] if hits else float("nan")
            print(f"    {m['model']:28} {len(m['states']):3d} states, {len(hits):2d} matched to NIST "
                  f"(median {med:.3f} cm-1)")
    hf = doc.get("hyperfine")
    if hf:
        print(f"  Hyperfine {hf['isotope']} (I = {hf['I']:g}, a_s = {hf['a_s_MHz']:.3f} MHz): "
              f"{len(hf['states'])} F states, n = {hf['n_min']}-{hf['n_max']}")
        big = max(hf["states"], key=lambda r: abs(r["shift_MHz"]), default=None)
        if big:
            print(f"    largest shift: {big['parent']} F = {big['F']:g}, {big['shift_MHz']:+.0f} MHz")
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{element}_rydberg.json")
    write_json(path, doc)
    print(f"  ✓ {path}")
    return path
