"""The GUI's pipeline-stage table: labels, CLI flags, outputs and help text.

Pure data (no Qt). The main window builds its stage list and options form
from it, the Help dialog renders it, and the tests check every flag against
the pipeline's own argparse parser. ``pipeline`` is the registry name in
``qali.pipelines.runner.IMPLEMENTATIONS``; ``outputs`` are templates under
the output folder's runtime root.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from qali.core.workspace import Workspace


def workspace_data_dir(root: Path) -> str:
    """``--data-dir`` flag default for the output folder *root*.

    Callable: the options form resolves it against the GUI's current folder
    each time it is built, so the shown default follows the folder.
    """
    return str(Workspace(root=root).data_json_dir)


def workspace_plots_dir(root: Path) -> str:
    """``--output-dir`` flag default for the output folder *root*."""
    return str(Workspace(root=root).plots_dir)


PIPELINE = [
    dict(id="runorca", label="ORCA (TD-DFT / SOC)", symbol="ORCA", pipeline="runorca",
         desc="Runs ORCA quantum chemistry for this "
              "species. Requires ORCA installed. "
              "TD-DFT and SOC are separate calculations.",
         positional=lambda el: [el],
         flags=[
             dict(name="--mode", kind="choice", label="Calculation mode",
                  choices=["auto", "tddft", "alkali", "soc", "alkali-soc", "casscf"],
                  default="auto",
                  help="auto: alkali doublets -> alkali TD-DFT; registered ions with an "
                       "SOC class -> soc; else generic TD-DFT. tddft: force generic TD-DFT. "
                       "alkali: force alkali TD-DFT (alkali / alkali-like only). "
                       "soc / alkali-soc: CASSCF/NEVPT2 + spin-orbit coupling. "
                       "casscf: CASSCF + SC-NEVPT2, no SOC (neutral alkalis only)."),
             dict(name="--soc-recipe", section="soc", kind="choice", label="Recipe",
                  choices=["casscf", "nevpt2"], default="nevpt2",
                  help="casscf: smaller active space, bare CASSCF+DoSOC (cheap screening). "
                       "nevpt2: larger active space + SC-NEVPT2+DoSOC (more accurate)."),
             dict(name="--nroots", kind="int", label="Excited-state roots", default="",
                  help="Number of excited states to compute. Leave blank for the runorca default: "
                       "20, or the per-class SOC default (4-6) in soc mode."),
             dict(name="--soc-norb", section="soc", kind="int", label="Active-space orbitals (override)",
                  default="", help="Override the CAS orbital count for SOC mode."),
             dict(name="--functional", section="functionals", kind="str", label="Functional (GS + EX)",
                  default="CAM-B3LYP",
                  help="Used for both the ground-state and excited-state jobs unless "
                       "overridden below."),
             dict(name="--functional-gs", section="functionals", kind="str", label="Ground state (override)",
                  default="", help="Override the functional for the ground-state job only."),
             dict(name="--functional-ex", section="functionals", kind="str", label="Excited states (override)",
                  default="",
                  help="Override the functional for the TD-DFT excited-state job only."),
             dict(name="--relativistic", section="model", kind="choice", label="Relativistic treatment",
                  choices=["auto", "ecp", "dkh", "x2c"], default="auto"),
             dict(name="--scf-tightness", section="model", kind="choice", label="SCF convergence (override)",
                  choices=[("", "(mode default)"), "loose", "normal", "tight", "verytight"],
                  default="",
                  help="Default: alkali GS+EX use VeryTightSCF; other TD-DFT uses TightSCF; "
                       "SOC/CASSCF use VeryTightSCF."),
             dict(name="--basis-tightness", section="model", kind="choice",
                  label="Heavy-element (Z>=87) basis tier",
                  choices=[("", "(none)"), "vdz", "vtz", "vqz"], default="vtz",
                  help="ANO-RCC basis tier for Fr and heavier. With '(none)' those elements "
                       "use a basis_set_exchange basis (the recipe default unless "
                       "--basis is given); harmlessly ignored for lighter elements."),
             dict(name="--basis-file", kind="path", label="External basis file (override)",
                  default="",
                  help="GAMESS-US or ORCA-format basis file (e.g. from "
                       "basissetexchange.org). Overrides the basis-tightness tier."),
             dict(name="--outname", kind="str", label="Output name suffix", default="",
                  help="Write data/<el>_<SUFFIX>.json instead of <el>.json, and tag "
                       "the orca_outputs/ run folder. Use this to keep a method-comparison "
                       "run separate from your main result."),
         ],
         outputs=["data/{el}.json", "data/{el}_soc.json"]),

    dict(id="orca_to_json", label="Re-parse ORCA output", symbol="→JSON",
         pipeline="orca_to_json",
         desc="Re-parses existing orca_outputs/<species>/<run>/ files into data/ "
              "without re-running ORCA (e.g. after hand-editing an input file).",
         positional=lambda el: [el],
         flags=[
             dict(name="--run", kind="path", browse="orca_run", label="ORCA run tag (folder name)", default="",
                  help="orca_outputs/<species>/<TAG>/ to re-parse. Required if more than "
                       "one tagged run exists for this species."),
             dict(name="--outname", kind="str", label="Output name suffix", default="",
                  help="Write data/<species>_<SUFFIX>.json instead of <species>.json."),
         ],
         outputs=["data/{el}.json"]),

    dict(id="dhf", label="DHF + core polarisation", symbol="DHF", pipeline="dhf",
         desc="One-valence spectrum, DHF core + fitted polarisation potential: levels, E1 network, lifetimes, alpha.",
         positional=lambda el: [el],
         flags=[
             dict(name="--alpha-core", kind="float", label="Core polarisability (au)", default="", section="model",
                  help="Blank: Qali's alpha_core table. 0 = pure DHF."),
             dict(name="--n-max", kind="int", label="Highest n", default="", section="model",
                  help="Report levels and lines up to this n. Blank: valence n + 6 (Na 9, Cs 12)."),
             dict(name="--omega", kind="strlist", label="alpha(omega) photon energies (eV)",
                  default="", section="model"),
             dict(name="--no-fit-p", kind="invflag", label="Fit p levels", section="fit",
                  help="Fit the p cutoffs to the lowest p levels. Untick to predict the resonance lines."),
             dict(name="--no-fit-d", kind="invflag", label="Fit d levels", section="fit",
                  help="Fit the d channel to NIST d levels. Untick: d on the IP cutoff."),
             dict(name="--d-one-level", kind="invflag", label="Second d level", section="fit",
                  help="Also fit a higher d level and a d alpha factor. Untick: lowest d only."),
             dict(name="--ip", kind="float", label="Ionization energy (cm-1)", default="", section="fit",
                  help="Blank: from NIST levels. Set it to run without NIST."),
             dict(name="--all", kind="flag", label="Run all available elements"),
             dict(name="--nist-dir", kind="path", browse="dir", label="NIST levels directory (override)",
                  default="", help="Blank: bundled NIST levels."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory",
                  default=workspace_data_dir),
         ],
         outputs=["data/{el}_dhf.json"]),

    dict(id="brueckner", label="Brueckner (DHF + Σ2)", symbol="BO", pipeline="brueckner",
         desc="Energy-dependent core polarisation: levels, RPA E1 network, lifetimes, alpha. Minutes on the first run.",
         positional=lambda el: [el],
         flags=[
             dict(name="--lmax", kind="int", label="Σ2 max l", default="5", section="model",
                  help="Highest l of the virtual orbitals in Σ2."),
             dict(name="--n-max", kind="int", label="Highest n", default="", section="model",
                  help="Report levels and lines up to this n. Blank: valence n + 6 (Na 9, Cs 12)."),
             dict(name="--omega", kind="strlist", label="alpha(omega) photon energies (eV)",
                  default="", section="model"),
             dict(name="--no-third-order", kind="invflag", label="Third-order dipoles", section="model",
                  help="Structural radiation and normalisation. Untick: faster, weak lines a few % low."),
             dict(name="--unscaled", kind="invflag", label="Scale Σ2 to NIST", section="fit",
                  help="One factor per l, j from the lowest NIST level. Untick: pure ab initio."),
             dict(name="--ip", kind="float", label="Ionization energy (cm-1)", default="", section="fit",
                  help="Blank: from NIST levels. Set it to run without NIST."),
             dict(name="--all", kind="flag", label="Run all available elements"),
             dict(name="--nist-dir", kind="path", browse="dir", label="NIST levels directory (override)",
                  default="", help="Blank: bundled NIST levels."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory",
                  default=workspace_data_dir),
         ],
         outputs=["data/{el}_brueckner.json"]),

    dict(id="cimbpt", label="CI+MBPT (two valence)", symbol="CI", pipeline="cimbpt",
         desc="Mg, Ca, Sr, Ba: two-electron CI with core polarisation; levels, E1 lines, lifetimes. "
              "About 10 minutes on the first run.",
         positional=lambda el: [el],
         flags=[
             dict(name="--scale", kind="flag", label="Scale Σ1 to the ion", section="fit",
                  help="One factor per l, j from the lowest NIST level of M+. Off: ab initio. "
                       "Helps where d levels matter (Ba: 2–6% → under 1%)."),
             dict(name="--no-sigma2", kind="invflag", label="Two-body screening (Σ2)", section="model",
                  help="Untick: faster, levels a few % off."),
             dict(name="--no-e1", kind="invflag", label="E1 lines and lifetimes", section="model",
                  help="RPA-dressed E1 lines between the levels. The Lifetimes stage reads them."),
             dict(name="--no-clock", kind="invflag", label="Clock: α, magic λ, BBR", section="model",
                  help="Polarisabilities of 1S0 and 3P0, magic wavelengths, blackbody shift."),
             dict(name="--wavelengths", kind="strlist", label="α(λ) wavelengths (nm)", default="", section="model"),
             dict(name="--ci-energies", kind="flag", label="CI energies in α", section="fit",
                  help="Off: NIST energies where the neutral NIST file has them."),
             dict(name="--per-kappa", kind="int", label="CI orbitals per l, j", default="12", section="model"),
             dict(name="--sigma2-per-kappa", kind="int", label="Σ2 orbitals per l, j", default="6",
                  section="model", help="Memory grows as its 4th power."),
             dict(name="--j-max", kind="int", label="Highest J", default="3", section="model"),
             dict(name="--nroots", kind="int", label="Levels per J", default="4", section="model"),
             dict(name="--all", kind="flag", label="Run all available elements"),
             dict(name="--nist-dir", kind="path", browse="dir", label="NIST levels directory (override)",
                  default="", help="Blank: bundled NIST levels."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory",
                  default=workspace_data_dir),
         ],
         outputs=["data/{el}_cimbpt.json", "plots/{el}/{el}_cimbpt.html"],
         replot=dict(stem="cimbpt", note="The page is drawn from the saved data, so every saved run can be drawn again.")),

    dict(id="rydberg", label="Rydberg series", symbol="QDT", pipeline="rydberg",
         desc="NIST levels + quantum defect theory -> Rydberg series; optionally DHF/Brueckner levels "
              "for series NIST lacks.",
         desc_two="LS Rydberg series of the ns nl configuration (Mg 3s, Ca 4s, Sr 5s, Ba 6s): quantum-defect fits, "
                  "NIST levels below their range.",
         positional=lambda el: [el],
         flags=[
             dict(name="--n-max", kind="int", label="Max n", default="50",
                  help="Maximum principal quantum number for the Rydberg series."),
             dict(mode="one", name="--model-levels", kind="choice", label="Model levels",
                  choices=[("", "None"), ("dhf", "DHF + core polarisation"), ("brueckner", "Brueckner")],
                  default="", help="Fill series NIST has no level of (Fr nf) from the model, marked theoretical."),
             dict(mode="one", name="--model-file", kind="path", browse="data", label="Model data", default="",
                  help="Structure-model file to read. Blank: <species>_dhf.json or _brueckner.json."),
             dict(mode="two", name="--isotope", kind="int", label="Odd isotope A (hyperfine)", default="",
                  help="25 Mg, 43 Ca, 87 Sr, 135/137 Ba: adds each level's hyperfine states. Blank: even isotope."),
             dict(mode="one", name="--nist-only", kind="flag", label="NIST-only (no QDT model)",
                  help="Write NIST ASD term levels only, no quantum-defect series. "
                       "Always on for neutral atoms that are not alkalis."),
             dict(name="--nist-dir", kind="path", browse="dir", label="NIST levels directory (override)",
                  default="",
                  help="Override the 'NIST Levels/' folder the script reads from. "
                       "Leave blank to use the bundled NIST levels."),
         ],
         outputs=["data/{el}_rydberg.json"]),

    dict(id="transitions", label="Transitions", symbol="E1", pipeline="transitions",
         desc="Applies electric-dipole selection rules to the level set.",
         positional=lambda el: [el],
         flags=[
             dict(name="--rydberg-file", kind="path", browse="data", label="Rydberg data", default="",
                  help="Rydberg file to read. Blank: <species>_rydberg.json."),
             dict(name="--wl-min", kind="float", label="Min wavelength (nm)", default="",
                  help="Only keep transitions above this wavelength."),
             dict(name="--wl-max", kind="float", label="Max wavelength (nm)", default="",
                  help="Only keep transitions below this wavelength."),
             dict(name="--n-max", kind="int", label="Max n", default="",
                  help="Only include states with n <= this value."),
             dict(name="--visible", kind="flag", label="Visible only (380-750 nm)",
                  help="Shorthand for --wl-min 380 --wl-max 750."),
             dict(name="--uv", kind="flag", label="UV only (10-400 nm)",
                  help="Shorthand for --wl-min 10 --wl-max 400."),
             dict(name="--ir", kind="flag", label="IR only (750 nm - 1 mm)",
                  help="Shorthand for --wl-min 750 --wl-max 1e6."),
         ],
         outputs=["data/{el}_transitions.json"]),

    dict(id="lifetimes", label="Lifetimes", symbol="A/τ", pipeline="lifetimes",
         desc="Einstein A coefficients and radiative lifetimes.",
         desc_two="Einstein A, branching and lifetimes of the CI+MBPT levels, from its E1 lines "
                  "with NIST energies where known. Needs CI+MBPT first.",
         positional=lambda el: [el],
         flags=[
             dict(mode="one", name="--rydberg-file", kind="path", browse="data", label="Rydberg data", default="",
                  help="Rydberg file to read. Blank: <species>_rydberg.json."),
             dict(mode="one", name="--transitions-file", kind="path", browse="data", label="Transitions data", default="",
                  help="Transitions file to read. Blank: <species>_transitions.json."),
             dict(mode="one", name="--orca-file", kind="path", browse="data", label="ORCA results", default="",
                  help="ORCA result file for the TD-DFT f-values. Blank: <species>.json."),
             dict(mode="one", name="--model-file", kind="path", browse="data", label="Model data", default="",
                  help="Structure-model file to read. Blank: <species>_dhf.json or _brueckner.json."),
             dict(mode="one", name="--n-max", kind="int", label="Max n (Rydberg cutoff)", default="",
                  help="Max principal quantum number for Rydberg transitions."),
             dict(mode="one", name="--orca-only", kind="flag", label="ORCA oscillator strengths only",
                  help="Only use ORCA TD-DFT oscillator strengths."),
             dict(mode="one", name="--nist-only", kind="flag", label="NIST/Rydberg transitions only",
                  help="Only use NIST / Rydberg (Numerov/Coulomb) transitions."),
             dict(mode="one", name="--model-f", kind="choice", label="Model f-values",
                  choices=[("", "None"), ("dhf", "DHF + core polarisation"), ("brueckner", "Brueckner")],
                  default="", help="Structure-model f-values where NIST and literature have none."),
             dict(mode="one", name="--extrapolation", kind="extrapolation", label="Extrapolation",
                  default="",
                  help="Extrapolation of ns->np oscillator strengths. "
                       "Set it with the Extrapolation... button."),
             dict(name="--cimbpt-file", mode="two", kind="path", browse="data", label="CI+MBPT data", default="",
                  help="CI+MBPT file to read. Blank: <species>_cimbpt.json."),
             dict(name="--ci-energies", mode="two", kind="flag", label="CI energies",
                  help="Line energies from CI+MBPT, not NIST. Off: NIST where known (better A)."),
         ],
         outputs=["data/{el}_lifetimes.json"]),

    dict(id="polarizability", label="Polarizability", symbol="α(ω)",
         pipeline="polarizability",
         desc="Dynamic polarizability, C6, magic wavelengths, AC Stark. Data only: the plots are on the Polarizability page (Visualise).",
         desc_two="α(ω), C6, magic and tune-out wavelengths, tensor α₂ of the CI+MBPT levels, from their dipole "
                  "spectra. Needs CI+MBPT first. Plots: the Polarizability page (Visualise).",
         always=["--no-plot"],
         positional=lambda el: [el],
         flags=[
             dict(mode="one", name="--rydberg-file", kind="path", browse="data", label="Rydberg data", default="",
                  help="Rydberg file to read. Blank: <species>_rydberg.json."),
             dict(mode="one", name="--transitions-file", kind="path", browse="data", label="Transitions data", default="",
                  help="Transitions file to read. Blank: <species>_transitions.json."),
             dict(mode="one", name="--model-file", kind="path", browse="data", label="Model data", default="",
                  help="Structure-model file to read. Blank: <species>_dhf.json or _brueckner.json."),
             dict(mode="one", name="--model-f", kind="choice", label="Model f-values",
                  choices=[("", "None"), ("dhf", "DHF + core polarisation"), ("brueckner", "Brueckner")],
                  default="", help="Structure-model f-values where NIST and literature have none."),
             dict(name="--excited", kind="str", label="Excited state label", default="",
                  help="e.g. 3p3/2 (two-electron: 5s5p 3P1). Default: lowest dipole-allowed state; two-electron: 3P0."),
             dict(name="--wl-min", section="wscan", kind="float", label="Min wavelength (nm)",
                  default="200", help="Lower bound of the alpha(omega) wavelength scan."),
             dict(name="--wl-max", section="wscan", kind="float", label="Max wavelength (nm)",
                  default="2000", help="Upper bound of the alpha(omega) wavelength scan."),
             dict(name="--n-grid", section="wscan", kind="int", label="Grid points", default="2000",
                  help="Density of the alpha(omega) wavelength grid."),
             dict(name="--intensity", section="acstark", kind="float", label="Intensity (kW/cm^2)",
                  default="10", help="Peak intensity for the AC Stark / trap-depth panel."),
             dict(name="--waist", section="acstark", kind="float", label="Beam waist (um)", default="1",
                  help="1/e^2 beam waist for trap-frequency estimates."),
             dict(mode="one", name="--isotope", kind="int", label="Isotope mass number A", default="",
                  help="Isotope whose mass is used for trap frequencies. Default: most abundant natural isotope."),
             dict(name="--wl", kind="float", label="Point-calc wavelength (nm)", default="",
                  help="Optional single wavelength for an AC Stark point calculation."),
             dict(mode="one", name="--all", kind="flag", label="Run all available elements",
                  help="Compute the polarizability workflow for all elements with sufficient data."),
             dict(mode="one", name="--state", kind="str", label="State-only alpha(0) lookup",
                  default="",
                  help="Example: 20s. Prints alpha(0) for one state and exits."),
             dict(mode="one", name="--extrapolation", kind="extrapolation", label="Extrapolation",
                  default="",
                  help="Extrapolation of ns->np oscillator strengths. "
                       "Set it with the Extrapolation... button."),
             dict(name="--cimbpt-file", mode="two", kind="path", browse="data", label="CI+MBPT data", default="",
                  help="CI+MBPT file to read. Blank: <species>_cimbpt.json."),
             dict(name="--ci-energies", mode="two", kind="flag", label="CI energies",
                  help="Line energies from CI+MBPT, not NIST. Off: NIST where known (better α)."),
         ],
         outputs=["data/{el}_polarizability.json"]),

    dict(id="blackbody", label="Blackbody (BBR)", symbol="BBR", pipeline="blackbody",
         desc="Static + dynamic BBR shifts, depopulation, photoionization. Writes one tabbed page.",
         desc_two="BBR shifts of the ground and clock (3P0) levels against T, static and dynamic, from the "
                  "CI+MBPT dipole spectra; BBR rates between the CI levels. Needs CI+MBPT and Lifetimes.",
         positional=lambda el: [el],
         flags=[
             dict(name="--no-plot", section="page", kind="invflag", label="Generate plot",
                  help="Untick to write the data only and skip the page."),
             dict(name="--no-tab-shifts", section="page", kind="invflag", label="Shifts vs T tab",
                  help="Page tab: static and dynamic shift of the ground, excited and difference."),
             dict(name="--no-tab-depopulation", section="page", kind="invflag", label="Depopulation tab",
                  help="Page tab: BBR depopulation against n, with the channels behind each rate."),
             dict(mode="one", name="--no-tab-photoionization", section="page", kind="invflag", label="Photoionization tab",
                  help="Page tab: direct and field photoionization against n."),
             dict(mode="one", name="--no-tab-rydberg", section="page", kind="invflag", label="Rydberg shifts tab",
                  help="Page tab: static and dynamic shift of the Rydberg states."),
             dict(name="--plot-units", section="page", kind="choice", label="Shift units when the page opens",
                  choices=[("hz", "Hz"), ("frac", "Fractional (\u0394\u03bd/\u03bd\u2080)")],
                  default="hz", help="Switchable on the page."),
             dict(name="--plot-t-min", section="page", kind="float", label="Min temperature (K)", default="10"),
             dict(name="--plot-t-max", section="page", kind="float", label="Max temperature (K)", default="1000"),
             dict(name="--excited", kind="str", label="Excited state label", default="",
                  help="e.g. 3p3/2. Default: auto (first fine-structure partner)."),
             dict(name="--T", kind="float", label="Temperature (K)", default="300",
                  help="Temperature for shifts, rates, and photoionization."),
             dict(mode="one", name="--n-min", section="depop", kind="int", label="Min n for the rates table", default="",
                  help="Default: ground n + 2."),
             dict(name="--no-rates", section="depop", kind="flag", label="Skip depopulation rates",
                  help="Skip the bound-bound Gamma_BBR table (shifts only)."),
             dict(mode="one", name="--shift-n-min", section="rshift", kind="int", label="Min n for the table",
                  default="", help="Lower bound of the on-the-fly alpha(0) / BBR-shift table."),
             dict(mode="one", name="--shift-n-max", section="rshift", kind="int", label="Max n for the table",
                  default="", help="Default: series n_max minus the pad (see below)."),
             dict(mode="one", name="--state", kind="str", label="Extra states (e.g. 20s,25s)", default="",
                  help="Comma-separated extra state labels to include in the shift table."),
             dict(mode="one", name="--no-rydberg-shifts", section="rshift", kind="flag", label="Skip the high-n table"),
             dict(mode="one", name="--no-rydberg-dyn", section="rshift", kind="flag", label="Skip dynamic Planck integral",
                  help="Static (Itano) shift only for high-n Rydberg states."),
             dict(mode="one", name="--no-rydberg-cont", section="rshift", kind="flag", label="Skip TRK/tail/continuum completion"),
             dict(mode="one", name="--n-tail-max", section="rshift", kind="int", label="QDT discrete tail max n", default="200"),
             dict(mode="one", name="--n-pad", section="rshift", kind="int", label="Headroom below series n_max", default="5"),
             dict(mode="one", name="--pi-n-min", section="photoion", kind="int", label="Min n for the table",
                  default="", help="Default: same as the BBR-rates min n."),
             dict(mode="one", name="--no-pi", section="photoion", kind="flag", label="Skip continuum photoionization / quenching"),
             dict(mode="one", name="--field", section="photoion", kind="float", label="Extraction field for SFI (V/cm)",
                  default="", help="Enables Beterov selective-field-ionization rates."),
             dict(mode="one", name="--no-mix", section="mixing", kind="flag", label="Skip multi-step BBR mixing"),
             dict(mode="one", name="--t1", section="mixing", kind="float", label="Ion-gate start (s)", default="0.0000003"),
             dict(mode="one", name="--t2", section="mixing", kind="float", label="Ion-gate end (s)", default="0.0000021"),
             dict(mode="one", name="--mix-dn-max", section="mixing", kind="int", label="Max |delta n| for partners",
                  default="3"),
             dict(mode="one", name="--extrapolation", kind="extrapolation", label="Extrapolation",
                  default="",
                  help="Extrapolation of ns->np oscillator strengths, applied to the f-values "
                       "behind the shifts, rates and photoionization."),
             dict(name="--polarizability-file", kind="path", browse="data", label="Polarizability data", default="",
                  help="Polarizability file to read. Blank: <species>_polarizability.json."),
             dict(name="--lifetimes-file", kind="path", browse="data", label="Lifetimes data", default="",
                  help="Lifetimes file to read. Blank: <species>_lifetimes.json."),
             dict(mode="one", name="--all", kind="flag", label="Run all available elements",
                  help="Process every element with a valid BBR dataset."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
             dict(name="--output-dir", kind="path", browse="dir", label="Output directory", default=workspace_plots_dir),
             dict(name="--cimbpt-file", mode="two", kind="path", browse="data", label="CI+MBPT data", default="",
                  help="CI+MBPT file to read. Blank: <species>_cimbpt.json."),
             dict(name="--ci-energies", mode="two", kind="flag", label="CI energies",
                  help="Line energies from CI+MBPT, not NIST. Off: NIST where known."),
         ],
         outputs=["data/{el}_blackbody.json",
                  "plots/{el}/{el}_blackbody.html"],
         replot=dict(stem="blackbody", note="Saved runs keep their page from this version on; older ones need one new run. Units and views are set on the page.")),

    dict(id="tweezer", label="Optical tweezer", symbol="R_sc", pipeline="tweezer",
         desc="Tweezer photon scattering rate & recoil heating. Data only: the plots are on the Polarizability page (Visualise).",
         desc_two="Ground-state scattering rate & recoil heating in a tweezer, from the CI+MBPT lines and the "
                  "two-electron Lifetimes widths. Data only.",
         positional=lambda el: [el],
         flags=[
             dict(name="--wl", kind="float", label="Trap wavelength (nm)", default="",
                  help="Blank: the per-element default (alkalis 1064 nm; Mg, Ca, Sr: clock magic)."),
             dict(name="--intensity", kind="float", label="Peak intensity (kW/cm^2)", default="50"),
             dict(name="--waist", kind="float", label="Beam waist (um)", default="1"),
             dict(name="--wl-min", section="wscan", kind="float", label="Min wavelength (nm)", default="400"),
             dict(name="--wl-max", section="wscan", kind="float", label="Max wavelength (nm)", default="1600"),
             dict(name="--n-grid", section="wscan", kind="int", label="Grid points", default="1500"),
             dict(name="--polarizability-file", kind="path", browse="data", label="Polarizability data", default="",
                  help="Polarizability file to read. Blank: <species>_polarizability.json."),
             dict(name="--lifetimes-file", kind="path", browse="data", label="Lifetimes data", default="",
                  help="Lifetimes file to read. Blank: <species>_lifetimes.json."),
             dict(name="--all", kind="flag", label="Run all available elements",
                  help="Run the tweezer tool for every element with both polarizability and lifetimes."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
             dict(name="--cimbpt-file", mode="two", kind="path", browse="data", label="CI+MBPT data", default="",
                  help="CI+MBPT file, used without a two-electron Polarizability file. Blank: <species>_cimbpt.json."),
             dict(name="--ci-energies", mode="two", kind="flag", label="CI energies",
                  help="Line energies from CI+MBPT, not NIST. Off: NIST where known."),
         ],
         outputs=["data/{el}_tweezer.json"]),

    dict(id="hyperfine", label="Hyperfine / Zeeman", symbol="F", pipeline="hyperfine",
         desc="Hyperfine levels, Breit-Rabi, microwave and Zeeman-resolved lines; needs {el}_hf_constants.json.",
         desc_two="Hyperfine levels and Breit-Rabi of the odd isotope (LS levels such as 5s5p 3P1), Zeeman-resolved "
                  "lines from the 1S0 ground; needs {el}_hf_constants.json.",
         positional=lambda el: [el],
         flags=[
             dict(name="--no-plot", kind="invflag", label="Generate plot",
                  help="Untick to write the data only and skip the plot."),
             dict(name="--isotope", kind="int", label="Isotope mass number A", default="",
                  help="Default: most abundant natural isotope (Fr: 210; Mg, Ca, Sr, Ba: the odd isotope)."),
             dict(name="--states", kind="strlist", label="States (e.g. 3s1/2 3p1/2 3p3/2)",
                  default="",
                  help="Space-separated state labels; default: everything in hf_constants.json."),
             dict(name="--B-max", section="fscan", kind="float", label="Max B (G)", default="500"),
             dict(name="--B-points", section="fscan", kind="int", label="Points", default="500"),
             dict(name="--all", kind="flag", label="Run all available elements",
                  help="Process every element with hf_constants available."),
             dict(name="--build-nuclear-data", section="input", kind="flag", label="Rebuild nuclear data",
                  help="Rebuild data/nuclear_data.json from the IAEA CSV files."),
             dict(name="--magn-csv", kind="path", label="Magnetic moment CSV", default="",
                  help="CSV file for magnetic moments. Blank: the bundled IAEA table."),
             dict(name="--elec-csv", kind="path", label="Electric moment CSV", default="",
                  help="CSV file for electric moments. Blank: the bundled IAEA table."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
             dict(name="--output-dir", kind="path", browse="dir", label="Output directory", default=""),
         ],
         outputs=["data/{el}_hyperfine.json",
                  "plots/{el}/{el}_hyperfine.html"],
         replot=dict(stem="hyperfine", note="Saved runs keep their page from this version on; older ones need one new run. Units and views are set on the page.")),

    dict(id="feshbach", label="Feshbach resonances", symbol="a(B)", pipeline="feshbach",
         desc="Scattering length, collisions, molecules and thresholds vs field; needs {el}_feshbach.json.",
         positional=lambda el: [el],
         flags=[
             dict(name="--no-plot", section="page", kind="invflag", label="Generate page",
                  help="Untick to write the data only and skip the page."),
             dict(name="--no-tab-collisions", section="page", kind="invflag", label="Cross section & loss tab",
                  help="Thermal cross section, elastic and three-body rates."),
             dict(name="--no-tab-molecules", section="page", kind="invflag", label="Molecules tab",
                  help="Feshbach-dimer binding energy."),
             dict(name="--no-tab-thresholds", section="page", kind="invflag", label="Thresholds tab",
                  help="Ground-state Zeeman levels and channel thresholds."),
             dict(name="--no-tab-resonances", section="page", kind="invflag", label="Resonances tab",
                  help="Resonance table with s_res."),
             dict(name="--field-unit", section="page", kind="choice", label="Field unit when the page opens",
                  choices=[("G", "gauss"), ("mT", "mT")], default="G", help="Switchable on the page."),
             dict(name="--kT-uK", section="gas", kind="float", label="Temperature (µK)", default="1",
                  help="For the thermal cross section and rates."),
             dict(name="--density", section="gas", kind="float", label="Density (cm⁻³)", default="",
                  help="Per spin state for a Fermi gas. Blank: 1e12 (fermions), 1e13 (bosons)."),
             dict(name="--B-max", section="fscan", kind="float", label="Max B (G)", default="",
                  help="Blank: past the highest resonance."),
             dict(name="--B-points", section="fscan", kind="int", label="Points", default="2000",
                  help="Uniform points; more are added around each pole."),
             dict(name="--channel", kind="str", label="Entrance channel", default="",
                  help="e.g. '|1,+1> + |1,+1>'. Blank: the channel with the most resonances."),
             dict(name="--isotope", kind="int", label="Isotope mass number A", default="",
                  help="Default: isotope_A from the feshbach JSON. Rb 85 has its own resonances."),
             dict(name="--all", kind="flag", label="Run all available elements",
                  help="Process every element with a valid *_feshbach.json file."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
             dict(name="--output-dir", kind="path", browse="dir", label="Output directory", default=""),
         ],
         outputs=["data/{el}_feshbach_out.json",
                  "plots/{el}/{el}_feshbach.html"],
         replot=dict(stem="feshbach_out", note="Saved runs keep their page from this version on; older ones need one new run. Units and views are set on the page.")),

    dict(id="grotrian", label="Grotrian diagram", symbol="hν", pipeline="plotinteractive",
         desc="Needs the Rydberg, Transitions and Lifetimes stages run first. ORCA levels are drawn over them when present.",
         positional=lambda el: [el],
         flags=[
             dict(name="--rydberg-file", kind="path", browse="data", label="Rydberg data", default="",
                  help="Rydberg file to read. Blank: <species>_rydberg.json."),
             dict(name="--transitions-file", kind="path", browse="data", label="Transitions data", default="",
                  help="Transitions file to read. Blank: <species>_transitions.json."),
             dict(name="--lifetimes-file", kind="path", browse="data", label="Lifetimes data", default="",
                  help="Lifetimes file to read. Blank: <species>_lifetimes.json."),
             dict(name="--energy-shift", kind="choice",
                  label="Energy reference",
                  choices=[
                      ("1", "Excitation energies"),
                      ("2", "Absolute energies"),
                      ("3", "Custom shift"),
                  ],
                  default="1",
                  help="1: excitation energies (ground = 0 eV). 2: absolute energies "
                       "(uses Absolute ground energy below). 3: apply Custom energy "
                       "shift below to all levels."),

             dict(name="--absolute-ground", kind="float",
                  label="Absolute ground energy (eV)",
                  default="",
                  help="Ground energy used when Energy reference is 2. Default: 0."),

             dict(name="--custom-shift", kind="float",
                  label="Custom energy shift (eV)",
                  default="",
                  help="Shift used when Energy reference is 3. Default: 0."),

             dict(name="--filter-ie", kind="choice",
                  label="Filter levels above ionization",
                  choices=[
                      ("y", "Filter above ionization"),
                      ("n", "Keep all levels"),
                  ],
                  default="y",
                  help="Applied when the ORCA data contains levels above the "
                       "ionization threshold (unphysical virtual/continuum states)."),

             dict(name="--transition-display", section="nistlines", kind="choice",
                  label="Show",
                  choices=[
                      ("1", "All"),
                      ("2", "Visible only"),
                      ("3", "UV + visible"),
                      ("4", "Custom wavelength range"),
                      ("5", "None"),
                  ],
                  default="1",
                  help="Which NIST/Rydberg transitions to draw. Option 4 uses "
                       "the wavelength range below."),

             dict(name="--transition-wl-min", section="nistlines", kind="float",
                  label="Min wavelength (nm)",
                  default="200",
                  help="Used when NIST/Rydberg transitions is custom range."),

             dict(name="--transition-wl-max", section="nistlines", kind="float",
                  label="Max wavelength (nm)",
                  default="2000",
                  help="Used when NIST/Rydberg transitions is custom range."),

             dict(name="--orca-display", section="orcalines", kind="choice",
                  label="Show",
                  choices=[
                      ("1", "All"),
                      ("2", "Visible only"),
                      ("3", "UV + visible"),
                      ("4", "Custom wavelength range"),
                      ("5", "None"),
                  ],
                  default="1",
                  help="Which ORCA/--extra transitions to draw. Option 4 uses "
                       "the wavelength range below."),

             dict(name="--orca-wl-min", section="orcalines", kind="float",
                  label="Min wavelength (nm)",
                  default="200",
                  help="Used when ORCA transitions is custom range."),

             dict(name="--orca-wl-max", section="orcalines", kind="float",
                  label="Max wavelength (nm)",
                  default="2000",
                  help="Used when ORCA transitions is custom range."),

             dict(name="--soc-file", kind="path", browse="data", label="SOC data to overlay", default="",
                  help="SOC data file to draw over the TD-DFT levels."),
             dict(name="--extra", kind="pathlist", browse="data", label="Extra data to overlay", default="",
                  help="More ORCA-format data files to draw over the levels; separate files with ;"),
             dict(name="--no-soc-overlay", section="orcalines", kind="flag", label="No SOC overlay",
                  help="Draw the TD-DFT levels only."),
             dict(name="--soc-only", section="orcalines", kind="flag", label="SOC-only (skip TD-DFT)",
                  help="Plot only the CASSCF/SOC data, skip the TD-DFT levels."),
         ],
         outputs=["plots/{el}/{el}_grotrian.html"]),

    dict(id="spectra", label="Spectrum", symbol="λ", pipeline="spectra",
         desc="One tabbed page: absorption, emission, the hyperfine D lines, curve of growth, colour strip "
              "and the line list. Needs the Lifetimes stage run first.",
         positional=lambda el: [el],
         flags=[
             dict(name="--lifetimes-file", kind="path", browse="data", label="Lifetimes data", default="",
                  help="Lifetimes file to read. Blank: <species>_lifetimes.json."),
             dict(name="--hf-file", kind="path", browse="data", label="Hyperfine constants", default="",
                  help="For the D-line tab. Blank: <El>_hf_constants.json."),
             dict(name="--no-tab-absorption", section="page", kind="invflag", label="Absorption tab",
                  help="Cross-section, optical depth, cell transmission or n − 1."),
             dict(name="--no-tab-emission", section="page", kind="invflag", label="Emission tab",
                  help="Optically thin emission at an excitation temperature."),
             dict(name="--no-tab-dlines", section="page", kind="invflag", label="D lines tab",
                  help="Hyperfine D1/D2 of a vapour cell, Doppler or saturated absorption."),
             dict(name="--no-tab-growth", section="page", kind="invflag", label="Curve of growth tab",
                  help="Equivalent width against column density."),
             dict(name="--no-tab-strip", section="page", kind="invflag", label="Strip tab",
                  help="The spectrum as colour bands."),
             dict(name="--no-tab-lines", section="page", kind="invflag", label="Lines tab",
                  help="Searchable line list with widths."),
             dict(name="--units", section="page", kind="choice", label="x axis when the page opens",
                  choices=[("nm", "Wavelength, vacuum"), ("air", "Wavelength, air"), ("cm", "cm⁻¹"),
                           ("eV", "eV"), ("THz", "THz")],
                  default="nm", help="Switchable on the page."),
             dict(name="--T", section="conditions", kind="float", label="Gas temperature (K)", default="",
                  help="Blank: a typical cell temperature (Li 623, Na 423, K 333, Rb and Cs 298 K)."),
             dict(name="--cell-length", section="conditions", kind="float", label="Cell length (cm)", default="5"),
             dict(name="--density", section="conditions", kind="float", label="Density (cm⁻³)", default="",
                  help="Blank: the saturated vapour at T (needed for ions and Fr)."),
             dict(name="--t-exc", section="conditions", kind="str", label="Excitation temperature (K)", default="5000",
                  help="Emission tab; 'inf' for equal population per sublevel."),
             dict(name="--instrument-pm", section="conditions", kind="float", label="Instrument FWHM (pm)", default="0"),
             dict(name="--wl-min", section="page", kind="float", label="View from (nm, vacuum)", default="",
                  help="Blank: the ground-state lines."),
             dict(name="--wl-max", section="page", kind="float", label="View to (nm, vacuum)", default=""),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
         ],
         outputs=["plots/{el}/{el}_spectrum.html"]),

    dict(id="response", label="Polarizability page", symbol="α·U", pipeline="polarizability_page",
         desc="One tabbed page: polarizability, magic wavelengths and optical tweezer. "
              "Needs the Polarizability stage run first. The tweezer tab requires lifetimes data.",
         positional=lambda el: [el],
         flags=[
             dict(name="--polarizability-file", kind="path", browse="data", label="Polarizability data", default="",
                  help="Polarizability file to read. Blank: <species>_polarizability.json."),
             dict(name="--lifetimes-file", kind="path", browse="data", label="Lifetimes data", default="",
                  help="Lifetimes file to read. Blank: <species>_lifetimes.json."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
             dict(name="--output-dir", kind="path", browse="dir", label="Output directory", default=workspace_plots_dir),
             dict(name="--no-polarizability", section="page", kind="invflag", label="Polarizability",
                  help="Tab with alpha(omega) of both states and the contributions table."),
             dict(name="--no-magic", section="page", kind="invflag", label="Magic wavelengths",
                  help="Tab with the differential polarizability and the magic wavelengths."),
             dict(name="--no-tweezer", section="page", kind="invflag", label="Optical tweezer",
                  help="Tab with scattering, heating and trap numbers. Needs lifetimes data."),
             dict(name="--units", section="page", kind="choice", label="Units when it opens",
                  choices=[("au", "Atomic units"), ("hz", "Hz per W/cm\u00b2"), ("uk", "\u00b5K per kW/cm\u00b2")],
                  default="au", help="Switchable on the page."),
             dict(name="--scale", section="page", kind="choice", label="Vertical scale when it opens",
                  choices=[("asinh", "asinh (poles and small values)"), ("lin", "Linear")],
                  default="asinh", help="Switchable on the page."),
             dict(name="--wl-min", section="wscan", kind="float", label="Min wavelength (nm)", default="300"),
             dict(name="--wl-max", section="wscan", kind="float", label="Max wavelength (nm)", default="1800"),
             dict(name="--cursor-wl", section="page", kind="float", label="Cursor wavelength (nm)", default="1064",
                  help="Where the cursor starts; click the plot to move it."),
             dict(name="--intensity", section="trap", kind="float", label="Intensity (kW/cm²)", default="10"),
             dict(name="--waist", section="trap", kind="float", label="Beam waist (\u00b5m)", default="1"),
         ],
         outputs=["plots/{el}/{el}_response.html"]),

    dict(id="orbital3d", label="Orbital viewer", symbol="|ψ|²", pipeline="orbital3d",
         desc="Orbital viewer: 3D, slices, radial functions and ⟨r⟩ for each state.",
         positional=lambda el: [el],
         flags=[
             dict(name="--rydberg-file", kind="path", browse="data", label="Rydberg data", default="",
                  help="Rydberg file to read. Blank: <species>_rydberg.json."),
             dict(name="--lifetimes-file", kind="path", browse="data", label="Lifetimes data", default="",
                  help="Lifetimes file to read. Blank: <species>_lifetimes.json."),
             dict(name="--render", kind="choice", label="Rendering",
                  choices=["volume", "isosurface"], default="volume",
                  help="volume: WebGL2 raymarched volume (default, works offline). "
                       "isosurface: classic Plotly |psi|^2 level-set surfaces."),
             dict(name="--radial", kind="choice", label="Radial function",
                  choices=["model", "coulomb"], default="model",
                  help="model: model potential for Li-Fr, inner shells included. "
                       "coulomb: Coulomb function at n*, outside the core only."),
             dict(name="--n-max", kind="int", label="Max n", default="10",
                  help="Highest n listed."),
             dict(name="--grid", kind="int", label="Grid points per axis", default="",
                  help="Blank = 96 (volume, max 128) or 55 (isosurface, max 75)."),
             dict(name="--isovalue", kind="float", label="Lowest level / outer isovalue", default="0.04"),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
         ],
         outputs=["plots/{el}/{el}_orbital3d.html"]),

    dict(id="stark", label="Stark map", symbol="F", pipeline="stark",
         desc="Rydberg state in a static or AC field, with a magnetic field if wanted: Stark map, polarisability, "
              "avoided crossings, ionisation.",
         desc_two="Rydberg state of Mg, Ca, Sr or Ba (LS series) in a static or AC field: Stark map, polarisability, "
                  "avoided crossings, with a magnetic field or ionisation widths if wanted; odd isotopes by F.",
         positional=lambda el: [el],
         flags=[
             dict(mode="one", name="--state", kind="str", label="State", default="50s1/2",
                  help="For example 50s1/2, 40p3/2, 60d5/2."),
             dict(mode="one", name="--mj", kind="str", label="m_j", default="1/2", help="Projection on the field axis."),
             dict(mode="two", name="--state", kind="str", label="State", default="50s 1S0",
                  help="n, l and the LS term, for example 50s 1S0, 40d 1D2, 50s 3S1."),
             dict(mode="two", name="--mj", kind="str", label="M_J (M_F)", default="0",
                  help="Projection on the field axis. With an odd isotope: M_F, for example 1/2."),
             dict(mode="two", name="--isotope", kind="int", label="Odd isotope A (hyperfine)", default="",
                  help="25 Mg, 43 Ca, 87 Sr, 135/137 Ba: the map of its hyperfine states. Blank: even isotope."),
             dict(mode="two", name="--F", kind="str", label="F", default="",
                  help="With an odd isotope. Blank: J + I."),
             dict(mode="two", name="--no-mixing", kind="invflag", label="MQDT mixing",
                  help="Sr, Ba P, D, F states: singlet–triplet and perturber mixing; Ca: 4snd J = 2 near n = 15. Off: pure LS, as ARC."),
             dict(name="--field-min", kind="float", label="Field from (V/cm)", default="0",
                  help="AC: peak amplitude."),
             dict(name="--field-max", kind="float", label="Field to (V/cm)", default="",
                  help="Blank: the Inglis-Teller field, where manifolds meet. AC: peak amplitude."),
             dict(name="--points", kind="int", label="Field points", default="",
                  help="Blank: 300 (120 with ionisation)."),
             dict(name="--ionisation", kind="flag", label="Ionisation widths", section="ionisation",
                  help="Static field; B along it. About 12 s per field per core at n = 30. Mg–Ba P, D, F: "
                       "MQDT mixing as the map, 10–25× slower. Odd isotope: several times slower."),
             dict(name="--ion-rate", kind="float", label="Onset Γ/h (MHz)", default="1", section="ionisation"),
             dict(name="--ramp-time", kind="float", label="Ramp time (ns)", default="", section="ramp",
                  help="Static map: carry the state through a linear ramp over the field range."),
             dict(name="--b-field", kind="float", label="B (G)", default="0", section="magnetic",
                  help="Zeeman and diamagnetic terms."),
             dict(name="--b-angle", kind="float", label="Angle to E (°)", default="0", section="magnetic",
                  help="Non-zero mixes m_j (M_J, M_F); it is then taken along B. Ionisation: 0 or 180 only."),
             dict(mode="one", name="--m-max", kind="str", label="Crossed fields: max |m_j|", default="", section="magnetic",
                  help="Blank: |m_j| + 2. Time grows fast with it."),
             dict(mode="two", name="--m-max", kind="str", label="Crossed fields: max |M_J|", default="", section="magnetic",
                  help="Odd isotope: |M_F|. Blank: + 2. Time grows fast with it."),
             dict(name="--workers", kind="int", label="Processes", default="0", section="ionisation",
                  help="0: every core but one."),
             dict(name="--ac-frequency", kind="float", label="Frequency (GHz)", default="", section="ac",
                  help="Blank: static field. Set: AC map (Floquet)."),
             dict(name="--sidebands", kind="int", label="Sidebands", default="2", section="ac",
                  help="Photon blocks each side. Time grows as (2n+1)³."),
             dict(name="--dc-field", kind="float", label="Static field (V/cm)", default="0", section="ac"),
             dict(name="--n-range", kind="int", label="Basis n ±", default="4", section="model"),
             dict(name="--l-max", kind="int", label="Basis max l", default="", section="model",
                  help="Blank: every l (odd isotope: 6)."),
             dict(name="--window", kind="float", label="Energy window (GHz)", default="", section="model",
                  help="Blank: 0.6 manifold spacings (AC: 1.5 × frequency; ionisation: 0.3)."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
         ],
         outputs=["data/{el}_stark.json", "plots/{el}/{el}_stark.html"],
         replot=dict(stem="stark", note="Units, colours, labels and what is shown are set on the page itself.")),

    dict(id="pair", label="Pair potential", symbol="V", pipeline="pair",
         desc="Two Rydberg atoms: pair potentials, C6 (or C3), blockade radius, Förster resonances in a field.",
         desc_two="Two Rydberg atoms of Mg, Ca, Sr or Ba (LS series): pair potentials, C6 (or C3), blockade radius, "
                  "Förster resonances in a field; odd isotopes by F.",
         positional=lambda el: [el],
         flags=[
             dict(mode="one", name="--state", kind="str", label="State", default="60s1/2",
                  help="Atom 1, for example 60s1/2 or 60d5/2."),
             dict(mode="one", name="--mj", kind="str", label="m_j", default="1/2"),
             dict(mode="two", name="--state", kind="str", label="State", default="60s 1S0",
                  help="Atom 1: n, l and the LS term, for example 60s 1S0 or 50s 3S1."),
             dict(mode="two", name="--mj", kind="str", label="M_J (M_F)", default="0",
                  help="With an odd isotope: M_F, for example 9/2."),
             dict(mode="two", name="--isotope", kind="int", label="Odd isotope A (hyperfine)", default="",
                  help="25 Mg, 43 Ca, 87 Sr, 135/137 Ba: pairs of its hyperfine states. Blank: even isotope."),
             dict(mode="two", name="--F", kind="str", label="F", default="", help="With an odd isotope. Blank: J + I."),
             dict(mode="two", name="--no-mixing", kind="invflag", label="MQDT mixing",
                  help="Sr, Ba: singlet–triplet and perturber mixing; Ca: 4snd J = 2 near n = 15. Off: pure LS, as ARC."),
             dict(name="--state2", kind="str", label="Second state", default="", help="Blank: the same."),
             dict(mode="one", name="--mj2", kind="str", label="Second m_j", default="", help="Blank: the same."),
             dict(mode="two", name="--mj2", kind="str", label="Second M_J (M_F)", default="", help="Blank: the same."),
             dict(mode="two", name="--F2", kind="str", label="Second F", default="", help="Blank: as atom 1 (same state) or J + I."),
             dict(name="--theta", kind="float", label="Axis angle θ (°)", default="0",
                  help="Between the atoms' axis and the quantisation axis."),
             dict(name="--rabi", kind="float", label="Rabi Ω/2π (MHz)", default="1", help="For the blockade radius."),
             dict(name="--r-min", kind="float", label="R from (µm)", default="", help="Blank: 0.3 blockade radii."),
             dict(name="--r-max", kind="float", label="R to (µm)", default="", help="Blank: 2 blockade radii."),
             dict(name="--points", kind="int", label="R points", default="200"),
             dict(name="--workers", kind="int", label="Processes", default="0",
                  help="For large bases. 0: every core but one."),
             dict(name="--field", kind="float", label="Field (V/cm)", default="0", section="efield",
                  help="Potentials of the Stark-dressed pair. About twice the pair states."),
             dict(name="--b-field", kind="float", label="Magnetic field B (G)", default="0", section="efield",
                  help="Along the quantisation axis."),
             dict(name="--forster-max", kind="float", label="Förster map to (V/cm)", default="", section="efield",
                  help="Blank: no map. Pair energies against field."),
             dict(name="--forster-b-max", kind="float", label="Förster map to (G)", default="", section="efield",
                  help="Blank: no map. Pair energies against B, at the field above."),
             dict(name="--forster-window", kind="float", label="Förster map window (GHz)", default="1",
                  section="efield"),
             dict(name="--n-range", kind="int", label="Basis n ±", default="4", section="model"),
             dict(name="--l-max", kind="int", label="Basis max l", default="", section="model",
                  help="Blank: the pair's highest l + 3."),
             dict(name="--dress-l-max", kind="int", label="Stark dressing max l", default="", section="efield",
                  help="Blank: every l (odd isotope: basis max l)."),
             dict(name="--ecut", kind="float", label="Pair energy cut (GHz)", default="", section="model",
                  help="Blank: smallest cut with C6 within 2 % (in a field: 1.7 spacings)."),
             dict(name="--window", kind="float", label="Energy window (GHz)", default="", section="model",
                  help="Blank: 1.5 × the shift at the smallest R."),
             dict(name="--c6-cut", kind="float", label="C6 energy cut (GHz)", default="", section="model",
                  help="Blank: every pair. ARC uses 25."),
             dict(name="--data-dir", kind="path", browse="dir", label="Data directory", default=workspace_data_dir),
         ],
         outputs=["data/{el}_pair.json", "plots/{el}/{el}_pair.html"],
         replot=dict(stem="pair", note="Units, colours, labels and what is shown are set on the page itself.")),

    dict(id="compare", label="Compare elements", symbol="Σ",
         pipeline="compare_elements",
         desc="Adds element(s) to the cross-element table and writes the Compare page.",
         positional=lambda el: [],
         flags=[
             dict(name="__elements", kind="str", label="Elements / families",
                  default="alkali",
                  help="Examples: alkali, Li,Na,K, Mg, alkaline_earth."),
             dict(name="--no-page", section="page", kind="invflag", label="Generate page",
                  help="Untick to write the table data only."),
             dict(name="--no-tab-cooling", section="page", kind="invflag", label="Laser cooling tab",
                  help="Scattering rate, molasses force, Doppler temperature."),
             dict(name="--no-tab-polarizability", section="page", kind="invflag", label="Polarizability tab",
                  help="α(λ) of every element and its tune-out wavelengths."),
             dict(name="--no-tab-c6", section="page", kind="invflag", label="C₆ tab",
                  help="Homo- and heteronuclear C₆."),
             dict(name="--no-tab-trends", section="page", kind="invflag", label="Trends tab",
                  help="Any quantity against Z."),
             dict(name="--no-tab-accuracy", section="page", kind="invflag", label="Accuracy tab",
                  help="Computed values against precision data."),
             dict(name="--T", kind="float", label="Temperature (K)", default="300",
                  help="For the Doppler columns of the D-line table."),
         ],
         outputs=["data/comparison_table.json", "plots/comparison.html"]),

]
# The sidebar's sections, in running order. Every stage is in exactly one
# (tests/test_gui_stage_table.py checks that).
STAGE_GROUPS = (
    ("Structure models", ("runorca", "orca_to_json", "dhf", "brueckner", "cimbpt")),
    ("Atomic structure", ("rydberg", "transitions", "lifetimes")),
    ("Atomic response", ("polarizability", "tweezer", "blackbody", "hyperfine", "feshbach", "stark", "pair")),
    ("Visualise", ("grotrian", "response", "spectra", "orbital3d")),
    ("Compare", ("compare",)),
)

STAGE_BY_ID = {s["id"]: s for s in PIPELINE}

# Short physics context per stage for the Help dialog's "Pipeline stages" tab, summarized from HTMLs/Pipeline Overview.html.
STAGE_PHYSICS = {
    "runorca": (
        "Runs ORCA quantum chemistry to get excitation energies and oscillator "
        "strengths from an actual multi-electron calculation (TD-DFT/TDA with "
        "CAM-B3LYP by default, or CASSCF + SC-NEVPT2 with spin-orbit coupling "
        "for fine structure) rather than the one-electron quantum-defect model. "
        "TD-DFT and SOC are separate calculations and are never combined into "
        "one job."
    ),
    "orca_to_json": (
        "Re-parses ORCA .out files already sitting in orca_outputs/ into the "
        "same data/<species>.json format the ORCA stage writes, without "
        "re-running ORCA -- useful after editing an input by hand or comparing "
        "basis sets/functionals."
    ),
    "dhf": (
        "Dirac-Hartree-Fock for the closed core (M+ for atoms, M2+ for the one-valence "
        "ions; exact exchange) plus a core-polarisation potential -alpha_c/2r^4 for the "
        "valence electron. Its cutoffs are fitted to the IP and, by default, the lowest p "
        "and d levels (and a higher d level); other levels, f values, lifetimes and alpha "
        "are predictions."
    ),
    "brueckner": (
        "The same DHF core, with the valence electron in the second-order correlation "
        "potential Sigma2(E): core polarisation that depends on the level's energy, which "
        "carries the d and f series of Ca+, Sr+, Ba+ that one static potential cannot. "
        "Sigma2 is scaled per l, j to the lowest NIST level (or not at all: pure ab initio). "
        "Dipoles include the core's RPA response, which also gives alpha_core, and the "
        "third-order structural radiation and normalisation."
    ),
    "cimbpt": (
        "Two valence electrons over the DHF core of the doubly charged ion: full configuration "
        "interaction in relativistic jj states (spin-orbit and singlet-triplet mixing exact, so "
        "the intercombination lines come out), with the core folded in at second order: Sigma1, "
        "the energy-dependent core polarisation of each electron, and Sigma2, the core's "
        "screening of the repulsion between them. Ab initio, or Sigma1 scaled to the ion's "
        "levels. Dipoles include the core's RPA response."
    ),
    "rydberg": (
        "Fits quantum defects delta_l from NIST energy levels via "
        "E = -Ry/(n-delta_l)^2, then extrapolates a full Rydberg series to "
        "high n. delta_l packages how much the ionic core distorts the pure "
        "hydrogenic Coulomb potential at small r; high-l states with almost "
        "no core penetration have delta_l near zero."
        " Mg, Ca, Sr and Ba (two valence electrons): one series per LS term of the "
        "ns nl configuration, from published quantum-defect fits (Ba: MQDT)."
    ),
    "transitions": (
        "Applies the electric-dipole (E1) selection rules -- Delta l = +-1, "
        "Delta J = 0, +-1 with J=0 to J=0 forbidden -- derived from the "
        "Wigner-Eckart theorem and parity, to build the full network of "
        "allowed transitions between levels."
    ),
    "lifetimes": (
        "Sums Einstein A coefficients over every allowed decay channel of a "
        "state to get its total spontaneous-emission rate and radiative "
        "lifetime tau = 1/sum(A). Oscillator strengths are taken from NIST "
        "first, then literature, then QD Numerov radial integrals "
        "(NIST-overlap scaled), with the Bates-Damgaard Coulomb approximation "
        "as a last resort. Ground ns->np lines beyond the measured ones take "
        "the Extrapolator's calibrated model instead of Numerov; in Rb, Cs "
        "and Fr every other s-p line takes its J-resolved form, and so do "
        "p-d lines in Rb and Cs. "
        "Mg, Ca, Sr, Ba (two valence electrons): A from the CI+MBPT dipoles "
        "and NIST energies, for every CI level with an E1 decay."
    ),
    "polarizability": (
        "Sums the dynamic polarizability alpha(omega) over the transition "
        "network (second-order perturbation theory), integrates it at "
        "imaginary frequency for the van der Waals C6 coefficient, and finds "
        "magic wavelengths where two states experience the same AC Stark "
        "shift. Lines with no measured f-value take the value Lifetimes "
        "extrapolated from the measured series where it has one (run "
        "Lifetimes first); ground ns->np lines then take the calibrated "
        "model, other lines the Numerov model. "
        "Mg, Ca, Sr, Ba (two valence electrons): the sum runs over the "
        "CI+MBPT dipole spectra with NIST energies, plus the RPA core."
    ),
    "blackbody": (
        "Computes the energy shift a thermal photon bath induces on a state "
        "(static Itano <E^2>_T term plus the full Planck-spectrum integral of "
        "alpha(omega)), and the BBR-driven depopulation and photoionization "
        "rates it causes for Rydberg states. The plot is one tabbed page (Shifts "
        "vs T, Depopulation, Photoionization, Rydberg shifts); tick the tabs you "
        "want. Temperature, units, n range and field change live in the browser, "
        "and the Rydberg tab marks states where the static formula does not apply."
        " Mg, Ca, Sr, Ba (two valence electrons): shifts from the CI+MBPT "
        "dipole spectra, rates between the CI levels; no Rydberg blocks."
    ),
    "tweezer": (
        "Uses the imaginary part of the complex polarizability (with finite "
        "upper-state linewidths) to get the photon scattering rate and recoil "
        "heating rate in a far-detuned optical tweezer -- the dissipative "
        "counterpart to polarizability.py's conservative trap depth."
        " Mg, Ca, Sr, Ba (two valence electrons): the ground state's lines "
        "from the CI+MBPT run, widths from the two-electron Lifetimes."
    ),
    "hyperfine": (
        "Diagonalizes the hyperfine + Zeeman Hamiltonian (magnetic-dipole, "
        "electric-quadrupole and octupole coupling of nuclear spin I to J) exactly "
        "at any field, level by level in m_F. One page: zero-field levels, Breit-Rabi "
        "curves with slopes and composition, the ground microwave lines with their "
        "field-insensitive points and clock Zeeman shift, Zeeman-resolved D lines "
        "with sigma/pi strengths, and the constants used."
    ),
    "feshbach": (
        "Scattering length a(B) per entrance channel from published coupled-channel "
        "tables and fits where they exist (6Li, Cs) and otherwise the isolated-resonance "
        "form a_bg*(1 - Delta/(B-B0)) over the literature poles; not a coupled-channels "
        "calculation of its own. From a(B): 1/(kF a) for a Fermi gas, the thermal cross "
        "section with the unitarity limit, elastic and three-body rates, Feshbach-dimer "
        "binding energies with the van der Waals correction, ground-state Zeeman "
        "thresholds, and s_res for each resonance."
    ),
    "grotrian": (
        "Builds the interactive energy-level (Grotrian) diagram from the "
        "Rydberg, transitions and lifetimes data, with the ORCA levels drawn over "
        "them when present: levels in columns by "
        "orbital l with J fine-structure bars, line weight by oscillator "
        "strength, filters (region, source, grade, n, wavelength, minimum f, "
        "ground or excited lower level), a matching-transitions table with a "
        "right-click View more (including extrapolation bands), and export "
        "to SVG, PNG, PDF and CSV."
    ),
    "response": (
        "Puts the polarizability, the magic wavelengths and the optical-tweezer "
        "numbers on one tabbed page. alpha(omega) is summed in the browser from "
        "the stored transition list, so units (a.u., Hz per W/cm^2, uK per kW/cm^2), "
        "wavelength range, trap intensity and cursor wavelength change live; the "
        "contributions table shows which lines make up alpha at the cursor. "
        "Render only: it reads the Polarizability and lifetimes data and runs no "
        "new physics."
    ),
    "spectra": (
        "Builds the spectrum from the lifetimes data: every line a Voigt profile "
        "(Doppler at the gas temperature, natural width from the level lifetimes, "
        "optional instrument and pressure widths) with area pi r_e c f. Tabs: "
        "absorption (cross-section, optical depth or transmission of a vapour cell "
        "whose density follows the vapour pressure, refractive index), optically "
        "thin emission at an excitation temperature, the hyperfine D lines with the "
        "natural isotope mix (Doppler or saturated absorption), the curve of growth, "
        "colour strips and the line list with air and vacuum wavelengths."
    ),
    "stark": (
        "Diagonalises H0 + F z for one m_j in a basis of |n l j m_j> states around the chosen "
        "Rydberg state (every l of n - 4 to n + 4 by default), with fine-structure-resolved energies "
        "from precision quantum defects and radial integrals in the Marinescu model potential. "
        "Each eigenvalue is coloured by its overlap with the chosen state, which shows where it "
        "goes through the avoided crossings with the hydrogenic manifolds. Also gives the "
        "polarisability (scalar and tensor) and the crossings' fields and gaps. With an AC "
        "frequency the field is F_dc + F_ac cos(2 pi f t), solved with Shirley's Floquet "
        "Hamiltonian (photon sidebands, as in ARC); the map is then quasienergy against the "
        "peak amplitude, with the dynamic polarisability alpha(omega). With Ionisation widths the "
        "static map is solved by complex scaling on a radial mesh, which includes the continuum: "
        "every level gets its ionisation width, and the map shows the classical limit -2 sqrt(F). With a "
        "field ramp time the state is carried through the map by the time-dependent Schrodinger equation "
        "(slow ramps in the eigenstates at each field, so a µs ramp takes minutes), "
        "with the Landau-Zener probability of each avoided crossing."
    ),
    "pair": (
        "Diagonalises E1 + E2 + V_dd(R) for two Rydberg atoms over pair states near the chosen "
        "pair (dipole-dipole coupling, any axis angle), split by exchange symmetry, with the "
        "energies and radial integrals of the Stark stage. Each eigenvalue is coloured by its "
        "weight on the chosen pair. C6 comes from second order in the pair's degenerate manifold "
        "(dE = C6/R^6, with its channels and Förster defects), C3 when the two levels are dipole "
        "coupled, and the blockade radius for the Rabi frequency, perturbative and diagonalised. "
        "Mg, Ca, Sr and Ba: LS states (60s 1S0) of the Rydberg stage's series, in zero field."
    ),
    "orbital3d": (
        "Orbital page for the ground state and every level up to Max n: a 3D volume "
        "(or |psi|^2 isosurfaces), a 2D slice through the quantisation axis, the radial "
        "function with core radius, turning points and nodes, a table of <r^k> and core "
        "penetration, and their scaling with n*. Radial functions come from the "
        "model potential for Li-Fr (inner shells included, eigenvalue checked against "
        "the level), hydrogenic functions for one-electron species, and the Coulomb "
        "function at n* otherwise (outside the core only). Angular part: spin-orbit m_j "
        "(spin-summed) or spin-free m_l."
    ),
    "compare": (
        "Builds or updates the cross-element table (D-line wavelengths, lifetimes, "
        "natural and Doppler widths, saturation intensities, recoil) and the Compare "
        "page: two-level laser cooling (scattering rate, 1D molasses force, Doppler "
        "temperature, slower length), ground-state alpha(lambda) with tune-out "
        "wavelengths, homo- and heteronuclear C6 by Casimir-Polder, trends against Z, "
        "and every computed lifetime, alpha(0), C6 and tune-out against precision data. "
        "alpha(lambda), C6 and tune-outs need the Polarizability stage run first."
    ),
}


OUTPUT_FLAGS = ("--output-dir", "--no-plot", "--outname")


# Option sections a stage can ask for with section=..., in display order, before Input / Output.
FLAG_SECTIONS = (("model", "Model"), ("fit", "Fit to NIST"), ("input", "Input"), ("output", "Output"),
                 ("options", "Options"), ("efield", "Fields"), ("ac", "AC field"),
                 ("magnetic", "Magnetic field"), ("ionisation", "Ionisation"), ("ramp", "Field ramp"),
                 ("functionals", "Functionals"), ("soc", "Spin-orbit (SOC)"),
                 ("wscan", "Wavelength scan"), ("acstark", "AC Stark"), ("trap", "Trap"),
                 ("conditions", "Conditions"), ("gas", "Gas"), ("fscan", "Field scan"),
                 ("depop", "Depopulation"), ("rshift", "Rydberg shifts"), ("photoion", "Photoionisation"),
                 ("mixing", "Mixing"), ("nistlines", "NIST lines"), ("orcalines", "ORCA lines"),
                 ("page", "Page"))


def flag_section(spec: dict) -> str:
    """Where an option sits in the options form: the spec's own "section" ("model", "fit"), else
    "input" (files and folders the stage reads), "output" (what it writes and where) or "options"
    (everything else)."""
    if spec.get("section"):
        return spec["section"]
    if spec["name"] in OUTPUT_FLAGS:
        return "output"
    if spec["kind"] in ("path", "pathlist") or spec["name"] == "__elements":
        return "input"
    return "options"


# The file a stage reads when the input field is left blank.
DEFAULT_INPUT_FILES = {
    "--rydberg-file": "{el}_rydberg.json",
    "--transitions-file": "{el}_transitions.json",
    "--lifetimes-file": "{el}_lifetimes.json",
    "--cimbpt-file": "{el}_cimbpt.json",
    "--blackbody-file": "{el}_blackbody.json",
    "--polarizability-file": "{el}_polarizability.json",
    "--orca-file": "{el}.json",
    "--hf-file": "{el}_hf_constants.json",
    "--model-file": "{el}_<model>.json",
    "--soc-file": "none",
    "--magn-csv": "bundled IAEA table",
    "--elec-csv": "bundled IAEA table",
}


def input_hint(spec: dict, species: str) -> str:
    """Grey text for a blank input field: what the stage reads then ("" when unknown)."""
    pattern = DEFAULT_INPUT_FILES.get(spec["name"])
    if pattern is None:
        return ""
    return pattern.format(el=species or '<el>')


def output_hint(stage: dict, species: str) -> str:
    """Grey text for the Save as field: the file the stage writes when no name is given."""
    outputs = stage.get("outputs") or []
    if not outputs:
        return ""
    return outputs[0].format(el=species or '<el>').rsplit('/', 1)[-1]


def stage_argv(stage: dict, species: str, extra_args: list[str]) -> list[str]:
    """``qali --pipeline`` arguments for *stage*: name, positionals, options."""
    return [str(value) for value in (stage["pipeline"], *stage["positional"](species), *extra_args,
                                     *stage.get("always", ()))]


def stage_has_output(stage: dict, workspace: Workspace, species: str) -> bool:
    """True if any of *stage*'s output files exists for *species*."""
    return any(
        workspace.output_path(template.format(el=species)).exists()
        for template in stage["outputs"]
    )


def isotope_prerequisite_issues(root: Path, stage_id: str, element: str, A: int) -> list[tuple[str, str]]:
    """Check that the data an isotope choice needs exists in the output folder *root*. Pure file
    inspection (no physics import). Returns a list of (severity, text); severity is 'error' when
    the stage cannot give a result for that isotope and 'warning' when it runs on approximations."""
    from qali.core.constants import ISOTOPE_MASS_AMU

    issues = []
    data = Path(workspace_data_dir(root))

    def _load(name):
        try:
            with (data / name).open(encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    nd = _load("nuclear_data.json")
    iso = None
    if nd:
        for rec in nd.get("isotopes", []):
            if rec.get("symbol") == element and rec.get("A") == A:
                iso = rec
                break
    if stage_id in ("hyperfine", "feshbach") and nd is not None and iso is None:
        issues.append(("error", f"{element}-{A} is not in nuclear_data.json (no nuclear spin or moments)."))
    if iso is not None and stage_id == "hyperfine" and not iso.get("I"):
        issues.append(("error", f"{element}-{A} has nuclear spin I = 0: no hyperfine structure."))

    if (element, A) not in ISOTOPE_MASS_AMU and stage_id in ("feshbach", "polarizability"):
        issues.append(("warning", f"No precise mass for {element}-{A} in constants.ISOTOPE_MASS_AMU; "
                                  f"the average {element} atomic weight is used (wrong by up to a few %)."))

    if stage_id == "hyperfine":
        raw = _load(f"{element}_hf_constants.json")
        if raw is None:
            issues.append(("error", f"{element}_hf_constants.json is missing: no hyperfine A/B constants for any isotope."))
        else:
            def _iso_of(block):
                m = re.match(rf"\s*{re.escape(element)}-(\d+)", str(block.get("_isotope", "")))
                return int(m.group(1)) if m else None
            main_A = _iso_of(raw)
            have = main_A == A or any(isinstance(v, dict) and k.startswith("_") and _iso_of(v) == A
                                      for k, v in raw.items())
            if main_A is not None and not have:
                ref = next((r for r in (nd or {}).get("isotopes", [])
                            if r.get("symbol") == element and r.get("A") == main_A), None)
                if iso is None or ref is None or not ref.get("g_I"):
                    issues.append(("error", f"No measured {element}-{A} hyperfine constants and no nuclear data to "
                                            f"rescale from {element}-{main_A}."))
                else:
                    extra = "" if ref.get("Q_barn") else " Quadrupole B cannot be rescaled (reference Q = 0) and will be 0."
                    issues.append(("warning", f"No measured {element}-{A} hyperfine constants. A and B will be RESCALED "
                                              f"from {element}-{main_A} (A by g_I, B by Q; hyperfine anomaly ~0.1-1 % "
                                              f"neglected, octupole dropped).{extra}"))

    if stage_id == "feshbach":
        fp = _load(f"{element}_feshbach.json")
        if fp is None:
            issues.append(("error", f"{element}_feshbach.json is missing."))
        else:
            jA = fp.get("isotope_A")
            if jA and int(jA) != A and str(A) not in (fp.get("isotopes") or {}):
                issues.append(("warning", f"{element}_feshbach.json holds a_bg / B0 / Delta for {element}-{jA}. "
                                          f"Resonances are isotope-specific, so those parameters are NOT those of "
                                          f"{element}-{A}; only the mass-dependent quantities change."))
    return issues
