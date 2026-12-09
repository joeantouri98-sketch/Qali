---
title: 'Qali: an integrated computational toolkit for atomic, molecular, and optical (AMO) physics'
tags:
  - Python
  - atomic physics
  - Rydberg atoms
  - quantum defect theory
  - many-body perturbation theory
  - optical clocks
  - laser cooling
  - optical tweezers
authors:
  - name: Youssef Antoury
    orcid: 0009-0009-4665-0029
    affiliation: 1
affiliations:
  - name: "Independent Researcher"
    index: 1
date: 4 December 2026
bibliography: paper.bib
---

**Youssef Antoury**  
Independent Researcher  
[ORCID: 0009-0009-4665-0029](https://orcid.org/0009-0009-4665-0029)

# Summary

`Qali` is a Python toolkit that turns public spectroscopic data and its own
relativistic structure calculations into a cross-checked set of atomic,
molecular, and optical (AMO) physics quantities for the alkali atoms
(Li–Fr), the singly charged alkaline-earth ions (Be⁺–Ba⁺) and the
two-valence atoms Mg, Ca, Sr and Ba, with a desktop interface and
publication figures.

For the alkali atoms, levels and lines from the NIST Atomic Spectra Database
[@NIST_ASD] are joined to a quantum-defect description of each Rydberg series;
electric-dipole selection rules give the transition network, and Einstein A
coefficients and lifetimes use Coulomb [@BatesDamgaard1949] or Numerov radial
integrals where no measured value exists. From this network follow dynamic
polarizabilities, $C_6$ coefficients and magic wavelengths, blackbody
radiation (BBR) shifts and rates [@Itano1982; @Beterov2009; @Beloy2025],
optical-tweezer scattering [@Grimm2000], hyperfine structure with Breit–Rabi
diagrams, and magnetic Feshbach resonances [@Chin2010].

Two structure models make the code independent of line data: a
Dirac–Hartree–Fock core with a fitted core-polarisation potential, and
Brueckner orbitals from the second-order correlation potential
[@Johnson2007], built in a dual-kinetic-balance B-spline basis
[@Shabaev2004], with E1 matrix elements dressed by the core's
random-phase-approximation response and corrected at third order
[@Roberts2023]. For two-valence atoms, configuration interaction of the two
electrons is combined with many-body perturbation theory for the core
(CI+MBPT) [@Dzuba1996]; its levels and dipoles drive the lifetimes,
polarizabilities, BBR shifts and trap parameters, including those of the
$^1S_0$–$^3P_0$ clock transition.

For Rydberg physics, `Qali` computes Stark maps in static, oscillating
(Floquet) [@Shirley1965] and combined electric and magnetic fields, field
ionisation widths by complex scaling, field ramps, and pair potentials,
$C_6$, blockade radii and Förster resonances, following the methods of
ARC [@Sibalic2017]. For Mg, Ca, Sr and Ba these use LS-coupled Rydberg
series with multichannel quantum defect theory for singlet–triplet mixing
and perturbers [@Vaillant2014]. For the odd isotopes, the hyperfine-induced
decay and Zeeman shift of the $^3P_0$ clock state [@Boyd2007] and the
hyperfine structure of the Rydberg series [@Muller2000; @Ding2018] are
computed.

Every stage writes JSON and an interactive HTML page. A figures module
redraws publication figures from saved recipes when a stage's output changes.

# Statement of need

Calculations of level structure, lifetimes, polarizabilities and BBR shifts
are a routine but labour-intensive part of designing cold-atom, Rydberg and
optical-clock experiments. They are often redone by hand for each
experiment: levels copied into spreadsheets, quantum defects fitted
separately, matrix elements estimated, and derived quantities computed in
one-off scripts that are rarely checked against each other.

Open tools cover parts of this chain. ARC [@Sibalic2017; @Robertson2021]
gives validated Rydberg energies, dipole matrix elements, Stark maps and pair
potentials for alkali and divalent atoms, and pairinteraction
[@Weber2017] computes Rydberg pair potentials efficiently. Neither connects Rydberg physics to
NIST-sourced or ab initio oscillator strengths, lifetimes, BBR shifts,
hyperfine structure, clock-state properties, Feshbach resonances and figures
in one place.

`Qali` covers this chain behind one set of conventions (energy zero,
sources and their priority, degeneracy factors, units). An accompanying
derivation reference traces each number to a formula and data source.
Each model is checked against measurements in the test suite. Examples:

- Brueckner-orbital D-line matrix elements of K–Fr agree with precision data to
  0.2 %.
- Sr CI+MBPT gives the clock-state polarisabilities to 0.4 % and the BBR clock
  shift at 300 K to 0.6 %.
- The $^{87}$Sr $^3P_0$ lifetime is 151.1 s, against 151.4(48) s measured
  [@Lu2024].
- $^{87}$Sr Rydberg hyperfine splittings agree with Ding et al. [@Ding2018]
  to 0.3 %.

The toolkit is for AMO experimentalists and students who need trustworthy
numbers for a specific transition or Rydberg state, and for instructors who
want a derived reference tied to runnable code.

# Functionality

Stages are command-line pipelines run through one entry point
(`qali --pipeline <stage> <species>`), and a PySide6 desktop interface
runs the same stages. Each reads and writes plain JSON, so any stage can
be rerun, inspected or replaced:

- **Spectroscopic track:** `rydberg` → `transitions` → `lifetimes` →
  `polarizability`, `blackbody`, `tweezer`, `hyperfine`, `feshbach`.
- **Structure models:** `dhf`, `brueckner` (one valence electron) and
  `cimbpt` (two). The two-electron modes of the downstream stages read
  `cimbpt`'s output.
- **Rydberg tools:** `stark` (static, AC, magnetic, ionisation, ramps) and
  `pair` (pair potentials, $C_6$, Förster maps). `rydberg --isotope A` adds
  odd-isotope hyperfine structure for two-valence atoms.
- **Visualisation:** Grotrian diagrams, spectra, orbital viewers and element
  comparisons, plus the `figure` stage, which redraws Figures-tab recipes as
  PDF, SVG or PNG.

An optional bridge to ORCA adds TD-DFT and spin–orbit calculations for
cross-checking fine structure [@Neese2020]. A `pytest` suite guards the
validated values.

# Acknowledgements

We acknowledge the NIST Atomic Spectra Database, the ARC and ORCA
development teams, and the authors of the measurements and calculations
cited in `REFERENCES.bib`, from which the benchmark values were drawn.

# References
