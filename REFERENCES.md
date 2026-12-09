# References

Bibliographic sources used by **Qali**, an integrated computational toolkit for AMO physics. BibTeX entries live in [`REFERENCES.bib`](REFERENCES.bib); the key in each table is its BibTeX key where the entry has one. When citing Steck / Gehm / Tiecke sheets, include the revision date used.

The references added for release 3.3 (from *Structure models* on) were checked against Crossref: DOI, authors, year, volume and page.

---

## Must cite (by what you use)

| If you use… | Cite at least… |
|-------------|----------------|
| This pipeline / code / regenerated tables | **Antoury_Qali** / **Qali** ([DOI](https://doi.org/10.5281/zenodo.21821148) · [GitHub](https://github.com/joeantouri98-sketch/Qali)) |
| NIST levels / lines / Acc / CompTable lifetimes from ASD | **NIST ASD** |
| Na / Rb / Cs hyperfine constants or Steck validation of D-line / \(I_{\rm sat}\) | **Steck** (steck.us/alkalidata; name the sheet + revision) |
| Li hyperfine (especially \(^6\)Li block) | **Allegrini22** and **Gehm** (*Properties of \(^6\)Li*) |
| K hyperfine | **Tiecke** (*Properties of Potassium*) and **Falke06**; Allegrini for recommended survey |
| Fr hyperfine / Fr spectroscopy | **Allegrini22** and **Sansonetti07**; Simsarian for Fr lifetimes |
| Nuclear spins / moments (`nuclear_data.json`) | **Stone / IAEA** nuclear moments tables |
| Feshbach \(a(B)\) numbers | **Chin10** plus the element-specific papers in the Feshbach section |
| Trap depth / tweezer scattering formulas | **Grimm00** |
| BBR shifts / PI | **Itano82**, **FarleyWing81**, **Beterov09**, **Beloy25** as used |
| `dhf` (DHF + core polarisation) | **Norcross1973**, **Mitroy10**; **Shabaev2004** (basis) |
| `brueckner` | **Johnson2007**, **JohnsonIdreesSapirstein1987**, **Roberts2023**; **Shabaev2004** |
| `cimbpt` and the two-electron modes of Lifetimes, Polarizability, Blackbody, Tweezer | **Dzuba1996**, **Johnson2007** |
| `stark`, `pair` (method) | **Sibalic17**; **Zimmerman1979**; AC: **Shirley1965**; ionisation: **Reinhardt1982**, **Baye2015**; ramps: **Zener1932** |
| Two-electron Rydberg levels (Mg, Ca, Sr, Ba) | the fit sources of the series used (*Two-electron Rydberg series and MQDT* below); MQDT: **Vaillant2014**, **Vaillant2024** |
| ³P₀ clock state (lifetime, Zeeman shift) | **Boyd2007**; the hyperfine constants of the isotope |
| Odd-isotope Rydberg hyperfine structure (`rydberg --isotope`) | **Muller2000**, **Ding2018**; the ion constant (*Ion ground-state hyperfine constants* below) |
| `integrations/arc.py` | **Sibalic17** and **Robertson21** |
| ORCA results | **ORCA** (Neese *et al.*) |

---

## Data sources and standards

| Key | Citation | Used for |
|-----|----------|----------|
| NIST-ASD | NIST Atomic Spectra Database (levels, lines, Acc codes) - [https://physics.nist.gov/asd](https://physics.nist.gov/asd) | `rydberg`, `lifetimes`, `compare_elements`, `f_values/` |
| CODATA2018 | CODATA 2018 / exact SI constants | `constants.py` |
| Steck | D. A. Steck, Alkali D Line Data (Na, \(^{85}\)Rb, \(^{87}\)Rb, Cs); [steck.us/alkalidata](https://steck.us/alkalidata/) | `*_hf_constants.json` (Na/Rb/Cs); CompTable / \(I_{\rm sat}\) validation |
| Gehm | M. E. Gehm, *Properties of \(^6\)Li* (standalone from PhD appendix, 2003); e.g. [NCSU JET copy](https://jet.physics.ncsu.edu/techdocs/pdf/PropertiesOfLi.pdf) | Li-6 hyperfine block in `Li_hf_constants.json` |
| Tiecke | T. G. Tiecke, *Properties of Potassium* (v1.0, 2010; from PhD appendix); [tobiastiecke.nl archive](https://www.tobiastiecke.nl/archive/PotassiumProperties.pdf) | K hyperfine in `K_hf_constants.json` |
| Allegrini22 | M. Allegrini, E. Arimondo, F. Tomassetti, *J. Phys. Chem. Ref. Data* **51**, 043102 (2022) [doi:10.1063/5.0090334](https://doi.org/10.1063/5.0090334) | Recommended alkali hyperfine (Li, K survey, Fr, …) |
| Sansonetti07 | J. E. Sansonetti, *J. Phys. Chem. Ref. Data* **36**, 497 (2007) | Fr spectroscopy / hyperfine |
| StoneIAEA | N. J. Stone (IAEA nuclear moments compilations / updates) | `nuclear_data.json` via `hyperfine.py --build-nuclear-data`; μ_I of the odd two-electron isotopes in `stark_hfs.NUCLEAR_MU` |

---

## Core methods

| Key | Citation | Used for |
|-----|----------|----------|
| Grimm00 | R. Grimm, M. Weidemüller, Yu. B. Ovchinnikov, *Adv. At. Mol. Opt. Phys.* **42**, 95 (2000) | AC Stark / ODT depth; tweezer scattering context |
| Chin10 | C. Chin, R. Grimm, P. Julienne, E. Tiesinga, *Rev. Mod. Phys.* **82**, 1225 (2010) | Feshbach \(a(B)\) form; \(a_{\rm bg}\) tables |
| Itano82 | W. M. Itano, L. L. Lewis, D. J. Wineland, *Phys. Rev. A* **25**, 1233 (1982) | Static BBR Stark field |
| FarleyWing81 | J. W. Farley, W. H. Wing, *Phys. Rev. A* **23**, 2397 (1981) | High-\(n\) asymptotic BBR shift |
| Beterov09 | I. I. Beterov *et al.*, *New J. Phys.* **11**, 013052 (2009) | BBR PI / SFI / mixing rates |
| Beloy2025 | K. Beloy *et al.*, *Phys. Rev. A* **111**, 062819 (2025) [doi:10.1103/m3rh-sdly](https://doi.org/10.1103/m3rh-sdly) (arXiv:2507.00948) | BBR Stark shift of Rydberg levels and its high-\(n\) limit (Sec. II) |
| BatesDamgaard49 | D. R. Bates, A. Damgaard, *Phil. Trans. R. Soc. A* **242**, 101 (1949) | Coulomb / Bates–Damgaard \(f\) fallback |
| Mitroy10 | J. Mitroy, M. S. Safronova, C. W. Clark, *J. Phys. B* **43**, 202001 (2010) | Polarizability / core \(\alpha\) context |
| Armstrong71 | L. Armstrong Jr., *Adv. At. Mol. Phys.* **7**, 149 (1971) | Hyperfine multipole formulas |
| GribakinFlambaum93 | G. F. Gribakin, V. V. Flambaum, *Phys. Rev. A* **48**, 546 (1993) | Mean scattering length \(\bar a\) |

---

## Lifetimes / D-line precision

| Key | Citation | Used for |
|-----|----------|----------|
| Simsarian98 | J. E. Simsarian *et al.*, *Phys. Rev. A* **57**, 2448 (1998) | Fr D-line lifetimes / precision \(f\) |
| Simsarian96 | J. E. Simsarian *et al.*, *Phys. Rev. Lett.* **76**, 3522 (1996) | Fr MOT / isotope context |
| Falke06 | S. Falke *et al.*, *Phys. Rev. A* **74**, 032503 (2006) | K D-line / hyperfine |
| Volz96 | U. Volz, H. Schmoranzer, *Phys. Scr.* **T65**, 48 (1996) | Optional Li/Na/Rb lifetime-\(f\) overlays |

---

## Feshbach resonance parameters (per element)

| Element | Key papers |
|---------|------------|
| \(^6\)Li | Zürn *et al.*, *Phys. Rev. Lett.* **110**, 135301 (2013) [arXiv:1211.1512] |
| \(^{23}\)Na | Inouye *et al.*, *Nature* **392**, 151 (1998); Stenger *et al.*, *Phys. Rev. Lett.* **82**, 2422 & 4569 (1999); Knoop *et al.*, *Phys. Rev. A* **83**, 042704 (2011) |
| \(^{39}\)K | D'Errico *et al.*, *New J. Phys.* **9**, 223 (2007) [arXiv:0705.3036] |
| \(^{87}\)Rb | Marte *et al.*, *Phys. Rev. Lett.* **89**, 283202 (2002) [arXiv:cond-mat/0210651]; Chin *et al.* RMP (2010) Table IV |
| \(^{133}\)Cs | Berninger *et al.*, *Phys. Rev. A* **87**, 032517 (2013) [arXiv:1212.5584]; Chin *et al.* RMP (2010) |

Published a(B) curves: Zürn et al., PRL 110, 135301 (2013), the coupled-channel ⁶Li table; Kraemer et al., Nature 440, 315 (2006), the Cs fit for 0–150 G; Jachymski & Julienne, PRA 88, 052701 (2013), the Cs fits for 490–900 G. Derived quantities: Gribakin & Flambaum, PRA 48, 546 (1993) (ā and the dimer correction); Weber et al., PRL 91, 123201 (2003) (L₃); Rem et al., PRL 110, 163202 (2013) (unitarity limit of L₃).

See `data_json/<El>_feshbach.json` notes for resonance-by-resonance refs.

---

## Structure models: DHF, Brueckner orbitals, RPA, third order (`dhf`, `brueckner`)

| Key | Citation | Used for |
|-----|----------|----------|
| JohnsonIdreesSapirstein1987 | Johnson *et al.*, *Phys. Rev. A* **35**, 3218 (1987) [doi:10.1103/physreva.35.3218](https://doi.org/10.1103/physreva.35.3218) | Σ(2), third-order dipoles |
| Norcross1973 | Norcross, *Phys. Rev. A* **7**, 606 (1973) [doi:10.1103/physreva.7.606](https://doi.org/10.1103/physreva.7.606) | core-polarisation potential |
| Roberts2023 | Roberts *et al.*, *Phys. Rev. A* **107**, 052812 (2023) [doi:10.1103/physreva.107.052812](https://doi.org/10.1103/physreva.107.052812) | third-order E1 (structural radiation, normalisation); Cs DHF+RPA check |
| Shabaev2004 | Shabaev *et al.*, *Phys. Rev. Lett.* **93**, 130405 (2004) [doi:10.1103/physrevlett.93.130405](https://doi.org/10.1103/physrevlett.93.130405) | B-spline / dual kinetic balance basis |
| Ginges2016 | Ginges & Berengut, *Phys. Rev. A* **93**, 052509 (2016) [doi:10.1103/PhysRevA.93.052509](https://doi.org/10.1103/PhysRevA.93.052509) | Cs Sigma(2) correlation energies (check) |
| Kaur2015 | Kaur *et al.*, *Phys. Rev. A* **92**, 031402 (2015) [doi:10.1103/PhysRevA.92.031402](https://doi.org/10.1103/PhysRevA.92.031402) | Mg2+ core polarisability (dhf) |
| Filippin2017 | Filippin *et al.*, *Phys. Rev. A* **97**, 012506 (2018) [doi:10.1103/PhysRevA.97.012506](https://doi.org/10.1103/PhysRevA.97.012506) | Ca2+, Sr2+, Ba2+ core polarisabilities (dhf) |
| Ladjimi2018 | Ladjimi *et al.*, *Mol. Phys.* **116**, 1812 (2018) [doi:10.1080/00268976.2018.1458999](https://doi.org/10.1080/00268976.2018.1458999) | Be2+ core polarisability (dhf) |
| Safronova2016 | Safronova *et al.*, *Phys. Rev. A* **94**, 012505 (2016) [doi:10.1103/physreva.94.012505](https://doi.org/10.1103/physreva.94.012505) | Cs matrix elements (core-polarised dipole check) |

---

## CI+MBPT (`cimbpt`)

| Key | Citation | Used for |
|-----|----------|----------|
| Dzuba1996 | Dzuba *et al.*, *Phys. Rev. A* **54**, 3948 (1996) [doi:10.1103/physreva.54.3948](https://doi.org/10.1103/physreva.54.3948) | CI+MBPT stage |

---

## Alkali Rydberg quantum defects (`physics/rydberg_stark/defects.py`)

| Key | Citation | Used for |
|-----|----------|----------|
| Li2003 | Li *et al.*, *Phys. Rev. A* **67**, 052502 (2003) [doi:10.1103/physreva.67.052502](https://doi.org/10.1103/physreva.67.052502) | Rb s, p, d defects |
| Han2006 | Han *et al.*, *Phys. Rev. A* **74**, 054502 (2006) [doi:10.1103/physreva.74.054502](https://doi.org/10.1103/physreva.74.054502) | Rb f defects |
| Goy1986 | Goy *et al.*, *Phys. Rev. A* **34**, 2889 (1986) [doi:10.1103/physreva.34.2889](https://doi.org/10.1103/physreva.34.2889) | Li s, p defects |
| WeberSansonetti1987 | Weber & Sansonetti, *Phys. Rev. A* **35**, 4650 (1987) [doi:10.1103/physreva.35.4650](https://doi.org/10.1103/physreva.35.4650) | Cs f, g defects |
| Deiglmayr2016 | Deiglmayr *et al.*, *Phys. Rev. A* **93**, 013424 (2016) [doi:10.1103/physreva.93.013424](https://doi.org/10.1103/physreva.93.013424) | Cs s, p, d5/2 defects and ionisation energy |
| LorenzenNiemax1983 | Lorenzen & Niemax, *Phys. Scr.* **27**, 300 (1983) [doi:10.1088/0031-8949/27/4/012](https://doi.org/10.1088/0031-8949/27/4/012) | Li d, f and Na defects (the paper's compilation of every alkali series, l ≤ 3) |
| LorenzenNiemax1984 | Lorenzen & Niemax, *Z. Phys. A* **315**, 127 (1984) [doi:10.1007/bf01419370](https://doi.org/10.1007/bf01419370) | Cs d3/2 defects |
| Sanguinetti2009 | Sanguinetti *et al.*, *J. Phys. B* **42**, 165004 (2009) [doi:10.1088/0953-4075/42/16/165004](https://doi.org/10.1088/0953-4075/42/16/165004) | Rb ionisation energy |
| Peper2019 | Peper *et al.*, *Phys. Rev. A* **100**, 012501 (2019) [doi:10.1103/physreva.100.012501](https://doi.org/10.1103/physreva.100.012501) | K defects and ionisation energy |
| Moore2020 | Moore *et al.*, *Phys. Rev. A* **102**, 062817 (2020) [doi:10.1103/PhysRevA.102.062817](https://doi.org/10.1103/PhysRevA.102.062817) | Rb g-series quantum defects |

---

## Radial functions and quantum defect theory

| Key | Citation | Used for |
|-----|----------|----------|
| Marinescu1994 | Marinescu *et al.*, *Phys. Rev. A* **49**, 982 (1994) [doi:10.1103/physreva.49.982](https://doi.org/10.1103/physreva.49.982) | model potential (radial functions, Stark maps) |
| Seaton1983 | Seaton, *Rep. Prog. Phys.* **46**, 167 (1983) [doi:10.1088/0034-4885/46/2/002](https://doi.org/10.1088/0034-4885/46/2/002) | quantum defect theory |

---

## Stark maps, ionisation, ramps and pair potentials (`stark`, `pair`)

| Key | Citation | Used for |
|-----|----------|----------|
| Shirley1965 | Shirley, *Phys. Rev.* **138**, B979 (1965) [doi:10.1103/physrev.138.b979](https://doi.org/10.1103/physrev.138.b979) | AC Stark maps (Floquet) |
| Zimmerman1979 | Zimmerman *et al.*, *Phys. Rev. A* **20**, 2251 (1979) [doi:10.1103/physreva.20.2251](https://doi.org/10.1103/physreva.20.2251) | Stark-map method |
| Reinhardt1982 | Reinhardt, *Annu. Rev. Phys. Chem.* **33**, 223 (1982) [doi:10.1146/annurev.pc.33.100182.001255](https://doi.org/10.1146/annurev.pc.33.100182.001255) | complex scaling (ionisation widths) |
| Ho1983 | Ho, *Phys. Rep.* **99**, 1 (1983) [doi:10.1016/0370-1573(83)90112-6](https://doi.org/10.1016/0370-1573(83)90112-6) | complex scaling (ionisation widths) |
| Baye2015 | Baye, *Phys. Rep.* **565**, 1 (2015) [doi:10.1016/j.physrep.2014.11.006](https://doi.org/10.1016/j.physrep.2014.11.006) | Lagrange-Laguerre mesh (ionisation) |
| Zener1932 | Zener, *Proc. R. Soc. Lond. A* **137**, 696 (1932) [doi:10.1098/rspa.1932.0165](https://doi.org/10.1098/rspa.1932.0165) | Landau-Zener ramps |
| SnowLundeen2007 | Snow & Lundeen, *Phys. Rev. A* **76**, 052505 (2007) [doi:10.1103/physreva.76.052505](https://doi.org/10.1103/physreva.76.052505) | Ba+ core polarisability (RESIS) |
| SnowLundeen2008 | Snow & Lundeen, *Phys. Rev. A* **77**, 052501 (2008) [doi:10.1103/PhysRevA.77.052501](https://doi.org/10.1103/PhysRevA.77.052501) | Mg+ core polarisability (RESIS) |
| Robicheaux2019 | Robicheaux, *J. Phys. B* **52**, 244001 (2019) [doi:10.1088/1361-6455/ab4c22](https://doi.org/10.1088/1361-6455/ab4c22) | ⁸⁷Sr 5sns F = 9/2 polarisabilities and C₆ (checks of `stark --isotope`, `pair --isotope`) |
| Hummel2024 | Hummel *et al.*, *Phys. Rev. A* **110**, 042821 (2024) [doi:10.1103/physreva.110.042821](https://doi.org/10.1103/physreva.110.042821) | ⁸⁷Sr 5s64s F = 9/2 intrinsic Förster resonance, its B map and field-insensitive point (checks of `pair --isotope` with fields) |

---

## Two-electron Rydberg series and MQDT (`rydberg_two.py`, `mqdt.py`)

| Key | Citation | Used for |
|-----|----------|----------|
| LeeLu1973 | Lee & Lu, *Phys. Rev. A* **8**, 1241 (1973) [doi:10.1103/physreva.8.1241](https://doi.org/10.1103/physreva.8.1241) | Lu-Fano MQDT form |
| Vaillant2012 | Vaillant *et al.*, *J. Phys. B* **45**, 135004 (2012) [doi:10.1088/0953-4075/45/13/135004](https://doi.org/10.1088/0953-4075/45/13/135004) | Ca, Sr defects |
| Vaillant2014 | Vaillant *et al.*, *J. Phys. B* **47**, 155001 (2014) [doi:10.1088/0953-4075/47/15/155001](https://doi.org/10.1088/0953-4075/47/15/155001) | Sr MQDT models |
| Vaillant2024 | Vaillant *et al.*, *J. Phys. B* **57**, 199401 (2024) [doi:10.1088/1361-6455/ad76f0](https://doi.org/10.1088/1361-6455/ad76f0) | Sr MQDT models (addendum) |
| Couturier2019 | Couturier *et al.*, *Phys. Rev. A* **99**, 022503 (2019) [doi:10.1103/physreva.99.022503](https://doi.org/10.1103/physreva.99.022503) | Sr triplet series, E_I |
| Brienza2023 | Brienza *et al.*, *Phys. Rev. A* **108**, 022815 (2023) [doi:10.1103/PhysRevA.108.022815](https://doi.org/10.1103/PhysRevA.108.022815) | Sr singlet S, P, D, F Rydberg–Ritz parameters (microwave, n = 50–73) |
| Amemiya2017 | Amemiya *et al.*, *Spectrochim. Acta B* **136**, 45 (2017) [doi:10.1016/j.sab.2017.08.010](https://doi.org/10.1016/j.sab.2017.08.010) | Mg 3snp ³P₀,₁ (n = 21–51) and 3snf ³F₂,₃ (n = 26–55) term energies (check of the Mg triplet fits) |
| BeigangOC1982 | Beigang *et al.*, *Opt. Commun.* **42**, 19 (1982) [doi:10.1016/0030-4018(82)90082-7](https://doi.org/10.1016/0030-4018(82)90082-7) | Sr 1S0, 1D2 levels |
| BeigangPS1982 | Beigang *et al.*, *Phys. Scr.* **26**, 183 (1982) [doi:10.1088/0031-8949/26/3/007](https://doi.org/10.1088/0031-8949/26/3/007) | Ca 3D3 fit |
| BeigangSchmidt1983 | Beigang & Schmidt, *Phys. Scr.* **27**, 172 (1983) [doi:10.1088/0031-8949/27/3/005](https://doi.org/10.1088/0031-8949/27/3/005) | Sr 3D1/3D3 check |
| BeigangPRA1983 | Beigang *et al.*, *Phys. Rev. A* **27**, 587 (1983) [doi:10.1103/physreva.27.587](https://doi.org/10.1103/physreva.27.587) | Ca 4snd mixing (43Ca hfs) |
| Esherick1977 | Esherick, *Phys. Rev. A* **15**, 1920 (1977) [doi:10.1103/physreva.15.1920](https://doi.org/10.1103/physreva.15.1920) | Sr J = 2 model |
| Armstrong1977 | Armstrong *et al.*, *Phys. Rev. A* **15**, 180 (1977) [doi:10.1103/physreva.15.180](https://doi.org/10.1103/physreva.15.180) | Ca J = 0, 2, 3D1 models |
| Armstrong1979 | Armstrong *et al.*, *J. Opt. Soc. Am.* **69**, 211 (1979) [doi:10.1364/josa.69.000211](https://doi.org/10.1364/josa.69.000211) | Ca 4snp models, Ba |
| Esherick1977OL | Esherick *et al.*, *Opt. Lett.* **1**, 19 (1977) [doi:10.1364/ol.1.000019](https://doi.org/10.1364/ol.1.000019) | Ca 3P0 defect |
| Aymar1978 | Aymar *et al.*, *Phys. Rev. A* **18**, 2173 (1978) [doi:10.1103/physreva.18.2173](https://doi.org/10.1103/physreva.18.2173) | Ba models |
| AymarRobaux1979 | Aymar & Robaux, *J. Phys. B* **12**, 531 (1979) [doi:10.1088/0022-3700/12/4/005](https://doi.org/10.1088/0022-3700/12/4/005) | Ba models |
| AymarCamus1983 | Aymar & Camus, *Phys. Rev. A* **28**, 850 (1983) [doi:10.1103/physreva.28.850](https://doi.org/10.1103/physreva.28.850) | Ba models |
| Post1985 | Post *et al.*, *J. Phys. B* **18**, 187 (1985) [doi:10.1088/0022-3700/18/2/007](https://doi.org/10.1088/0022-3700/18/2/007) | Ba models |
| Gentile1990 | Gentile *et al.*, *Phys. Rev. A* **42**, 440 (1990) [doi:10.1103/physreva.42.440](https://doi.org/10.1103/physreva.42.440) | Ca series |
| Weber1986 | Weber *et al.*, *Phys. Scr.* **34**, 14 (1986) [doi:10.1088/0031-8949/34/1/003](https://doi.org/10.1088/0031-8949/34/1/003) | Ca 4s15d mixing |
| vanLeeuwen1983 | van Leeuwen & Hogervorst, *J. Phys. B* **16**, 3873 (1983) [doi:10.1088/0022-3700/16/21/018](https://doi.org/10.1088/0022-3700/16/21/018) | Ca 4s15d mixing |
| Gudde1993 | Güdde *et al.*, *Phys. Rev. A* **47**, 4725 (1993) [doi:10.1103/physreva.47.4725](https://doi.org/10.1103/physreva.47.4725) | Sr J = 2 refit, 87Sr 1D2 hfs check |
| Rafiq2007 | Rafiq *et al.*, *J. Phys. B* **40**, 3181 (2007) [doi:10.1088/0953-4075/40/15/017](https://doi.org/10.1088/0953-4075/40/15/017) | Mg singlet series |
| Bhatia1990 | Bhatia *et al.*, *J. Phys. B* **23**, 3475 (1990) [doi:10.1088/0953-4075/23/20/012](https://doi.org/10.1088/0953-4075/23/20/012) | Ca 1D2 perturbation near n = 63 |
| Zelener2019 | Zelener *et al.*, *JETP Lett.* **110**, 761 (2019) [doi:10.1134/S0021364019240093](https://doi.org/10.1134/S0021364019240093) | Ca ionisation energy |
| Miyabe2006 | Miyabe *et al.*, *J. Phys. Soc. Jpn.* **75**, 034302 (2006) [doi:10.1143/jpsj.75.034302](https://doi.org/10.1143/jpsj.75.034302) | Ca Rydberg constant |
| Muller2000 | Müller *et al.*, *Eur. Phys. J. D* **12**, 33 (2000) [doi:10.1007/s100530070040](https://doi.org/10.1007/s100530070040) | Ca 3F fits, 43Ca Rydberg hfs |
| Ding2018 | Ding *et al.*, *Phys. Rev. A* **98**, 042505 (2018) [doi:10.1103/physreva.98.042505](https://doi.org/10.1103/physreva.98.042505) | 87Sr Rydberg hfs model and check |

---

## Two-valence hyperfine constants (`<El>_hf_constants.json`, clock state)

| Key | Citation | Used for |
|-----|----------|----------|
| Putlitz1963 | zu Putlitz, *Z. Phys.* **175**, 543 (1963) [doi:10.1007/bf01375346](https://doi.org/10.1007/bf01375346) | 87Sr 5s5p 3P1 A, B |
| HeiderBrink1977 | Heider & Brink, *Phys. Rev. A* **16**, 1371 (1977) [doi:10.1103/physreva.16.1371](https://doi.org/10.1103/physreva.16.1371) | 87Sr 3P2 A, B |
| Grundevik1979 | Grundevik *et al.*, *Phys. Rev. Lett.* **42**, 1528 (1979) [doi:10.1103/physrevlett.42.1528](https://doi.org/10.1103/physrevlett.42.1528) | 43Ca 3P A |
| Grundevik1983 | Grundevik *et al.*, *Z. Phys. A* **311**, 143 (1983) [doi:10.1007/bf01415098](https://doi.org/10.1007/bf01415098) | 87Sr 4d5s 1D2 |
| Arnold1981 | Arnold *et al.*, *Hyperfine Interact.* **9**, 159 (1981) [doi:10.1007/bf01020912](https://doi.org/10.1007/bf01020912) | 43Ca hfs |
| OlssonSalomonson1982 | Olsson & Salomonson, *Z. Phys. A* **307**, 99 (1982) [doi:10.1007/bf01414825](https://doi.org/10.1007/bf01414825) | 43Ca hfs (theory) |
| Nortershauser1998 | Nörtershäuser *et al.*, *Spectrochim. Acta B* **53**, 709 (1998) [doi:10.1016/s0584-8547(98)00108-6](https://doi.org/10.1016/s0584-8547(98)00108-6) | 43Ca 4s4p 1P1, 4s4d 1D2 |
| He2009 | He *et al.*, *Phys. Rev. A* **80**, 024501 (2009) [doi:10.1103/PhysRevA.80.024501](https://doi.org/10.1103/PhysRevA.80.024501) | 25Mg hfs |
| Kjoller2015 | Kjøller *et al.*, *Phys. Rev. A* **91**, 032515 (2015) [doi:10.1103/PhysRevA.91.032515](https://doi.org/10.1103/PhysRevA.91.032515) | 25Mg hfs |
| Lurio1962 | Lurio, *Phys. Rev.* **126**, 1768 (1962) [doi:10.1103/PhysRev.126.1768](https://doi.org/10.1103/PhysRev.126.1768) | 25Mg 3P A |
| vanWijngaarden1995 | van Wijngaarden & Li, *Can. J. Phys.* **73**, 484 (1995) [doi:10.1139/p95-069](https://doi.org/10.1139/p95-069) | 135/137Ba hfs |
| Schmelling1974 | Schmelling, *Phys. Rev. A* **9**, 1097 (1974) [doi:10.1103/physreva.9.1097](https://doi.org/10.1103/physreva.9.1097) | 135/137Ba 3P1 |

---

## Ion ground-state hyperfine constants (odd-isotope Rydberg hfs, `rydberg_hfs.ION_HFS`)

| Key | Citation | Used for |
|-----|----------|----------|
| Brewer2019 | Brewer *et al.*, *Phys. Rev. A* **100**, 013409 (2019) [doi:10.1103/physreva.100.013409](https://doi.org/10.1103/physreva.100.013409) | 25Mg+ ground-state A |
| Arbes1994 | Arbes *et al.*, *Z. Phys. D* **31**, 27 (1994) [doi:10.1007/bf01426573](https://doi.org/10.1007/bf01426573) | 43Ca+ ground-state A |
| Sunaoshi1993 | Sunaoshi *et al.*, *Hyperfine Interact.* **78**, 241 (1993) [doi:10.1007/bf00568145](https://doi.org/10.1007/bf00568145) | 87Sr+ ground-state A |
| Becker1981 | Becker *et al.*, *J. Phys. Colloq.* **42**, C8 (1981) [doi:10.1051/jphyscol:1981841](https://doi.org/10.1051/jphyscol:1981841) | 135/137Ba+ ground-state A |

---

## The ³P₀ clock state (`clock_hfs.py`, Blackbody)

| Key | Citation | Used for |
|-----|----------|----------|
| Boyd2007 | Boyd *et al.*, *Phys. Rev. A* **76**, 022510 (2007) [doi:10.1103/physreva.76.022510](https://doi.org/10.1103/physreva.76.022510) | 3P0 hyperfine quenching, Breit-Wills |
| PorsevDerevianko2004 | Porsev & Derevianko, *Phys. Rev. A* **69**, 042506 (2004) [doi:10.1103/physreva.69.042506](https://doi.org/10.1103/physreva.69.042506) | 3P0 lifetimes (ab initio) |
| Dolde2025 | Dolde *et al.*, *Phys. Rev. A* **112**, 023121 (2025) [doi:10.1103/f6pt-flnt](https://doi.org/10.1103/f6pt-flnt) | 87Sr 3P0 lifetime, BBR quench |
| Dorscher2018 | Dörscher *et al.*, *Phys. Rev. A* **97**, 063419 (2018) [doi:10.1103/physreva.97.063419](https://doi.org/10.1103/physreva.97.063419) | 3D1 -> 3P0 branching, BBR quench |

---

## Benchmark lifetimes (Lifetimes stage, both modes)

| Key | Citation | Used for |
|-----|----------|----------|
| Hansen2008 | Hansen *et al.*, *Phys. Rev. A* **77**, 062502 (2008) [doi:10.1103/PhysRevA.77.062502](https://doi.org/10.1103/PhysRevA.77.062502) | Mg 3P1 lifetime |
| Ciurylo2004 | Ciuryło *et al.*, *Phys. Rev. A* **70**, 062710 (2004) [doi:10.1103/PhysRevA.70.062710](https://doi.org/10.1103/PhysRevA.70.062710) | Ca 3P1 lifetime |
| Yasuda2006 | Yasuda *et al.*, *Phys. Rev. A* **73**, 011403 (2006) [doi:10.1103/PhysRevA.73.011403](https://doi.org/10.1103/PhysRevA.73.011403) | Sr 5s5p 1P1 lifetime |
| Scielzo2006 | Scielzo *et al.*, *Phys. Rev. A* **73**, 010501 (2006) [doi:10.1103/physreva.73.010501](https://doi.org/10.1103/physreva.73.010501) | Ba 3P1 lifetime |
| Puljic2025 | Puljić *et al.*, *Phys. Rev. A* **111**, 032809 (2025) [doi:10.1103/PhysRevA.111.032809](https://doi.org/10.1103/PhysRevA.111.032809) | Sr 5s5p 1P1 lifetime |
| Drozdowski1997 | Drozdowski *et al.*, *Z. Phys. D* **41**, 125 (1997) [doi:10.1007/s004600050300](https://doi.org/10.1007/s004600050300) | Ca, Sr 3P1 lifetimes |

---

## Benchmark polarizabilities, matrix elements and dispersion coefficients

| Key | Citation | Used for |
|-----|----------|----------|
| SafronovaClark2004 | Safronova & Clark, *Phys. Rev. A* **69**, 040501 (2004) [doi:10.1103/physreva.69.040501](https://doi.org/10.1103/physreva.69.040501) | Cs α comparison |
| Grossman2000 | Grossman *et al.*, *Phys. Rev. A* **62**, 062502 (2000) [doi:10.1103/PhysRevA.62.062502](https://doi.org/10.1103/PhysRevA.62.062502) | Fr 7D lifetimes |
| AminiGould2003 | Amini & Gould, *Phys. Rev. Lett.* **91**, 153001 (2003) [doi:10.1103/physrevlett.91.153001](https://doi.org/10.1103/physrevlett.91.153001) | Cs α measurement |
| Ekstrom1995 | Ekstrom *et al.*, *Phys. Rev. A* **51**, 3883 (1995) [doi:10.1103/physreva.51.3883](https://doi.org/10.1103/physreva.51.3883) | Na α measurement |
| Holmgren2010 | Holmgren *et al.*, *Phys. Rev. A* **81**, 053607 (2010) [doi:10.1103/physreva.81.053607](https://doi.org/10.1103/physreva.81.053607) | α measurements |
| Rafac1994 | Rafac *et al.*, *Phys. Rev. A* **50**, R1976 (1994) [doi:10.1103/PhysRevA.50.R1976](https://doi.org/10.1103/PhysRevA.50.R1976) | Cs lifetimes |
| Patterson2015 | Patterson *et al.*, *Phys. Rev. A* **91**, 012506 (2015) [doi:10.1103/physreva.91.012506](https://doi.org/10.1103/physreva.91.012506) | Cs 6P3/2 lifetime |
| Leonard2015 | Leonard *et al.*, *Phys. Rev. A* **92**, 052501 (2015) [doi:10.1103/PhysRevA.92.052501](https://doi.org/10.1103/PhysRevA.92.052501) | Rb tune-out |
| Miffre2006 | Miffre *et al.*, *Eur. Phys. J. D* **38**, 353 (2006) [doi:10.1140/epjd/e2006-00015-5](https://doi.org/10.1140/epjd/e2006-00015-5) | Li α |
| Derevianko2010 | Derevianko *et al.*, *At. Data Nucl. Data Tables* **96**, 323 (2010) [doi:10.1016/j.adt.2009.12.002](https://doi.org/10.1016/j.adt.2009.12.002) | C6 reference table |
| McAlexander1996 | McAlexander *et al.*, *Phys. Rev. A* **54**, R5 (1996) [doi:10.1103/physreva.54.r5](https://doi.org/10.1103/physreva.54.r5) | Li 2P lifetime |
| Derevianko2001 | Derevianko *et al.*, *Phys. Rev. A* **63**, 052704 (2001) [doi:10.1103/physreva.63.052704](https://doi.org/10.1103/physreva.63.052704) | heteronuclear C6 |

---

## Reference dispersion coefficients and constants

| Key | Citation | Used for |
|-----|----------|----------|
| Yan1996 | Yan *et al.*, *Phys. Rev. A* **54**, 2824 (1996) [doi:10.1103/physreva.54.2824](https://doi.org/10.1103/physreva.54.2824) | Li C6 |
| Derevianko1999 | Derevianko *et al.*, *Phys. Rev. Lett.* **82**, 3589 (1999) [doi:10.1103/physrevlett.82.3589](https://doi.org/10.1103/physrevlett.82.3589) | alkali C6 reference values |
| PorsevDerevianko2002 | Porsev & Derevianko, *Phys. Rev. A* **65**, 020701 (2002) [doi:10.1103/PhysRevA.65.020701](https://doi.org/10.1103/PhysRevA.65.020701) | Mg, Ba C6 (calculated) |
| Stein2010 | Stein *et al.*, *Eur. Phys. J. D* **57**, 171 (2010) [doi:10.1140/epjd/e2010-00058-y](https://doi.org/10.1140/epjd/e2010-00058-y) | Sr C6 (measured) |
| Pachomow2017 | Pachomow *et al.*, *Phys. Rev. A* **95**, 043422 (2017) [doi:10.1103/physreva.95.043422](https://doi.org/10.1103/physreva.95.043422) | Ca C6 (measured) |
| Schwerdtfeger2019 | Schwerdtfeger & Nagle, *Mol. Phys.* **117**, 1200 (2019) [doi:10.1080/00268976.2018.1535143](https://doi.org/10.1080/00268976.2018.1535143) | Mg, Ca, Sr, Ba recommended alpha(0) |

---

## Magic wavelengths and trap benchmarks (Tweezer)

| Key | Citation | Used for |
|-----|----------|----------|
| Degenhardt2004 | Degenhardt *et al.*, *Phys. Rev. A* **70**, 023414 (2004) [doi:10.1103/PhysRevA.70.023414](https://doi.org/10.1103/PhysRevA.70.023414) | Ca 1P1 lifetime / tweezer |
| Kulosa2015 | Kulosa *et al.*, *Phys. Rev. Lett.* **115**, 240801 (2015) [doi:10.1103/PhysRevLett.115.240801](https://doi.org/10.1103/PhysRevLett.115.240801) | Mg magic wavelength |
| LeTargat2013 | Le Targat *et al.*, *Nat. Commun.* **4**, 2109 (2013) [doi:10.1038/ncomms3109](https://doi.org/10.1038/ncomms3109) | Sr magic wavelength |

---

## Level and line compilations

| Key | Citation | Used for |
|-----|----------|----------|
| SugarCorliss1979 | Sugar & Corliss, *J. Phys. Chem. Ref. Data* **8**, 865 (1979) [doi:10.1063/1.555609](https://doi.org/10.1063/1.555609) | Ca levels (NIST compilation) |
| SansonettiNave2010 | Sansonetti & Nave, *J. Phys. Chem. Ref. Data* **39**, 033103 (2010) [doi:10.1063/1.3449176](https://doi.org/10.1063/1.3449176) | Sr levels, 5snf series |
| Morton2003 | Morton, *Astrophys. J. Suppl. Ser.* **149**, 205 (2003) [doi:10.1086/377639](https://doi.org/10.1086/377639) | Mg 3s3p 1P1 known lifetime |
| Morton2000 | Morton, *Astrophys. J. Suppl. Ser.* **130**, 403 (2000) [doi:10.1086/317349](https://doi.org/10.1086/317349) | air-vacuum wavelength conversion (Spectrum) |

---

## Laser cooling

| Key | Citation | Used for |
|-----|----------|----------|
| Lett1989 | Lett *et al.*, *J. Opt. Soc. Am. B* **6**, 2084 (1989) [doi:10.1364/josab.6.002084](https://doi.org/10.1364/josab.6.002084) | Doppler / molasses |

---

## Spectrum stage

| Key | Citation | Used for |
|-----|----------|----------|
| DasNatarajan2007 | Das & Natarajan, *Phys. Rev. A* **75**, 052508 (2007) [doi:10.1103/physreva.75.052508](https://doi.org/10.1103/physreva.75.052508) | Li D-line frequencies |
| Alcock1984 | Alcock *et al.*, *Can. Metall. Q.* **23**, 309 (1984) [doi:10.1179/cmq.1984.23.3.309](https://doi.org/10.1179/cmq.1984.23.3.309) | vapour pressure |

---

## Feshbach resonances: further sources

| Key | Citation | Used for |
|-----|----------|----------|
| Lange2009 | Lange *et al.*, *Phys. Rev. A* **79**, 013622 (2009) [doi:10.1103/physreva.79.013622](https://doi.org/10.1103/physreva.79.013622) | Cs scattering length |
| Rem2013 | Rem *et al.*, *Phys. Rev. Lett.* **110**, 163202 (2013) [doi:10.1103/physrevlett.110.163202](https://doi.org/10.1103/physrevlett.110.163202) | three-body loss |
| JachymskiJulienne2013 | Jachymski & Julienne, *Phys. Rev. A* **88**, 052701 (2013) [doi:10.1103/physreva.88.052701](https://doi.org/10.1103/physreva.88.052701) | overlapping resonances |
| Weber2003 | Weber *et al.*, *Phys. Rev. Lett.* **91**, 123201 (2003) [doi:10.1103/physrevlett.91.123201](https://doi.org/10.1103/physrevlett.91.123201) | three-body loss L3 |
| Kraemer2006 | Kraemer *et al.*, *Nature* **440**, 315 (2006) [doi:10.1038/nature04626](https://doi.org/10.1038/nature04626) | Cs a(B) |
| Hazlett2012 | Hazlett *et al.*, *Phys. Rev. Lett.* **108**, 045304 (2012) [doi:10.1103/physrevlett.108.045304](https://doi.org/10.1103/physrevlett.108.045304) | Li a(B) |
| Blackley2013 | Blackley *et al.*, *Phys. Rev. A* **87**, 033611 (2013) [doi:10.1103/physreva.87.033611](https://doi.org/10.1103/physreva.87.033611) | 85Rb a(B) |
| Erhard2004 | Erhard *et al.*, *Phys. Rev. A* **69**, 032705 (2004) [doi:10.1103/physreva.69.032705](https://doi.org/10.1103/physreva.69.032705) | 87Rb resonance |

---

## Books and preprints (release 3.3)

| Key | Citation | Used for |
|-----|----------|----------|
| Johnson2007 | W. R. Johnson, *Atomic Structure Theory: Lectures on Atomic Physics* (Springer, 2007) | angular algebra, two-particle states, RPA (`atomic_structure/`) |
| Lu2024 | X.-T. Lu *et al.*, arXiv:2401.11173 (2024) | measured ⁸⁷Sr ³P₀ lifetime (clock-state check) |

---

## ARC (`integrations/arc.py`; the methods of the Stark and pair stages)

| Key | Citation | Used for |
|-----|----------|----------|
| Sibalic17 | N. Šibalić *et al.*, *Comput. Phys. Commun.* **220**, 319 (2017) | ARC alkali Rydberg library; Stark maps, pair potentials, Förster maps, Floquet (methods followed) |
| Robertson21 | E. J. Robertson *et al.*, *Comput. Phys. Commun.* **261**, 107814 (2021) | ARC 3.0 divalent / extensions |

License: BSD-3-Clause. Install separately with `uv sync --extra arc`.

---

## Software / tools (non-paper)

- **ORCA** quantum chemistry package (Neese *et al.*) - TD-DFT / CASSCF–NEVPT2+SOC jobs via the `runorca` pipeline
- **NIST ASD** exports under `NIST Levels/` and `f_values/`
- **Plotly** - interactive HTML plots
