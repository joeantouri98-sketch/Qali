<p align="center"><img src="Qali.png" alt="Qali" width="180"></p>
<img width="1920" height="1039" alt="Screenshot 2026-11-18 125149" src="https://github.com/user-attachments/assets/0c4f4c18-8e5b-4f3d-a22f-f214635dd17d" />

# Qali

Qali is a free desktop app and Python toolkit for calculating and exploring the properties of alkali atoms (lithium to francium) and of the two-valence atoms magnesium, calcium, strontium and barium.

Qali was called **LiNaK** until November 2026. Everything made with LiNaK keeps working: the `linak` and `linak-gui` commands, `import linak`, the `LINAK_PROJECT_ROOT` and `LINAK_SETTINGS_FILE` variables, your saved settings, and existing `LiNaK` data folders and `.linak` output folders.

Pick an atom, run the calculations you need, and browse the results as interactive plots. No programming is required.

## What you can calculate

- Energy levels and Rydberg series
- Transitions, oscillator strengths and lifetimes
- Polarizability, C6 coefficients and magic wavelengths
- Blackbody radiation shifts
- Optical tweezer properties
- Extrapolated ns→np oscillator strengths for high Rydberg levels (including Fr)
- Hyperfine structure and Zeeman diagrams
- Feshbach resonances: a(B) from published tables and fits, collisions and loss, dimer energies, thresholds
- Publication figures (PDF, SVG, EPS, PNG, TIFF) with matplotlib: Grotrian diagrams, quantum defects, scaling laws, theory vs experiment, α(λ), line-by-line α₀ and C₆ (contributions, convergence, uncertainty budget), decay branching, df/dε across the ionization limit, blackbody shifts and rates, Breit–Rabi diagrams, Feshbach a(B), radial wavefunctions, and plots of any table in your results
- Grotrian diagrams, absorption and emission spectra (vapour cells, hyperfine D lines, saturated absorption), orbital pages (3D, slices, model-potential radial functions, ⟨r⟩ and core penetration) and element comparisons

Reference data from the NIST Atomic Spectra Database is included. You can also add results from the [ORCA](https://www.faccts.de/orca/) quantum chemistry program if you have it installed.

## What is supported

| Species | Support |
|---|---|
| Li, Na, K, Rb, Cs, Fr | Full set of calculations. Fr has no Feshbach data. |
| Ions such as Na⁺ (written `Na_c1`) | Levels, transitions, lifetimes, plots and ORCA |
| Fe and Cr | Levels, transitions, lifetimes, plots and ORCA |
| Mg, Ca, Sr, Ba | Two-electron CI+MBPT levels, E1 lines and clock polarisabilities; lifetimes and branching (Lifetimes), α(ω), C6, magic and tune-out wavelengths, tensor α₂ (Polarizability), BBR shifts and rates (Blackbody), tweezer scattering and heating (Optical tweezer) in their two-electron mode; hyperfine and Zeeman structure of ²⁵Mg, ⁴³Ca, ⁸⁷Sr, ¹³⁵/¹³⁷Ba; hyperfine-induced ³P₀ clock lifetime (Lifetimes, Blackbody); LS Rydberg series of all four (Sr, Ca and Ba with MQDT singlet–triplet mixing and perturbers), Stark and Stark–Zeeman maps with field-ionisation widths, and pair potentials (C6, blockade, Förster maps); Figures: level diagram, cascade, BBR clock shifts and rates |
| Other atoms such as Al | Set the species and import its NIST levels and lines in the dialog that opens. The stages that then work are listed there. |

Example results for Li, Na, K, Rb, Cs, Fr and Na⁺ are included, so you can explore the app straight away.

## Install

### The easy way: the launcher

Download the launcher for your computer from the [latest release](https://github.com/joeantouri98-sketch/Qali/releases/latest):

| Computer | Download | Then |
|----------|----------|------|
| Windows | [Qali.exe](https://github.com/joeantouri98-sketch/Qali/releases/latest/download/Qali.exe) ([Arm](https://github.com/joeantouri98-sketch/Qali/releases/latest/download/Qali-arm64.exe)) | Double-click it. |
| macOS | [Qali-macOS.zip](https://github.com/joeantouri98-sketch/Qali/releases/latest/download/Qali-macOS.zip) | Unzip, move Qali.app into Applications, and the first time right-click it and choose Open. |
| Linux | [qali-linux-x86_64](https://github.com/joeantouri98-sketch/Qali/releases/latest/download/qali-linux-x86_64) ([aarch64](https://github.com/joeantouri98-sketch/Qali/releases/latest/download/qali-linux-aarch64)) | `chmod +x qali-linux-x86_64`, run it, and `./qali-linux-x86_64 --install` adds Qali to your applications menu. |

The first start sets everything up (Python and Qali's packages, about 600 MB) and shows its progress; later starts open the Control Panel at once. Help > Check for updates tells you when a newer release is out. The launcher is not signed, so Windows asks once ("More info", then "Run anyway"). More in [packaging/launcher/README.md](packaging/launcher/README.md).

### From the source

You need [Python](https://www.python.org/downloads/) 3.12, 3.13 or 3.14, [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/joeantouri98-sketch/Qali.git
cd Qali
uv sync
```

Then start the app from the `Qali` folder:

```bash
uv run qali-gui
```

The first start copies the example data into your output folder (about 340 MB), so the lists may take a moment to fill.

If you prefer not to use uv, you can run `python -m pip install .` inside a virtual environment and then start the app with `qali-gui`.

## Using the app

1. Click a species at the top left, or type one such as `K` or `Na_c1` and press Enter.
2. Choose a stage from the **Pipeline** list. A filled dot means that stage already has results.
3. Adjust its settings in the **Options** tab on the right.
4. Press **Run stage** or F5, and follow the progress in the **Console**.
5. Open your results from the **Plots** and **Data** tabs. They appear in the **Viewer**.
6. Open the **Overview** tab for a summary of everything calculated for that species.

Work through the Pipeline list from top to bottom, because later stages use the results of earlier ones. The ORCA stages at the top are optional. Most stages finish within a few minutes, but ORCA calculations can take hours.

### Handy features

- **Themes:** choose Dark, Light, Qali or Follow system under **View > Theme** (or in **Edit > Preferences**).
- **Icon colours:** each species has its own colour on its icons. Change it under right-click > **Properties...** > **Icon colour**.
- **More room for plots:** drag a side panel or the Console panel to the window edge to collapse it, or use the shortcuts below.
- **Move the Console panel:** drag its tab bar or press its ⇅ button to place it above or below the viewer.
- **Plot windows:** the ↗ button beside a panel's tabs opens its plot in a window of its own. Each press opens another, so you can keep several side by side.
- **Whole-view zoom:** Ctrl + wheel (or Ctrl + = / − / 0) magnifies the whole plot in the viewer, the Figures tab and plot windows.
- **Delete a species:** right-click it and choose whether to remove it from the list only or delete its data as well. Deleted files go to the Recycle Bin. Type the name again to bring the species back.
- **Figures:** the **Figures** tab draws publication figures from your results. Pick a figure, a species and a journal size (APS, Nature, thesis, slides or custom), then **Export...** a PDF, SVG, EPS, PNG or TIFF. **Script...** writes a Python script that redraws the figure, **Data...** saves the plotted numbers as CSV, and **Save...** keeps a recipe (`.qfig`) that you can redraw from the command line. For a Grotrian diagram, **Levels and lines...** chooses the levels and then the lines between them. **Input** picks which result each figure reads: the usual output, a run you saved under a name with **Save as**, or any other file of that stage (from another output folder, say). On the figure, the mouse wheel zooms (Shift: x only, Alt: y only), dragging pans, right-dragging zooms to a box and a double-click returns to the full view; the view you leave is what you export. The plot builder plots any table in your results or in any JSON file; x, y and filters can be expressions such as `log10(lifetime_ns)` or `(n > 20) & (n < 40)`, a lower panel can show each series against the first, and a series can go on a right-hand axis or in an inset, or be drawn as a heat map or contours of a z column; an axis can be broken to leave out a range. **Edit > Preferences > Plots** sets the size, style and export format new figures start with. Text in LaTeX needs a LaTeX installation with `dvipng` and the cm-super fonts.
- **Edit data:** create or open JSON and CSV datasets from the **Edit** menu.
- **File properties and versions:** right-click a file in the Plots, Data or Shared list and choose **Properties...** for its dates, size and the Qali version and stage that made it. ⚠ marks an output that is out of date (its stage has changed, or an input stage was rerun since); the tooltip says why.
- **Tests:** **Run > Tests** runs the suite on all cores (**Parallel**, needs `uv sync --group dev`) and can leave out the slow ab initio tests (**Skip slow**; `pytest -m "not slow"`).
- **Search:** press Ctrl+F in the viewer or the data editor to find text.
- **Built-in tables:** **Edit > Preferences > Tables and variables** shows the constants and data files that ship with Qali, with units, and lets you change them and add rows (a new lifetime, a new element). Tick **Override** on a known lifetime to use it instead of the computed one. **Published matrix elements** shows each published |D| next to NIST's and chooses, per line, which one Polarizability and Lifetimes use (published by default); you can add lines of your own. Your changes are saved in the `tables/` folder of your output folder, and Restore Defaults brings the originals back.
- **Species properties:** right-click a species and choose **Properties...** to see, edit or add the built-in values and data files for that element. **Set up missing data...** there opens the same dialog that appears when you set a species Qali has no data for.
- **Extrapolation:** **Edit > Preferences > Extrapolator** sets the model used for ns→np oscillator strengths. Ground ns→np lines with no measured value take this calibrated model in every stage; **Use** in a stage's Extrapolation... replaces it with the fit to the measured lines.
- **Run the tests:** **Run > Tests...** runs all, selected or failed tests with progress.
- **Help:** the **Help** menu explains every stage and option.

| Shortcut | Action |
|---|---|
| F5 | Run the selected stage |
| Shift+F5 | Stop the running stage |
| Ctrl+B | Show or hide the Pipeline panel |
| Ctrl+\ | Show or hide the Options panel |
| Ctrl+\` | Show or hide the Console panel |
| Ctrl+Shift+\` | Move the Console panel above or below the viewer |
| Ctrl+F | Find in the viewer or data editor (F3 / Shift+F3 for next / previous) |

## Where your results are saved

By default, Qali saves everything in your user data folder:

| System | Folder |
|---|---|
| Windows | `%LOCALAPPDATA%\Qali` |
| macOS | `~/Library/Application Support/Qali` |
| Linux | `~/.local/share/Qali` |

To save somewhere else, use **File > Open output folder...** Qali remembers your choice. **File > Use default output folder** switches back.

Inside the output folder:

| Folder | Contents |
|---|---|
| `data/` | Results as JSON files |
| `plots/` | Interactive HTML plots, which also open in any web browser |
| `orca_outputs/` | Raw ORCA runs |
| `tables/` | Your edits to the built-in tables (only if you make any) |

If you choose the Qali source folder itself, results go into a hidden `.qali` folder inside it.

## Optional: ORCA

ORCA is a separate program that you install yourself. Qali works without it, but it is needed for the ORCA stages. It finds ORCA in either of these ways:

- the ORCA folder is on your system `PATH`
- the `ORCA_EXE` environment variable holds the full path to the ORCA program

Restart the app after changing either one. Heavy elements such as Fr also need an extra package:

```bash
uv sync --extra basis
```

## Running the tests

From the `Qali` folder:

```bash
uv sync --group dev
uv run pytest
```

Or use **Run > Tests...** in the app.

## Using the command line

Everything in the app is also available from the terminal. Start each command from the `Qali` folder:

```bash
uv run qali --pipeline rydberg Na --n-max 50
uv run qali --pipeline transitions Na
uv run qali --pipeline lifetimes Na
uv run qali --pipeline cimbpt Sr && uv run qali --pipeline lifetimes Sr   # two valence electrons
uv run qali --pipeline polarizability Na
uv run qali --pipeline blackbody Na --T 300
uv run qali --pipeline tweezer Na --wl 1064 --intensity 50 --waist 1
uv run qali --pipeline hyperfine Na
uv run qali --pipeline feshbach Na
uv run qali --pipeline plotinteractive Na --plots 1
uv run qali --pipeline compare_elements          # table JSON + plots/comparison.html
uv run qali --pipeline scattering_rate --element Na --line D2   # same page, Laser cooling tab
uv run qali --pipeline figure Rb_grotrian.qfig --out Rb_grotrian.pdf   # redraw a recipe saved in the Figures tab
uv run qali --pipeline figure Na_tau.qfig --input lifetimes=hot         # ... from a run saved as "hot"
```

To see every option for a stage:

```bash
uv run qali --pipeline rydberg --help
```

All stage names:

`runorca`, `orca_to_json`, `dhf`, `brueckner`, `cimbpt`, `rydberg`, `transitions`, `lifetimes`, `polarizability`, `tweezer`, `blackbody`, `hyperfine`, `feshbach`, `plotinteractive`, `polarizability_page`, `spectra`, `orbital3d`, `compare_elements`, `scattering_rate`, `figure`

ORCA examples:

```bash
uv run qali --pipeline runorca Na
uv run qali --pipeline runorca Na --mode soc --soc-recipe nevpt2
```

To set the output folder for one command on macOS or Linux, use `QALI_PROJECT_ROOT`:

```bash
QALI_PROJECT_ROOT=/path/to/folder uv run qali --pipeline rydberg Na
```

## Good to know

- Energies in the Rydberg results are measured from the ionization limit, so that limit is 0 and the ground state is negative.
- Do not edit generated JSON files by hand. Run the stage again instead.
- The optional [ARC](https://arc-alkali-rydberg-calculator.readthedocs.io/) bridge exports energy levels only and never overwrites your NIST results. Install it with `uv sync --extra arc`, then run `uv run python -m qali.integrations.arc Na --n-max 50`.

## Troubleshooting

| Problem | What to try |
|---|---|
| The ORCA stage says ORCA was not found | Check the [ORCA section](#optional-orca), then restart the app. |
| A species or result is missing | Check **Output folder** in the status bar. Qali reads only the current folder. |
| Overview says data is unavailable | Run the missing stage. Overview shows saved results and does not calculate anything. |
| A stage reports missing data | Run the earlier stages first. |

If that does not help, please [open an issue](https://github.com/joeantouri98-sketch/Qali/issues) with the species, what you ran and the full error message.

## Learn more

- [Pipeline Overview](src/qali/resources/HTMLs/Pipeline%20Overview.html): the physics, derivations and all command-line options
- [References](REFERENCES.md): data sources and which papers to cite
- [Architecture](ARCHITECTURE.md): how the code is organised
- [Contributing](CONTRIBUTING.md): reporting bugs, making changes and building the app

## Citing Qali

If you use Qali in a paper or thesis, please cite:

Youssef Antoury, *Qali: an integrated computational toolkit for AMO physics* (2026). DOI: [10.5281/zenodo.21821148](https://doi.org/10.5281/zenodo.21821148)

Please also cite the sources of any numbers you quote, such as NIST ASD. [REFERENCES.md](REFERENCES.md) lists what to cite, and [REFERENCES.bib](REFERENCES.bib) has the BibTeX entries. If you report ORCA or ARC results, cite those programs too.

## License

Qali is released under the [GNU General Public License v3.0 or later](LICENSE) (GPL-3.0-or-later). Plotly.js, bundled for the offline plots, is MIT-licensed. ARC (BSD-3-Clause) is an optional dependency. ORCA is separate software with its own license.

## Contact

Youssef Antoury: [Joeantouri98@gmail.com](mailto:Joeantouri98@gmail.com)

