"""
Regenerate every pipeline output for the alkalis in the README order, one command, same arguments each time.

    python tools/regenerate_all.py                 # Li Na K Rb Cs Fr, all stages
    python tools/regenerate_all.py Li Na           # subset
    python tools/regenerate_all.py --dry-run       # print the commands only
    python tools/regenerate_all.py --skip-blackbody
    python tools/regenerate_all.py --refresh-bundled   # update the example data shipped in src/qali/resources
    python tools/regenerate_all.py --refresh-bundled --extras --two-valence --jobs 2   # everything (hours)
    python tools/regenerate_all.py --refresh-bundled --no-alkali-chain --extras --two-valence --jobs 2
                                                  # only the extra stages, added to the bundle as it is

Stages per element: rydberg (n-max 50) -> transitions -> lifetimes; then the batch stages
polarizability --all, blackbody --all --field 100, tweezer --all, hyperfine --all, feshbach --all,
compare_elements; then the pages of each element (plotinteractive, orbital3d, spectra, polarizability_page).
With the default element list it also makes the Na+ pages (from the bundled Na_c1 data) and the Rb 30s Stark
example (--skip-stark leaves it out; it takes about 15 min). Each is `qali --pipeline <stage>` writing into the
output folder (QALI_PROJECT_ROOT, else the per-user data folder). ORCA overlays (runorca) are NOT run: existing data/<El>.json / *_soc.json are used.
Blackbody needs --field 100 (without it the SFI anchors are 0).

--extras adds, for each alkali: dhf, brueckner (about 15 min each), the 30s1/2 Stark map with ionisation and the
60s pair potential. --two-valence adds Mg, Ca, Sr, Ba: cimbpt (up to an hour each), rydberg, lifetimes,
polarizability, blackbody, tweezer, the 30s 1S0 Stark map, the pair potential and the polarizability page
(the Grotrian diagram has no two-electron mode yet).
--no-alkali-chain leaves out the standard alkali stages, so the extras can be added to a bundle that is current.
--jobs N runs up to N elements' chains at once (the batch stages of the alkali chain still run one by one).
Solver caches (*_cache.npz) are never copied into the bundle.

--refresh-bundled is the safe way to update the bundled example data: it runs everything in a fresh
temporary folder seeded from the bundle (so neither old input copies in your own output folder nor your
Preferences edits leak in), then copies back only what the stages wrote. Input files (constants, Feshbach
parameters, NIST tables) are never copied back. Nothing is copied if any stage fails. Never copy your own
output folder over src/qali/resources/data_json by hand: it holds older copies of the input files.
"""
import argparse
import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from qali.core.workspace import SEEDED_FILE

ELEMENTS = ['Li', 'Na', 'K', 'Rb', 'Cs', 'Fr']
TWO_VALENCE = ['Mg', 'Ca', 'Sr', 'Ba']
ION_EXAMPLE = 'Na_c1'           # bundled Na+ data (ORCA): only its pages are made here
STARK_EXAMPLE = ['stark', 'Rb', '--state', '30s1/2', '--ionisation', '--points', '60']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('elements', nargs='*', default=ELEMENTS)
    ap.add_argument('--n-max', default='50')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-blackbody', action='store_true')
    ap.add_argument('--skip-stark', action='store_true', help='leave out the Rb 30s Stark example')
    ap.add_argument('--refresh-bundled', action='store_true',
                    help='run in a fresh temporary folder and copy the outputs into the bundled resources')
    ap.add_argument('--extras', action='store_true',
                    help='add DHF, Brueckner, the 30s Stark map and the pair potential for each alkali')
    ap.add_argument('--two-valence', action='store_true', help='add Mg, Ca, Sr, Ba (CI+MBPT and the stages on it)')
    ap.add_argument('--no-alkali-chain', action='store_true',
                    help='leave out the standard alkali stages (use with --extras or --two-valence)')
    ap.add_argument('--jobs', type=int, default=1, help='elements run at once (default 1)')
    a = ap.parse_args()
    if a.refresh_bundled and a.dry_run:
        ap.error('--refresh-bundled and --dry-run do not go together')
    qali = [sys.executable, '-m', 'qali', '--pipeline']
    # child scripts print Greek letters (mu_I, alpha, ...): when stdout is redirected, Windows Python falls back to
    # cp1252 and crashes with UnicodeEncodeError, so force UTF-8 for them
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    scratch, before = None, {}
    if a.refresh_bundled:
        scratch, before = _fresh_folder()
        env['QALI_PROJECT_ROOT'] = str(scratch)
        print(f'Running in a fresh folder: {scratch}', flush=True)
    alkalis = [el for el in a.elements if el in ELEMENTS or el not in TWO_VALENCE]
    chains = [] if a.no_alkali_chain else [[[*qali, 'rydberg', el, '--n-max', a.n_max], [*qali, 'transitions', el],
                                            [*qali, 'lifetimes', el]] for el in alkalis]
    extra = []
    if a.two_valence:                       # first: the CI+MBPT chains are the longest
        extra += [[[*qali, 'cimbpt', el], [*qali, 'rydberg', el], [*qali, 'lifetimes', el],
                   [*qali, 'polarizability', el], [*qali, 'blackbody', el], [*qali, 'tweezer', el],
                   [*qali, 'stark', el, '--state', '30s 1S0', '--ionisation', '--points', '60'], [*qali, 'pair', el],
                   [*qali, 'polarizability_page', el]] for el in TWO_VALENCE[::-1]]
    if a.extras:
        extra += [[[*qali, 'dhf', el], [*qali, 'brueckner', el], [*qali, 'pair', el],
                   [*qali, 'stark', el, '--state', '30s1/2', '--ionisation', '--points', '60']]
                  for el in alkalis if el != 'Rb'] + [[[*qali, 'dhf', 'Rb'], [*qali, 'brueckner', 'Rb'],
                                                       [*qali, 'pair', 'Rb'], [*qali, *STARK_EXAMPLE]]] * ('Rb' in alkalis)
    batch = [] if a.no_alkali_chain else [[*qali, 'polarizability', '--all']]
    if not a.no_alkali_chain:
        if not a.skip_blackbody:
            batch.append([*qali, 'blackbody', '--all', '--field', '100'])
        batch += [[*qali, 'tweezer', '--all'], [*qali, 'hyperfine', '--all'], [*qali, 'feshbach', '--all'],
                  [*qali, 'compare_elements']]
        for el in alkalis:                  # the pages; spectra reads hyperfine, polarizability_page polarizability
            batch += [[*qali, 'plotinteractive', el], [*qali, 'orbital3d', el], [*qali, 'spectra', el],
                      [*qali, 'polarizability_page', el]]
        if alkalis == ELEMENTS:
            batch += [[*qali, stage, ION_EXAMPLE] for stage in ('plotinteractive', 'orbital3d', 'spectra')]
            if not a.skip_stark and not a.extras:
                batch.append([*qali, *STARK_EXAMPLE])
    failed: list[str] = []
    jobs = 1 if a.dry_run else max(1, a.jobs)

    def run(c):
        if a.dry_run:
            print('>>', ' '.join(c[4:]), flush=True)
            return True
        t0 = time.time()
        r = subprocess.run(c, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                           encoding='utf-8', errors='replace', env=env)
        print(f'   {" ".join(c[4:])}: {"ok" if r.returncode == 0 else "FAILED"} ({time.time() - t0:.0f} s)', flush=True)
        if r.returncode:
            failed.append(' '.join(c[4:]))
            print(r.stderr[-800:], flush=True)
        return r.returncode == 0

    def run_chain(chain):
        for c in chain:                     # a chain stops at its first failure: the later stages read it
            if not run(c):
                return

    # the alkali chains, then their batch stages, then the extra chains (each element's chain on its own)
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(run_chain, chains))
    for c in batch:
        run(c)
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(run_chain, extra))
    print('\nFAILED: ' + ('; '.join(failed) if failed else 'none'))
    if scratch is not None:
        if failed:
            print(f'Bundled data left unchanged because a stage failed; the run is in {scratch}')
        else:
            _copy_back(scratch, before)
            shutil.rmtree(scratch, ignore_errors=True)
    sys.exit(1 if failed else 0)


def _bundle():
    from qali.core.paths import resource_root
    return resource_root()


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fresh_folder():
    """A temporary output folder holding a copy of the bundled inputs, and their digests."""
    scratch = Path(tempfile.mkdtemp(prefix='qali_regen_'))
    data = scratch / 'data'
    shutil.copytree(_bundle() / 'data_json', data)
    return scratch, {p.relative_to(data): _digest(p) for p in data.rglob('*') if p.is_file()}


def _copy_back(scratch, before):
    """Copy what the stages wrote (new or changed files) into the bundled data_json and plots."""
    bundle, copied = _bundle(), 0
    data = scratch / 'data'
    for path in sorted(data.rglob('*')):
        rel = path.relative_to(data)
        if rel.name == SEEDED_FILE or rel.name.endswith('_cache.npz'):  # the workspace's record; solver caches
            continue
        if path.is_file() and before.get(rel) != _digest(path):
            target = bundle / 'data_json' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    plots = scratch / 'plots'
    for path in sorted(plots.rglob('*')) if plots.is_dir() else []:
        if path.is_file():
            target = bundle / 'plots' / path.relative_to(plots)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    print(f'Copied {copied} output files into {bundle}. Input files were left as they are.')


if __name__ == '__main__':
    main()
