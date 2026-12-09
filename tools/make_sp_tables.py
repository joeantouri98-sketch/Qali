"""Build the packaged s <-> p dipole tables of the heavy alkalis (physics/extrapolation/sp_model.py).

    python tools/make_sp_tables.py [Rb Cs Fr]

Writes src/qali/resources/extrapolation/tables/sp_table_<El>.json. Rebuild after changing the model settings
of a species in extrapolation/model_params.json (a table carries their hash and is ignored once stale) or its
Rydberg data. A few minutes per species.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qali.physics.extrapolation.sp_model import SP_SPECIES, build_sp_table  # noqa: E402

OUT = ROOT / "src" / "qali" / "resources" / "extrapolation" / "tables"


def main(argv: list[str]) -> int:
    for el in argv or list(SP_SPECIES):
        t0 = time.time()
        table = build_sp_table(el, OUT)
        print(f"{el}: {len(table['rows'])} pairs, lam {table['lam']}, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
