"""Stark maps of Sr and Ca Rydberg states in an LS basis (S a spectator), checked against ARC."""
from __future__ import annotations

import json

import pytest

from qali.core import species_data as sd
from qali.core.paths import reference_path
from qali.physics.rydberg_stark import stark_two as T
from qali.physics.rydberg_stark.stark import angular_z, polarizability
from qali.physics.rydberg_two import TwoElectronSeries
from qali.pipelines.cimbpt import neutral_levels


@pytest.fixture(scope="module")
def sr():
    return TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels"))))


def test_ls_angular_factors():
    # S = 1/2: the alkali factors up to a phase of each state (the order the spin is coupled in)
    for l, lp, j2, jp2, m2 in [(0, 1, 1, 3, 1), (1, 2, 3, 5, -3), (2, 1, 3, 1, 1), (2, 3, 5, 7, 5)]:
        assert abs(T.angular_z_ls(l, 1, j2, lp, jp2, m2)) == pytest.approx(abs(angular_z(l, j2, lp, jp2, m2)))
    # S = 1: z is Hermitian between LS states
    for L, Lp, J, Jp, M in [(0, 1, 1, 2, 1), (1, 2, 1, 3, 0), (2, 3, 2, 2, -1)]:
        assert T.angular_z_ls(L, 2, 2 * J, Lp, 2 * Jp, 2 * M) == pytest.approx(T.angular_z_ls(Lp, 2, 2 * Jp, L, 2 * J, 2 * M))
    assert T.parse_state("40d 1D2") == (40, 2, 0, 2) and T.parse_state("5s50s 3S1") == (50, 0, 1, 1)
    with pytest.raises(ValueError):
        T.parse_state("40d 3D4")


@pytest.mark.parametrize("n,L,S,J,arc", [(40, 1, 0, 1, 67.153), (40, 2, 0, 2, 50.923)])
def test_sr_polarizabilities_match_arc(monkeypatch, n, L, S, J, arc):
    """ARC 3.10 Strontium88 StarkMap.getPolarizability, M_J = 0, n ± 4, every l (MHz/(V/cm)²), with ARC's singlet
    fits (Qali's are Brienza et al. 2023's)."""
    from qali.physics import rydberg_two
    for term, row in rydberg_two.ARC_SR_SINGLETS.items():
        monkeypatch.setitem(rydberg_two.TWO_ELECTRON_DEFECTS["Sr"], term, row)
    sr = TwoElectronSeries("Sr", neutral_levels("Sr", str(reference_path("NIST Levels"))))
    b = T.build_basis(sr, n, L, S, J, 0, n - 4, n + 4, n + 3)
    assert polarizability(b) == pytest.approx(arc, rel=3e-3)
    assert polarizability(T.with_M(b, 1)) == pytest.approx(polarizability(T.with_M(b, -1)))


def test_ca_triplet_basis_says_what_it_lacks():
    ca = TwoElectronSeries("Ca", neutral_levels("Ca", str(reference_path("NIST Levels"))))
    b = T.build_basis(ca, 30, 0, 1, 1, 0, 28, 32, 6)
    assert not b.meta["missing"]     # 3P0 from the interval rule, 3D3 and 3F from Beigang 1982 / Müller 2000


def test_stage_runs_for_sr(tmp_path):
    from qali.pipelines import stark
    d, o = tmp_path / "data", tmp_path / "plots"
    assert stark.main(["Sr", "--state", "30p 1P1", "--mj", "1", "--points", "12", "--n-range", "2",
                       "--data-dir", str(d), "--output-dir", str(o)]) == 0
    doc = json.loads((d / "Sr_stark.json").read_text(encoding="utf-8"))
    assert doc["two_electron"]["S"] == 0 and doc["state"] == "5s30p 1P1" and doc["mj"] == 1
    assert set(doc["polarizability"]["by_mj"]) == {"0", "1"} and doc["polarizability"]["alpha2"] != 0
    assert (o / "Sr" / "Sr_stark.html").is_file()
    assert not sd.stage_unavailable("stark", "Sr") and not sd.stage_unavailable("stark", "Ba")
