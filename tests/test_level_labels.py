"""One shared reader for one- and two-electron level labels."""
from qali.core import level_labels as ll
from qali.core import species_data as sd


def test_one_electron_labels():
    p = ll.parse("5p3/2")
    assert (p.kind, p.n, p.l, p.J, p.parity, p.group) == ("one", 5, 1, 1.5, -1, "5p")
    assert ll.tex("40d5/2") == "40d$_{5/2}$"


def test_two_electron_labels():
    p = ll.parse("5s5p 3P1")
    assert (p.kind, p.config, p.multiplicity, p.L, p.J, p.parity, p.term, p.group) == \
        ("two", "5s5p", 3, 1, 1.0, -1, "3P", "5s5p 3P")
    assert ll.parse("5s² 1S0").parity == 1 and ll.parse("4d5s 3D2").parity == 1
    assert ll.parse("5p² 3P0").parity == 1
    assert ll.tex("5s5p 3P1") == "5s5p $^3$P$_{1}$"
    assert ll.tex("5s² 1S0") == "5s$^{2}$ $^1$S$_{0}$"            # the fonts have no '²'
    assert ll.html("4d5s 1D2") == "4d5s <sup>1</sup>D<sub>2</sub>"
    assert ll.parse("hello") is None and ll.tex("hello") == "hello"


def test_structure_mode_and_stage_notes():
    assert sd.structure_mode("Sr") == "two" and sd.structure_mode("Sr_c1") == "one"
    assert sd.structure_mode("Rb") == "one"
    assert all(sd.mode_note(s, el) == "" for s in ("rydberg", "stark", "pair") for el in ("Mg", "Ca", "Sr", "Ba"))
    assert "use CI+MBPT" in sd.mode_note("feshbach", "Sr")
    assert sd.mode_note("rydberg", "Sr") == ""
    assert sd.mode_note("rydberg", "Rb") == "" and sd.mode_note("cimbpt", "Sr") == ""
    assert "one-electron species" in sd.mode_note("cimbpt", "Rb")


def test_levels_are_paired_by_order_and_stop_where_the_run_drops_one():
    nist = {"5s² 1S0": 0.0, "4d5s 3D1": 18159.0, "5s6s 3S1": 29039.0, "5s7s 3S1": 37425.0,
            "5s8s 3S1": 40761.0, "5s7d 3D1": 41864.0}
    run = [("g", 0, 1, 0.0), ("a", 1, 1, 18186.0), ("b", 1, 1, 29150.0), ("c", 1, 1, 37594.0),
           ("d", 1, 1, 41852.0)]                                   # the run has no 5s8s: d is 5s7d
    m = ll.match_by_order(run, nist)
    assert m["g"] == (0.0, "5s² 1S0") and m["c"][1] == "5s7s 3S1" and "d" not in m
    shifted = [(k, J, p, e * 1.05) for k, J, p, e in run[:4]]        # a uniform +5 % run still pairs
    assert set(ll.match_by_order(shifted, nist)) == {"g", "a", "b", "c"}
