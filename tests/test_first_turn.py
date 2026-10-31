"""First-turn N2 offset (energies.FIRST_TURN_N2_OFFSET): added to the Table 1 N2 cell only where the residue is at N2
of the segment (not N1, N3, the interior or C1-C3), and the same for the charged and the neutral form."""
import pytest

import pyagadir.energies as E
from pyagadir.chemistry import T_REF


def _int_energy(seq, pH, monkeypatch=None, off=None):
    if monkeypatch is not None:
        monkeypatch.setattr(E, "FIRST_TURN_N2_OFFSET", off)
    n = len(seq) + 2  # Ac and Am tokens
    return E.EnergyCalculator(seq=seq, i=0, j=n, pH=pH, T=0.0, ionic_strength=0.05, ncap="Ac", ccap="Am").get_dG_Int()


@pytest.mark.parametrize("pH", [7.0, 12.5])
def test_lys_n2_offset_charge_independent(pH, monkeypatch):
    seq = "AKAAAAAAAAAA"  # Ac = N-cap (index 0), A1 = N1, K2 = N2
    k_off = E.FIRST_TURN_N2_OFFSET["K"]
    with_off = _int_energy(seq, pH)
    without = _int_energy(seq, pH, monkeypatch, {})
    d = with_off - without
    assert d[2] == pytest.approx(k_off * 273.15 / T_REF, abs=1e-9)
    assert abs(d).sum() == pytest.approx(abs(d[2]), abs=1e-12)


@pytest.mark.parametrize("seq", ["KAAAAAAAAAAA", "AAKAAAAAAAAA", "AAAAAAKAAAAA", "AAAAAAAAAKAA"])
def test_no_offset_off_n2(seq, monkeypatch):
    with_off = _int_energy(seq, 7.0)
    without = _int_energy(seq, 7.0, monkeypatch, {})
    assert abs(with_off - without).max() == 0.0


def test_measured_cells_untouched():
    for aa in "ALIVMGSTNQDEP":
        assert aa not in E.FIRST_TURN_N2_OFFSET


def _glu_calc(seq, pH):
    n = len(seq) + 2  # Ac and Am tokens
    return E.EnergyCalculator(seq=seq, i=0, j=n, pH=pH, T=0.0, ionic_strength=0.05, ncap="Ac", ccap="Am")


def _glu_term(calc, monkeypatch):
    """get_dG_Int with and without Gln's last-turn offsets (zeroed), at the calculator's own helix ionisation."""
    with_off = calc.get_dG_Int()
    monkeypatch.setattr(E, "C_TERM_OFFSET", {**E.C_TERM_OFFSET, "Q": (0.0, 0.0, 0.0)})
    without = calc.get_dG_Int()
    monkeypatch.undo()
    return with_off - without


@pytest.mark.parametrize("c_dist", [1, 2, 3])
def test_neutral_glu_takes_gln_last_turn_offset(c_dist, monkeypatch):
    """A Glu at C1-C3 takes Gln's last-turn offset weighted by its helix-state neutral fraction (energies.get_dG_Int):
    nearly all of it at pH 2, almost none at pH 7."""
    k = 13 - c_dist  # token index: Ac = 0, residues 1-12, the C-cap is the Am token (13)
    seq = "A" * (k - 1) + "E" + "A" * (12 - k)
    for pH, neutral_min, neutral_max in ((2.0, 0.9, 1.0), (7.0, 0.0, 0.05)):
        calc = _glu_calc(seq, pH)
        neutral = 1.0 - abs(float(calc.modified_seq_ionization_hel[k]))
        assert neutral_min <= neutral <= neutral_max
        d = _glu_term(calc, monkeypatch)
        assert d[k] == pytest.approx(neutral * E.C_TERM_OFFSET["Q"][c_dist - 1] * 273.15 / T_REF, abs=1e-9)
        assert abs(d).sum() == pytest.approx(abs(d[k]), abs=1e-12)


def test_interior_glu_takes_no_last_turn_offset(monkeypatch):
    calc = _glu_calc("AAAAAEAAAAAA", 2.0)  # Glu seven residues before the C-cap
    assert abs(_glu_term(calc, monkeypatch)).max() == 0.0
