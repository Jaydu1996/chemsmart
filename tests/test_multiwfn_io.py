"""Tests for Multiwfn output parsers."""

import re

import pytest
from ase.units import Bohr

from chemsmart.io.multiwfn.alie import MultiwfnALIEOutputFile
from chemsmart.io.multiwfn.cdft import MultiwfnCDFTOutputFile
from chemsmart.io.multiwfn.fchk import parse_fchk_atoms
from chemsmart.io.multiwfn.pipop import MultiwfnPiPopOutputFile


class TestParseFchkAtoms:
    def test_atoms_parsed(self, multiwfn_fchk_file):
        atoms = parse_fchk_atoms(multiwfn_fchk_file)
        assert len(atoms) == 2
        assert atoms[0]["index"] == 1
        assert atoms[0]["element"] == "C"
        assert atoms[1]["element"] == "H"
        assert atoms[1]["x"] == pytest.approx(2.0 * Bohr)
        assert atoms[0]["x"] == pytest.approx(0.0)


class TestMultiwfnCDFTOutputFile:
    def test_hirshfeld_charges(self, sample_cdft_output_file):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        charges = parser.hirshfeld_charges
        assert list(charges.columns) == [
            "atom",
            "element",
            "q_N",
            "q_Np1",
            "q_Nm1",
        ]
        assert len(charges) == 3
        assert charges.iloc[0]["element"] == "C"
        assert charges.iloc[0]["q_N"] == pytest.approx(0.0215)
        assert charges.iloc[0]["q_Np1"] == pytest.approx(0.0160)
        assert charges.iloc[0]["q_Nm1"] == pytest.approx(0.0552)
        assert charges.iloc[1]["element"] == "O"

    def test_fukui_functions(self, sample_cdft_output_file):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        fukui = parser.fukui_functions
        assert list(fukui.columns) == [
            "atom",
            "element",
            "f_minus",
            "f_plus",
            "f0",
        ]
        assert fukui.iloc[0]["f_minus"] == pytest.approx(0.0338)
        assert fukui.iloc[0]["f_plus"] == pytest.approx(0.0054)
        assert fukui.iloc[0]["f0"] == pytest.approx(0.0196)

    def test_dual_descriptor(self, sample_cdft_output_file):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        cdd = parser.dual_descriptor
        assert list(cdd.columns) == ["atom", "element", "CDD"]
        assert cdd.iloc[0]["CDD"] == pytest.approx(-0.0283)
        assert cdd.iloc[1]["CDD"] == pytest.approx(-0.0937)

    def test_local_softness(self, sample_cdft_output_file):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        softness = parser.local_softness
        assert list(softness.columns) == [
            "atom",
            "element",
            "s_minus",
            "s_plus",
            "s0",
            "s_plus_over_minus",
            "s_minus_over_plus",
            "hyper_softness_s2",
        ]
        assert softness.iloc[0]["s_minus"] == pytest.approx(0.2899)
        assert softness.iloc[0]["s_plus"] == pytest.approx(0.0467)
        assert softness.iloc[0]["hyper_softness_s2"] == pytest.approx(-2.0876)

    def test_local_philicity(self, sample_cdft_output_file):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        philicity = parser.local_philicity
        assert list(philicity.columns) == [
            "atom",
            "element",
            "local_electrophilicity",
            "local_nucleophilicity",
        ]
        assert philicity.iloc[0]["local_electrophilicity"] == pytest.approx(
            0.02040
        )
        assert philicity.iloc[0]["local_nucleophilicity"] == pytest.approx(
            0.04751
        )

    def test_global_parameters(self, sample_cdft_output_file):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        global_params = parser.global_parameters
        assert global_params["IP_eV"] == pytest.approx(6.4620)
        assert global_params["EA_eV"] == pytest.approx(3.2924)
        assert global_params["hardness_eV"] == pytest.approx(3.1696)
        assert global_params["softness_eV^-1"] == pytest.approx(0.3155)
        assert global_params["electrophilicity_eV"] == pytest.approx(3.7523)
        assert global_params["nucleophilicity_eV"] == pytest.approx(1.4071)
        assert global_params["E_N_Hartree"] == pytest.approx(-977.927638)
        assert global_params["E_Np1_Hartree"] == pytest.approx(-978.048630)
        assert global_params["E_Nm1_Hartree"] == pytest.approx(-977.690165)

    def test_normal_termination(self, sample_cdft_output_file):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        assert parser.normal_termination

    def test_write_csvs(self, sample_cdft_output_file, tmp_path):
        parser = MultiwfnCDFTOutputFile(filename=sample_cdft_output_file)
        written = parser.write_csvs(folder=str(tmp_path), label="mol")
        names = {path.split("\\")[-1].split("/")[-1] for path in written}
        assert "mol_hirshfeld.csv" in names
        assert "mol_fukui.csv" in names
        assert "mol_CDD.csv" in names
        assert "mol_softness.csv" in names
        assert "mol_philicity.csv" in names
        assert "mol_global_CDFT.csv" in names
        for path in written:
            with open(path) as f:
                assert f.read().strip()


class TestMultiwfnALIEOutputFile:
    def test_minima_without_atoms(self, sample_alie_output_file):
        parser = MultiwfnALIEOutputFile(filename=sample_alie_output_file)
        minima = parser.minima
        assert len(minima) == 3
        assert minima.iloc[0]["ALIE_au"] == pytest.approx(0.49943501)
        assert minima.iloc[0]["ALIE_eV"] == pytest.approx(13.590318)
        assert minima.iloc[0]["ALIE_kcalmol"] == pytest.approx(313.400460)
        # coordinates are already in Angstrom in the Multiwfn output
        assert minima.iloc[0]["x_Ang"] == pytest.approx(-6.348513)
        assert minima.iloc[0]["y_Ang"] == pytest.approx(-2.368606)
        assert minima.iloc[0]["z_Ang"] == pytest.approx(2.652485)
        assert minima.iloc[0]["nearest_atom"] is None

    def test_maxima_section_not_parsed_as_minima(
        self, sample_alie_output_file
    ):
        parser = MultiwfnALIEOutputFile(filename=sample_alie_output_file)
        # only the 3 minima; the 1 maximum row must not be included
        assert len(parser.minima) == 3

    def test_nearest_atom_assignment(
        self, sample_alie_output_file, multiwfn_fchk_file
    ):
        atoms = parse_fchk_atoms(multiwfn_fchk_file)
        parser = MultiwfnALIEOutputFile(
            filename=sample_alie_output_file, atoms=atoms
        )
        minima = parser.minima
        assert minima.iloc[0]["nearest_atom"] in (1, 2)
        assert minima.iloc[0]["nearest_element"] in ("C", "H")
        assert minima.iloc[0]["dist_to_atom_Ang"] > 0

    def test_normal_termination(self, sample_alie_output_file):
        parser = MultiwfnALIEOutputFile(filename=sample_alie_output_file)
        assert parser.normal_termination

    def test_write_csvs(self, sample_alie_output_file, tmp_path):
        parser = MultiwfnALIEOutputFile(filename=sample_alie_output_file)
        written = parser.write_csvs(folder=str(tmp_path), label="mol")
        assert len(written) == 1
        assert written[0].endswith("mol_ALIE_minima.csv")


class TestMultiwfnPiPopOutputFile:
    def test_pi_population(self, sample_pipop_output_file):
        parser = MultiwfnPiPopOutputFile(filename=sample_pipop_output_file)
        population = parser.pi_population
        assert list(population.columns) == ["atom", "element", "pi_population"]
        assert len(population) == 3
        assert population.iloc[0]["element"] == "C"
        assert population.iloc[0]["pi_population"] == pytest.approx(
            -0.00399938
        )
        assert population.iloc[2]["pi_population"] == pytest.approx(0.81261451)

    def test_pi_counts(self, sample_pipop_output_file):
        parser = MultiwfnPiPopOutputFile(filename=sample_pipop_output_file)
        assert parser.num_pi_orbitals == 11
        assert parser.num_pi_electrons == pytest.approx(22.0)

    def test_normal_termination(self, sample_pipop_output_file):
        parser = MultiwfnPiPopOutputFile(filename=sample_pipop_output_file)
        assert parser.normal_termination

    def test_write_csvs(self, sample_pipop_output_file, tmp_path):
        parser = MultiwfnPiPopOutputFile(filename=sample_pipop_output_file)
        written = parser.write_csvs(folder=str(tmp_path), label="mol")
        assert len(written) == 1
        assert written[0].endswith("mol_pi_population.csv")


class TestMultiwfnRegexPatterns:
    def test_cdft_global_floats_accept_signs_and_exponents(self):
        from chemsmart.utils.repattern import multiwfn_cdft_global_patterns

        pattern = multiwfn_cdft_global_patterns["E_N_Hartree"]
        match = re.search(pattern, "E(N): -9.77927638E+02 Hartree")
        assert match is not None
        assert float(match.group(1)) == pytest.approx(-977.927638)
        assert re.search(pattern, "E(N): unavailable") is None

    def test_alie_minimum_row_rejects_non_numeric_lines(self):
        from chemsmart.utils.repattern import multiwfn_alie_minimum_row_pattern

        line = "* 2 4.0E-1 10.0 230.0 -1.0 2.0 3.0"
        match = re.match(multiwfn_alie_minimum_row_pattern, line)
        assert match is not None
        assert match.group(1) == "2"
        assert re.match(multiwfn_alie_minimum_row_pattern, "minimum 2") is None

    def test_pipop_population_requires_complete_atom_row(self):
        from chemsmart.utils.repattern import (
            multiwfn_pipop_population_row_pattern,
        )

        line = "Atom 1(C ) Population: 8.1E-1 Net charge: 5.2E+0"
        match = re.search(multiwfn_pipop_population_row_pattern, line)
        assert match is not None
        assert float(match.group(3)) == pytest.approx(0.81)
        incomplete = "Atom 1(C ) Population: 0.81"
        assert (
            re.search(multiwfn_pipop_population_row_pattern, incomplete)
            is None
        )
