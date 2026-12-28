"""
Parser for Multiwfn atomic pi electron population output.

Via the LMO route (main function 19, Pipek-Mezey localization), Multiwfn
identifies pi-type localized orbitals, zeroes the occupation of all
non-pi orbitals, and runs Mulliken population analysis, so the remaining
per-atom population is the pi electron population.
"""

import logging
import os
import re

import pandas as pd

from chemsmart.io.multiwfn.base import MultiwfnOutputFile
from chemsmart.utils.repattern import (
    multiwfn_pipop_num_electrons_pattern,
    multiwfn_pipop_num_orbitals_pattern,
    multiwfn_pipop_population_row_pattern,
    multiwfn_pipop_spin_population_row_pattern,
    multiwfn_pipop_total_net_charge_pattern,
)

logger = logging.getLogger(__name__)


class MultiwfnPiPopOutputFile(MultiwfnOutputFile):
    """Parser for Multiwfn pi electron population output files."""

    @property
    def pi_population(self):
        """Per-atom pi electron populations."""
        rows = []
        population_row_pattern = re.compile(
            multiwfn_pipop_population_row_pattern
        )
        spin_row_pattern = re.compile(multiwfn_pipop_spin_population_row_pattern)
        spin_header = "Atom Alpha pop. Beta pop. Spin pop. Atomic charge"
        in_spin_table = False
        for line in self.contents:
            if " ".join(line.split()) == spin_header:
                in_spin_table = True
                continue
            if in_spin_table and "Total net charge:" in line:
                in_spin_table = False
                continue
            if in_spin_table:
                match = spin_row_pattern.fullmatch(line)
            else:
                match = population_row_pattern.search(line)
            if match is None:
                continue
            population = float(match.group(3))
            if in_spin_table:
                population += float(match.group(4))
            rows.append(
                {
                    "atom": int(match.group(1)),
                    "element": match.group(2),
                    "pi_population": population,
                }
            )
        return pd.DataFrame(rows, columns=["atom", "element", "pi_population"])

    @property
    def num_pi_orbitals(self):
        """Total number of identified pi orbitals, if reported."""
        text = "\n".join(self.contents)
        match = re.search(multiwfn_pipop_num_orbitals_pattern, text)
        return int(match.group(1)) if match else None

    @property
    def num_pi_electrons(self):
        """Total number of electrons in pi orbitals, if reported."""
        text = "\n".join(self.contents)
        match = re.search(multiwfn_pipop_num_electrons_pattern, text)
        return float(match.group(1)) if match else None

    @property
    def total_net_charge(self):
        """Total net charge printed after the population table."""
        text = "\n".join(self.contents)
        match = re.search(multiwfn_pipop_total_net_charge_pattern, text)
        return float(match.group(1)) if match else None

    @property
    def normal_termination(self):
        """Whether the population table and all summary values are present."""
        return (
            not self.pi_population.empty
            and self.num_pi_orbitals is not None
            and self.num_pi_electrons is not None
            and self.total_net_charge is not None
        )

    def write_csvs(self, folder, label):
        """Write the pi population table to a CSV file in ``folder``."""
        os.makedirs(folder, exist_ok=True)
        logger.info(
            f"Parsed {self.num_pi_orbitals} pi orbitals and "
            f"{self.num_pi_electrons} pi electrons from {self.filename}."
        )
        filepath = os.path.join(folder, f"{label}_pi_population.csv")
        self.pi_population.to_csv(filepath, index=False)
        logger.info(f"Wrote Multiwfn pi population to {filepath}")
        return [filepath]
