"""
Parser for Multiwfn conceptual DFT (CDFT) output.

Multiwfn main function 22, option 2 computes Hirshfeld-charge-based
three-state (N, N+1, N-1) finite-difference descriptors and writes them
to ``CDFT.txt``. This module parses its condensed descriptor tables and
global quantities and writes them to CSV files.
"""

import logging
import os
import re

import pandas as pd

from chemsmart.io.multiwfn.base import MultiwfnOutputFile
from chemsmart.utils.repattern import (
    float_pattern_with_exponential,
    multiwfn_cdft_atom_row_pattern,
    multiwfn_cdft_combined_header_pattern,
    multiwfn_cdft_global_patterns,
    multiwfn_cdft_philicity_header_pattern,
    multiwfn_cdft_softness_header_pattern,
)

logger = logging.getLogger(__name__)

GLOBAL_DESCRIPTOR_COLUMNS = [
    "IP_eV",
    "EA_eV",
    "hardness_eV",
    "softness_eV^-1",
    "electrophilicity_eV",
    "nucleophilicity_eV",
]


def load_global_descriptors_for_label(cdft_dir, label):
    """
    Return the six global CDFT descriptors for one molecule label.

    Looks up ``<cdft_dir>/<label>/CDFT.txt``,
    ``<cdft_dir>/<label>/<label>_global_CDFT.csv``, and
    ``<cdft_dir>/<label>_global_CDFT.csv`` in that order. Missing values
    are returned as NaN.
    """
    folder = os.path.join(cdft_dir, label)
    candidates = [
        os.path.join(folder, "CDFT.txt"),
        os.path.join(folder, f"{label}_global_CDFT.csv"),
        os.path.join(cdft_dir, f"{label}_global_CDFT.csv"),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        if path.endswith(".txt"):
            parameters = MultiwfnCDFTOutputFile(
                filename=path
            ).global_parameters
        else:
            table = pd.read_csv(path)
            parameters = table.iloc[0].to_dict() if not table.empty else {}
        values = {
            key: parameters.get(key) for key in GLOBAL_DESCRIPTOR_COLUMNS
        }
        if any(
            value is not None and pd.notna(value) for value in values.values()
        ):
            return values
        logger.warning(
            f"Global CDFT values missing in {path}; trying next source."
        )
    return {key: float("nan") for key in GLOBAL_DESCRIPTOR_COLUMNS}


def _parse_atom_table(lines, header_pattern, num_values):
    """
    Parse rows like ``1(C )   0.0215   0.0160 ...`` after a table header.

    Returns:
        list[list]: Atom index, element, and the requested numeric values.
    """
    rows = []
    in_table = False
    value_pattern = re.compile(
        r"^\s*"
        + r"\s+".join(
            f"({float_pattern_with_exponential})" for _ in range(num_values)
        )
        + r"\s*$"
    )
    atom_row_pattern = re.compile(multiwfn_cdft_atom_row_pattern)
    for line in lines:
        if not in_table:
            if re.search(header_pattern, line):
                in_table = True
            continue
        atom_match = atom_row_pattern.match(line)
        if atom_match:
            rest = line[atom_match.end() :]
            floats = value_pattern.match(rest)
            if floats:
                rows.append(
                    [int(atom_match.group(1)), atom_match.group(2)]
                    + [float(v) for v in floats.groups()]
                )
                continue
        if rows:
            break
    return rows


class MultiwfnCDFTOutputFile(MultiwfnOutputFile):
    """Parser for the ``CDFT.txt`` file from main function 22, option 2."""

    @property
    def combined_table(self):
        """Combined Hirshfeld charges, Fukui functions, and CDD table."""
        rows = _parse_atom_table(
            self.contents,
            multiwfn_cdft_combined_header_pattern,
            7,
        )
        return pd.DataFrame(
            rows,
            columns=[
                "atom",
                "element",
                "q_N",
                "q_Np1",
                "q_Nm1",
                "f_minus",
                "f_plus",
                "f0",
                "CDD",
            ],
        )

    @property
    def hirshfeld_charges(self):
        """Per-atom Hirshfeld charges of the three charge states."""
        table = self.combined_table
        return table[["atom", "element", "q_N", "q_Np1", "q_Nm1"]]

    @property
    def fukui_functions(self):
        """Per-atom condensed Fukui functions f-, f+, and f0."""
        table = self.combined_table
        return table[["atom", "element", "f_minus", "f_plus", "f0"]]

    @property
    def dual_descriptor(self):
        """Per-atom condensed dual descriptor (CDD)."""
        table = self.combined_table
        return table[["atom", "element", "CDD"]]

    @property
    def local_philicity(self):
        """Per-atom electrophilicity and nucleophilicity indices in e*eV."""
        rows = _parse_atom_table(
            self.contents,
            multiwfn_cdft_philicity_header_pattern,
            2,
        )
        return pd.DataFrame(
            rows,
            columns=[
                "atom",
                "element",
                "local_electrophilicity",
                "local_nucleophilicity",
            ],
        )

    @property
    def local_softness(self):
        """Per-atom softness, relative softness, and hyper-softness."""
        rows = _parse_atom_table(
            self.contents,
            multiwfn_cdft_softness_header_pattern,
            6,
        )
        return pd.DataFrame(
            rows,
            columns=[
                "atom",
                "element",
                "s_minus",
                "s_plus",
                "s0",
                "s_plus_over_minus",
                "s_minus_over_plus",
                "hyper_softness_s2",
            ],
        )

    @property
    def global_parameters(self):
        """Molecular global CDFT quantities found in ``CDFT.txt``."""
        text = "\n".join(self.contents)
        parameters = {}
        for key, pattern in multiwfn_cdft_global_patterns.items():
            match = re.search(pattern, text)
            if match:
                parameters[key] = float(match.group(1))
        return parameters

    @property
    def normal_termination(self):
        """Whether all CDFT tables and global quantities are available."""
        tables = (
            self.combined_table,
            self.local_philicity,
            self.local_softness,
        )
        if any(table.empty for table in tables):
            return False
        atom_columns = [table["atom"].tolist() for table in tables]
        if any(atoms != atom_columns[0] for atoms in atom_columns[1:]):
            return False
        return set(multiwfn_cdft_global_patterns) == set(
            self.global_parameters
        )

    def write_csvs(self, folder, label):
        """Write all parsed descriptor tables to CSV files in ``folder``."""
        os.makedirs(folder, exist_ok=True)
        written = []

        tables = {
            "hirshfeld": self.hirshfeld_charges,
            "fukui": self.fukui_functions,
            "CDD": self.dual_descriptor,
            "softness": self.local_softness,
            "philicity": self.local_philicity,
        }
        for suffix, table in tables.items():
            filepath = os.path.join(folder, f"{label}_{suffix}.csv")
            table.to_csv(filepath, index=False)
            logger.info(f"Wrote Multiwfn CDFT table to {filepath}")
            written.append(filepath)

        filepath = os.path.join(folder, f"{label}_global_CDFT.csv")
        pd.DataFrame([{"molecule": label, **self.global_parameters}]).to_csv(
            filepath, index=False
        )
        logger.info(f"Wrote Multiwfn global CDFT data to {filepath}")
        written.append(filepath)
        return written
