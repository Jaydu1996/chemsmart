"""
Parser for Multiwfn ALIE (average local ionization energy) output.

Multiwfn main function 12 performs quantitative molecular surface
analysis; with ALIE as the mapped function it locates surface minima on
the rho = 0.001 a.u. vdW isosurface. Sites with low ALIE are susceptible
to electrophilic attack. This module parses the minima from the captured
Multiwfn standard output and assigns each minimum to its nearest atom.
"""

import logging
import os
import re

import pandas as pd

from chemsmart.io.multiwfn.base import MultiwfnOutputFile
from chemsmart.io.multiwfn.cdft import (
    GLOBAL_DESCRIPTOR_COLUMNS,
    load_global_descriptors_for_label,
)
from chemsmart.utils.repattern import (
    multiwfn_alie_maxima_header_pattern,
    multiwfn_alie_minimum_row_pattern,
    multiwfn_alie_num_minima_pattern,
)

logger = logging.getLogger(__name__)

LOCAL_ALIE_COLUMNS = [
    "molecule",
    "minimum_id",
    "ALIE_kcalmol",
    "nearest_atom",
    "nearest_element",
    "dist_to_atom_Ang",
]

CONSOLIDATED_ALIE_COLUMNS = [*LOCAL_ALIE_COLUMNS, *GLOBAL_DESCRIPTOR_COLUMNS]


def write_consolidated_alie_csv(jobs, filepath, cdft_dir=None):
    """
    Write one consolidated ALIE (kcal/mol), mapping-atom, and global CDFT table.

    Args:
        jobs: MultiwfnALIEJob instances (or objects with ``label`` and
            ``output`` attributes) whose completed outputs are collected.
        filepath: Destination CSV path.
        cdft_dir: Directory containing CDFT results used to look up the six
            global descriptors by job label. Defaults to the current
            working directory; missing values are left blank.

    Returns:
        str: The written CSV path.
    """
    cdft_dir = cdft_dir or os.getcwd()
    frames = []
    for job in jobs:
        output = job.output
        if output is None or not output.normal_termination:
            logger.warning(
                f"Skipping job {job.label}: no complete ALIE output for "
                "consolidation."
            )
            continue
        frame = output.minima[LOCAL_ALIE_COLUMNS[1:]].copy()
        frame.insert(0, "molecule", job.label)
        frames.append(frame)

    consolidated = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=LOCAL_ALIE_COLUMNS)
    )
    consolidated = consolidated[LOCAL_ALIE_COLUMNS]
    global_cache = {}

    def _globals(molecule):
        if molecule not in global_cache:
            global_cache[molecule] = load_global_descriptors_for_label(
                cdft_dir, molecule
            )
        return global_cache[molecule]

    global_rows = pd.DataFrame(
        [_globals(molecule) for molecule in consolidated["molecule"]],
        columns=GLOBAL_DESCRIPTOR_COLUMNS,
    )
    consolidated = pd.concat(
        [consolidated.reset_index(drop=True), global_rows], axis=1
    )[CONSOLIDATED_ALIE_COLUMNS]
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    consolidated.to_csv(filepath, index=False)
    logger.info(f"Wrote consolidated Multiwfn ALIE table to {filepath}")
    return filepath


class MultiwfnALIEOutputFile(MultiwfnOutputFile):
    """
    Parser for Multiwfn ALIE surface analysis output files.

    Args:
        filename: Path to the captured Multiwfn output file.
        atoms: Optional list of atom dictionaries with coordinates in
            Angstrom, used for nearest-atom assignment of the minima.
    """

    def __init__(self, filename, atoms=None):
        super().__init__(filename)
        self.atoms = atoms

    @property
    def minima(self):
        """Surface ALIE minima with optional nearest-atom assignments."""
        rows = self._parse_minima_rows()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "minimum_id",
                    "ALIE_au",
                    "ALIE_eV",
                    "ALIE_kcalmol",
                    "x_Ang",
                    "y_Ang",
                    "z_Ang",
                    "nearest_atom",
                    "nearest_element",
                    "dist_to_atom_Ang",
                ]
            )
        data = []
        for row in rows:
            index, value_au, value_ev, value_kcal, x, y, z = row
            entry = {
                "minimum_id": index,
                "ALIE_au": value_au,
                "ALIE_eV": value_ev,
                "ALIE_kcalmol": value_kcal,
                "x_Ang": x,
                "y_Ang": y,
                "z_Ang": z,
            }
            nearest = self._nearest_atom(x, y, z)
            if nearest is not None:
                atom, distance = nearest
                entry["nearest_atom"] = atom["index"]
                entry["nearest_element"] = atom["element"]
                entry["dist_to_atom_Ang"] = distance
            else:
                entry["nearest_atom"] = None
                entry["nearest_element"] = None
                entry["dist_to_atom_Ang"] = None
            data.append(entry)
        return pd.DataFrame(data)

    @property
    def declared_num_minima(self):
        """Number of minima declared by Multiwfn, if reported."""
        text = "\n".join(self.contents)
        match = re.search(multiwfn_alie_num_minima_pattern, text)
        return int(match.group(1)) if match else None

    @property
    def has_maxima_section(self):
        """Whether output reached the section following the minima table."""
        return any(
            re.search(multiwfn_alie_maxima_header_pattern, line)
            for line in self.contents
        )

    def _parse_minima_rows(self):
        """Return rows between the minima and maxima section headers."""
        rows = []
        in_section = False
        minimum_row_pattern = re.compile(multiwfn_alie_minimum_row_pattern)
        for line in self.contents:
            if not in_section:
                if re.search(multiwfn_alie_num_minima_pattern, line):
                    in_section = True
                continue
            if re.search(multiwfn_alie_maxima_header_pattern, line):
                break
            match = minimum_row_pattern.match(line)
            if match:
                rows.append(
                    [int(match.group(1))]
                    + [float(v) for v in match.groups()[1:]]
                )
        return rows

    def _nearest_atom(self, x, y, z):
        """Return the atom nearest to the supplied Cartesian point."""
        if not self.atoms:
            return None
        best_atom, best_distance = None, float("inf")
        for atom in self.atoms:
            distance = (
                (x - atom["x"]) ** 2
                + (y - atom["y"]) ** 2
                + (z - atom["z"]) ** 2
            ) ** 0.5
            if distance < best_distance:
                best_atom, best_distance = atom, distance
        return best_atom, best_distance

    @property
    def normal_termination(self):
        """Whether the declared minima and following section are complete."""
        return (
            self.declared_num_minima is not None
            and len(self.minima) == self.declared_num_minima
            and self.has_maxima_section
        )

    def write_csvs(self, folder, label):
        """Write the ALIE minima table to a CSV file in ``folder``."""
        os.makedirs(folder, exist_ok=True)
        filepath = os.path.join(folder, f"{label}_ALIE_minima.csv")
        self.minima.to_csv(filepath, index=False)
        logger.info(f"Wrote Multiwfn ALIE minima to {filepath}")
        return [filepath]
