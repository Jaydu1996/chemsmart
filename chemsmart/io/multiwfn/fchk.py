"""
Minimal Gaussian fchk atom parser.

Reads atomic numbers and Cartesian coordinates (Bohr) from an fchk file
and returns per-atom entries with coordinates in Angstrom. Used by the
Multiwfn ALIE parser for nearest-atom assignment of surface minima.
"""

import logging
from pathlib import Path

from ase.data import chemical_symbols
from ase.units import Bohr

logger = logging.getLogger(__name__)


def parse_fchk_atoms(fchk_path):
    """
    Parse atomic numbers and coordinates from a Gaussian fchk file.

    Args:
        fchk_path: Path to the .fchk/.fch file.

    Returns:
        list[dict]: One dict per atom with keys index (1-based), Z,
        element, x, y, z (coordinates in Angstrom).

    Raises:
        ValueError: If required arrays are not found in the file.
    """
    text = Path(fchk_path).read_text(encoding="ascii", errors="replace")
    lines = text.splitlines()

    def read_array(start_label, is_int):
        for i, line in enumerate(lines):
            if line.startswith(start_label):
                n = int(line.split("N=")[1])
                values, j = [], i + 1
                while len(values) < n:
                    values.extend(lines[j].split())
                    j += 1
                if is_int:
                    return [int(v) for v in values[:n]]
                return [float(v) for v in values[:n]]
        raise ValueError(f"{start_label} not found in {fchk_path}")

    atomic_numbers = read_array("Atomic numbers", True)
    coordinates = read_array("Current cartesian coordinates", False)
    atoms = []
    for k, znum in enumerate(atomic_numbers):
        x, y, z = coordinates[3 * k : 3 * k + 3]
        atoms.append(
            {
                "index": k + 1,
                "Z": znum,
                "element": (
                    chemical_symbols[znum]
                    if 0 <= znum < len(chemical_symbols)
                    else str(znum)
                ),
                "x": x * Bohr,
                "y": y * Bohr,
                "z": z * Bohr,
            }
        )
    return atoms
