"""
Multiwfn output file parser base.

This module provides the base class for parsing Multiwfn standard-output
log files captured by the Multiwfn job runner.
"""

import logging
from functools import cached_property

from chemsmart.utils.mixins import FileMixin

logger = logging.getLogger(__name__)


class MultiwfnOutputFile(FileMixin):
    """
    Base parser for Multiwfn standard-output log files.

    Args:
        filename: Path to the captured Multiwfn output file.
    """

    def __init__(self, filename):
        self.filename = filename

    @cached_property
    def contents(self):
        """Read text emitted in the system's local console encoding."""
        with open(self.filepath, "r", encoding="utf-8", errors="replace") as f:
            return [line.strip() for line in f.readlines()]
