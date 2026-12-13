"""
Multiwfn job module initialization.

This module provides Multiwfn job functionality including job classes and
runners for wavefunction analysis (CDFT descriptors, ALIE surface
analysis, and atomic pi electron populations).
"""

from .job import (
    MultiwfnALIEJob,
    MultiwfnCDFTJob,
    MultiwfnJob,
    MultiwfnPiPopJob,
)
from .runner import FakeMultiwfnJobRunner, MultiwfnJobRunner

jobs = MultiwfnJob.subclasses()

__all__ = [
    "MultiwfnALIEJob",
    "MultiwfnCDFTJob",
    "MultiwfnJob",
    "MultiwfnPiPopJob",
    "MultiwfnJobRunner",
    "FakeMultiwfnJobRunner",
    "jobs",
]
