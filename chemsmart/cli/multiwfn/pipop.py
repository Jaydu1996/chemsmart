"""
CLI for Multiwfn atomic pi electron population jobs (LMO route).

Localizes molecular orbitals (Pipek-Mezey), identifies pi-type localized
orbitals, zeroes the occupation of all non-pi orbitals, and runs
Mulliken population analysis, so the remaining per-atom population is
the pi electron population. Suitable for non-planar systems.
"""

import logging

import click

from chemsmart.cli.job import click_job_options
from chemsmart.cli.multiwfn.multiwfn import build_file_jobs, multiwfn
from chemsmart.jobs.multiwfn.job import MultiwfnPiPopJob
from chemsmart.utils.cli import MyCommand

logger = logging.getLogger(__name__)


@multiwfn.command("pipop", cls=MyCommand)
@click.pass_context
@click_job_options
def pipop(ctx, skip_completed, **kwargs):
    """Run Multiwfn atomic pi electron population analysis.

    Example:

        chemsmart run multiwfn -f mol.fchk -l mol pipop

    In batch mode, every wavefunction file in the directory given via -d
    becomes a separate job:

        chemsmart run multiwfn -d ./collection -t fchk pipop
    """
    job_settings = ctx.obj["job_settings"]
    job_settings.jobtype = "pipop"
    logger.info(f"Multiwfn pi population settings: {job_settings.__dict__}")
    return build_file_jobs(ctx, MultiwfnPiPopJob, skip_completed)
