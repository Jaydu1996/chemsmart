"""
CLI for Multiwfn ALIE (average local ionization energy) surface analysis.

Computes ALIE on the rho = 0.001 a.u. vdW surface and locates surface
minima; sites with low ALIE are susceptible to electrophilic attack.
"""

import logging

import click

from chemsmart.cli.job import click_job_options
from chemsmart.cli.multiwfn.multiwfn import build_file_jobs, multiwfn
from chemsmart.jobs.multiwfn.job import MultiwfnALIEJob
from chemsmart.utils.cli import MyCommand

logger = logging.getLogger(__name__)


@multiwfn.command("alie", cls=MyCommand)
@click_job_options
@click.pass_context
def alie(ctx, skip_completed, **kwargs):
    """Run Multiwfn ALIE surface analysis on one wavefunction file.

    Example:

        chemsmart run multiwfn -f mol.fchk -l mol alie

    In batch mode, every wavefunction file in the directory given via -d
    becomes a separate job:

        chemsmart run multiwfn -d ./collection -t fchk alie
    """
    job_settings = ctx.obj["job_settings"]
    job_settings.jobtype = "alie"
    logger.info(f"Multiwfn ALIE settings: {job_settings.__dict__}")
    return build_file_jobs(ctx, MultiwfnALIEJob, skip_completed)
