"""
CLI for Multiwfn ALIE (average local ionization energy) surface analysis.

Computes ALIE on the rho = 0.001 a.u. vdW surface and locates surface
minima; sites with low ALIE are susceptible to electrophilic attack.
"""

import logging
import os

import click

from chemsmart.cli.job import click_job_options
from chemsmart.cli.multiwfn.multiwfn import build_file_jobs, multiwfn
from chemsmart.jobs.multiwfn.job import MultiwfnALIEJob
from chemsmart.utils.cli import MyCommand

logger = logging.getLogger(__name__)


@multiwfn.command("alie", cls=MyCommand)
@click_job_options
@click.option(
    "-o",
    "--consolidated-output",
    type=str,
    default=None,
    help="Path of the consolidated CSV table written after batch (-d) jobs. "
    "Defaults to ALIE_consolidated.csv in the current working directory.",
)
@click.option(
    "--cdft-dir",
    type=str,
    default=None,
    help="Directory containing CDFT outputs (<label>/CDFT.txt or "
    "<label>_global_CDFT.csv) supplying the six global CDFT descriptors "
    "for the consolidated batch table. Defaults to current directory.",
)
@click.pass_context
def alie(ctx, skip_completed, consolidated_output, cdft_dir, **kwargs):
    """Run Multiwfn ALIE surface analysis on one wavefunction file.

    Example:

        chemsmart run multiwfn -f mol.fchk -l mol alie

    In batch mode, every wavefunction file in the directory given via -d
    becomes a separate job. After local batch execution finishes, an
    additional consolidated CSV stores ALIE (kcal/mol), each minimum's
    nearest atom, and the six global CDFT descriptors:

        chemsmart run multiwfn -d ./collection -t fchk alie
    """
    if consolidated_output is not None and ctx.obj.get("directory") is None:
        raise click.UsageError(
            "--consolidated-output only applies in batch mode with "
            "-d/--directory."
        )
    if cdft_dir is not None:
        if ctx.obj.get("directory") is None:
            raise click.UsageError(
                "--cdft-dir only applies in batch mode with -d/--directory."
            )
        if not os.path.isdir(cdft_dir):
            raise click.BadParameter(
                f"Directory does not exist: {cdft_dir}",
                param_hint="--cdft-dir",
            )
    job_settings = ctx.obj["job_settings"]
    job_settings.jobtype = "alie"
    ctx.obj["consolidated_output"] = consolidated_output
    ctx.obj["cdft_dir"] = cdft_dir
    logger.info(f"Multiwfn ALIE settings: {job_settings.__dict__}")
    return build_file_jobs(ctx, MultiwfnALIEJob, skip_completed)
