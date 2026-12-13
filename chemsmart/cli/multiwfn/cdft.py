"""
CLI for Multiwfn conceptual DFT (CDFT) descriptor jobs.

Computes Hirshfeld-charge-based condensed Fukui functions, condensed
dual descriptor, local softness, local philicity, and global CDFT
quantities via finite difference over three charge states (N, N+1, N-1).
"""

import functools
import logging

import click

from chemsmart.cli.job import click_job_options
from chemsmart.cli.multiwfn.multiwfn import build_cdft_jobs, multiwfn
from chemsmart.utils.cli import MyCommand

logger = logging.getLogger(__name__)


def click_cdft_pairing_options(f):
    """Options controlling batch pairing of charge-state files."""

    @click.option(
        "--n-pattern",
        type=str,
        default=r"PC-(\d+)",
        help="Regex matching N-state (normal charge) filenames in batch "
        "mode. Must contain one capture group for the molecule id.",
    )
    @click.option(
        "--np1-pattern",
        type=str,
        default=r"rp_4_(\d+)",
        help="Regex matching N+1-state (one extra electron) filenames in "
        "batch mode. Must contain one capture group for the molecule id.",
    )
    @click.option(
        "--nm1-pattern",
        type=str,
        default=r"op_4_(\d+)",
        help="Regex matching N-1-state (one fewer electron) filenames in "
        "batch mode. Must contain one capture group for the molecule id.",
    )
    @functools.wraps(f)
    def wrapper_common_options(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper_common_options


@multiwfn.command("cdft", cls=MyCommand)
@click_job_options
@click_cdft_pairing_options
@click.pass_context
def cdft(
    ctx,
    skip_completed,
    n_pattern,
    np1_pattern,
    nm1_pattern,
    **kwargs,
):
    """Run Multiwfn conceptual DFT (CDFT) analysis.

    Requires three wavefunction files given via -f in the order
    N, N+1, N-1 charge states, e.g.:

        chemsmart run multiwfn -f mol_N.fchk -f mol_Np1.fchk \\
            -f mol_Nm1.fchk -l mol cdft

    In batch mode (-d), files are paired into charge-state triples by the
    --n-pattern/--np1-pattern/--nm1-pattern regexes (each with one capture
    group for the molecule id); molecules with incomplete states are
    skipped with a warning.
    """
    job_settings = ctx.obj["job_settings"]
    job_settings.jobtype = "cdft"
    ctx.obj["n_pattern"] = n_pattern
    ctx.obj["np1_pattern"] = np1_pattern
    ctx.obj["nm1_pattern"] = nm1_pattern
    logger.info(f"Multiwfn CDFT settings: {job_settings.__dict__}")
    return build_cdft_jobs(ctx, skip_completed)
