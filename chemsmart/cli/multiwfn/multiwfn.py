"""
CLI for Multiwfn wavefunction analysis jobs.

Multiwfn is an interactive, menu-driven program for wavefunction
analysis. CHEMSMART drives it by piping keystroke sequences to its
standard input. Multiwfn is not installed by CHEMSMART: download it from
http://sobereva.com/multiwfn (available for Windows, Linux, macOS) and
configure the MULTIWFN section of your server YAML (EXEFOLDER pointing
to your Multiwfn installation directory).
"""

import functools
import glob
import logging
import os
import re

import click

from chemsmart.cli.job import click_filenames_options
from chemsmart.jobs.multiwfn.job import MultiwfnCDFTJob
from chemsmart.jobs.multiwfn.settings import MultiwfnJobSettings
from chemsmart.utils.cli import MyGroup
from chemsmart.utils.io import clean_label

logger = logging.getLogger(__name__)


def click_multiwfn_folder_options(f):
    """Directory options used by Multiwfn wavefunction inputs."""

    @click.option(
        "-d",
        "--directory",
        default=None,
        help="Directory containing wavefunction files for batch jobs.",
    )
    @click.option(
        "-t",
        "--filetype",
        default=None,
        help="Wavefunction extension for batch jobs; defaults to fchk. "
        "Use chk for Gaussian binary checkpoints.",
    )
    @functools.wraps(f)
    def wrapper_common_options(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper_common_options


def click_multiwfn_label_options(f):
    """Label options used by Multiwfn jobs."""

    @click.option(
        "-l",
        "--label",
        type=str,
        default=None,
        help="Job label for a single wavefunction or CDFT charge-state set.",
    )
    @click.option(
        "-a",
        "--append-label",
        type=str,
        default=None,
        help="Suffix appended to labels derived from input filenames.",
    )
    @functools.wraps(f)
    def wrapper_common_options(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper_common_options


def click_multiwfn_settings_options(f):
    """Common click options for Multiwfn Job Settings."""

    @click.option(
        "-nt",
        "--num-threads",
        type=click.IntRange(min=1),
        default=None,
        help="Number of threads written to Multiwfn's settings.ini. "
        "Defaults to the server's core count.",
    )
    @functools.wraps(f)
    def wrapper_common_options(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper_common_options


@click.group(cls=MyGroup)
@click_filenames_options
@click_multiwfn_folder_options
@click_multiwfn_label_options
@click_multiwfn_settings_options
@click.pass_context
def multiwfn(
    ctx,
    filenames,
    directory,
    filetype,
    label,
    append_label,
    num_threads,
):
    """CLI subcommand for Multiwfn wavefunction analysis jobs.

    Multiwfn must be installed separately (Windows, Linux, macOS builds
    are available from http://sobereva.com/multiwfn) and the MULTIWFN
    section of your server YAML must point EXEFOLDER to your Multiwfn
    installation directory.

    Single-molecule mode: pass wavefunction file(s) with -f.
    Batch mode: pass a directory with -d; each wavefunction file inside
    becomes a separate job (CDFT batches instead pair three charge-state
    files per molecule by filename patterns).

    Gaussian .chk inputs are converted during execution using formchk.
    """
    ctx.ensure_object(dict)

    if filenames and directory is not None:
        raise click.UsageError(
            "Cannot specify both -f/--filenames and -d/--directory. "
            "Choose one."
        )
    if not filenames and directory is None:
        raise click.UsageError(
            "Must provide wavefunction file(s) via -f/--filenames or a "
            "batch directory via -d/--directory."
        )

    if label is not None and append_label is not None:
        raise click.UsageError(
            "Only give label or append-label, but not both!"
        )
    if directory is not None and label is not None:
        raise click.UsageError(
            "--label applies to one job and cannot be used in batch mode; "
            "use --append-label to suffix labels derived from filenames."
        )

    job_settings = MultiwfnJobSettings(num_threads=num_threads)

    ctx.obj["job_settings"] = job_settings
    ctx.obj["filenames"] = list(filenames) if filenames else None
    ctx.obj["directory"] = directory
    ctx.obj["filetype"] = filetype if filetype is not None else "fchk"
    ctx.obj["label"] = label
    ctx.obj["append_label"] = append_label


@multiwfn.result_callback()
@click.pass_context
def multiwfn_process_pipeline(ctx, *args, **kwargs):
    kwargs.update({"subcommand": ctx.invoked_subcommand})
    ctx.obj[ctx.info_name] = kwargs
    return args[0]


def _batch_files(ctx):
    """Collect batch input files from the directory stored on the context."""
    directory = ctx.obj["directory"]
    filetype = ctx.obj["filetype"]
    files = sorted(
        glob.glob(os.path.join(directory, f"*.{filetype.lstrip('.')}"))
    )
    if not files:
        raise click.UsageError(
            f"No .{filetype.lstrip('.')} files found in directory "
            f"{directory}."
        )
    return files


def _label_from_filename(filename, append_label=None):
    """Derive a job label from an input filename."""
    label = os.path.splitext(os.path.basename(filename))[0]
    if append_label is not None:
        label = f"{label}_{append_label}"
    return clean_label(label)


def build_file_jobs(ctx, job_cls, skip_completed):
    """
    Build one job per wavefunction file (single or batch mode).

    Args:
        ctx: Click context carrying multiwfn options.
        job_cls: MultiwfnJob subclass to instantiate.
        skip_completed: Skip completed jobs when True.

    Returns:
        MultiwfnJob or list[MultiwfnJob].
    """
    job_settings = ctx.obj["job_settings"]
    label = ctx.obj["label"]
    append_label = ctx.obj["append_label"]

    if ctx.obj["directory"] is not None:
        jobs = []
        for filename in _batch_files(ctx):
            job_label = _label_from_filename(filename, append_label)
            logger.info(f"Creating job {job_label}")
            job = job_cls(
                filenames=[filename],
                settings=job_settings,
                label=job_label,
                skip_completed=skip_completed,
            )
            job.consolidated_output = ctx.obj.get("consolidated_output")
            job.cdft_dir = ctx.obj.get("cdft_dir")
            jobs.append(job)
        return jobs

    filenames = ctx.obj["filenames"]
    if len(filenames) > 1:
        raise click.UsageError(
            f"{job_cls.__name__} accepts exactly one wavefunction file, "
            f"but {len(filenames)} were given."
        )
    job_label = (
        clean_label(label)
        if label is not None
        else _label_from_filename(filenames[0], append_label)
    )
    logger.info(f"Creating job {job_label}")
    return job_cls(
        filenames=filenames,
        settings=job_settings,
        label=job_label,
        skip_completed=skip_completed,
    )


def build_cdft_jobs(ctx, skip_completed):
    """
    Build CDFT jobs from three charge-state wavefunction files.

    Single mode: the three -f files are used as N, N+1, N-1 states.
    Batch mode: files in -d are grouped into charge-state triples by
    matching the stored filename patterns; molecules with incomplete
    states are skipped with a warning.

    Args:
        ctx: Click context carrying multiwfn options.
        skip_completed: Skip completed jobs when True.

    Returns:
        MultiwfnCDFTJob or list[MultiwfnCDFTJob].
    """
    job_settings = ctx.obj["job_settings"]
    label = ctx.obj["label"]
    append_label = ctx.obj["append_label"]

    if ctx.obj["directory"] is not None:
        triples = _pair_charge_state_files(ctx)
        jobs = []
        for mol_id, (n_file, np1_file, nm1_file) in triples:
            job_label = _label_from_filename(n_file, append_label)
            logger.info(
                f"Creating CDFT job {job_label} from states "
                f"N={os.path.basename(n_file)}, "
                f"N+1={os.path.basename(np1_file)}, "
                f"N-1={os.path.basename(nm1_file)}"
            )
            jobs.append(
                MultiwfnCDFTJob(
                    filenames=[n_file, np1_file, nm1_file],
                    settings=job_settings,
                    label=job_label,
                    skip_completed=skip_completed,
                )
            )
        if not jobs:
            raise click.UsageError(
                "No complete charge-state triples (N, N+1, N-1) were found "
                "in the batch directory. Check the --n-pattern, "
                "--np1-pattern and --nm1-pattern options."
            )
        return jobs

    filenames = ctx.obj["filenames"]
    if len(filenames) != 3:
        raise click.UsageError(
            "cdft requires exactly three wavefunction files given via -f "
            "in the order N, N+1, N-1 charge states, "
            f"but {len(filenames)} were given."
        )
    job_label = (
        clean_label(label)
        if label is not None
        else _label_from_filename(filenames[0], append_label)
    )
    logger.info(f"Creating CDFT job {job_label}")
    return MultiwfnCDFTJob(
        filenames=filenames,
        settings=job_settings,
        label=job_label,
        skip_completed=skip_completed,
    )


def _pair_charge_state_files(ctx):
    """
    Group batch files into (N, N+1, N-1) triples by filename patterns.

    Each pattern must contain one capture group that extracts the
    molecule identifier. Triples are returned sorted by identifier;
    incomplete molecules are skipped with a warning.

    Returns:
        list[tuple]: (mol_id, (n_file, np1_file, nm1_file)) entries.
    """
    files = _batch_files(ctx)
    patterns = {
        "N": ctx.obj["n_pattern"],
        "N+1": ctx.obj["np1_pattern"],
        "N-1": ctx.obj["nm1_pattern"],
    }
    compiled_patterns = {}
    for state, pattern in patterns.items():
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise click.UsageError(
                f"Invalid regex for charge state {state}: {exc}"
            ) from exc
        if compiled.groups != 1:
            raise click.UsageError(
                f"Regex for charge state {state} must contain exactly one "
                f"capture group, but contains {compiled.groups}."
            )
        compiled_patterns[state] = compiled

    matched = {state: {} for state in patterns}
    for filename in files:
        basename = os.path.basename(filename)
        state_matches = []
        for state, pattern in compiled_patterns.items():
            match = pattern.search(basename)
            if match:
                state_matches.append((state, match.group(1)))
        if len(state_matches) > 1:
            states = ", ".join(state for state, _ in state_matches)
            raise click.UsageError(
                f"Batch file {basename!r} matches multiple charge states "
                f"({states}); use unambiguous pairing patterns."
            )
        if state_matches:
            state, mol_id = state_matches[0]
            if not mol_id:
                raise click.UsageError(
                    f"Pairing pattern for {state} captured an empty molecule "
                    f"identifier from {basename!r}."
                )
            if mol_id in matched[state]:
                raise click.UsageError(
                    f"Multiple {state} files match molecule identifier "
                    f"{mol_id!r}: {matched[state][mol_id]!r} and {filename!r}."
                )
            matched[state][mol_id] = filename

    triples = []
    all_ids = sorted(
        set().union(*(set(v) for v in matched.values())),
        key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x),
    )
    for mol_id in all_ids:
        files_by_state = [matched[state].get(mol_id) for state in patterns]
        if all(f is not None for f in files_by_state):
            triples.append((mol_id, tuple(files_by_state)))
        else:
            logger.warning(
                f"Skipping molecule {mol_id}: incomplete charge states "
                f"(found {sum(f is not None for f in files_by_state)}/3)."
            )
    return triples
