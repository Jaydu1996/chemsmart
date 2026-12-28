"""
Multiwfn job runner implementation.

Multiwfn is an interactive, menu-driven program. The runner drives it by
piping a keystroke script to its standard input and capturing its
standard output to the job's output file. A ``settings.ini`` with
``isilent=1`` is written into the running directory first so that no GUI
popups block batch execution.
"""

import logging
import os
import subprocess
from contextlib import suppress
from functools import lru_cache
from glob import glob
from shutil import SameFileError, copy, which
from tempfile import TemporaryDirectory

from chemsmart.jobs.job import JobFailedError
from chemsmart.jobs.multiwfn.writer import MultiwfnInputWriter
from chemsmart.jobs.runner import JobRunner
from chemsmart.settings.executable import GaussianExecutable, MultiwfnExecutable

logger = logging.getLogger(__name__)


class MultiwfnJobRunner(JobRunner):
    """Job runner for Multiwfn wavefunction analysis jobs."""

    PROGRAM = "MULTIWFN"
    JOBTYPES = ["multiwfncdft", "multiwfnalie", "multiwfnpipop"]

    FAKE = False
    SCRATCH = False

    def __init__(
        self, server, scratch=None, fake=False, scratch_dir=None, **kwargs
    ):
        if scratch is None:
            scratch = self.SCRATCH
        super().__init__(
            server=server,
            scratch=scratch,
            scratch_dir=scratch_dir,
            fake=fake,
            **kwargs,
        )
        logger.debug(f"Multiwfn jobrunner server: {self.server}")
        logger.debug(f"Multiwfn jobrunner scratch: {self.scratch}")
        logger.debug(f"Multiwfn jobrunner fake mode: {self.fake}")

    @property
    @lru_cache(maxsize=12)
    def executable(self):
        try:
            logger.info(
                f"Obtaining Multiwfn executable from server: "
                f"{self.server.name}"
            )
            return MultiwfnExecutable.from_servername(
                servername=self.server.name
            )
        except FileNotFoundError as exc:
            logger.error(
                f"No server file {self.server} is found for Multiwfn: {exc}\n"
                f"Available servers: {MultiwfnExecutable.available_servers}"
            )
            raise

    def _prerun(self, job):
        os.makedirs(job.folder, exist_ok=True)
        job.backup()
        self._assign_variables(job)
        self._stage_wavefunction_files(job)

    def _assign_variables(self, job):
        self.job_outputfile = os.path.abspath(job.outputfile)
        self.job_errfile = os.path.abspath(job.errfile)

        if self.scratch and self.scratch_dir:
            self._set_up_variables_in_scratch(job)
        else:
            self._set_up_variables_in_job_directory(job)

        if self.executable and self.executable.local_run is not None:
            logger.info(f"Multiwfn local run is {self.executable.local_run}.")
            job.local = self.executable.local_run

        logger.debug(f"Multiwfn running directory: {self.running_directory}")
        logger.debug(f"Multiwfn keystroke input: {self.job_inputfile}")
        logger.debug(f"Multiwfn output path: {self.job_outputfile}")
        logger.debug(f"Multiwfn error path: {self.job_errfile}")

    def _set_up_variables_in_scratch(self, job):
        scratch_job_dir = os.path.join(self.scratch_dir, job.execution_name)
        if not os.path.exists(scratch_job_dir):
            with suppress(FileExistsError):
                os.makedirs(scratch_job_dir)
        self.running_directory = scratch_job_dir
        self.job_inputfile = os.path.abspath(
            os.path.join(scratch_job_dir, f"{job.label}.txt")
        )

    def _set_up_variables_in_job_directory(self, job):
        self.running_directory = job.folder
        self.job_inputfile = os.path.abspath(job.inputfile)

    def _stage_wavefunction_files(self, job):
        """Prepare formatted wavefunctions in the running directory."""
        for filename, runtime_name in zip(job.filenames, job.wavefunction_files):
            if filename.lower().endswith(".chk"):
                if not self.fake:
                    self._format_checkpoint(job, filename, runtime_name)
                continue
            with suppress(SameFileError):
                logger.info(
                    f"Copying wavefunction file {filename} to "
                    f"{self.running_directory}"
                )
                copy(filename, self.running_directory)

    def _format_checkpoint(self, job, filename, runtime_name):
        env = self._update_os_environ(job)
        formchk = which("formchk", path=env.get("PATH"))
        if formchk is None:
            with suppress(FileNotFoundError, KeyError, ValueError):
                gaussian = GaussianExecutable.from_servername(self.servername)
                if gaussian.executable_folder:
                    formchk = which("formchk", path=gaussian.executable_folder)
        if formchk is None:
            raise JobFailedError(
                f"Cannot read {filename}: Gaussian formchk was not found. "
                "Add it to PATH or configure GAUSSIAN.EXEFOLDER."
            )

        logger.info(
            "Converting Gaussian checkpoint %s to %s", filename, runtime_name
        )
        run_directory = os.path.abspath(self.running_directory)
        destination = os.path.join(run_directory, runtime_name)
        with TemporaryDirectory(dir=run_directory) as temporary:
            output = os.path.join(temporary, runtime_name)
            try:
                result = subprocess.run(
                    [
                        os.path.abspath(formchk),
                        os.path.abspath(filename),
                        output,
                    ],
                    cwd=temporary,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    errors="replace",
                )
                if (
                    result.returncode
                    or not os.path.isfile(output)
                    or os.path.getsize(output) == 0
                ):
                    detail = result.stderr.strip() or result.stdout.strip()
                    raise JobFailedError(
                        f"formchk failed for {filename} (exit {result.returncode}): "
                        f"{detail or 'no formatted checkpoint was written'}."
                    )
                os.replace(output, destination)
            except OSError as error:
                raise JobFailedError(
                    f"formchk failed for {filename}: {error}"
                ) from error

    def _num_threads(self, job):
        if job.settings.num_threads is not None:
            return job.settings.num_threads
        return self.num_cores

    def _write_input(self, job):
        logger.info(f"Writing Multiwfn input for job: {job.label}")
        writer = MultiwfnInputWriter(
            job=job,
            num_threads=self._num_threads(job),
            source_settings_ini=self._source_settings_ini(),
        )
        writer.write(target_directory=self.running_directory)

    def _source_settings_ini(self):
        """Return Multiwfn's installed settings.ini when available."""
        executable_folder = self.executable.executable_folder
        if executable_folder is None:
            return None
        candidate = os.path.join(
            os.path.expanduser(executable_folder), "settings.ini"
        )
        return candidate if os.path.exists(candidate) else None

    def _update_os_environ(self, job):
        """Set Multiwfnpath so Multiwfn can locate installation resources."""
        env = super()._update_os_environ(job)
        executable_folder = self.executable.executable_folder
        if executable_folder is not None:
            env["Multiwfnpath"] = os.path.expanduser(executable_folder)
            logger.debug(f"Multiwfnpath set to {env['Multiwfnpath']}")
        return env

    def _get_command(self, job):
        executable = self.executable.get_executable()
        command = [
            executable,
            job.primary_wavefunction_file,
            "-nt",
            str(self._num_threads(job)),
            "-silent",
        ]
        logger.debug(f"Generated Multiwfn command: {command}")
        return command

    def _create_process(self, job, command, env):
        logger.info(
            f"Executing Multiwfn command: {' '.join(command)}\n"
            f"Piping keystrokes from: {self.job_inputfile}\n"
            f"Writing output file to: {self.job_outputfile}\n"
            f"Writing err file to: {self.job_errfile}"
        )
        with (
            open(self.job_inputfile, "r") as stdin,
            open(self.job_outputfile, "w") as out,
            open(self.job_errfile, "w") as err,
        ):
            return subprocess.Popen(
                command,
                stdin=stdin,
                stdout=out,
                stderr=err,
                env=env,
                cwd=self.running_directory,
            )

    def _postrun(self, job, **kwargs):
        if self.scratch:
            logger.debug(
                f"Copying Multiwfn scratch files from: "
                f"{self.running_directory}"
            )
            for filepath in glob(os.path.join(self.running_directory, "*")):
                destination = os.path.join(
                    job.folder, os.path.basename(filepath)
                )
                if os.path.abspath(filepath) == os.path.abspath(destination):
                    continue
                logger.info(
                    f"Copying Multiwfn file {filepath} to {job.folder}"
                )
                with suppress(IsADirectoryError):
                    copy(filepath, job.folder)
        self._write_analysis_outputs(job)

    def _write_analysis_outputs(self, job):
        """Validate and parse the analysis output, then write CSV files."""
        output = job.output
        if output is None:
            message = (
                f"Multiwfn job {job.label} failed: analysis output "
                f"{job.analysis_outputfile} was not written. See {job.errfile}."
            )
            logger.error(message)
            raise JobFailedError(message)
        if not output.normal_termination:
            message = (
                f"Multiwfn job {job.label} failed: complete results were not "
                f"found in {job.analysis_outputfile}. See {job.errfile}."
            )
            logger.error(message)
            raise JobFailedError(message)
        output.write_csvs(folder=job.folder, label=job.label)


class FakeMultiwfnJobRunner(MultiwfnJobRunner):
    """Fake Multiwfn runner for CLI, submit, and parser smoke tests."""

    FAKE = True

    def __init__(self, server, scratch=None, fake=True, **kwargs):
        super().__init__(server=server, scratch=scratch, fake=fake, **kwargs)

    @property
    @lru_cache(maxsize=12)
    def executable(self):
        return MultiwfnExecutable(executable_folder=None, local_run=True)

    def _set_up_variables_in_scratch(self, job):
        scratch_job_dir = os.path.join(self.scratch_dir, job.execution_name)
        if not os.path.exists(scratch_job_dir):
            with suppress(FileExistsError):
                os.makedirs(scratch_job_dir)
        self.running_directory = scratch_job_dir
        self._append_suffix_to_job_label(job, "_fake")
        self.job_inputfile = os.path.abspath(
            os.path.join(scratch_job_dir, f"{job.label}.txt")
        )

    def _set_up_variables_in_job_directory(self, job):
        self.running_directory = job.folder
        self._append_suffix_to_job_label(job, "_fake")
        self.job_inputfile = os.path.abspath(
            os.path.join(job.folder, f"{job.label}.txt")
        )
        self.job_outputfile = os.path.abspath(
            os.path.join(job.folder, f"{job.label}.out")
        )
        self.job_errfile = os.path.abspath(
            os.path.join(job.folder, f"{job.label}.err")
        )

    def run(self, job, **kwargs):
        self._prerun(job=job)
        self._write_input(job=job)
        command = self._get_command(job)
        analysis_outputfile = os.path.join(
            self.running_directory, os.path.basename(job.analysis_outputfile)
        )
        FakeMultiwfn(
            inputfile=self.job_inputfile,
            outputfile=self.job_outputfile,
            analysis_outputfile=analysis_outputfile,
            errfile=self.job_errfile,
            command=command,
            jobtype=job.settings.jobtype,
        ).run()
        self._postrun(job=job)
        self._postrun_cleanup(job=job)
        return 0


class FakeMultiwfn:
    """Small fake Multiwfn execution simulator."""

    def __init__(
        self,
        inputfile,
        outputfile,
        errfile,
        command,
        jobtype,
        analysis_outputfile=None,
    ):
        self.inputfile = inputfile
        self.outputfile = outputfile
        self.analysis_outputfile = analysis_outputfile or outputfile
        self.errfile = errfile
        self.command = command
        self.jobtype = jobtype

    def run(self):
        if not os.path.exists(self.inputfile):
            raise FileNotFoundError(f"File {self.inputfile} not found.")
        with open(self.outputfile, "w") as out:
            out.write(
                "------------------------------------------------------------\n"
            )
            out.write("* Multiwfn version 0.0.0 (Fake)\n")
            out.write(
                f"program call               : {' '.join(self.command)}\n"
            )
            out.write(
                "------------------------------------------------------------\n"
            )
            if self.analysis_outputfile == self.outputfile:
                out.write(self._fake_body())
            out.write("* finished run (fake Multiwfn)\n")
        if self.analysis_outputfile != self.outputfile:
            with open(self.analysis_outputfile, "w") as out:
                out.write(self._fake_body())
        with open(self.errfile, "w") as err:
            err.write("")
        return 0

    def _fake_body(self):
        if self.jobtype == "alie":
            return (
                " The number of surface minima:    2\n"
                "   #       a.u.         eV      kcal/mol           "
                "X/Y/Z coordinate(Angstrom)\n"
                "     1  0.39719555   10.808241  249.244182      "
                "-5.792154  -1.419872  -0.166983\n"
                "     2  0.49943501   13.590318  313.400460      "
                "-6.348513  -2.368606   2.652485\n"
                " The number of surface maxima:    1\n"
            )
        if self.jobtype == "pipop":
            return (
                " Total number of pi orbitals:    3\n"
                " Total number of electrons in pi orbitals:   6.000000\n"
                " Population of atoms:\n"
                " Atom     1(C )    Population:  0.81261451    "
                "Net charge:  5.18738549\n"
                " Atom     2(H )    Population:  0.00441795    "
                "Net charge:  0.99558205\n"
                " Total net charge:  6.00000000\n"
                "               ---------- Mulliken population analysis "
                "----------\n"
            )
        return (
            " Hirshfeld charges, condensed Fukui functions and condensed "
            "dual descriptors\n"
            ' Units used below are "e" (elementary charge)\n'
            "     Atom     q(N)    q(N+1)   q(N-1)     f-       f+       "
            "f0      CDD\n"
            "     1(C )   0.0215   0.0160   0.0552   0.0338   0.0054   "
            "0.0196  -0.0283\n"
            "     2(H )   0.0486   0.0436   0.0779   0.0292   0.0050   "
            "0.0171  -0.0242\n"
            "\n"
            " Condensed local electrophilicity/nucleophilicity index "
            "(e*eV)\n"
            "     Atom              Electrophilicity          "
            "Nucleophilicity\n"
            "     1(C )                  0.02040                  "
            "0.04751\n"
            "     2(H )                  0.03114                  "
            "0.04908\n"
            "\n"
            " Condensed local softness (e/Hartree), relative "
            "electrophilicity/nucleophilicity (dimensionless) and "
            "condensed local hyper-softness (e/Hartree^2)\n"
            "     Atom         s-          s+          s0        s+/s-     "
            "  s-/s+       s(2)\n"
            "     1(C )      0.2899      0.0467      0.1683      0.1611    "
            "  6.2089     -2.0876\n"
            "     2(H )      0.2508      0.0431      0.1469      0.1718    "
            "  5.8219     -1.7832\n"
            "\n"
            " E(N):     -977.927638 Hartree\n"
            " E(N+1):     -978.048630 Hartree\n"
            " E(N-1):     -977.690165 Hartree\n"
            " First vertical IP:     0.237473 Hartree,    6.4620 eV\n"
            " First vertical EA:     0.120992 Hartree,    3.2924 eV\n"
            " Hardness (=fundamental gap):    0.116481 Hartree,    "
            "3.1696 eV\n"
            " Softness:      8.585062 Hartree^-1,    0.3155 eV^-1\n"
            " Electrophilicity index:    0.137894 Hartree,    3.7523 eV\n"
            " Nucleophilicity index:     0.051711 Hartree,    1.4071 eV\n"
        )
