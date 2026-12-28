"""
Multiwfn job implementation.

This module contains job classes for running Multiwfn wavefunction
analysis tasks (conceptual DFT descriptors, ALIE surface analysis, and
atomic pi electron populations) through the CHEMSMART framework.

Multiwfn is an interactive, menu-driven program. CHEMSMART drives it by
piping keystroke sequences to its standard input, so each job type is
defined by its input wavefunction file(s) and its menu keystroke
sequence. Users must install Multiwfn themselves (available for Windows,
Linux, and macOS from http://sobereva.com/multiwfn) and configure the
MULTIWFN section of their server YAML.
"""

import logging
import os
from glob import glob
from typing import Type

from chemsmart.io.multiwfn.alie import MultiwfnALIEOutputFile
from chemsmart.io.multiwfn.cdft import MultiwfnCDFTOutputFile
from chemsmart.io.multiwfn.fchk import parse_fchk_atoms
from chemsmart.io.multiwfn.pipop import MultiwfnPiPopOutputFile
from chemsmart.jobs.job import Job
from chemsmart.jobs.multiwfn.settings import MultiwfnJobSettings

logger = logging.getLogger(__name__)


class MultiwfnJob(Job):
    """Base class for Multiwfn wavefunction analysis jobs."""

    PROGRAM = "MULTIWFN"
    TYPE = "multiwfn"
    JOBTYPE = "cdft"
    OUTPUT_CLASS = None

    WAVEFUNCTION_EXTENSIONS = (
        ".chk",
        ".fchk",
        ".fch",
        ".wfn",
        ".wfx",
        ".molden",
        ".gms",
        ".mwfn",
    )

    def __init__(
        self,
        filenames=None,
        settings=None,
        label=None,
        jobrunner=None,
        **kwargs,
    ):
        """
        Initialize MultiwfnJob.

        Args:
            filenames: List of input wavefunction files.
            settings: MultiwfnJobSettings instance.
            label: Job label for identification.
            jobrunner: Job runner instance.
            **kwargs: Additional keyword arguments.
        """
        if settings is not None and not isinstance(
            settings, MultiwfnJobSettings
        ):
            raise ValueError(
                f"Settings must be instance of {MultiwfnJobSettings} for "
                f"{self.__class__.__name__}, but is {settings} instead!"
            )
        if settings is not None and settings.jobtype not in (
            None,
            self.JOBTYPE,
        ):
            raise ValueError(
                f"{self.__class__.__name__} requires jobtype "
                f"{self.JOBTYPE!r}, but got {settings.jobtype!r}."
            )
        if settings is None:
            settings = MultiwfnJobSettings(jobtype=self.JOBTYPE)

        if filenames is None or len(filenames) == 0:
            raise ValueError(
                "No wavefunction files provided for Multiwfn job. "
                "Please provide at least one file."
            )
        if not isinstance(filenames, (list, tuple)):
            filenames = [filenames]
        filenames = list(filenames)
        self._validate_files(filenames)

        if label is None:
            label = os.path.splitext(os.path.basename(filenames[0]))[0]
        self.label = label

        super().__init__(
            molecule=None, label=label, jobrunner=jobrunner, **kwargs
        )

        self.settings = settings.copy()
        self.settings.jobtype = self.JOBTYPE
        self.filenames = filenames

    def _validate_files(self, filenames):
        """Validate input existence, formats, and unique runtime names."""
        runtime_names = set()
        for filename in filenames:
            if not os.path.exists(filename):
                raise FileNotFoundError(
                    f"File {filename} does not exist for Multiwfn job."
                )
            if not filename.lower().endswith(self.WAVEFUNCTION_EXTENSIONS):
                raise ValueError(
                    f"Unsupported file format for Multiwfn: {filename}.\n"
                    f"Supported formats are "
                    f"{', '.join(self.WAVEFUNCTION_EXTENSIONS)}"
                )
            runtime_file = self._runtime_wavefunction_name(filename)
            runtime_name = os.path.normcase(runtime_file)
            if runtime_name in runtime_names:
                raise ValueError(
                    "Wavefunction files in one Multiwfn job must have unique "
                    f"basenames after checkpoint conversion; {runtime_file!r} "
                    "would be written more than once in the run directory."
                )
            runtime_names.add(runtime_name)

    @staticmethod
    def _runtime_wavefunction_name(filename):
        basename = os.path.basename(filename)
        stem, extension = os.path.splitext(basename)
        return f"{stem}.fchk" if extension.lower() == ".chk" else basename

    @classmethod
    def settings_class(cls) -> Type[MultiwfnJobSettings]:
        """Return the settings class for this job type."""
        return MultiwfnJobSettings

    def _determine_folder(self):
        folder = os.path.abspath(os.getcwd())
        if self.label:
            folder = os.path.join(folder, self.label)
        return folder

    def base_folder(self):
        return self._determine_folder()

    @property
    def inputfile(self):
        """Keystroke script file piped to Multiwfn's standard input."""
        return os.path.join(self.folder, f"{self.label}.txt")

    @property
    def settings_ini(self):
        """Multiwfn settings.ini written into the running directory."""
        return os.path.join(self.folder, "settings.ini")

    @property
    def outputfile(self):
        """Output file capturing Multiwfn's standard output."""
        return os.path.join(self.folder, f"{self.label}.out")

    @property
    def analysis_outputfile(self):
        """File containing the results consumed by the output parser."""
        return self.outputfile

    @property
    def errfile(self):
        return os.path.join(self.folder, f"{self.label}.err")

    @property
    def wavefunction_files(self):
        """Wavefunction file names as used inside the running directory."""
        return [self._runtime_wavefunction_name(f) for f in self.filenames]

    @property
    def primary_wavefunction_file(self):
        """Wavefunction file passed on the Multiwfn command line."""
        return self.wavefunction_files[0]

    def keystroke_inputs(self):
        """Return the interactive menu keystrokes for this job."""
        raise NotImplementedError

    def _backup_files(self, **kwargs):
        folder = self._create_backup_folder_name()
        files = [
            self.inputfile,
            self.settings_ini,
            self.outputfile,
            self.errfile,
        ]
        if self.analysis_outputfile != self.outputfile:
            files.append(self.analysis_outputfile)
        files.extend(glob(os.path.join(self.folder, f"{self.label}_*.csv")))
        for filename in dict.fromkeys(files):
            self.backup_file(filename, folder=folder, **kwargs)

    def _output_kwargs(self):
        return {}

    @property
    def output(self):
        """Return the parser for this job's completed analysis output."""
        if self.OUTPUT_CLASS is None or not os.path.exists(
            self.analysis_outputfile
        ):
            logger.debug(
                f"Analysis output file not found: {self.analysis_outputfile}"
            )
            return None
        return self.OUTPUT_CLASS(
            filename=self.analysis_outputfile, **self._output_kwargs()
        )

    def _output(self):
        return self.output

    def _job_is_complete(self):
        output = self.output
        return output is not None and output.normal_termination

    def _run(self, **kwargs):
        logger.info(
            f"Running MultiwfnJob {self} with jobrunner {self.jobrunner}"
        )
        self.jobrunner.run(self, **kwargs)


class MultiwfnCDFTJob(MultiwfnJob):
    """
    Multiwfn conceptual DFT job (main function 22, option 2).

    Computes Hirshfeld-charge-based condensed Fukui functions, condensed
    dual descriptor, local softness, local philicity, and global CDFT
    quantities via finite difference over three charge states (N, N+1,
    N-1 electrons). The input files must be given in that order.
    """

    TYPE = "multiwfncdft"
    JOBTYPE = "cdft"
    OUTPUT_CLASS = MultiwfnCDFTOutputFile

    def __init__(self, filenames=None, **kwargs):
        if isinstance(filenames, (str, os.PathLike)):
            filenames = [filenames]
        if filenames is not None and len(filenames) != 3:
            raise ValueError(
                "MultiwfnCDFTJob requires exactly three wavefunction files "
                "(N, N+1, N-1 charge states), "
                f"but {len(filenames) if filenames else 0} were given!"
            )
        super().__init__(filenames=filenames, **kwargs)

    @property
    def analysis_outputfile(self):
        """CDFT descriptor file written by Multiwfn in its run directory."""
        return os.path.join(self.folder, "CDFT.txt")

    def keystroke_inputs(self):
        n_file, np1_file, nm1_file = self.wavefunction_files
        return ["22", "2", n_file, np1_file, nm1_file, "0", "q"]


class MultiwfnALIEJob(MultiwfnJob):
    """Multiwfn ALIE analysis on the rho = 0.001 a.u. vdW surface."""

    TYPE = "multiwfnalie"
    JOBTYPE = "alie"
    OUTPUT_CLASS = MultiwfnALIEOutputFile

    def _output_kwargs(self):
        atoms = None
        wavefunction_file = self.filenames[0]
        if wavefunction_file.lower().endswith(".chk"):
            wavefunction_file = os.path.join(
                self.folder, self.primary_wavefunction_file
            )
            if not os.path.isfile(wavefunction_file):
                return {"atoms": None}
        if wavefunction_file.lower().endswith((".fchk", ".fch")):
            try:
                atoms = parse_fchk_atoms(wavefunction_file)
            except (OSError, ValueError, IndexError) as exc:
                logger.warning(
                    f"Could not read atomic coordinates from "
                    f"{wavefunction_file} for nearest-atom assignment: {exc}"
                )
        return {"atoms": atoms}

    def keystroke_inputs(self):
        return ["12", "2", "2", "0", "-1", "q"]


class MultiwfnPiPopJob(MultiwfnJob):
    """Multiwfn atomic pi electron population via pi-type LMOs."""

    TYPE = "multiwfnpipop"
    JOBTYPE = "pipop"
    OUTPUT_CLASS = MultiwfnPiPopOutputFile

    def keystroke_inputs(self):
        # Pipek-Mezey localization exports and reloads new.fch before
        # returning to the main menu. Option 2 retains only pi occupations;
        # option 7 -> 5 then performs Mulliken population analysis.
        return [
            "19",
            "1",
            "100",
            "22",
            "-1",
            "0",
            "2",
            "0",
            "7",
            "5",
            "1",
            "n",
            "0",
            "0",
            "q",
        ]
