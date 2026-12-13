"""
Multiwfn job settings module.

This module contains the MultiwfnJobSettings class for configuring
Multiwfn wavefunction analysis jobs.
"""

import logging

logger = logging.getLogger(__name__)


class MultiwfnJobSettings:
    """
    Settings for Multiwfn job configuration.

    Attributes:
        jobtype (str): Analysis task to run. One of:
            - ``cdft``: conceptual DFT analysis (main function 22, option 2),
              Hirshfeld-charge-based three-state finite difference. Requires
              three wavefunction files (N, N+1, N-1 charge states).
            - ``alie``: average local ionization energy on the molecular
              surface (main function 12).
            - ``pipop``: atomic pi electron population via Pipek-Mezey
              localized orbitals (main function 19).
        num_threads (int | None): Number of threads written to Multiwfn's
            ``settings.ini``. If None, the job runner uses the server's
            core count.
    """

    JOBTYPES = ["cdft", "alie", "pipop"]

    def __init__(self, jobtype=None, num_threads=None):
        """
        Initialize Multiwfn job settings.

        Args:
            jobtype: Analysis task, one of MultiwfnJobSettings.JOBTYPES.
            num_threads: Threads for Multiwfn's settings.ini.
        """
        if jobtype is not None and jobtype not in self.JOBTYPES:
            raise ValueError(
                f"Multiwfn jobtype must be one of {self.JOBTYPES}, "
                f"but is {jobtype} instead!"
            )
        if num_threads is not None and (
            isinstance(num_threads, bool)
            or not isinstance(num_threads, int)
            or num_threads < 1
        ):
            raise ValueError(
                "Multiwfn num_threads must be a positive integer."
            )
        self.jobtype = jobtype
        self.num_threads = num_threads

    def copy(self):
        """
        Create a copy of the settings.

        Returns:
            MultiwfnJobSettings: New instance with copied parameters.
        """
        return MultiwfnJobSettings(
            jobtype=self.jobtype, num_threads=self.num_threads
        )

    @classmethod
    def default(cls):
        """
        Create default Multiwfn job settings.

        Returns:
            MultiwfnJobSettings: Instance with default values.
        """
        return cls(jobtype="cdft", num_threads=None)

    @classmethod
    def from_dict(cls, settings_dict):
        """
        Create settings instance from dictionary.

        Args:
            settings_dict: Dictionary containing setting parameters.

        Returns:
            MultiwfnJobSettings: New instance created from dictionary.
        """
        return cls(**settings_dict)
