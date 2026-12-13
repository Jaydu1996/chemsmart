"""
Multiwfn input writer module.

Writes the files Multiwfn needs in its running directory:
- ``settings.ini``: forces silent batch execution (``isilent=1``) and
  sets the thread count. When a ``settings.ini`` from the Multiwfn
  installation is available, it is copied and patched; otherwise a
  minimal one is written.
- keystroke script: the interactive menu sequence piped to Multiwfn's
  standard input.
"""

import logging
import os
import re

from chemsmart.utils.repattern import multiwfn_ini_integer_option_pattern

logger = logging.getLogger(__name__)


class MultiwfnInputWriter:
    """
    Writer for Multiwfn job input files.

    Args:
        job: MultiwfnJob instance whose inputs are written.
        num_threads: Number of threads for settings.ini. If None, the
            job's settings value is used, falling back to 1.
        source_settings_ini: Optional path to Multiwfn's own settings.ini
            (e.g. from the installation directory), which is copied and
            patched instead of writing a minimal file.
    """

    def __init__(self, job, num_threads=None, source_settings_ini=None):
        self.job = job
        if num_threads is None:
            num_threads = job.settings.num_threads
        self.num_threads = num_threads if num_threads is not None else 1
        self.source_settings_ini = source_settings_ini

    def write(self, target_directory=None):
        """
        Write settings.ini and the keystroke script.

        Args:
            target_directory: Directory to write into. Defaults to the
                job folder.
        """
        if target_directory is None:
            target_directory = self.job.folder
        self._write_settings_ini(target_directory)
        self._write_keystrokes(target_directory)

    def _write_settings_ini(self, target_directory):
        """Write Multiwfn's settings.ini with silent-mode enabled."""
        settings_ini = os.path.join(target_directory, "settings.ini")
        logger.info(f"Writing Multiwfn settings.ini to: {settings_ini}")
        if self.source_settings_ini is not None and os.path.exists(
            self.source_settings_ini
        ):
            logger.debug(
                f"Patching Multiwfn settings.ini from source: "
                f"{self.source_settings_ini}"
            )
            with open(
                self.source_settings_ini, "r", encoding="gbk", errors="replace"
            ) as f:
                text = f.read()
            text = self._set_integer_option(text, "nthreads", self.num_threads)
            text = self._set_integer_option(text, "isilent", 1)
            with open(settings_ini, "w", encoding="gbk") as f:
                f.write(text)
        else:
            with open(settings_ini, "w") as f:
                f.write(f"nthreads= {self.num_threads}\n")
                # isilent=1 suppresses GUI popups so batch runs
                # do not block
                f.write("isilent= 1\n")

    @staticmethod
    def _set_integer_option(text, option, value):
        pattern = multiwfn_ini_integer_option_pattern.format(
            option=re.escape(option)
        )
        replacement = rf"\g<1>{value}"
        if re.search(pattern, text):
            return re.sub(pattern, replacement, text)
        return f"{text.rstrip()}\n{option}= {value}\n"

    def _write_keystrokes(self, target_directory):
        """Write the interactive menu keystroke sequence for the job."""
        keystroke_file = os.path.join(
            target_directory, f"{self.job.label}.txt"
        )
        logger.info(f"Writing Multiwfn keystroke script to: {keystroke_file}")
        keystrokes = self.job.keystroke_inputs()
        logger.debug(f"Multiwfn keystroke sequence: {keystrokes}")
        with open(keystroke_file, "w") as f:
            for keystroke in keystrokes:
                f.write(f"{keystroke}\n")
