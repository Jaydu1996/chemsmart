"""Tests for Multiwfn job classes."""

import os
import shutil

import pytest

from chemsmart.jobs.multiwfn.job import (
    MultiwfnALIEJob,
    MultiwfnCDFTJob,
    MultiwfnJob,
    MultiwfnPiPopJob,
)
from chemsmart.jobs.multiwfn.settings import MultiwfnJobSettings


class TestMultiwfnJobBase:
    def test_job_creation(self, multiwfn_fchk_file, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnJob(
            filenames=[multiwfn_fchk_file],
            settings=MultiwfnJobSettings(jobtype="cdft"),
            label="test",
        )
        assert job.PROGRAM == "MULTIWFN"
        assert job.label == "test"
        assert job.folder == os.path.join(os.path.abspath(tmp_path), "test")

    def test_label_derived_from_filename(
        self, multiwfn_fchk_file, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnJob(filenames=[multiwfn_fchk_file])
        assert job.label == "mol"

    def test_default_settings_assigned(
        self, multiwfn_fchk_file, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnJob(filenames=[multiwfn_fchk_file])
        assert job.settings.jobtype == "cdft"

    def test_wrong_settings_type_raises(self, multiwfn_fchk_file):
        with pytest.raises(ValueError, match="Settings"):
            MultiwfnJob(filenames=[multiwfn_fchk_file], settings=object())

    def test_missing_files_raise(self):
        with pytest.raises(ValueError, match="No wavefunction files"):
            MultiwfnJob(filenames=None)
        with pytest.raises(ValueError, match="No wavefunction files"):
            MultiwfnJob(filenames=[])

    def test_nonexistent_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            MultiwfnJob(filenames=[str(tmp_path / "missing.fchk")])

    def test_unsupported_extension_raises(self, tmp_path):
        bad_file = tmp_path / "mol.txt"
        bad_file.write_text("content")
        with pytest.raises(ValueError, match="Unsupported file format"):
            MultiwfnJob(filenames=[str(bad_file)])

    def test_duplicate_basenames_raise(self, tmp_path):
        first = tmp_path / "first" / "mol.fchk"
        second = tmp_path / "second" / "mol.fchk"
        first.parent.mkdir()
        second.parent.mkdir()
        first.write_text("first")
        second.write_text("second")
        with pytest.raises(ValueError, match="unique basenames"):
            MultiwfnCDFTJob(filenames=[str(first), str(second), str(first)])

    def test_binary_checkpoint_name_cannot_collide_with_formatted_input(
        self, tmp_path
    ):
        files = [tmp_path / name for name in ("mol.CHK", "mol.fchk", "ion.fchk")]
        for path in files:
            path.touch()
        with pytest.raises(ValueError, match="mol.fchk.*written more than once"):
            MultiwfnCDFTJob(filenames=[str(path) for path in files])

    def test_base_keystrokes_not_implemented(self, multiwfn_fchk_file):
        job = MultiwfnJob(filenames=[multiwfn_fchk_file])
        with pytest.raises(NotImplementedError):
            job.keystroke_inputs()


class TestMultiwfnCDFTJob:
    def test_requires_three_files(self, multiwfn_fchk_file):
        with pytest.raises(ValueError, match="three"):
            MultiwfnCDFTJob(filenames=[multiwfn_fchk_file])
        with pytest.raises(ValueError, match="three"):
            MultiwfnCDFTJob(filenames=multiwfn_fchk_file)

    def test_type_and_default_settings(self, multiwfn_cdft_files):
        job = MultiwfnCDFTJob(filenames=multiwfn_cdft_files)
        assert job.TYPE == "multiwfncdft"
        assert job.settings.jobtype == "cdft"
        assert job.analysis_outputfile.endswith("CDFT.txt")

    def test_mismatched_settings_raise(self, multiwfn_cdft_files):
        with pytest.raises(ValueError, match="requires jobtype"):
            MultiwfnCDFTJob(
                filenames=multiwfn_cdft_files,
                settings=MultiwfnJobSettings(jobtype="alie"),
            )

    def test_keystroke_sequence(self, multiwfn_cdft_files):
        job = MultiwfnCDFTJob(filenames=multiwfn_cdft_files)
        keystrokes = job.keystroke_inputs()
        assert keystrokes[:2] == ["22", "2"]
        assert keystrokes[2:5] == [
            "mol_N.fchk",
            "mol_Np1.fchk",
            "mol_Nm1.fchk",
        ]
        assert keystrokes[5:] == ["0", "q"]

    def test_keystrokes_use_converted_names_for_binary_checkpoints(self, tmp_path):
        files = [tmp_path / name for name in ("N.chk", "Np1.fchk", "Nm1.CHK")]
        for path in files:
            path.touch()
        job = MultiwfnCDFTJob(filenames=[str(path) for path in files])
        assert job.primary_wavefunction_file == "N.fchk"
        assert job.keystroke_inputs()[2:5] == ["N.fchk", "Np1.fchk", "Nm1.fchk"]


class TestMultiwfnALIEJob:
    def test_type_default_settings_and_keystrokes(self, multiwfn_fchk_file):
        job = MultiwfnALIEJob(filenames=[multiwfn_fchk_file])
        assert job.TYPE == "multiwfnalie"
        assert job.settings.jobtype == "alie"
        assert job.keystroke_inputs() == ["12", "2", "2", "0", "-1", "q"]

    def test_mismatched_settings_raise(self, multiwfn_fchk_file):
        with pytest.raises(ValueError, match="requires jobtype"):
            MultiwfnALIEJob(
                filenames=[multiwfn_fchk_file],
                settings=MultiwfnJobSettings(jobtype="cdft"),
            )


class TestMultiwfnPiPopJob:
    def test_type_default_settings_and_keystrokes(self, multiwfn_fchk_file):
        job = MultiwfnPiPopJob(filenames=[multiwfn_fchk_file])
        assert job.TYPE == "multiwfnpipop"
        assert job.settings.jobtype == "pipop"
        assert job.keystroke_inputs() == [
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


class TestMultiwfnJobCompletion:
    def test_cdft_uses_cdft_txt_not_console_marker(
        self,
        multiwfn_cdft_files,
        sample_cdft_output_file,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnCDFTJob(filenames=multiwfn_cdft_files, label="cdft")
        os.makedirs(job.folder, exist_ok=True)
        with open(job.outputfile, "w") as f:
            f.write("Condensed dual descriptor\n")
        assert not job.is_complete()

        shutil.copyfile(sample_cdft_output_file, job.analysis_outputfile)
        assert job.is_complete()
        assert job.output.filename == job.analysis_outputfile

    def test_cdft_truncated_tables_are_incomplete(
        self,
        multiwfn_cdft_files,
        sample_cdft_output_file,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnCDFTJob(filenames=multiwfn_cdft_files, label="cdft")
        os.makedirs(job.folder, exist_ok=True)
        with open(sample_cdft_output_file) as f:
            contents = f.read()
        with open(job.analysis_outputfile, "w") as f:
            f.write(contents.split("Condensed local softness")[0])
        assert not job.is_complete()

    def test_alie_requires_declared_number_of_minima(
        self, multiwfn_fchk_file, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnALIEJob(filenames=[multiwfn_fchk_file], label="alie")
        os.makedirs(job.folder, exist_ok=True)
        with open(job.outputfile, "w") as f:
            f.write(
                "The number of surface minima: 2\n"
                "1 0.4 10.0 230.0 0.0 0.0 0.0\n"
                "The number of surface maxima: 0\n"
            )
        assert not job.is_complete()

    def test_alie_allows_zero_minima(
        self, multiwfn_fchk_file, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnALIEJob(filenames=[multiwfn_fchk_file], label="alie")
        os.makedirs(job.folder, exist_ok=True)
        with open(job.outputfile, "w") as f:
            f.write(
                "The number of surface minima: 0\n"
                "The number of surface maxima: 0\n"
            )
        assert job.is_complete()

    def test_pipop_requires_summary_values(
        self,
        multiwfn_fchk_file,
        sample_pipop_output_file,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnPiPopJob(filenames=[multiwfn_fchk_file], label="pipop")
        os.makedirs(job.folder, exist_ok=True)
        with open(sample_pipop_output_file) as f:
            contents = f.read()
        with open(job.outputfile, "w") as f:
            f.write(contents.replace("Total net charge:  143.00000000", ""))
        assert not job.is_complete()
