"""
Tests for the ``multiwfn`` CLI command group and its subcommands.

Each test uses :class:`click.testing.CliRunner` to invoke the group and
:mod:`unittest.mock` to intercept the job constructor so that the call
kwargs can be inspected without running an actual Multiwfn job.

Note: the job classes are patched via module objects imported with
importlib, because in ``chemsmart.cli.multiwfn.__init__`` the submodule
names are shadowed by the Click commands of the same name.
"""

import importlib
import os
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from chemsmart.cli.multiwfn import multiwfn
from tests.helpers import run_multiwfn_and_capture_kwargs

alie_module = importlib.import_module("chemsmart.cli.multiwfn.alie")
pipop_module = importlib.import_module("chemsmart.cli.multiwfn.pipop")
multiwfn_module = importlib.import_module("chemsmart.cli.multiwfn.multiwfn")


class TestMultiwfnGroup:
    def test_missing_input_raises(self):
        result = CliRunner().invoke(
            multiwfn, ["alie"], obj={}, standalone_mode=False
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, Exception)

    def test_filenames_and_directory_mutually_exclusive(
        self, multiwfn_fchk_file, wavefunction_batch_directory
    ):
        result = CliRunner().invoke(
            multiwfn,
            [
                "-f",
                multiwfn_fchk_file,
                "-d",
                wavefunction_batch_directory,
                "alie",
            ],
            obj={},
            standalone_mode=False,
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, Exception)


class TestMultiwfnALIECLI:
    def test_single_file_job(self, multiwfn_fchk_file):
        result, kwargs = run_multiwfn_and_capture_kwargs(
            ["-f", multiwfn_fchk_file, "alie"],
            alie_module,
            "MultiwfnALIEJob",
        )
        assert result.exit_code == 0, result.output
        assert kwargs is not None
        assert kwargs["label"] == "mol"
        assert kwargs["settings"].jobtype == "alie"
        assert kwargs["filenames"] == [multiwfn_fchk_file]

    def test_custom_label(self, multiwfn_fchk_file):
        result, kwargs = run_multiwfn_and_capture_kwargs(
            ["-f", multiwfn_fchk_file, "-l", "custom_name", "alie"],
            alie_module,
            "MultiwfnALIEJob",
        )
        assert result.exit_code == 0, result.output
        assert kwargs["label"] == "custom_name"

    def test_append_label(self, multiwfn_fchk_file):
        result, kwargs = run_multiwfn_and_capture_kwargs(
            ["-f", multiwfn_fchk_file, "-a", "extra", "alie"],
            alie_module,
            "MultiwfnALIEJob",
        )
        assert result.exit_code == 0, result.output
        assert kwargs["label"] == "mol_extra"

    def test_num_threads(self, multiwfn_fchk_file):
        result, kwargs = run_multiwfn_and_capture_kwargs(
            ["-f", multiwfn_fchk_file, "-nt", "8", "alie"],
            alie_module,
            "MultiwfnALIEJob",
        )
        assert result.exit_code == 0, result.output
        assert kwargs["settings"].num_threads == 8

    def test_multiple_files_rejected(self, multiwfn_fchk_file):
        result = CliRunner().invoke(
            multiwfn,
            ["-f", multiwfn_fchk_file, "-f", multiwfn_fchk_file, "alie"],
            obj={},
            standalone_mode=False,
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, Exception)

    def test_batch_directory(self, wavefunction_batch_directory):
        with patch.object(alie_module, "MultiwfnALIEJob") as mock_job_cls:
            mock_job_cls.return_value = MagicMock()
            result = CliRunner().invoke(
                multiwfn,
                ["-d", wavefunction_batch_directory, "-t", "fchk", "alie"],
                catch_exceptions=False,
                obj={},
            )
        assert result.exit_code == 0, result.output
        # one job per wavefunction file in the batch directory
        assert mock_job_cls.call_count == 3

    def test_consolidated_output_only_in_batch_mode(
        self, multiwfn_fchk_file, tmp_path
    ):
        target = str(tmp_path / "combined.csv")
        result = CliRunner().invoke(
            multiwfn,
            [
                "-f",
                multiwfn_fchk_file,
                "alie",
                "--consolidated-output",
                target,
            ],
            obj={},
            standalone_mode=False,
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, Exception)

    def test_batch_jobs_carry_consolidated_output(
        self, wavefunction_batch_directory, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        target = str(tmp_path / "combined.csv")
        result = CliRunner().invoke(
            multiwfn,
            [
                "-d",
                wavefunction_batch_directory,
                "alie",
                "-o",
                target,
            ],
            obj={},
            standalone_mode=False,
        )
        assert result.exit_code == 0, result.output
        jobs = result.return_value
        assert len(jobs) == 3
        assert all(job.consolidated_output == target for job in jobs)

    def test_cdft_dir_validation_and_propagation(
        self, wavefunction_batch_directory, multiwfn_fchk_file, tmp_path
    ):
        single = CliRunner().invoke(
            multiwfn,
            [
                "-f",
                multiwfn_fchk_file,
                "alie",
                "--cdft-dir",
                str(tmp_path),
            ],
            obj={},
            standalone_mode=False,
        )
        assert single.exit_code != 0

        missing = CliRunner().invoke(
            multiwfn,
            [
                "-d",
                wavefunction_batch_directory,
                "alie",
                "--cdft-dir",
                str(tmp_path / "does_not_exist"),
            ],
            obj={},
            standalone_mode=False,
        )
        assert missing.exit_code != 0

        batch = CliRunner().invoke(
            multiwfn,
            [
                "-d",
                wavefunction_batch_directory,
                "alie",
                "--cdft-dir",
                str(tmp_path),
            ],
            obj={},
            standalone_mode=False,
        )
        assert batch.exit_code == 0, batch.output
        assert all(job.cdft_dir == str(tmp_path) for job in batch.return_value)


class TestMultiwfnPiPopCLI:
    def test_single_file_job(self, multiwfn_fchk_file):
        result, kwargs = run_multiwfn_and_capture_kwargs(
            ["-f", multiwfn_fchk_file, "pipop"],
            pipop_module,
            "MultiwfnPiPopJob",
        )
        assert result.exit_code == 0, result.output
        assert kwargs is not None
        assert kwargs["settings"].jobtype == "pipop"

    def test_batch_directory(self, wavefunction_batch_directory):
        with patch.object(pipop_module, "MultiwfnPiPopJob") as mock_job_cls:
            mock_job_cls.return_value = MagicMock()
            result = CliRunner().invoke(
                multiwfn,
                ["-d", wavefunction_batch_directory, "-t", "fchk", "pipop"],
                catch_exceptions=False,
                obj={},
            )
        assert result.exit_code == 0, result.output
        # one job per wavefunction file in the batch directory
        assert mock_job_cls.call_count == 3


class TestMultiwfnCDFTCLI:
    def test_requires_three_files(self, multiwfn_fchk_file):
        result = CliRunner().invoke(
            multiwfn,
            ["-f", multiwfn_fchk_file, "cdft"],
            obj={},
            standalone_mode=False,
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, Exception)

    def test_single_job(self, multiwfn_cdft_files):
        args = []
        for f in multiwfn_cdft_files:
            args += ["-f", f]
        args += ["-l", "mol_cdft", "cdft"]
        result, kwargs = run_multiwfn_and_capture_kwargs(
            args, multiwfn_module, "MultiwfnCDFTJob"
        )
        assert result.exit_code == 0, result.output
        assert kwargs is not None
        assert kwargs["label"] == "mol_cdft"
        assert kwargs["settings"].jobtype == "cdft"
        assert kwargs["filenames"] == multiwfn_cdft_files

    def test_batch_pairing(self, cdft_batch_directory):
        with patch.object(multiwfn_module, "MultiwfnCDFTJob") as mock_job_cls:
            mock_job_cls.return_value = MagicMock()
            result = CliRunner().invoke(
                multiwfn,
                ["-d", cdft_batch_directory, "cdft"],
                catch_exceptions=False,
                obj={},
            )
        assert result.exit_code == 0, result.output
        # two complete triples; PC-3 is incomplete and skipped
        assert mock_job_cls.call_count == 2
        labels = set()
        for call in mock_job_cls.call_args_list:
            labels.add(call.kwargs["label"])
            filenames = call.kwargs["filenames"]
            assert len(filenames) == 3
            assert os.path.basename(filenames[0]).startswith("PC-")
            assert os.path.basename(filenames[1]).startswith("rp_4_")
            assert os.path.basename(filenames[2]).startswith("op_4_")
        assert labels == {"PC-1", "PC-2"}


class TestMultiwfnOptionValidation:
    @pytest.mark.parametrize("option", ["--program", "--index"])
    def test_unused_generic_options_are_rejected(
        self, multiwfn_fchk_file, option
    ):
        result = CliRunner().invoke(
            multiwfn,
            ["-f", multiwfn_fchk_file, option, "orca", "alie"],
            obj={},
        )
        assert result.exit_code != 0
        assert "No such option" in result.output

    def test_num_threads_must_be_positive(self, multiwfn_fchk_file):
        result = CliRunner().invoke(
            multiwfn,
            ["-f", multiwfn_fchk_file, "-nt", "0", "alie"],
            obj={},
        )
        assert result.exit_code != 0
        assert "Invalid value" in result.output

    def test_batch_label_is_rejected(self, wavefunction_batch_directory):
        result = CliRunner().invoke(
            multiwfn,
            [
                "-d",
                wavefunction_batch_directory,
                "--label",
                "shared",
                "alie",
            ],
            obj={},
        )
        assert result.exit_code != 0
        assert "cannot be used in batch mode" in result.output

    @pytest.mark.parametrize(
        "pattern, error",
        [
            ("[", "Invalid regex"),
            ("(\\d+)-(\\w+)", "exactly one capture group"),
        ],
    )
    def test_invalid_pairing_regex_is_rejected(
        self, cdft_batch_directory, pattern, error
    ):
        result = CliRunner().invoke(
            multiwfn,
            ["-d", cdft_batch_directory, "cdft", "--n-pattern", pattern],
            obj={},
        )
        assert result.exit_code != 0
        assert error in result.output

    def test_duplicate_state_identifier_is_rejected(
        self, cdft_batch_directory
    ):
        duplicate = os.path.join(cdft_batch_directory, "PC-1_duplicate.fchk")
        with open(duplicate, "w") as f:
            f.write("duplicate")
        result = CliRunner().invoke(
            multiwfn, ["-d", cdft_batch_directory, "cdft"], obj={}
        )
        assert result.exit_code != 0
        assert "Multiple N files" in result.output

    def test_file_matching_multiple_states_is_rejected(
        self, cdft_batch_directory
    ):
        result = CliRunner().invoke(
            multiwfn,
            [
                "-d",
                cdft_batch_directory,
                "cdft",
                "--n-pattern",
                "(PC)",
                "--np1-pattern",
                "(PC)",
            ],
            obj={},
        )
        assert result.exit_code != 0
        assert "multiple charge states" in result.output
