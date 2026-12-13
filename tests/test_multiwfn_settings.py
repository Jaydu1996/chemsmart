"""Tests for Multiwfn job settings and the Multiwfn executable handler."""

import platform
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from chemsmart.cli.config import multiwfn as configure_multiwfn
from chemsmart.jobs.multiwfn.settings import MultiwfnJobSettings
from chemsmart.settings.executable import MultiwfnExecutable


class TestMultiwfnJobSettings:
    def test_default_settings(self):
        settings = MultiwfnJobSettings.default()
        assert settings.jobtype == "cdft"
        assert settings.num_threads is None

    def test_valid_jobtypes(self):
        for jobtype in ("cdft", "alie", "pipop"):
            settings = MultiwfnJobSettings(jobtype=jobtype)
            assert settings.jobtype == jobtype

    def test_invalid_jobtype_raises(self):
        with pytest.raises(ValueError, match="jobtype"):
            MultiwfnJobSettings(jobtype="esp")

    @pytest.mark.parametrize("num_threads", [0, -1, 1.5, True])
    def test_nonpositive_or_noninteger_threads_raise(self, num_threads):
        with pytest.raises(ValueError, match="positive integer"):
            MultiwfnJobSettings(num_threads=num_threads)

    def test_copy(self):
        settings = MultiwfnJobSettings(jobtype="alie", num_threads=8)
        copied = settings.copy()
        assert copied.jobtype == "alie"
        assert copied.num_threads == 8
        copied.num_threads = 2
        assert settings.num_threads == 8

    def test_from_dict(self):
        settings = MultiwfnJobSettings.from_dict(
            {"jobtype": "pipop", "num_threads": 4}
        )
        assert settings.jobtype == "pipop"
        assert settings.num_threads == 4


class TestMultiwfnExecutable:
    def test_executable_folder_is_optional_for_path_fallback(self):
        assert MultiwfnExecutable.REQUIRES_EXEFOLDER is False

    def test_get_executable_from_folder(self):
        executable = MultiwfnExecutable(executable_folder="/opt/Multiwfn")
        path = executable.get_executable()
        expected_name = (
            "Multiwfn.exe" if platform.system() == "Windows" else "Multiwfn"
        )
        assert path.endswith(expected_name)
        assert "Multiwfn" in path

    def test_get_executable_path_resolution(self):
        executable = MultiwfnExecutable(executable_folder=None)
        path = executable.get_executable()
        expected_name = (
            "Multiwfn.exe" if platform.system() == "Windows" else "Multiwfn"
        )
        assert path == expected_name

    def test_from_servername(self, multiwfn_server):
        executable = MultiwfnExecutable.from_servername(multiwfn_server.name)
        assert executable.local_run is True
        assert executable.executable_folder is None


class TestMultiwfnConfigCommand:
    def test_valid_folder_is_expanded_and_saved(self, tmp_path):
        cfg = SimpleNamespace(chemsmart_server=str(tmp_path / "servers"))
        with patch("chemsmart.cli.config.update_yaml_files") as update:
            result = CliRunner().invoke(
                configure_multiwfn,
                ["--folder", str(tmp_path)],
                obj={"cfg": cfg},
            )
        assert result.exit_code == 0
        update.assert_called_once_with(
            cfg.chemsmart_server, "~/bin/Multiwfn", str(tmp_path)
        )

    def test_missing_folder_is_a_usage_error(self, tmp_path):
        cfg = SimpleNamespace(chemsmart_server=str(tmp_path / "servers"))
        missing = tmp_path / "missing"
        result = CliRunner().invoke(
            configure_multiwfn,
            ["--folder", str(missing)],
            obj={"cfg": cfg},
        )
        assert result.exit_code != 0
        assert "Multiwfn folder not found" in result.output
