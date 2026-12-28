"""Tests for Multiwfn job settings and the Multiwfn executable handler."""

import platform
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from chemsmart.cli.config import config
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

    def test_get_executable_path_resolution(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PATH", str(tmp_path))
        executable = MultiwfnExecutable(executable_folder=None)
        path = executable.get_executable()
        expected_name = (
            "Multiwfn.exe" if platform.system() == "Windows" else "Multiwfn"
        )
        assert path == expected_name

    @pytest.mark.parametrize("use_path", [False, True])
    def test_linux_resolves_headless_binary(
        self, tmp_path, monkeypatch, use_path
    ):
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        monkeypatch.setattr(
            "shutil.which", lambda name: name if name == "Multiwfn_noGUI" else None
        )
        headless = tmp_path / "Multiwfn_noGUI"
        headless.touch()
        executable = MultiwfnExecutable(
            executable_folder=None if use_path else str(tmp_path)
        )
        expected = headless.name if use_path else str(headless)
        assert executable.get_executable() == expected

    def test_from_servername(self, multiwfn_server):
        executable = MultiwfnExecutable.from_servername(multiwfn_server.name)
        assert executable.local_run is True
        assert executable.executable_folder is None


class TestMultiwfnConfigCommand:
    def test_configures_and_reconfigures_isolated_legacy_yaml(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        isolated_config = tmp_path / ".chemsmart-multiwfn"
        monkeypatch.setenv("CHEMSMART_CONFIG_DIR", str(isolated_config))
        default_server = tmp_path / ".chemsmart" / "server" / "local.yaml"
        isolated_server = isolated_config / "server" / "local.yaml"
        default_server.parent.mkdir(parents=True)
        isolated_server.parent.mkdir(parents=True)
        default_yaml = "MULTIWFN:\n    EXEFOLDER: ~/bin/Multiwfn\n"
        default_server.write_text(default_yaml)
        isolated_server.write_text("# keep\nGAUSSIAN:\n    EXEFOLDER: /g16\n")

        for name in ("Multiwfn release", "Multiwfn noGUI"):
            install_dir = tmp_path / name
            install_dir.mkdir()
            result = CliRunner().invoke(
                config, ["multiwfn", "--folder", str(install_dir)]
            )
            assert result.exit_code == 0, result.output
            isolated_yaml = isolated_server.read_text()
            assert "# keep" in isolated_yaml
            assert yaml.safe_load(isolated_yaml) == {
                "GAUSSIAN": {"EXEFOLDER": "/g16"},
                "MULTIWFN": {"EXEFOLDER": str(install_dir)},
            }
            assert default_server.read_text() == default_yaml

    def test_missing_folder_is_a_usage_error(self, tmp_path):
        missing = tmp_path / "missing"
        result = CliRunner().invoke(
            config, ["multiwfn", "--folder", str(missing)]
        )
        assert result.exit_code != 0
        assert "Multiwfn folder not found" in result.output
