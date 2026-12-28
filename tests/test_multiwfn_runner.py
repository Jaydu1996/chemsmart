"""Tests for Multiwfn job runners (fake execution mode)."""

import os
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from chemsmart.jobs.job import JobFailedError
from chemsmart.jobs.multiwfn.job import (
    MultiwfnALIEJob,
    MultiwfnCDFTJob,
    MultiwfnPiPopJob,
)
from chemsmart.jobs.multiwfn.runner import (
    FakeMultiwfnJobRunner,
    MultiwfnJobRunner,
)
from chemsmart.jobs.multiwfn.settings import MultiwfnJobSettings
from chemsmart.jobs.multiwfn.writer import MultiwfnInputWriter
from chemsmart.settings.executable import MultiwfnExecutable


class TestMultiwfnJobRunnerRegistry:
    def test_jobtypes(self):
        assert MultiwfnJobRunner.JOBTYPES == [
            "multiwfncdft",
            "multiwfnalie",
            "multiwfnpipop",
        ]

    def test_fake_runner_selected(self, multiwfn_server):
        runner = FakeMultiwfnJobRunner(server=multiwfn_server)
        assert runner.FAKE is True
        executable = runner.executable
        assert executable.local_run is True

    def test_command_sets_threads_and_silent_mode(
        self, multiwfn_cdft_files, multiwfn_jobrunner_no_scratch
    ):
        job = MultiwfnCDFTJob(
            filenames=multiwfn_cdft_files,
            settings=MultiwfnJobSettings(num_threads=3),
        )
        command = multiwfn_jobrunner_no_scratch._get_command(job)
        assert command[2:] == ["-nt", "3", "-silent"]


class TestFakeMultiwfnJobRunner:
    def test_cdft_run_writes_inputs_outputs_and_csvs(
        self,
        multiwfn_cdft_files,
        multiwfn_jobrunner_no_scratch,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnCDFTJob(
            filenames=multiwfn_cdft_files,
            settings=MultiwfnJobSettings(jobtype="cdft", num_threads=4),
            label="cdft",
            jobrunner=multiwfn_jobrunner_no_scratch,
        )
        job.run()

        assert job.label == "cdft_fake"
        keystroke_file = os.path.join(job.folder, f"{job.label}.txt")
        settings_ini = os.path.join(job.folder, "settings.ini")
        assert os.path.exists(keystroke_file)
        assert os.path.exists(settings_ini)

        with open(keystroke_file) as f:
            keystrokes = f.read().splitlines()
        assert keystrokes[:2] == ["22", "2"]
        assert keystrokes[2:5] == [
            "mol_N.fchk",
            "mol_Np1.fchk",
            "mol_Nm1.fchk",
        ]

        with open(settings_ini) as f:
            ini = f.read()
        assert "isilent= 1" in ini
        assert "nthreads= 4" in ini

        for name in ("mol_N.fchk", "mol_Np1.fchk", "mol_Nm1.fchk"):
            assert os.path.exists(os.path.join(job.folder, name))

        assert os.path.exists(job.outputfile)
        assert os.path.exists(job.analysis_outputfile)
        with open(job.outputfile) as f:
            assert "Hirshfeld charges" not in f.read()
        assert job.is_complete()

        for suffix in (
            "hirshfeld",
            "fukui",
            "CDD",
            "softness",
            "philicity",
            "global_CDFT",
        ):
            assert os.path.exists(
                os.path.join(job.folder, f"{job.label}_{suffix}.csv")
            )

    def test_alie_run(
        self,
        multiwfn_fchk_file,
        multiwfn_jobrunner_no_scratch,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnALIEJob(
            filenames=[multiwfn_fchk_file],
            label="alie",
            jobrunner=multiwfn_jobrunner_no_scratch,
        )
        job.run()
        assert job.is_complete()
        assert os.path.exists(
            os.path.join(job.folder, f"{job.label}_ALIE_minima.csv")
        )

    def test_pipop_run(
        self,
        multiwfn_fchk_file,
        multiwfn_jobrunner_no_scratch,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnPiPopJob(
            filenames=[multiwfn_fchk_file],
            label="pipop",
            jobrunner=multiwfn_jobrunner_no_scratch,
        )
        job.run()
        assert job.is_complete()
        assert os.path.exists(
            os.path.join(job.folder, f"{job.label}_pi_population.csv")
        )

    def test_default_num_threads_from_server(
        self,
        multiwfn_fchk_file,
        multiwfn_jobrunner_no_scratch,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnALIEJob(
            filenames=[multiwfn_fchk_file],
            label="alie",
            jobrunner=multiwfn_jobrunner_no_scratch,
        )
        job.run()
        with open(os.path.join(job.folder, "settings.ini")) as f:
            ini = f.read()
        assert "nthreads= 64" in ini

    def test_incomplete_analysis_raises(
        self,
        multiwfn_cdft_files,
        multiwfn_jobrunner_no_scratch,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnCDFTJob(filenames=multiwfn_cdft_files, label="cdft")
        os.makedirs(job.folder)
        with open(job.analysis_outputfile, "w") as f:
            f.write("Condensed dual descriptor\n")
        with pytest.raises(JobFailedError, match="complete results"):
            multiwfn_jobrunner_no_scratch._write_analysis_outputs(job)

    def test_rerun_backs_up_previous_outputs(
        self,
        multiwfn_cdft_files,
        multiwfn_jobrunner_no_scratch,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        job = MultiwfnCDFTJob(
            filenames=multiwfn_cdft_files,
            label="cdft",
            jobrunner=multiwfn_jobrunner_no_scratch,
        )
        os.makedirs(job.folder)
        for filename, contents in (
            (job.outputfile, "old console"),
            (job.analysis_outputfile, "old CDFT"),
            (os.path.join(job.folder, "cdft_global_CDFT.csv"), "old CSV"),
        ):
            with open(filename, "w") as f:
                f.write(contents)

        job.run()

        backup_folders = [
            name for name in os.listdir(job.folder) if name.startswith("bk.")
        ]
        assert len(backup_folders) == 1
        backup = os.path.join(job.folder, backup_folders[0])
        with open(os.path.join(backup, "CDFT.txt")) as f:
            assert f.read() == "old CDFT"
        assert os.path.exists(os.path.join(backup, "cdft.out"))
        assert os.path.exists(os.path.join(backup, "cdft_global_CDFT.csv"))


class TestMultiwfnCheckpointConversion:
    @pytest.mark.parametrize("scratch", [False, True])
    def test_alie_stages_formatted_checkpoint_and_reads_atoms(
        self, multiwfn_fchk_file, multiwfn_server, tmp_path, monkeypatch, scratch
    ):
        monkeypatch.chdir(tmp_path)
        source = tmp_path / "sample with spaces.CHK"
        source.write_bytes(b"binary checkpoint")
        monkeypatch.setattr(
            MultiwfnJobRunner, "executable", MultiwfnExecutable()
        )
        converter = str(tmp_path / "formchk")
        monkeypatch.setattr(
            "chemsmart.jobs.multiwfn.runner.which", lambda *a, **k: converter
        )

        def convert(command, **kwargs):
            assert command[:2] == [converter, str(source)]
            Path(command[2]).write_bytes(Path(multiwfn_fchk_file).read_bytes())
            return CompletedProcess(command, 0, "", "")

        monkeypatch.setattr(
            "chemsmart.jobs.multiwfn.runner.subprocess.run", convert
        )
        runner = MultiwfnJobRunner(
            server=multiwfn_server, scratch=scratch, scratch_dir=str(tmp_path)
        )
        job = MultiwfnALIEJob(filenames=[str(source)], label="alie")
        runner._prerun(job)
        runner._write_input(job)
        assert runner._get_command(job)[1] == "sample with spaces.fchk"
        assert source.read_bytes() == b"binary checkpoint"
        assert not source.with_suffix(".fchk").exists()
        with open(job.outputfile, "w") as stream:
            stream.write(
                " The number of surface minima: 0\n"
                " The number of surface maxima: 1\n"
            )
        runner._postrun(job)
        assert job.output.atoms[0]["element"] == "C"

    def test_formchk_failure_does_not_reuse_stale_output(
        self, multiwfn_server, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        checkpoint = tmp_path / "mol.chk"
        checkpoint.touch()
        job = MultiwfnALIEJob(filenames=[str(checkpoint)])
        formatted = Path(job.folder) / "mol.fchk"
        formatted.parent.mkdir()
        formatted.write_text("prior run")
        monkeypatch.setattr(
            MultiwfnJobRunner, "executable", MultiwfnExecutable()
        )
        monkeypatch.setattr(
            "chemsmart.jobs.multiwfn.runner.which", lambda *a, **k: "formchk"
        )
        monkeypatch.setattr(
            "chemsmart.jobs.multiwfn.runner.subprocess.run",
            lambda command, **kwargs: CompletedProcess(command, 0, "", ""),
        )
        runner = MultiwfnJobRunner(server=multiwfn_server)
        with pytest.raises(JobFailedError, match="no formatted checkpoint"):
            runner._prerun(job)
        assert formatted.read_text() == "prior run"


class TestMultiwfnInputWriter:
    def test_missing_thread_setting_is_added_and_silent_mode_is_patched(
        self, multiwfn_fchk_file, tmp_path
    ):
        source = tmp_path / "source_settings.ini"
        source.write_text("isilent = 0 ! keep this comment\n", encoding="gbk")
        job = MultiwfnALIEJob(
            filenames=[multiwfn_fchk_file],
            settings=MultiwfnJobSettings(num_threads=6),
        )
        target = tmp_path / "run"
        target.mkdir()
        MultiwfnInputWriter(
            job=job, num_threads=6, source_settings_ini=str(source)
        ).write(target_directory=str(target))

        contents = (target / "settings.ini").read_text(encoding="gbk")
        assert "nthreads= 6" in contents
        assert "isilent = 1 ! keep this comment" in contents
