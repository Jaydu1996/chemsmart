"""
Direct unit tests for ``chemsmart.cli.run.process_pipeline``, the
result-callback that dispatches whatever a subcommand returns (a
single Job, a list of Jobs, or None) to local execution.
"""

import importlib
import os
from unittest.mock import patch

import pytest

import chemsmart.cli.run as run_module
from chemsmart.cli.run import process_pipeline
from chemsmart.jobs.job import Job


class TestProcessPipeline:
    def test_no_args_returns_none(self, run_ctx):
        """Some subcommands (e.g. post-processing) return nothing at all."""
        ctx = run_ctx
        assert process_pipeline.__wrapped__(ctx) is None

    def test_none_job_returns_none(self, run_ctx):
        ctx = run_ctx
        assert process_pipeline.__wrapped__(ctx, None) is None

    def test_empty_job_list_returns_none(self, run_ctx):
        ctx = run_ctx
        assert process_pipeline.__wrapped__(ctx, []) is None

    def test_invalid_single_job_type_raises(self, run_ctx):
        ctx = run_ctx
        with pytest.raises(ValueError, match="Invalid job type"):
            process_pipeline.__wrapped__(ctx, "not-a-job")

    def test_rejects_non_job_batch_payload(self, run_ctx):
        """Scheduler-style batch payloads that are not Job lists stay blocked."""
        ctx = run_ctx
        with pytest.raises(
            ValueError, match="Batch job submission is not supported"
        ):
            process_pipeline.__wrapped__(ctx, ["not-a-job", "also-not-a-job"])

    def test_single_job_runs_locally(self, mocker, run_ctx):
        ctx = run_ctx
        mock_job = mocker.MagicMock(spec=Job)
        mocker.patch.object(
            ctx.obj["jobrunner"], "from_job", return_value=mocker.MagicMock()
        )
        process_pipeline.__wrapped__(ctx, mock_job)
        mock_job.run.assert_called_once()

    def test_job_list_runs_each_locally(self, mocker, run_ctx):
        ctx = run_ctx
        mock_jobs = [mocker.MagicMock(spec=Job) for _ in range(2)]
        mocker.patch.object(
            ctx.obj["jobrunner"], "from_job", return_value=mocker.MagicMock()
        )
        process_pipeline.__wrapped__(ctx, mock_jobs)
        for job in mock_jobs:
            job.run.assert_called_once()


class TestProcessPipelineBranches:
    def test_no_args_returned_skips_job_execution(self, run_ctx):
        assert process_pipeline.__wrapped__(run_ctx) is None

    def test_empty_job_list_skips_job_execution(self, run_ctx):
        assert process_pipeline.__wrapped__(run_ctx, []) is None

    def test_none_job_skips_job_execution(self, run_ctx):
        assert process_pipeline.__wrapped__(run_ctx, None) is None


class TestSetStartMethodModuleLevel:
    def test_start_method_setup_covers_all_os_branches(self):
        """Reloading the module with platform.system() patched
        re-executes the module-level Darwin/Windows/else branches.
        Since a start method is already set from the real import,
        each patched reload also exercises the RuntimeError handler."""
        try:
            with patch("platform.system", return_value="Windows"):
                importlib.reload(run_module)
            assert run_module.system_type == "Windows"

            with patch("platform.system", return_value="Linux"):
                importlib.reload(run_module)
            assert run_module.system_type == "Linux"

            with patch("platform.system", return_value="Darwin"):
                importlib.reload(run_module)
            assert run_module.system_type == "Darwin"
        finally:
            # restore the real platform for any subsequent tests/modules
            # that rely on chemsmart.cli.run reflecting the actual OS
            importlib.reload(run_module)


class TestMultiwfnALIEConsolidationPipeline:
    def test_batch_writes_default_consolidated_csv(
        self,
        run_ctx,
        multiwfn_fchk_file,
        sample_alie_output_file,
        sample_cdft_output_file,
        tmp_path,
        monkeypatch,
    ):
        import shutil

        import pandas as pd

        from chemsmart.jobs.multiwfn.job import MultiwfnALIEJob

        monkeypatch.chdir(tmp_path)
        jobs = [
            MultiwfnALIEJob(
                filenames=[multiwfn_fchk_file], label=name, jobrunner=None
            )
            for name in ("mol1", "mol2")
        ]
        for job in jobs:
            job.consolidated_output = None

        def fake_run_single_job(job, jobrunner):
            os.makedirs(job.folder, exist_ok=True)
            shutil.copy(sample_alie_output_file, job.outputfile)
            if job.label == "mol1":
                shutil.copy(
                    sample_cdft_output_file,
                    os.path.join(job.folder, "CDFT.txt"),
                )

        monkeypatch.setattr(run_module, "_run_single_job", fake_run_single_job)
        process_pipeline.__wrapped__(run_ctx, jobs)

        consolidated = tmp_path / "ALIE_consolidated.csv"
        assert consolidated.is_file()
        table = pd.read_csv(consolidated)
        assert len(table) == 6
        assert table["molecule"].tolist() == ["mol1"] * 3 + ["mol2"] * 3
        assert table["ALIE_kcalmol"].iloc[0] == pytest.approx(313.400460)
        assert table["IP_eV"].iloc[:3].tolist() == pytest.approx([6.4620] * 3)
        assert table["IP_eV"].iloc[3:].isna().all()

    def test_single_alie_job_does_not_write_consolidated_csv(
        self,
        run_ctx,
        multiwfn_fchk_file,
        sample_alie_output_file,
        tmp_path,
        monkeypatch,
    ):
        import shutil

        from chemsmart.jobs.multiwfn.job import MultiwfnALIEJob

        monkeypatch.chdir(tmp_path)
        job = MultiwfnALIEJob(
            filenames=[multiwfn_fchk_file], label="mol1", jobrunner=None
        )

        def fake_run_single_job(single_job, jobrunner):
            os.makedirs(single_job.folder, exist_ok=True)
            shutil.copy(sample_alie_output_file, single_job.outputfile)

        monkeypatch.setattr(run_module, "_run_single_job", fake_run_single_job)
        process_pipeline.__wrapped__(run_ctx, job)
        assert not (tmp_path / "ALIE_consolidated.csv").exists()
