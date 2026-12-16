"""Tests for Azure artifact sync helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dl_azure.metrics_sources.azure_mlflow import AzureMlflowMetricsSource


class _MockJobs:
    """Minimal Azure job operations stub."""

    def __init__(self, source_dir: Path) -> None:
        self.source_dir = source_dir

    def download(
        self,
        name: str,
        *,
        download_path: str = ".",
        output_name: str | None = None,
        all: bool = False,
    ) -> None:
        del name, output_name, all
        target = Path(download_path) / "bundle" / "nested" / "run_artifacts"
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.yaml").write_text("{}", encoding="utf-8")
        final_metrics = target / "final" / "metrics"
        final_metrics.mkdir(parents=True, exist_ok=True)
        (final_metrics / "summary.json").write_text("{}", encoding="utf-8")
        (final_metrics / "history.json").write_text("{}", encoding="utf-8")


class _MockMlClient:
    """Minimal ML client stub with job downloads."""

    def __init__(self) -> None:
        self.jobs = _MockJobs(Path("."))


def test_azure_sync_downloads_into_expected_artifact_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Azure sync should copy the downloaded run bundle into the local run dir."""
    monkeypatch.chdir(tmp_path)
    source = AzureMlflowMetricsSource()
    sweep_path = tmp_path / "experiments" / "demo.yaml"
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_path.write_text("base_config: configs/base.yaml\n", encoding="utf-8")
    (tmp_path / "azure-config.json").write_text(
        json.dumps(
            {
                "subscription_id": "sub",
                "resource_group": "rg",
                "workspace_name": "ws",
            }
        ),
        encoding="utf-8",
    )
    tracking_dir = sweep_path.parent / sweep_path.stem
    tracking_dir.mkdir(parents=True, exist_ok=True)
    config_path = tracking_dir / "run_0.yaml"
    config_path.write_text(
        "runtime:\n"
        "  output_dir: outputs/artifacts\n"
        "  name: demo_run\n"
        "sweep_file: experiments/demo.yaml\n",
        encoding="utf-8",
    )

    sweep_data = {
        "_sweep_path": str(sweep_path),
        "_tracking_dir": str(tracking_dir),
    }
    run_data = {
        "tracking_run_id": "azure-job-1",
        "tracking_run_ref": {"run_id": "azure-job-1"},
        "config_path": str(config_path),
    }

    source._get_sync_ml_client = lambda sweep_data: _MockMlClient()  # type: ignore[method-assign]
    synced = source.sync_run_artifacts(0, run_data, sweep_data)

    artifact_dir = Path(str(synced["artifact_dir"]))
    assert artifact_dir.exists()
    assert (artifact_dir / "config.yaml").exists()
    assert (artifact_dir / "final" / "metrics" / "summary.json").exists()
    assert (artifact_dir / "final" / "metrics" / "history.json").exists()


def test_sync_recovers_telemetry_without_final_metrics_and_keeps_prior_attempts(
    tmp_path: Path,
) -> None:
    """Preempted jobs can have partial diagnostics and no final report."""
    source = AzureMlflowMetricsSource()
    artifact_dir = tmp_path / "local_run"
    old = artifact_dir / "diagnostics" / "attempt_old" / "events"
    old.parent.mkdir(parents=True)
    old.write_text("first")
    client = _MockMlClient()

    def download(name: str, *, download_path: str, all: bool) -> None:
        assert name == "retry" and all
        root = Path(download_path) / "outputs" / "artifacts" / "demo"
        rank = root / "diagnostics" / "attempt_retry" / "ranks" / "rank_1"
        rank.mkdir(parents=True)
        (rank / "events.zst").write_bytes(b"second")
        (root / "config.yaml").write_text("extends: base.yaml")
        (root / "config_sources.json").write_text("{}")
        (root / "launch_config.yaml").write_text("count: ${runtime.world_size}")
        (root / "resolved_config.yaml").write_text("count: 2")

    client.jobs.download = download
    source._get_sync_ml_client = lambda _: client
    result = source.sync_run_artifacts(
        0,
        {"tracking_run_id": "retry", "artifact_dir": str(artifact_dir)},
        {"_tracking_dir": str(tmp_path)}, force=True,
    )
    assert result["metrics_summary_path"] is None
    assert old.read_text() == "first"
    assert (artifact_dir / "launch_config.yaml").read_text() == "count: ${runtime.world_size}"
    assert (artifact_dir / "resolved_config.yaml").read_text() == "count: 2"
    assert (artifact_dir / "config_sources.json").read_text() == "{}"
    assert (
        artifact_dir / "diagnostics/attempt_retry/ranks/rank_1/events.zst"
    ).read_bytes() == b"second"
