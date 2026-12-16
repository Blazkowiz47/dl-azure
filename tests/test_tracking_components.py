"""Tests for Azure tracker and metrics source registration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlflow
from mlflow.entities import Metric
import pytest
import torch
from pytest import MonkeyPatch
import yaml

import dl_azure
from dl_azure.callbacks.mlflow import AzureMlflowCallback
from dl_azure.metrics_sources.azure_mlflow import AzureMlflowMetricsSource
from dl_azure.trackers.azure_mlflow import AzureMlflowTracker
from dl_core.core import CALLBACK_REGISTRY, METRICS_SOURCE_REGISTRY, TRACKER_REGISTRY


class _DummyAccelerator:
    """Small accelerator test double."""

    def is_main_process(self) -> bool:
        """Return that this is the main process."""
        return True


class _DummyTrainer:
    """Small trainer test double."""

    def __init__(self) -> None:
        self.accelerator = _DummyAccelerator()
        self.config = {
            "runtime": {"name": "demo-run"},
            "experiment": {"name": "demo-experiment"},
            "tracking": {
                "backend": "azure_mlflow",
                "uri": "azureml://tracking",
                "context": "parent-run-789",
                "run_name": "demo-run",
            },
        }
        self.artifact_manager = SimpleNamespace(run_dir=".", output_dir="artifacts")


class _DummyMetricPoint:
    """Minimal MLflow metric history point for tests."""

    def __init__(self, step: int, value: float) -> None:
        self.step = step
        self.value = value


def test_azure_tracker_and_metrics_source_are_registered() -> None:
    """Importing dl-azure should register tracker, metrics source, and callback."""
    assert dl_azure.__version__ == "0.0.30"
    assert TRACKER_REGISTRY.is_registered("azure_mlflow")
    assert METRICS_SOURCE_REGISTRY.is_registered("azure_mlflow")
    assert CALLBACK_REGISTRY.is_registered("azure_mlflow")


def test_azure_metrics_source_populates_remote_selection_fields(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Azure metrics source should reconstruct selection fields from MLflow."""
    config_path = tmp_path / "backbone_sweep_run.yaml"
    config_path.write_text(
        yaml.dump(
            {"callbacks": {"checkpoint": {"monitor": "test/accuracy", "mode": "max"}}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    histories = {
        "test/accuracy": [
            _DummyMetricPoint(step=1, value=0.75),
            _DummyMetricPoint(step=2, value=0.82),
            _DummyMetricPoint(step=3, value=0.8),
        ],
        "test/loss": [
            _DummyMetricPoint(step=1, value=0.9),
            _DummyMetricPoint(step=2, value=0.7),
            _DummyMetricPoint(step=3, value=0.6),
        ],
        "train/loss": [
            _DummyMetricPoint(step=1, value=1.1),
            _DummyMetricPoint(step=2, value=0.9),
            _DummyMetricPoint(step=3, value=0.8),
        ],
    }
    metric_history_calls: list[str] = []

    class _FakeClient:
        def __init__(self, tracking_uri: str) -> None:
            self.tracking_uri = tracking_uri

        def get_run(self, run_id: str) -> SimpleNamespace:
            assert run_id == "azure-run-123"
            return SimpleNamespace(
                info=SimpleNamespace(status="FINISHED"),
                data=SimpleNamespace(
                    metrics={
                        "test/accuracy": 0.8,
                        "test/loss": 0.6,
                        "train/loss": 0.8,
                    },
                    tags={"mlflow.runName": "azure-backbone-run"},
                ),
            )

        def get_metric_history(
            self,
            run_id: str,
            metric_name: str,
        ) -> list[_DummyMetricPoint]:
            assert run_id == "azure-run-123"
            metric_history_calls.append(metric_name)
            return histories.get(metric_name, [])

    monkeypatch.setattr(
        "dl_azure.metrics_sources.azure_mlflow.mlflow.tracking.MlflowClient",
        _FakeClient,
    )

    source = AzureMlflowMetricsSource()
    record = source.collect_run(
        run_index=0,
        run_data={
            "status": "completed",
            "config_path": str(config_path),
            "tracking_run_name": "backbone_sweep_run",
            "tracking_run_ref": {
                "backend": "azure_mlflow",
                "run_id": "azure-run-123",
                "tracking_uri": "azureml://tracking",
            },
        },
        sweep_data={
            "tracking_backend": "azure_mlflow",
            "metrics_source_backend": "azure_mlflow",
        },
    )

    assert record["selection_metric"] == "test/accuracy"
    assert record["selection_mode"] == "max"
    assert record["selection_value"] == 0.82
    assert record["best_epoch"] == 2
    assert record["final_metrics"]["test/accuracy"] == 0.8
    assert record["best_metrics"]["test/accuracy"] == 0.82
    assert record["best_metrics"]["test/loss"] == 0.7
    assert "train/loss" not in record["best_metrics"]
    assert metric_history_calls.count("test/accuracy") == 1
    assert metric_history_calls == ["test/accuracy", "test/loss"]


def test_azure_mlflow_callback_uses_tracking_config(
    monkeypatch: MonkeyPatch,
) -> None:
    """The Azure MLflow callback should resolve tracking URI and parent run."""
    events: list[tuple[str, str | None]] = []

    def fake_set_tracking_uri(uri: str) -> None:
        events.append(("uri", uri))

    def fake_set_experiment(name: str) -> None:
        events.append(("experiment", name))

    def fake_start_run(
        run_id: str | None = None,
        run_name: str | None = None,
        parent_run_id: str | None = None,
        nested: bool = False,
    ):
        del nested
        events.append(("start", run_id or run_name))
        if parent_run_id is not None:
            events.append(("parent", parent_run_id))
        return SimpleNamespace(info=SimpleNamespace(run_id="child-run-999"))

    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.mlflow",
        SimpleNamespace(
            set_tracking_uri=fake_set_tracking_uri,
            set_experiment=fake_set_experiment,
            active_run=lambda: None,
            start_run=fake_start_run,
            log_params=lambda *_args, **_kwargs: None,
            log_artifact=lambda *_args, **_kwargs: None,
            log_artifacts=lambda *_args, **_kwargs: None,
            end_run=lambda **_kwargs: None,
        ),
    )

    callback = AzureMlflowCallback()
    callback.set_trainer(_DummyTrainer())
    callback.on_training_start()

    assert ("uri", "azureml://tracking") in events
    assert ("experiment", "demo-experiment") in events
    assert ("start", "demo-run") in events
    assert ("parent", "parent-run-789") in events


def test_azure_mlflow_tracker_setup_sweep_reuses_parent_job_context() -> None:
    """The Azure tracker should use the Azure parent job as tracking context."""
    tracker = AzureMlflowTracker({"tracking_uri": "azureml://tracking"})
    tracker_state = tracker.setup_sweep(
        experiment_name="demo-experiment",
        sweep_id="sweep-001",
        sweep_config={"tracking": {}},
        total_runs=2,
        tracking_context="azure-parent-job",
    )

    assert tracker_state == {
        "tracking_context": "azure-parent-job",
        "tracking_uri": "azureml://tracking",
    }


@pytest.mark.parametrize("nested", [False, True])
def test_azure_mlflow_tracker_discovers_uri_with_v2_sdk(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    nested: bool,
) -> None:
    """Workspace discovery should use the supported Azure ML v2 client."""
    azure_config_path = tmp_path / "azure-config.json"
    settings = (
        '{"subscription_id": "sub-123", '
        '"resource_group": "rg-demo", '
        '"workspace_name": "workspace-demo"}'
    )
    azure_config_path.write_text(
        '{"azure": ' + settings + '}' if nested else settings, encoding="utf-8"
    )
    client_arguments: dict[str, object] = {}

    class _FakeMLClient:
        def __init__(self, **kwargs: object) -> None:
            client_arguments.update(kwargs)
            self.workspaces = SimpleNamespace(
                get=lambda name: SimpleNamespace(
                    name=name,
                    mlflow_tracking_uri="azureml://v2-tracking",
                )
            )

    credential = object()
    monkeypatch.setattr(
        "dl_azure.trackers.azure_mlflow.DefaultAzureCredential",
        lambda: credential,
    )
    monkeypatch.setattr("dl_azure.trackers.azure_mlflow.MLClient", _FakeMLClient)
    monkeypatch.setattr(
        "dl_azure.metrics_sources.azure_mlflow.DefaultAzureCredential", lambda: credential
    )
    monkeypatch.setattr("dl_azure.metrics_sources.azure_mlflow.MLClient", _FakeMLClient)
    source = AzureMlflowMetricsSource()
    monkeypatch.setattr(source, "_resolve_azure_config_path", lambda _: azure_config_path)
    assert isinstance(source._get_sync_ml_client({}), _FakeMLClient)
    assert client_arguments["subscription_id"] == "sub-123"
    client_arguments.clear()

    tracker = AzureMlflowTracker({"azure_config_path": str(azure_config_path)})

    assert tracker._resolve_tracking_uri() == "azureml://v2-tracking"
    assert client_arguments == {
        "credential": credential,
        "subscription_id": "sub-123",
        "resource_group_name": "rg-demo",
        "workspace_name": "workspace-demo",
    }


def test_azure_mlflow_tracker_setup_sweep_creates_parent_run_for_local_executor(
    monkeypatch: MonkeyPatch,
) -> None:
    """The Azure tracker should open a parent run when no context exists."""
    events: list[tuple[str, str]] = []

    def fake_set_tracking_uri(uri: str) -> None:
        events.append(("uri", uri))

    def fake_set_experiment(name: str) -> None:
        events.append(("experiment", name))

    def fake_start_run(run_name: str | None = None):
        events.append(("start", run_name or ""))
        return SimpleNamespace(info=SimpleNamespace(run_id="azure-parent-local"))

    monkeypatch.setattr(
        "dl_azure.trackers.azure_mlflow.mlflow",
        SimpleNamespace(
            set_tracking_uri=fake_set_tracking_uri,
            set_experiment=fake_set_experiment,
            start_run=fake_start_run,
            end_run=lambda: events.append(("end", "parent")),
        ),
    )

    tracker = AzureMlflowTracker(
        {
            "tracking_uri": "azureml://tracking",
            "experiment_name": "shared-azure-experiment",
        }
    )
    tracker_state = tracker.setup_sweep(
        experiment_name="demo-experiment",
        sweep_id="sweep-001",
        sweep_config={"tracking": {}, "sweep_file": "experiments/live_local.yaml"},
        total_runs=3,
    )
    tracker.teardown_sweep()

    assert tracker_state == {
        "tracking_context": "azure-parent-local",
        "tracking_uri": "azureml://tracking",
    }
    assert ("uri", "azureml://tracking") in events
    assert ("experiment", "shared-azure-experiment") in events
    assert ("start", "live_local") in events
    assert ("end", "parent") in events


def test_azure_mlflow_callback_prefers_existing_azure_run_id(
    monkeypatch: MonkeyPatch,
) -> None:
    """The Azure callback should reuse the active Azure ML run when present."""
    events: list[tuple[str, str | None]] = []

    def fake_set_tracking_uri(uri: str) -> None:
        events.append(("uri", uri))

    def fake_set_experiment(name: str) -> None:
        events.append(("experiment", name))

    def fake_start_run(
        run_id: str | None = None,
        run_name: str | None = None,
        parent_run_id: str | None = None,
        nested: bool = False,
    ):
        del nested, parent_run_id
        events.append(("start", run_id or run_name))
        return SimpleNamespace(info=SimpleNamespace(run_id=run_id or "child-run-999"))

    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.mlflow",
        SimpleNamespace(
            set_tracking_uri=fake_set_tracking_uri,
            set_experiment=fake_set_experiment,
            active_run=lambda: SimpleNamespace(
                info=SimpleNamespace(run_id="azure-job-123")
            ),
            start_run=fake_start_run,
            log_params=lambda *_args, **_kwargs: None,
            log_artifact=lambda *_args, **_kwargs: None,
            log_artifacts=lambda *_args, **_kwargs: None,
            end_run=lambda **_kwargs: None,
        ),
    )
    monkeypatch.setenv("MLFLOW_RUN_ID", "azure-job-123")

    callback = AzureMlflowCallback()
    callback.set_trainer(_DummyTrainer())
    callback.on_training_start()

    assert ("uri", "azureml://tracking") in events
    assert ("start", "azure-job-123") not in events
    assert ("start", "parent-run-789") not in events


def test_azure_mlflow_callback_attaches_to_job_run_without_resetting_experiment(
    monkeypatch: MonkeyPatch,
) -> None:
    """The Azure callback should attach to the job run without a run-id reopen."""
    events: list[tuple[str, str | None]] = []

    def fake_set_tracking_uri(uri: str) -> None:
        events.append(("uri", uri))

    def fake_set_experiment(name: str) -> None:
        events.append(("experiment", name))

    def fake_start_run(
        run_id: str | None = None,
        run_name: str | None = None,
        parent_run_id: str | None = None,
        nested: bool = False,
    ):
        del run_name, parent_run_id, nested
        events.append(("start", run_id))
        return SimpleNamespace(info=SimpleNamespace(run_id="azure-job-456"))

    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.mlflow",
        SimpleNamespace(
            set_tracking_uri=fake_set_tracking_uri,
            set_experiment=fake_set_experiment,
            active_run=lambda: None,
            start_run=fake_start_run,
            log_params=lambda *_args, **_kwargs: None,
            log_artifact=lambda *_args, **_kwargs: None,
            log_artifacts=lambda *_args, **_kwargs: None,
            end_run=lambda: None,
        ),
    )
    monkeypatch.setenv("MLFLOW_RUN_ID", "azure-job-456")

    callback = AzureMlflowCallback()
    callback.set_trainer(_DummyTrainer())
    callback.on_training_start()

    assert ("uri", "azureml://tracking") in events
    assert ("experiment", "demo-experiment") not in events
    assert ("start", None) in events


def test_azure_mlflow_callback_logs_phase_metrics_with_epoch_steps(
    monkeypatch: MonkeyPatch,
) -> None:
    """The Azure callback should log phase metrics separately with correct steps."""
    metric_events: list[tuple[dict[str, float], int]] = []

    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.mlflow",
        SimpleNamespace(
            set_tracking_uri=lambda *_args, **_kwargs: None,
            set_experiment=lambda *_args, **_kwargs: None,
            active_run=lambda: None,
            start_run=lambda **_kwargs: SimpleNamespace(
                info=SimpleNamespace(run_id="child-run-999")
            ),
            log_params=lambda *_args, **_kwargs: None,
            log_artifact=lambda *_args, **_kwargs: None,
            log_artifacts=lambda *_args, **_kwargs: None,
            log_metrics=lambda metrics, step: metric_events.append((metrics, step)),
            tracking=SimpleNamespace(
                MlflowClient=lambda **kwargs: SimpleNamespace(
                    log_batch=lambda run_id, metrics, synchronous: metric_events.append(
                        (
                            {metric.key: metric.value for metric in metrics},
                            metrics[0].step,
                        )
                    )
                )
            ),
            end_run=lambda: None,
        ),
    )

    callback = AzureMlflowCallback()
    callback.set_trainer(_DummyTrainer())
    callback.on_training_start()
    callback.on_test_end(0, {"accuracy": 0.61})
    callback.on_train_end(
        1,
        {
            "loss": 0.5,
            "diverged": float("nan"),
            "overflow": torch.tensor(float("inf")),
        },
    )
    callback.on_validation_end(1, {"accuracy": 0.75})
    callback.on_epoch_end(
        1,
        {
            "train/loss": 0.5,
            "validation/accuracy": 0.75,
            "general/state/global_step": 32.0,
        },
    )
    callback.on_epoch_end(2, {"diverged": float("nan")})

    assert metric_events == [
        ({"test/accuracy": 0.61}, 0),
        ({"train/loss": 0.5}, 1),
        ({"validation/accuracy": 0.75}, 1),
        ({"general/state/global_step": 32.0}, 1),
    ]


@pytest.fixture
def metric_batches(monkeypatch: MonkeyPatch) -> list[list[Metric]]:
    """Capture synchronous batch requests without contacting a tracking server."""
    batches: list[list[Metric]] = []
    clock = iter(range(1000, 1000000))

    def log_batch(run_id: str, metrics: list[Metric], synchronous: bool) -> None:
        assert run_id in {"callback-run", "callback-next"}
        assert synchronous is True
        batches.append(list(metrics))

    monkeypatch.setattr(
        mlflow.tracking,
        "MlflowClient",
        lambda **kwargs: SimpleNamespace(log_batch=log_batch),
    )
    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.time", SimpleNamespace(time=lambda: next(clock))
    )
    return batches


def test_azure_snapshot_uses_evaluation_identity_and_existing_batch_schedule(
    metric_batches: list[list[Metric]],
) -> None:
    from dl_core.execution.monitoring import MetricResult

    callback = AzureMlflowCallback(upload_interval=10)
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    for evaluation_id, value in [("a", 0.5), ("a", 0.5), ("b", 0.75)]:
        callback.on_snapshot("validation", 3, evaluation_id, {
            "validation/accuracy": MetricResult(value),
            "validation/missing": MetricResult(None),
        })
        callback.on_validation_end(3, {"accuracy": value})
    assert metric_batches == []
    callback.on_training_end()
    assert [(m.key, m.step, m.value) for m in metric_batches[0]] == [
        ("validation/accuracy", 3, 0.5), ("validation/accuracy", 3, 0.75)
    ]
    assert len(metric_batches) == 1


@pytest.mark.parametrize(
    "interval",
    [
        0,
        -1,
        True,
        1.5,
        "5",
        None,
        [],
        {"other": 1},
        {"train": 0},
        {"validation": False},
        {"test": 2.5},
        {"train": "10"},
    ],
)
def test_upload_interval_rejects_invalid_configuration(interval: object) -> None:
    with pytest.raises(ValueError, match="upload_interval"):
        AzureMlflowCallback(upload_interval=interval)


def test_upload_interval_normalization_and_metadata() -> None:
    assert AzureMlflowCallback(upload_interval=7).upload_interval == {
        "train": 7,
        "validation": 7,
        "test": 7,
    }
    configured = {"train": 5000}
    callback = AzureMlflowCallback(upload_interval=configured)
    assert callback.upload_interval == {"train": 5000, "validation": 1, "test": 1}
    assert configured == {"train": 5000}
    configured["train"] = 2
    assert callback.upload_interval["train"] == 5000
    assert AzureMlflowCallback(upload_interval={}).upload_interval == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    field = next(
        field for field in callback.CONFIG_FIELDS if field["name"] == "upload_interval"
    )
    assert field["default"] == 1


@pytest.mark.parametrize(
    "report_interval,upload_interval,stop,batch_sizes",
    [
        (500, 5000, 10000, [10, 10]),
        (500, 100, 1500, [1, 1, 1]),
        (20, 5000, 10000, [250, 250]),
    ],
)
def test_uploads_preserve_every_report_without_recomputing_metrics(
    metric_batches: list[list[Metric]],
    report_interval: int,
    upload_interval: int,
    stop: int,
    batch_sizes: list[int],
) -> None:
    callback = AzureMlflowCallback(upload_interval=upload_interval)
    trainer = _DummyTrainer()
    # The callback must never ask the trainer's metric manager for new values.
    trainer.metric_managers = {
        "manager": SimpleNamespace(compute=lambda *_: pytest.fail("Recomputed metrics"))
    }
    callback.set_trainer(trainer)
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    steps = list(range(report_interval, stop + 1, report_interval))
    for step in steps:
        callback.on_train_end(step, {"loss": step / 10000})
        if step < upload_interval:
            assert metric_batches == []
    assert [len(batch) for batch in metric_batches] == batch_sizes
    points = [point for batch in metric_batches for point in batch]
    assert [(point.key, point.value, point.step) for point in points] == [
        ("train/loss", step / 10000, step) for step in steps
    ]
    assert [point.timestamp for point in points] == [
        1000000 + index * 1000 for index in range(len(steps))
    ]
    assert not callback._pending_metrics


def test_split_intervals_and_final_flush_are_independent(
    metric_batches: list[list[Metric]],
) -> None:
    callback = AzureMlflowCallback(
        upload_interval={"train": 1000, "validation": 2000, "test": 3000}
    )
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    for step in range(500, 3001, 500):
        callback.on_train_end(step, {"loss": step})
        callback.on_validation_end(step, {"loss": step})
        callback.on_test_end(step, {"loss": step})
    assert [
        (batch[0].key, [point.step for point in batch]) for batch in metric_batches
    ] == [
        ("train/loss", [500, 1000]),
        ("train/loss", [1500, 2000]),
        ("validation/loss", [500, 1000, 1500, 2000]),
        ("train/loss", [2500, 3000]),
        ("test/loss", [500, 1000, 1500, 2000, 2500, 3000]),
    ]
    callback.on_training_end()
    assert [point.step for point in metric_batches[-1]] == [2500, 3000]
    assert metric_batches[-1][0].key == "validation/loss"
    assert not callback._pending_metrics


def test_training_and_general_metrics_share_the_upload_schedule(
    metric_batches: list[list[Metric]],
) -> None:
    callback = AzureMlflowCallback(upload_interval={"train": 1000})
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    for step in (500, 1000):
        callback.on_train_end(step, {"loss": 0.5})
        callback.on_iteration_end(
            step, {"train/loss": 0.5, "validation/acc": 0.8, "general/lr": 0.01}
        )
        if step == 500:
            assert not metric_batches
    assert [len(batch) for batch in metric_batches] == [3, 1]
    assert [(point.key, point.step) for batch in metric_batches for point in batch] == [
        ("train/loss", 500),
        ("general/lr", 500),
        ("train/loss", 1000),
        ("general/lr", 1000),
    ]


def test_repeated_step_reports_are_preserved_and_irregular_reports_can_flush(
    metric_batches: list[list[Metric]],
) -> None:
    callback = AzureMlflowCallback(upload_interval=1000)
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    for step, value in ((600, 1.0), (600, 0.9), (1200, 0.8), (1800, 0.7), (2400, 0.6)):
        callback.on_train_end(step, {"loss": value})
    assert [
        [(point.step, point.value) for point in batch] for batch in metric_batches
    ] == [
        [(600, 1.0), (600, 0.9), (1200, 0.8)],
        [(1800, 0.7), (2400, 0.6)],
    ]


@pytest.mark.parametrize("completion", ["iterations", "epochs", "early_stop"])
def test_terminal_reports_bypass_batch_intervals(
    metric_batches: list[list[Metric]],
    completion: str,
) -> None:
    callback = AzureMlflowCallback(upload_interval=5000)
    trainer = _DummyTrainer()
    callback.set_trainer(trainer)
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    callback.on_train_end(500, {"loss": 1.0})
    if completion == "early_stop":
        trainer.stop_training = True
    else:
        trainer.PROGRESS_UNITS = completion
        setattr(trainer, completion, 750)
    callback.on_train_end(750, {"loss": 0.5})
    callback.on_validation_end(750, {"acc": 0.9})
    callback.on_test_end(750, {"acc": 0.8})
    assert [[point.step for point in batch] for batch in metric_batches] == [
        [500, 750],
        [750],
        [750],
    ]


def test_unphased_metrics_bypass_intervals_and_empty_reports_do_not_send(
    metric_batches: list[list[Metric]],
    monkeypatch: MonkeyPatch,
) -> None:
    immediate: list[tuple[dict[str, float], int]] = []
    monkeypatch.setattr(
        mlflow, "log_metrics", lambda metrics, step: immediate.append((metrics, step))
    )
    callback = AzureMlflowCallback(upload_interval=5000)
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    callback.on_train_end(500, {"loss": 0.5})
    for payload in (
        None,
        {},
        {"invalid": float("nan"), "flag": True, "tensor": torch.tensor([1, 2])},
    ):
        callback.on_train_end(5000, payload)
    callback._log_metrics(600, {"final/best/validation/acc": 0.9})
    assert immediate == [({"final/best/validation/acc": 0.9}, 600)]
    assert not metric_batches
    callback.on_training_end()
    assert [point.step for point in metric_batches[0]] == [500]


def test_non_main_process_and_missing_run_do_not_buffer_or_send(
    metric_batches: list[list[Metric]],
    monkeypatch: MonkeyPatch,
) -> None:
    callback = AzureMlflowCallback(upload_interval=1000)
    callback.set_trainer(_DummyTrainer())
    callback.on_train_end(1000, {"loss": 1.0})
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    monkeypatch.setattr(callback, "is_main_process", lambda: False)
    callback.on_train_end(1000, {"loss": 1.0})
    callback.on_training_end()
    callback.on_training_finalized()
    assert not callback._pending_metrics
    assert not metric_batches


def test_failed_batch_retains_only_unacknowledged_chunks(
    metric_batches: list[list[Metric]],
    monkeypatch: MonkeyPatch,
) -> None:
    attempts = 0

    def log_batch(run_id: str, metrics: list[Metric], synchronous: bool) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("Temporary upload failure")
        assert synchronous
        metric_batches.append(list(metrics))

    monkeypatch.setattr(
        mlflow.tracking,
        "MlflowClient",
        lambda **kwargs: SimpleNamespace(log_batch=log_batch),
    )
    callback = AzureMlflowCallback(upload_interval=2501)
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    for step in range(1, 2502):
        callback.on_train_end(step, {"loss": step})
    assert [len(batch) for batch in metric_batches] == [1000]
    assert len(callback._pending_metrics["train"]) == 1501
    assert callback._pending_metrics["train"][0].step == 1001
    assert "train" not in callback._last_upload_step
    callback.on_train_end(2502, {"loss": 2502})
    assert [len(batch) for batch in metric_batches] == [1000, 1000, 502]
    assert [point.step for batch in metric_batches for point in batch] == list(
        range(1, 2503)
    )
    assert not callback._pending_metrics


@pytest.mark.parametrize("status", ["completed", "failed", "interrupted"])
@pytest.mark.parametrize("owns_run", [True, False])
def test_teardown_flushes_every_split_before_closing_only_owned_runs(
    metric_batches: list[list[Metric]],
    monkeypatch: MonkeyPatch,
    status: str,
    owns_run: bool,
) -> None:
    ended: list[str] = []
    monkeypatch.setattr(mlflow, "end_run", lambda status: ended.append(status))
    callback = AzureMlflowCallback(upload_interval=5000)
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    callback._owns_run = owns_run
    monkeypatch.setattr(callback, "_log_default_artifacts", lambda: None)
    callback.on_train_end(500, {"loss": 1.0})
    callback.on_validation_end(700, {"loss": 0.5})
    callback.on_test_end(900, {"loss": 0.25})
    callback.on_training_end({"status": status})
    assert len(metric_batches) == 3
    assert [batch[0].step for batch in metric_batches] == [500, 700, 900]
    assert ended == []
    assert callback.run is not None
    callback.on_training_finalized({"status": status})
    assert len(metric_batches) == 3
    expected = {"completed": "FINISHED", "failed": "FAILED", "interrupted": "KILLED"}[
        status
    ]
    assert ended == ([expected] if owns_run else [])
    assert callback.run is None


def test_failed_final_upload_keeps_the_run_and_buffer_for_retry(
    metric_batches: list[list[Metric]],
    monkeypatch: MonkeyPatch,
) -> None:
    def fail_batch(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Upload unavailable")

    client = mlflow.tracking.MlflowClient()
    monkeypatch.setattr(mlflow.tracking, "MlflowClient", lambda **kwargs: client)
    working_log_batch = client.log_batch
    client.log_batch = fail_batch
    ended: list[str] = []
    monkeypatch.setattr(mlflow, "end_run", lambda status: ended.append(status))
    callback = AzureMlflowCallback(upload_interval=5000)
    callback.set_trainer(_DummyTrainer())
    callback.run = SimpleNamespace(info=SimpleNamespace(run_id="callback-run"))
    callback._owns_run = True
    monkeypatch.setattr(callback, "_log_default_artifacts", lambda: None)
    callback.on_train_end(500, {"loss": 1.0})
    callback.on_training_end({"status": "failed"})
    callback.on_training_finalized({"status": "failed"})
    assert callback.run is not None
    assert callback._owns_run
    assert callback._pending_metrics["train"][0].step == 500
    assert not ended
    client.log_batch = working_log_batch
    callback.on_training_finalized({"status": "failed"})
    assert [point.step for point in metric_batches[0]] == [500]
    assert ended == ["FAILED"]
    assert callback.run is None
    assert not callback._pending_metrics


def test_new_run_resets_the_upload_schedule(
    metric_batches: list[list[Metric]],
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("AZUREML_RUN_ID", raising=False)
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda *_: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda *_: None)
    monkeypatch.setattr(
        mlflow,
        "start_run",
        lambda **kwargs: SimpleNamespace(info=SimpleNamespace(run_id="callback-next")),
    )
    callback = AzureMlflowCallback(upload_interval=1000, log_config=False)
    callback.set_trainer(_DummyTrainer())
    callback._last_upload_step["train"] = 10000
    callback.on_training_start()
    callback.on_train_end(500, {"loss": 1.0})
    assert not metric_batches
    callback.on_train_end(1000, {"loss": 0.5})
    assert [point.step for point in metric_batches[0]] == [500, 1000]


def test_batch_uploads_preserve_history_in_a_local_mlflow_store(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Exercise the real MLflow batch API without any Azure or network calls."""
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("AZUREML_RUN_ID", raising=False)
    previous_uri = mlflow.get_tracking_uri()
    trainer = _DummyTrainer()
    trainer.config["tracking"] = {"uri": tmp_path.as_uri()}
    callback = AzureMlflowCallback(upload_interval=5000, log_config=False)
    callback.set_trainer(trainer)
    monkeypatch.setattr(callback, "_log_default_artifacts", lambda: None)
    try:
        callback.on_training_start()
        run_id = callback.run.info.run_id
        client = mlflow.tracking.MlflowClient(tracking_uri=tmp_path.as_uri())
        for step in range(500, 5000, 500):
            callback.on_train_end(step, {"loss": step / 10000})
        assert client.get_metric_history(run_id, "train/loss") == []
        callback.on_train_end(5000, {"loss": 0.5})
        points = sorted(
            client.get_metric_history(run_id, "train/loss"),
            key=lambda point: point.step,
        )
        assert [(point.step, point.value) for point in points] == [
            (step, step / 10000) for step in range(500, 5001, 500)
        ]
        assert all(point.timestamp > 0 for point in points)
        callback.on_train_end(5500, {"loss": 0.55})
        # Finalization must also flush if the earlier training-end hook was skipped.
        callback.on_training_finalized({"status": "completed"})
        points = client.get_metric_history(run_id, "train/loss")
        assert sorted(point.step for point in points) == list(range(500, 5501, 500))
        assert client.get_run(run_id).info.status == "FINISHED"
    finally:
        if callback.run is not None and callback._owns_run:
            mlflow.end_run(status="FAILED")
        mlflow.set_tracking_uri(previous_uri)


def test_azure_mlflow_callback_excludes_staging_from_local_outputs(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Local Azure MLflow runs must exclude raw recovery uploads."""
    run_dir = tmp_path / "outputs" / "artifacts" / "demo-experiment" / "demo-run"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "metrics" / "summary.json").write_text("{}", encoding="utf-8")
    (run_dir / "checkpoints" / "recovery_incomplete").mkdir(parents=True)
    (run_dir / "checkpoints" / "recovery_incomplete" / "shared.pth").write_bytes(b"partial")
    uploads: list[Path] = []

    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.mlflow",
        SimpleNamespace(
            set_tracking_uri=lambda *_args, **_kwargs: None,
            set_experiment=lambda *_args, **_kwargs: None,
            active_run=lambda: None,
            start_run=lambda **_kwargs: SimpleNamespace(
                info=SimpleNamespace(run_id="child-run-999")
            ),
            log_params=lambda *_args, **_kwargs: None,
            log_artifact=lambda path, **kwargs: uploads.append(Path(path)),
            end_run=lambda **_kwargs: None,
        ),
    )

    trainer = _DummyTrainer()
    trainer.config["runtime"]["output_dir"] = "outputs/artifacts"
    trainer.artifact_manager = SimpleNamespace(
        run_dir=str(run_dir),
        output_dir="outputs/artifacts",
    )

    callback = AzureMlflowCallback()
    callback.set_trainer(trainer)
    callback.on_training_start()
    callback.on_training_end()
    assert uploads == []
    callback.on_training_finalized()

    assert uploads == [run_dir / "metrics" / "summary.json"]


def test_azure_mlflow_fallback_uploads_final_artifact_paths(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Local fallback uploads should use the artifact manager's final tree."""
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("AZUREML_RUN_ID", raising=False)
    run_dir = tmp_path / "artifacts" / "runs" / "demo-run"
    metrics_dir = run_dir / "final" / "metrics"
    metrics_dir.mkdir(parents=True)
    for path in (
        run_dir / "config.yaml",
        run_dir / "final" / "run_info.json",
        metrics_dir / "summary.json",
        metrics_dir / "history.json",
    ):
        path.write_text("{}", encoding="utf-8")
    uploads: list[tuple[Path, str | None]] = []
    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.mlflow",
        SimpleNamespace(
            log_artifact=lambda path, artifact_path=None: uploads.append(
                (Path(path), artifact_path)
            )
        ),
    )
    trainer = _DummyTrainer()
    trainer.artifact_manager = SimpleNamespace(
        run_dir=run_dir,
        output_dir=tmp_path / "artifacts",
    )
    callback = AzureMlflowCallback()
    callback.set_trainer(trainer)

    callback._log_default_artifacts()

    assert uploads == [
        (run_dir / "config.yaml", None),
        (run_dir / "final" / "run_info.json", "final"),
        (metrics_dir / "summary.json", "final/metrics"),
        (metrics_dir / "history.json", "final/metrics"),
    ]


def test_azure_mlflow_callback_propagates_final_run_status(
    monkeypatch: MonkeyPatch,
) -> None:
    """Owned Azure MLflow runs should preserve trainer outcomes."""

    statuses: list[str] = []
    monkeypatch.setattr(
        "dl_azure.callbacks.mlflow.mlflow",
        SimpleNamespace(end_run=lambda status: statuses.append(status)),
    )
    callback = AzureMlflowCallback()
    callback.set_trainer(_DummyTrainer())
    callback._log_default_artifacts = lambda: None

    for run_status in ["completed", "failed", "interrupted"]:
        callback.run = SimpleNamespace()
        callback._owns_run = True
        previous_count = len(statuses)
        callback.on_training_end({"status": run_status})
        assert len(statuses) == previous_count
        callback.on_training_finalized({"status": run_status})

    assert statuses == ["FINISHED", "FAILED", "KILLED"]


def test_azure_local_sweep_child_keeps_active_parent_run(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A locally executed Azure sweep child should nest under its parent."""
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("AZUREML_RUN_ID", raising=False)
    tracker = AzureMlflowTracker({"tracking_uri": tmp_path.as_uri()})
    state = tracker.setup_sweep(
        experiment_name="demo-experiment",
        sweep_id="sweep-001",
        sweep_config={"tracking": {}},
        total_runs=1,
    )
    parent_id = state["tracking_context"]
    trainer = _DummyTrainer()
    trainer.config["tracking"].update(
        uri=state["tracking_uri"],
        context=parent_id,
    )
    trainer.artifact_manager = SimpleNamespace(run_dir=tmp_path / "run")
    callback = AzureMlflowCallback(log_config=False)
    callback.set_trainer(trainer)

    try:
        callback.on_training_start()
        child_id = callback.run.info.run_id
        assert child_id != parent_id
        callback.on_training_finalized({"status": "completed"})
        assert mlflow.active_run().info.run_id == parent_id
        client = mlflow.tracking.MlflowClient(tracking_uri=state["tracking_uri"])
        child_run = client.get_run(child_id)
        assert child_run.data.tags["mlflow.parentRunId"] == parent_id
        assert child_run.info.status == "FINISHED"
        assert client.get_run(parent_id).info.status == "RUNNING"
    finally:
        active_run = mlflow.active_run()
        if (
            callback.run is not None
            and active_run is not None
            and active_run.info.run_id == callback.run.info.run_id
        ):
            mlflow.end_run(status="FAILED")
        tracker.teardown_sweep()


def test_azure_mlflow_metrics_source_prefers_remote_metrics(
    monkeypatch: MonkeyPatch,
) -> None:
    """The Azure MLflow metrics source should use remote metrics when present."""
    source = METRICS_SOURCE_REGISTRY.get("azure_mlflow")

    monkeypatch.setattr(
        "dl_azure.metrics_sources.azure_mlflow.mlflow",
        SimpleNamespace(
            tracking=SimpleNamespace(
                MlflowClient=lambda tracking_uri: SimpleNamespace(
                    get_run=lambda run_id: SimpleNamespace(
                        info=SimpleNamespace(status="FINISHED"),
                        data=SimpleNamespace(
                            metrics={"validation/accuracy": 0.95},
                            tags={"mlflow.runName": "demo-run"},
                        ),
                    )
                )
            )
        ),
    )

    run_record = source.collect_run(
        run_index=0,
        run_data={
            "tracking_run_id": "azure-job-123",
            "tracking_run_name": "demo-run",
            "tracking_backend": "azure_mlflow",
            "metrics_source_backend": "azure_mlflow",
            "tracking_run_ref": {
                "backend": "azure_mlflow",
                "run_id": "azure-job-123",
                "tracking_uri": "azureml://tracking",
            },
            "status": "running",
            "config_path": str(Path("config.yaml")),
        },
        sweep_data={"tracking_backend": "azure_mlflow"},
    )

    assert run_record["remote_summary_available"] is True
    assert run_record["final_metrics"]["validation/accuracy"] == 0.95
    assert run_record["status"] == "completed"
