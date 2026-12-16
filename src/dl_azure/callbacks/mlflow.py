"""Azure MLflow callback for dl-core training loops."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING

import mlflow
from mlflow.entities import Metric
from mlflow.utils.validation import MAX_METRICS_PER_BATCH
import torch

from dl_core.core.base_callback import Callback
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import register_callback

if TYPE_CHECKING:
    from dl_core.execution.monitoring import MetricResult


def _to_json_safe(value: Any) -> Any:
    """Convert nested config values into an MLflow-safe payload."""
    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _extract_scalars(logs: dict[str, Any] | None) -> dict[str, float]:
    """Extract scalar metrics from a callback log payload."""
    if not logs:
        return {}

    scalars: dict[str, float] = {}
    for key, value in logs.items():
        if isinstance(value, bool):
            continue
        try:
            if isinstance(value, (int, float)):
                scalar = float(value)
            elif isinstance(value, torch.Tensor) and value.numel() == 1:
                scalar = float(value.item())
            elif hasattr(value, "item") and callable(value.item):
                scalar = float(value.item())
            else:
                continue
        except Exception:
            continue
        if math.isfinite(scalar):
            scalars[key] = scalar
    return scalars


def _flatten_dict(
    value: dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    """Flatten a nested configuration dictionary for MLflow params."""
    items: list[tuple[str, Any]] = []
    for key, item in value.items():
        flat_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(item, dict):
            items.extend(_flatten_dict(item, flat_key, sep=sep).items())
            continue
        items.append((flat_key, _to_json_safe(item)))
    return dict(items)


@register_callback("azure_mlflow")
class AzureMlflowCallback(Callback):
    """Log training metadata and metrics to Azure MLflow."""

    CONFIG_FIELDS = Callback.CONFIG_FIELDS + [
        config_field(
            "experiment_name",
            "str | None",
            "Optional Azure MLflow experiment override for this training run.",
            default=None,
        ),
        config_field(
            "run_name",
            "str | None",
            "Optional Azure MLflow child run name override.",
            default=None,
        ),
        config_field(
            "tracking_uri",
            "str | None",
            "Explicit Azure MLflow tracking URI override.",
            default=None,
        ),
        config_field(
            "parent_run_id",
            "str | None",
            "Parent Azure MLflow run id used for sweep nesting.",
            default=None,
        ),
        config_field(
            "run_id_file",
            "str | None",
            "Optional file path where the active Azure MLflow run id is written.",
            default=None,
        ),
        config_field(
            "log_config",
            "bool",
            "Log the flattened trainer config as Azure MLflow params.",
            default=True,
        ),
        config_field(
            "upload_interval",
            "int | dict[str, int]",
            "Reported-step interval for batched metric uploads for train, validation, and test. "
            "An integer applies to every split; missing mapping entries default to 1.",
            default=1,
        ),
    ]

    def __init__(
        self,
        experiment_name: str | None = None,
        run_name: str | None = None,
        tracking_uri: str | None = None,
        parent_run_id: str | None = None,
        run_id_file: str | None = None,
        log_config: bool = True,
        upload_interval: int | dict[str, int] = 1,
        **kwargs: Any,
    ) -> None:
        intervals = {"train": 1, "validation": 1, "test": 1}
        if isinstance(upload_interval, dict):
            if any(split not in intervals for split in upload_interval):
                raise ValueError(
                    "upload_interval only accepts train, validation, and test keys"
                )
            intervals.update(upload_interval)
        elif type(upload_interval) is int:
            intervals = dict.fromkeys(intervals, upload_interval)
        else:
            raise ValueError("upload_interval must be an integer or a split mapping")
        if any(
            type(interval) is not int or interval < 1 for interval in intervals.values()
        ):
            raise ValueError("upload_interval values must be positive integers")
        super().__init__(
            experiment_name=experiment_name,
            run_name=run_name,
            tracking_uri=tracking_uri,
            parent_run_id=parent_run_id,
            run_id_file=run_id_file,
            log_config=log_config,
            upload_interval=upload_interval,
            **kwargs,
        )
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.parent_run_id = parent_run_id
        self.run_id_file = run_id_file
        self.log_config = log_config
        self.upload_interval = intervals
        self._last_upload_step: dict[str, int] = {}
        self._pending_metrics: dict[str, list[Metric]] = {}
        self._evaluations: dict[str, set[str | int]] = {}
        self.run: Any | None = None
        self._owns_run = False

    def _resolve_experiment_name(self) -> str:
        """Return the MLflow experiment name for the current training run."""
        trainer_config = getattr(self.trainer, "config", {})
        tracking = trainer_config.get("tracking", {})
        experiment = trainer_config.get("experiment", {})
        return (
            tracking.get("experiment_name")
            or experiment.get("name")
            or self.experiment_name
            or "default"
        )

    def _resolve_tracking_uri(self) -> str | None:
        """Return the MLflow tracking URI for the current training run."""
        trainer_config = getattr(self.trainer, "config", {})
        tracking = trainer_config.get("tracking", {})
        return self.tracking_uri or tracking.get("tracking_uri") or tracking.get("uri")

    def _resolve_parent_run_id(self) -> str | None:
        """Return the parent MLflow run id when sweep nesting is enabled."""
        trainer_config = getattr(self.trainer, "config", {})
        tracking = trainer_config.get("tracking", {})
        return (
            self.parent_run_id
            or tracking.get("parent_run_id")
            or tracking.get("context")
        )

    def _resolve_existing_run_id(self) -> str | None:
        """Return the Azure-provided MLflow run id when running inside a job."""
        return os.environ.get("MLFLOW_RUN_ID") or os.environ.get("AZUREML_RUN_ID")

    def _resolve_run_name(self) -> str | None:
        """Return the MLflow run name for the current training run."""
        trainer_config = getattr(self.trainer, "config", {})
        runtime = trainer_config.get("runtime", {})
        tracking = trainer_config.get("tracking", {})
        return tracking.get("run_name") or runtime.get("name") or self.run_name

    def _log_params(self) -> None:
        """Log flattened trainer config into MLflow parameters."""
        trainer_config = getattr(self.trainer, "config", {})
        try:
            mlflow.log_params(_flatten_dict(trainer_config))
        except Exception as exc:
            self.logger.warning(f"Failed to log Azure MLflow parameters: {exc}")

    def _log_artifact_if_exists(self, path: Path, artifact_path: str | None) -> None:
        """Upload one artifact if it exists on disk."""
        if not path.exists():
            return
        try:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
        except Exception as exc:
            self.logger.warning(f"Failed to upload artifact {path.name}: {exc}")

    def _is_azure_job_run(self) -> bool:
        """Return whether the current process is already inside an Azure job run."""
        return self._resolve_existing_run_id() is not None

    def _should_log_full_run_dir(self, artifact_manager: Any) -> bool:
        """Return whether the full run tree should be uploaded recursively."""
        if self._is_azure_job_run():
            return False

        output_dir = getattr(artifact_manager, "output_dir", None)
        if output_dir is None:
            return False

        normalized_output_dir = Path(output_dir).as_posix().strip("/").rstrip("/")
        return normalized_output_dir == "outputs" or normalized_output_dir.startswith(
            "outputs/"
        )

    def _log_default_artifacts(self) -> None:
        """Upload run artifacts when Azure does not persist them automatically."""
        artifact_manager = getattr(self.trainer, "artifact_manager", None)
        if artifact_manager is None:
            return

        run_dir = Path(artifact_manager.run_dir)
        if self._is_azure_job_run():
            return
        if self._should_log_full_run_dir(artifact_manager):
            if not run_dir.exists():
                return
            # Never recursively upload in-progress recovery generations.
            # The Azure Blob store owns recovery publication and visibility.
            for path in sorted(run_dir.rglob("*")):
                relative = path.relative_to(run_dir)
                if (
                    path.is_symlink() or not path.is_file()
                    or any(part.startswith("recovery_") for part in relative.parts)
                    or path.name in {"latest.json", "previous.json", ".recovery.lock"}
                ):
                    continue
                parent = relative.parent
                self._log_artifact_if_exists(path, parent.as_posix() if parent.parts else None)
            return

        for name in ("config.yaml", "launch_config.yaml", "resolved_config.yaml", "config_sources.json"):
            self._log_artifact_if_exists(run_dir / name, None)
        self._log_artifact_if_exists(run_dir / "final" / "run_info.json", "final")
        self._log_artifact_if_exists(
            run_dir / "final" / "metrics" / "summary.json", "final/metrics"
        )
        self._log_artifact_if_exists(
            run_dir / "final" / "metrics" / "history.json", "final/metrics"
        )

    def _write_run_id_file(self) -> None:
        """Persist the active run id for sweep bookkeeping when requested."""
        if not self.run_id_file or self.run is None:
            return
        try:
            Path(self.run_id_file).write_text(
                self.run.info.run_id,
                encoding="utf-8",
            )
        except Exception as exc:
            self.logger.warning(f"Failed to write Azure MLflow run id file: {exc}")

    def _write_tracking_session(self, tracking_uri: str) -> None:
        """Persist Azure MLflow session metadata inside the artifact directory."""
        artifact_manager = getattr(self.trainer, "artifact_manager", None)
        if artifact_manager is None:
            return
        if not hasattr(artifact_manager, "save_tracking_session"):
            return
        if self.run is None:
            return

        parent_run_id = self._resolve_parent_run_id()
        session_data = {
            "backend": "azure_mlflow",
            "run_id": self.run.info.run_id,
            "run_name": self._resolve_run_name(),
            "tracking_uri": tracking_uri,
            "experiment_name": self._resolve_experiment_name(),
            "parent_run_id": parent_run_id,
        }
        artifact_manager.save_tracking_session(session_data)

    def on_training_start(self, logs: dict[str, Any] | None = None) -> None:
        """Initialize the Azure MLflow run at the beginning of training."""
        super().on_training_start(logs)
        if not self.is_main_process():
            return
        if self.run is not None:
            return

        self._last_upload_step.clear()
        self._pending_metrics.clear()
        self._evaluations.clear()
        tracking_uri = self._resolve_tracking_uri()
        if not tracking_uri:
            raise RuntimeError("Azure MLflow callback requires tracking.uri")

        mlflow.set_tracking_uri(tracking_uri)

        existing_run_id = self._resolve_existing_run_id()
        parent_run_id = self._resolve_parent_run_id()
        if existing_run_id:
            active_run = mlflow.active_run()
            if active_run is not None:
                active_run_id = getattr(
                    getattr(active_run, "info", None),
                    "run_id",
                    None,
                )
                if active_run_id and active_run_id != existing_run_id:
                    self.logger.warning(
                        "Active Azure MLflow run id "
                        f"{active_run_id} does not match environment run id "
                        f"{existing_run_id}; reusing the active run."
                    )
                self.run = active_run
            else:
                self.run = mlflow.start_run()
            self._owns_run = False
        elif parent_run_id:
            mlflow.set_experiment(self._resolve_experiment_name())
            self.run = mlflow.start_run(
                run_name=self._resolve_run_name(),
                parent_run_id=parent_run_id,
                nested=True,
            )
            self._owns_run = True
        else:
            mlflow.set_experiment(self._resolve_experiment_name())
            self.run = mlflow.start_run(run_name=self._resolve_run_name())
            self._owns_run = True

        self._write_run_id_file()
        self._write_tracking_session(tracking_uri)
        if self.log_config:
            self._log_params()

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Buffer finalized, split-prefixed results once per evaluation."""
        if not self.is_main_process() or self.run is None:
            return
        seen = self._evaluations.setdefault(split, set())
        if evaluation_id in seen:
            return
        seen.add(evaluation_id)
        self._log_metrics(
            index, {key: result.value for key, result in results.items()},
            upload_split=split, finalized=True,
        )

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Log non-phase epoch metrics to Azure MLflow."""
        super().on_epoch_end(epoch, logs)
        self._log_metrics(epoch, logs, upload_split="train")

    def on_train_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Log train metrics to Azure MLflow."""
        super().on_train_end(epoch, logs)
        self._log_metrics(epoch, logs, phase="train")

    def on_validation_end(
        self,
        epoch: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log validation metrics to Azure MLflow."""
        super().on_validation_end(epoch, logs)
        self._log_metrics(epoch, logs, phase="validation")

    def on_test_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Log test metrics to Azure MLflow."""
        super().on_test_end(epoch, logs)
        self._log_metrics(epoch, logs, phase="test")

    def _log_metrics(
        self,
        epoch: int,
        logs: dict[str, Any] | None,
        *,
        phase: str | None = None,
        upload_split: str | None = None,
        finalized: bool = False,
    ) -> None:
        """Log scalar metrics to Azure MLflow with consistent step numbering."""
        if not self.is_main_process():
            return
        if self.run is None or phase in self._evaluations:
            return

        scalars = _extract_scalars(logs)
        if phase is not None:
            scalars = {f"{phase}/{key}": value for key, value in scalars.items()}
        elif not finalized:
            scalars = {
                key: value
                for key, value in scalars.items()
                if not key.startswith(("train/", "validation/", "test/"))
            }
        if not scalars:
            return

        split = upload_split or phase
        if split in self.upload_interval:
            timestamp = int(time.time() * 1000)
            self._pending_metrics.setdefault(split, []).extend(
                Metric(key, value, timestamp, epoch) for key, value in scalars.items()
            )
            last_step = self._last_upload_step.get(split)
            total_steps = getattr(
                self.trainer, getattr(self.trainer, "PROGRESS_UNITS", "epochs"), None
            )
            final_report = bool(getattr(self.trainer, "stop_training", False)) or (
                isinstance(total_steps, int) and epoch >= total_steps
            )
            # Train and general metrics arrive separately at the same step.
            # Both must pass when that reporting step is eligible.
            if (
                final_report
                or self.upload_interval[split] == 1
                or epoch == last_step
                or epoch - (last_step if last_step is not None else 0)
                >= self.upload_interval[split]
            ):
                self._flush_pending_metrics(split)
            return

        try:
            mlflow.log_metrics(scalars, step=epoch)
        except Exception as exc:
            self.logger.warning(f"Failed to log Azure MLflow metrics: {exc}")

    def _flush_pending_metrics(self, split: str | None = None) -> None:
        """Upload recorded points in batches, removing only acknowledged chunks."""
        if not self.is_main_process() or self.run is None:
            return
        client = None
        for name in [split] if split is not None else list(self._pending_metrics):
            pending = self._pending_metrics.get(name)
            if not pending:
                continue
            step = max(metric.step for metric in pending)
            try:
                if client is None:
                    client = mlflow.tracking.MlflowClient(
                        tracking_uri=self._resolve_tracking_uri()
                    )
                while pending:
                    batch = pending[:MAX_METRICS_PER_BATCH]
                    client.log_batch(
                        self.run.info.run_id, metrics=batch, synchronous=True
                    )
                    del pending[: len(batch)]
            except Exception as exc:
                self.logger.warning(f"Failed to log Azure MLflow metrics: {exc}")
            else:
                self._last_upload_step[name] = step
                del self._pending_metrics[name]

    def on_training_end(self, logs: dict[str, Any] | None = None) -> None:
        """Flush pending metrics, keeping the run open until artifacts are finalized."""
        super().on_training_end(logs)
        self._flush_pending_metrics()

    def on_training_finalized(self, logs: dict[str, Any] | None = None) -> None:
        """Upload finalized artifacts and close an owned Azure MLflow run."""
        super().on_training_finalized(logs)
        if not self.is_main_process():
            return
        if self.run is None:
            return

        self._flush_pending_metrics()
        if self._pending_metrics:
            self.logger.error(
                "Azure MLflow metrics remain buffered after final upload failure; "
                "keeping the callback attached to its run for a retry."
            )
            return
        self._log_default_artifacts()
        run_status = (logs or {}).get("status", "completed")
        mlflow_status = {
            "completed": "FINISHED",
            "failed": "FAILED",
            "interrupted": "KILLED",
        }.get(str(run_status), "FAILED")
        try:
            if self._owns_run:
                mlflow.end_run(status=mlflow_status)
        finally:
            self.run = None
            self._owns_run = False
            self._last_upload_step.clear()
