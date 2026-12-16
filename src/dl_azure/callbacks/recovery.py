"""Optional Azure preemption and remote recovery publication."""

from __future__ import annotations

import math
import signal
import time
from typing import Any

from azure.identity import DefaultAzureCredential
from azure.storage.blob import ContainerClient

from dl_core.core import config_field, register_callback
from dl_core.core.base_callback import Callback

from dl_azure.storage.recovery import AzureBlobRecoveryStore


@register_callback("azure_recovery")
class AzureRecoveryCallback(Callback):
    """Queue urgent recovery on SIGTERM and mirror local commits on rank zero."""

    requires_all_ranks = True
    required_hooks = frozenset({"on_checkpoint", "on_training_start"})
    CONFIG_FIELDS = Callback.CONFIG_FIELDS + [
        config_field("account_name", "str", "Recovery storage account.", required=True),
        config_field("container_name", "str", "Recovery container.", required=True),
        config_field("prefix", "str", "Parent directory for run IDs.", default="recovery"),
        config_field(
            "grace_seconds", "float | None",
            "Opt into SIGTERM handling with this remaining time budget.", default=None,
        ),
    ]

    def __init__(
        self,
        account_name: str,
        container_name: str,
        prefix: str = "recovery",
        grace_seconds: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if grace_seconds is not None and (
            type(grace_seconds) not in (int, float)
            or not math.isfinite(grace_seconds) or grace_seconds <= 0
        ):
            raise ValueError("grace_seconds must be a positive finite number")
        self.account_name = account_name
        self.container_name = container_name
        self.prefix = prefix
        self.grace_seconds = grace_seconds
        self.store: AzureBlobRecoveryStore | None = None
        self._previous_handler: Any = None
        self._credential: DefaultAzureCredential | None = None

    def on_training_start(self, logs: dict[str, Any] | None = None) -> None:
        """Install the optional handler after the worker has initialized."""
        if getattr(self.trainer, "recovery", None) is None:
            raise RuntimeError("azure_recovery requires a trainer with recovery support")
        if self.grace_seconds is not None and self._previous_handler is None:
            self._previous_handler = signal.signal(signal.SIGTERM, self._preempt)

    def _preempt(self, signum: int, frame: object) -> None:
        # Never do I/O, force an optimizer step or enter a collective in a handler.
        assert self.grace_seconds is not None
        self.trainer.recovery.request(
            urgent=True, deadline=time.monotonic() + self.grace_seconds
        )
        self.trainer.stop_reason = "preemption"
        self.trainer.stop_training = True

    def on_checkpoint(self, epoch: int, metrics: dict[str, Any]) -> None:
        """Publish only a manifest announced by core after local commit."""
        recovery = self.trainer.recovery
        if not self.is_main_process() or recovery.latest_manifest is None:
            return
        if self.store is None:
            self._credential = DefaultAzureCredential()
            container = ContainerClient(
                account_url=f"https://{self.account_name}.blob.core.windows.net",
                container_name=self.container_name,
                credential=self._credential,
            )
            self.store = AzureBlobRecoveryStore(
                container, f"{self.prefix}/{self.trainer.execution.run_id}/checkpoints"
            )
        self.store.publish(recovery.latest_manifest, deadline=recovery.deadline)

    def on_training_finalized(self, logs: dict[str, Any] | None = None) -> None:
        """Return signal handling to the worker and release owned clients."""
        if self._previous_handler is not None:
            signal.signal(signal.SIGTERM, self._previous_handler)
            self._previous_handler = None
        if self._credential is not None:
            if self.store is not None:
                self.store.container.close()
                self.store = None
            self._credential.close()
            self._credential = None
