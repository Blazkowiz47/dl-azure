"""Azure recovery protocol tests using an in-memory Blob container."""

import json
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import Mock

from azure.core import MatchConditions
from azure.core.exceptions import (
    ResourceExistsError, ResourceModifiedError, ResourceNotFoundError,
)
import pytest

from dl_core.recovery import RecoveryStore
from dl_core.core.base_callback import CallbackList
from dl_azure.callbacks import AzureRecoveryCallback
from dl_azure.storage import AzureBlobRecoveryStore


class _Blobs:
    def __init__(self):
        self.data = {}
        self.writes = []
        self.etag = 0
        self.failure = ""

    def upload_blob(self, name, data, *, overwrite, etag=None, match_condition=None):
        if name in self.data and not overwrite:
            raise ResourceExistsError()
        if overwrite:
            assert name.endswith("latest.json")
            assert match_condition == MatchConditions.IfNotModified
            if etag != self.etag or self.failure == "race":
                raise ResourceModifiedError()
        if name.endswith("manifest.json") and self.failure == "manifest":
            raise OSError("interrupted")
        if name.endswith("latest.json"):
            self.etag += 1
        payload = data if isinstance(data, bytes) else data.read()
        if self.failure == "corrupt" and name.endswith("shared.pth"):
            payload = b"broken"
        self.data[name] = payload
        self.writes.append(name)

    def download_blob(self, name):
        if name not in self.data:
            raise ResourceNotFoundError()
        data = self.data[name]
        return SimpleNamespace(
            properties=SimpleNamespace(etag=self.etag),
            chunks=lambda: (data[:3], data[3:]),
            readall=lambda: data,
            readinto=lambda stream: stream.write(data),
        )


@pytest.fixture()
def local(tmp_path: Path) -> RecoveryStore:
    return RecoveryStore(
        tmp_path / "checkpoints", run_id="run", attempt_id="one", config_fingerprint="hash"
    )


@pytest.mark.parametrize("failure,error", [
    ("manifest", OSError), ("corrupt", ValueError), ("race", ResourceModifiedError),
])
def test_partial_upload_cannot_replace_remote_commit(
    local: RecoveryStore, tmp_path: Path, failure: str, error: type[Exception]
) -> None:
    blobs = _Blobs()
    store = AzureBlobRecoveryStore(blobs, "demo")
    first = local.save(1, {"step": 1}, {"rank": 0})
    store.publish(first)
    pointer = blobs.data["demo/latest.json"]
    assert blobs.writes[-2:] == [f"demo/{first.parent.name}/manifest.json", "demo/latest.json"]
    second = local.save(2, {"step": 2}, {"rank": 0})
    blobs.failure = failure
    with pytest.raises(error):
        store.publish(second)
    assert blobs.data["demo/latest.json"] == pointer
    restored = store.download_latest(tmp_path / "restored")
    assert local.load(restored)[0] == {"step": 1}
    if failure != "corrupt":
        blobs.failure = ""
        store.publish(second)
        store.publish(second)
        assert blobs.etag == 2
        with pytest.raises(ValueError, match="Stale"):
            store.publish(first)
        restored = store.download_latest(tmp_path / "retry")
        assert local.load(restored)[0] == {"step": 2}
        del blobs.data[f"demo/{second.parent.name}/ranks/rank_0.pth"]
        restored = store.download_latest(tmp_path / "fallback")
        assert local.load(restored)[0] == {"step": 1}


def test_expiry_before_commit_hides_even_complete_remote_manifest(
    local: RecoveryStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blobs = _Blobs()
    store = AzureBlobRecoveryStore(blobs, "demo")
    manifest = local.save(1, {}, {})
    monkeypatch.setattr(
        "dl_azure.storage.recovery.time",
        SimpleNamespace(monotonic=lambda: 9 if len(blobs.writes) < 3 else 10),
    )
    with pytest.raises(TimeoutError):
        store.publish(manifest, deadline=10)
    assert blobs.writes[-1].endswith("manifest.json")
    with pytest.raises(ResourceNotFoundError):
        store.download_latest(tmp_path / "restored")
    assert "demo/latest.json" not in blobs.data
    (manifest.parent / "shared.pth").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        store.publish(manifest)


def test_preemption_requests_capture_and_only_main_rank_publishes(
    local: RecoveryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback = AzureRecoveryCallback("account", "container", grace_seconds=5)
    recovery = SimpleNamespace(request=Mock(), latest_manifest=None, deadline=None)
    trainer = SimpleNamespace(recovery=recovery, stop_training=False)
    callback.set_trainer(trainer)
    handler = Mock(return_value=signal.SIG_DFL)
    monkeypatch.setattr(signal, "signal", handler)
    monkeypatch.setattr("dl_azure.callbacks.recovery.time", SimpleNamespace(monotonic=lambda: 4))
    blobs = _Blobs()
    callback.store = AzureBlobRecoveryStore(blobs, "demo")
    callback.on_training_start()
    handler.call_args.args[1](signal.SIGTERM, None)
    recovery.request.assert_called_once_with(urgent=True, deadline=9)
    assert trainer.stop_training and trainer.stop_reason == "preemption"
    assert not blobs.writes
    recovery.latest_manifest = local.save(3, {}, {})
    trainer.accelerator = SimpleNamespace(is_main_process=lambda: False)
    callback.on_checkpoint(3, {})
    assert not blobs.writes
    trainer.accelerator = None
    recovery.deadline = 0
    with pytest.raises(TimeoutError):
        callback.on_checkpoint(3, {})
    recovery.deadline = None
    callback.on_checkpoint(3, {})
    assert json.loads(blobs.data["demo/latest.json"])["iteration"] == 3
    callback.on_training_finalized()
    handler.assert_called_with(signal.SIGTERM, signal.SIG_DFL)


def test_missing_recovery_or_unset_grace_leaves_worker_handler_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = Mock()
    monkeypatch.setattr(signal, "signal", handler)
    callback = AzureRecoveryCallback("account", "container", grace_seconds=2)
    callback.set_trainer(SimpleNamespace(recovery=None))
    with pytest.raises(RuntimeError, match="recovery support"):
        callback.on_training_start()
    callback = AzureRecoveryCallback("account", "container")
    callback.set_trainer(SimpleNamespace(recovery=Mock()))
    callback.on_training_start()
    callback.on_training_finalized()
    handler.assert_not_called()


def test_callback_list_propagates_remote_failure_and_closes_client(
    local: RecoveryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    blobs = _Blobs()
    blobs.failure = "manifest"
    blobs.close = Mock()
    credential = Mock()
    monkeypatch.setattr("dl_azure.callbacks.recovery.DefaultAzureCredential", lambda: credential)
    monkeypatch.setattr("dl_azure.callbacks.recovery.ContainerClient", lambda **kwargs: blobs)
    callbacks = CallbackList([AzureRecoveryCallback("account", "container")])
    callbacks.set_trainer(SimpleNamespace(
        execution=SimpleNamespace(run_id="demo"),
        recovery=SimpleNamespace(latest_manifest=local.save(1, {}, {}), deadline=None),
    ))
    callbacks.on_training_start()
    with pytest.raises(RuntimeError, match="interrupted"):
        callbacks.on_checkpoint(1, {})
    assert blobs.writes[0].startswith("recovery/demo/checkpoints/")
    assert "recovery/demo/checkpoints/latest.json" not in blobs.data
    callbacks.on_training_finalized()
    blobs.close.assert_called_once()
    credential.close.assert_called_once()
