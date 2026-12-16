"""Publish verified dl-core recovery generations to Azure Blob Storage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from typing import Any

from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.storage.blob import ContainerClient


class AzureBlobRecoveryStore:
    """Mirror a single run under a dedicated prefix with a conditional commit."""

    def __init__(self, container: ContainerClient, prefix: str) -> None:
        self.container = container
        self.prefix = prefix.strip("/")
        if not self.prefix or ".." in self.prefix.split("/"):
            raise ValueError("A run-specific recovery prefix is required")
        self.pointer = f"{self.prefix}/latest.json"

    def publish(self, manifest: Path, *, deadline: float | None = None) -> None:
        """Upload a local commit and advance latest.json only after read-back."""
        from dl_core.recovery.store import committed_files

        def check_deadline() -> None:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Azure recovery publication deadline expired")

        check_deadline()
        files = committed_files(manifest)
        content = manifest.read_bytes()
        generation = json.loads(content)
        reference = {"id": generation["id"], "sha256": hashlib.sha256(content).hexdigest()}
        identity = {
            key: generation[key]
            for key in ("run_id", "config_fingerprint", "world_size", "format_version")
        }
        options: dict[str, Any] = {"overwrite": False}
        previous = []
        try:
            current = self.container.download_blob(self.pointer)
        except ResourceNotFoundError:
            pass
        else:
            pointer = json.loads(current.readall())
            if any(pointer[key] != value for key, value in identity.items()):
                raise ValueError("Incompatible Azure recovery history")
            if pointer["iteration"] > generation["iteration"]:
                raise ValueError("Stale Azure recovery iteration")
            previous = pointer["generations"][:1]
            if previous == [reference]:
                return
            options = {
                "overwrite": True,
                "etag": current.properties.etag,
                "match_condition": MatchConditions.IfNotModified,
            }

        # An interrupted upload may have already created some immutable blobs.
        # Never overwrite them, and verify their contents even on a retry.
        for path in files:
            check_deadline()
            relative = path.relative_to(manifest.parent).as_posix()
            name = f"{self.prefix}/{manifest.parent.name}/{relative}"
            expected = (
                {"size": len(content), "sha256": reference["sha256"]}
                if path == manifest else generation["files"][relative]
            )
            with path.open("rb") as stream:
                try:
                    self.container.upload_blob(name, stream, overwrite=False)
                except ResourceExistsError:
                    pass
            check_deadline()
            digest = hashlib.sha256()
            size = 0
            for chunk in self.container.download_blob(name).chunks():
                check_deadline()
                digest.update(chunk)
                size += len(chunk)
            if expected != {"size": size, "sha256": digest.hexdigest()}:
                raise ValueError(f"Azure recovery checksum mismatch for {name}")

        new_pointer = {
            **identity, "iteration": generation["iteration"],
            "generations": [reference, *previous],
        }
        check_deadline()
        self.container.upload_blob(self.pointer, json.dumps(new_pointer).encode(), **options)

    def download_latest(self, destination: Path) -> Path:
        """Materialize the newest verified remote commit in a fresh directory."""
        from dl_core.recovery.store import read_manifest, verify_file

        pointer = json.loads(self.container.download_blob(self.pointer).readall())
        if pointer["format_version"] != 1:
            raise ValueError("Unsupported Azure recovery pointer format")
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        for reference in pointer["generations"]:
            if not re.fullmatch("[a-f0-9]{32}", reference["id"]):
                raise ValueError("Invalid Azure recovery ID")
            with TemporaryDirectory(dir=destination.parent) as temp:
                stage = Path(temp) / "checkpoints"
                folder = stage / f"recovery_{reference['id']}"
                folder.mkdir(parents=True)
                prefix = f"{self.prefix}/{folder.name}"
                try:
                    (folder / "manifest.json").write_bytes(
                        self.container.download_blob(f"{prefix}/manifest.json").readall()
                    )
                    manifest = read_manifest(stage, reference)
                    if any(
                        manifest[key] != pointer[key]
                        for key in ("run_id", "config_fingerprint", "world_size")
                    ):
                        raise ValueError("Incompatible Azure recovery manifest")
                    for name, metadata in manifest["files"].items():
                        path = folder / name
                        path.parent.mkdir(exist_ok=True)
                        with path.open("xb") as stream:
                            self.container.download_blob(f"{prefix}/{name}").readinto(stream)
                        verify_file(path, metadata)
                except (ResourceNotFoundError, KeyError, ValueError, TypeError):
                    continue
                (stage / "latest.json").write_text(
                    json.dumps({"format_version": 1, "generations": [reference]}),
                    encoding="utf-8",
                )
                stage.rename(destination)
                return destination / "latest.json"
        raise ValueError("No valid committed Azure recovery generation")
