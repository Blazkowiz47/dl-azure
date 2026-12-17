"""Tests for the Azure init extension plugin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dl_core.init_experiment import create_experiment_scaffold
from dl_core.init_extensions import ProjectNames, ScaffoldContext

from dl_azure.init_extension import (
    AzureInitExtension,
    _merged_azure_config,
)


def test_invalid_existing_azure_config_is_not_replaced(tmp_path: Path) -> None:
    """Invalid user config needs repair, not replacement with placeholders."""
    config_path = tmp_path / "azure-config.json"
    config_path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        _merged_azure_config(tmp_path)

    assert config_path.read_text(encoding="utf-8") == "{invalid"


def test_existing_nested_azure_values_override_scaffold_defaults(tmp_path: Path) -> None:
    (tmp_path / "azure-config.json").write_text(json.dumps({"azure": {
        "account_name": "my-account",
        "download": {"backend": "sdk", "sdk": {"max_concurrency": 8}},
    }}))
    rendered = json.loads(_merged_azure_config(tmp_path))["azure"]
    assert rendered["account_name"] == "my-account"
    assert rendered["download"]["backend"] == "sdk"
    assert rendered["download"]["max_concurrent_files"] == 4
    assert rendered["download"]["sdk"]["max_concurrency"] == 8
    assert rendered["download"]["sdk"]["read_buffer_kib"] == 64


def test_azure_init_extension_updates_scaffold_files(tmp_path: Path) -> None:
    """The Azure init extension should patch the scaffold for Azure usage."""
    context = ScaffoldContext(
        target_dir=tmp_path,
        templates_dir=tmp_path,
        project=ProjectNames(
            project_name="demo",
            project_slug="demo",
            component_name="demo",
            dataset_name="demo",
            dataset_class_name="DemoDataset",
            model_name="resnet_example",
            model_class_name="ResNetExample",
            trainer_name="demo",
            trainer_class_name="DemoTrainer",
        ),
        files={
            Path("pyproject.toml"): (
                "[project]\n"
                "dependencies = [\n"
                '    "deep-learning-core",\n'
                "]\n"
            ),
            Path("README.md"): "# demo\n",
            Path("AGENTS.md"): (
                "# Demo Experiment Repository Guidelines\n\n"
                "## CLI Examples\n\n"
                "- `uv run dl-sweep experiments/lr_sweep.yaml --dry-run`\n"
            ),
            Path("src") / "bootstrap.py": (
                '"""Project bootstrap hooks for local component loading."""\n'
            ),
            Path("configs") / "base.yaml": (
                "callbacks:\n"
                "  metric_logger:\n"
                "    log_frequency: 1\n"
            ),
            Path("configs") / "base_sweep.yaml": (
                "tracking:\n"
                "  # experiment_name: demo\n"
                "  # Optional tracker destination override. Defaults to the repository root name.\n"
                "  # sweep_name: demo\n"
                "  # Optional sweep grouping override. Defaults to the sweep filename.\n"
                '  run_name_template: "lr_{optimizers.lr}"\n'
            ),
            Path("experiments") / "lr_sweep.yaml": (
                "fixed:\n  executors: preset:executors.local\n"
            ),
            Path("configs") / "presets.yaml": (
                "# presets\nexecutors:\n  local:\n    executor.name: local\n"
            ),
        },
        enabled_extensions={"azure"},
    )

    AzureInitExtension().apply(context)

    pyproject_text = context.get_file("pyproject.toml")
    assert '"deep-learning-core"' in pyproject_text
    assert '"deep-learning-core[azure]"' not in pyproject_text
    assert "import dl_azure" in context.get_file(Path("src") / "bootstrap.py")
    assert "preset:executors.azure" in context.get_file(
        Path("experiments") / "lr_sweep.yaml"
    )
    assert "backend: azure_mlflow" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "# experiment_name: demo" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "# sweep_name: demo" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "azure_mlflow:" in context.get_file(Path("configs") / "base.yaml")
    assert "experiment_name:" not in context.get_file(Path("configs") / "base.yaml")
    assert "executors:" in context.get_file(Path("configs") / "presets.yaml")
    presets_text = context.get_file(Path("configs") / "presets.yaml")
    assert presets_text.count("executors:\n") == 1
    assert "  local:\n" in presets_text
    preset = yaml.safe_load(presets_text)["executors"]["azure"]
    assert preset["executor.compute_target"] == "<compute-target>"
    assert preset["executor.environment_name"] == "<environment-name>"
    assert preset["executor.datastore_name"] == "<datastore-name-or-null>"
    assert preset["executor.retry_limit"] == 0
    assert preset["executor.dont_wait_for_completion"] is False
    assert preset["executor.azure_config_path"] == "azure-config.json"
    assert "executor.command" in context.get_file("README.md")
    assert "executor.command" in context.get_file("AGENTS.md")
    assert "{config_path}" in context.get_file("AGENTS.md")
    assert '"subscription_id": "<subscription-id>"' in context.get_file(
        "azure-config.json"
    )
    assert '"deep-learning-azure>=0.0.31,<0.1"' in context.get_file("pyproject.toml")
    gitignore_text = context.get_file(".gitignore")
    assert "outputs/" in gitignore_text
    assert "azure_logs/" in gitignore_text
    assert "*.log" in gitignore_text
    dataset_file = context.get_file(Path("src") / "datasets" / "demo.py")
    compile(dataset_file, "demo.py", "exec")
    assert dataset_file.count("ImageSpec(") == 2
    assert "pad-datasets" not in dataset_file
    assert "dataset.azure.container_name" in dataset_file
    azure_config = json.loads(context.get_file("azure-config.json"))["azure"]
    assert azure_config["download"]["backend"] == "azcopy"
    assert azure_config["download"]["sdk"]["read_buffer_kib"] == 64

    AzureInitExtension().apply(context)
    assert context.get_file(Path("configs") / "base.yaml").count(
        "  azure_mlflow:\n"
    ) == 1
    assert context.get_file(Path("configs") / "base_sweep.yaml").count(
        "  backend: azure_mlflow\n"
    ) == 1
    assert context.get_file(Path("configs") / "presets.yaml").count(
        "  azure:\n"
    ) == 1

    context.set_file("configs/base.yaml", "dataset: {name: demo}\n")
    context.set_file("configs/base_sweep.yaml", "tracking: {backend: mlflow}\n")
    with pytest.raises(ValueError, match="already configured"):
        AzureInitExtension().apply(context)
    context.set_file("configs/base_sweep.yaml", "tracking: {sweep_name: demo}\n")
    context.set_file("configs/presets.yaml", "executors: {azure: {executor.compute_target: mine}}\n")
    context.set_file("experiments/lr_sweep.yaml", "fixed: {executors: 'preset:executors.local'}\n")
    AzureInitExtension().apply(context)
    base = yaml.safe_load(context.get_file("configs/base.yaml"))
    assert base["callbacks"] == {
        "azure_mlflow": {"type": "azure_mlflow", "run_name": None, "log_config": True}
    }
    tracking = yaml.safe_load(context.get_file("configs/base_sweep.yaml"))["tracking"]
    assert tracking == {"backend": "azure_mlflow", "sweep_name": "demo"}
    presets = yaml.safe_load(context.get_file("configs/presets.yaml"))
    assert presets["executors"]["azure"]["executor.compute_target"] == "mine"
    assert "preset:executors.azure" in context.get_file("experiments/lr_sweep.yaml")

    custom = "fixed: {executors: 'preset:executors.custom'}\n"
    context.set_file("experiments/lr_sweep.yaml", custom)
    AzureInitExtension().apply(context)
    assert context.get_file("experiments/lr_sweep.yaml") == custom


def test_azure_init_extension_merges_existing_azure_config(tmp_path: Path) -> None:
    """Existing Azure config values should be preserved and missing keys added."""
    (tmp_path / "azure-config.json").write_text(
        '{\n  "workspace_name": "existing-workspace"\n}\n',
        encoding="utf-8",
    )
    context = ScaffoldContext(
        target_dir=tmp_path,
        templates_dir=tmp_path,
        project=ProjectNames(
            project_name="demo",
            project_slug="demo",
            component_name="demo",
            dataset_name="demo",
            dataset_class_name="DemoDataset",
            model_name="resnet_example",
            model_class_name="ResNetExample",
            trainer_name="demo",
            trainer_class_name="DemoTrainer",
        ),
        files={
            Path("pyproject.toml"): (
                "[project]\n"
                "dependencies = [\n"
                '    "deep-learning-core",\n'
                "]\n"
            ),
            Path("README.md"): "# demo\n",
            Path("AGENTS.md"): (
                "# Demo Experiment Repository Guidelines\n\n"
                "## CLI Examples\n\n"
                "- `uv run dl-sweep experiments/lr_sweep.yaml --dry-run`\n"
            ),
            Path("src") / "bootstrap.py": (
                '"""Project bootstrap hooks for local component loading."""\n'
            ),
            Path("configs") / "base.yaml": (
                "callbacks:\n"
                "  metric_logger:\n"
                "    log_frequency: 1\n"
            ),
            Path("configs") / "base_sweep.yaml": (
                "tracking:\n"
                "  # experiment_name: demo\n"
                "  # Optional tracker destination override. Defaults to the repository root name.\n"
                "  # sweep_name: demo\n"
                "  # Optional sweep grouping override. Defaults to the sweep filename.\n"
                '  run_name_template: "lr_{optimizers.lr}"\n'
            ),
            Path("experiments") / "lr_sweep.yaml": (
                "fixed:\n  executors: preset:executors.local\n"
            ),
            Path("configs") / "presets.yaml": "# presets\n",
        },
        enabled_extensions={"azure"},
    )

    AzureInitExtension().apply(context)

    rendered = context.get_file("azure-config.json")
    assert '"workspace_name": "existing-workspace"' in rendered
    assert '"subscription_id": "<subscription-id>"' in rendered
    assert '"account_name": "<storage-account-name>"' in rendered


def test_azure_in_place_init_preserves_dataset_files_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """Azure wiring should not replace an existing project's dataset code."""
    target = tmp_path / "demo"
    dataset_dir = target / "src" / "datasets"
    dataset_dir.mkdir(parents=True)
    dataset_file = dataset_dir / "demo.py"
    dataset_init = dataset_dir / "__init__.py"
    dataset_file.write_text("# user dataset\n", encoding="utf-8")
    dataset_init.write_text("# user exports\n", encoding="utf-8")

    def initialize() -> None:
        create_experiment_scaffold(
            root_dir=str(target),
            enabled_extensions={"azure"},
            discovered_extensions={"azure": AzureInitExtension()},
        )

    initialize()
    paths = [
        target / "pyproject.toml",
        target / "README.md",
        target / "configs" / "base.yaml",
        target / "configs" / "base_sweep.yaml",
        target / "experiments" / "lr_sweep.yaml",
    ]
    first_pass = {path: path.read_bytes() for path in paths}
    initialize()

    assert dataset_file.read_text(encoding="utf-8") == "# user dataset\n"
    assert dataset_init.read_text(encoding="utf-8") == "# user exports\n"
    assert "Existing dataset files were preserved" in (target / "README.md").read_text()
    assert all(path.read_bytes() == first_pass[path] for path in paths)
