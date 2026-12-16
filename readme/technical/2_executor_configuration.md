# Technical: 2. Executor Configuration

The Azure executor registers under the name `azure`.

## Example Config

```yaml
executor:
  name: azure
  compute_target: gpu-cluster
  environment_name: dl_lab
  environment_version: latest
  datastore_name: my-datastore
  process_count_per_node: 1
  dont_wait_for_completion: false
  retry_limit: 0
  # parent_job_name: existing-azure-parent-job
  # command: python scripts/custom_job.py --config {config_path}
```

## Fields

- `name`
  - must be `azure`
- `compute_target`
  - Azure ML compute target name
- `environment_name`
  - Azure ML environment name
- `environment_version`
  - Azure ML environment version, defaults to `latest`
- `datastore_name`
  - optional datastore to mount into the job
- `process_count_per_node`
  - if supplied for the default worker command, must match the number of
    `accelerator.devices` for `multi_gpu`, or 1 for a single process
- `dont_wait_for_completion`
  - if `true`, submit and return without waiting for each child job
  - accepted jobs remain `running` in sweep tracking until completion is known
- `retry_limit`
  - number of retry rounds for failed runs, including raised submissions
  - applies to both one-worker and parallel sweeps; running and unknown jobs
    are never retried automatically
  - retries atomically claim failed runs so overlapping `--resume` commands do
    not submit the same child job twice
- `azure_config_path`
  - optional path to the Azure workspace config file
  - defaults to `azure-config.json`
- `parent_job_name`
  - optional existing Azure ML parent job name for child-job nesting
  - takes precedence over the parent job inferred from `--resume`
  - distinct from `tracking.parent_run_id`, which controls MLflow nesting
- `command`
  - optional Azure ML command override for each submitted child job
  - when omitted, the executor submits the default `python -m dl_core.worker ...`
  - supports `{config_path}`, `{run_name}`, `{run_index}`, `{run_number}`,
    `{tracking_context}`, and `{tracking_uri}`
  - prefer plain `python ...` commands over `uv run python ...` because the
    Azure ML environment already defines the runtime

## Additional Inputs

The executor also reads:

- `azure-config.json` by default, or the configured `executor.azure_config_path`;
  workspace fields may be under `azure` or in the legacy flat project format
- `AZURE_ACCESS_KEY` on the submitting machine when generating a read-only SAS
  token for child jobs; the account key itself is not sent to Azure ML jobs

## Submission Model

The executor submits each generated sweep run as an Azure ML command job. The
parent process is a sweep orchestrator, while each child config becomes its own
Azure job. Child jobs receive the scoped storage token when one is configured.
Child job and tracking names reuse the generated run config's `runtime.name`.
The executor records accepted jobs as `running` and indeterminate jobs as
`unknown`; `--resume` skips both until their status is reconciled.
Ctrl+C leaves only ambiguous in-flight Azure submissions `unknown`; finished
submissions retain their recorded result, and parallel sweeps cancel jobs that
have not started.
If tracking fails after Azure accepts a job, submission stops and logs the job
ID for manual reconciliation instead of retrying it.

When `executor.command` is set, the executor still uses the same Azure ML job
submission flow, but swaps the child job command to the configured string.

## Launch inputs and diagnostics

The sweep checks each selected run's resources without constructing a model
or opening a dataset. Compute, environment and datastore are selected from
each resolved run. Use `--preview` for a read-only check and `--dry-run`
for generated run files. At submission the executor creates a fresh
`azure_launch/<id>/` beside the input. The worker and the `{config_path}`
placeholder receive a repository-relative `launch_config.yaml`. The directory
also holds `config.yaml` and `config_sources.json`. Run from the code root and
keep these files inside it and included by the SDK's upload rules. The executor
rejects absolute paths outside that tree and files excluded by ignore rules.
Supply credentials outside YAML. A retry starts with the original run input.
Each submission gives all ranks its launch ID through `DL_CORE_ATTEMPT_ID`.
The generated ID stays out of the frozen YAML, so retries produce separate
diagnostic histories. For elastic restarts, `DL_CORE_AUTO_ATTEMPT_ID`
identifies the generated value so core can append a restart number.
An explicit `runtime.attempt_id` or job environment override takes precedence.

The worker writes `resolved_config.yaml` after resolving runtime fields.
`dl-sync` copies managed outputs including `diagnostics/attempt_<id>/ranks/`
even when only partial diagnostics survive. Refresh merges matching paths,
so files from earlier attempts remain available. Raw output directories may
contain incomplete checkpoints. Use the recovery pointer to select a commit.

## Azure Blob recovery

To mirror recovery checkpoints, configure an ordinary recovery-capable
trainer with a named callback. The storage identity selected by
`DefaultAzureCredential` needs read and write access to the target container.
The dataset SAS is read-only and is never used for this callback.

```yaml
callbacks:
  remote_backup:
    type: azure_recovery
    account_name: mystorage
    container_name: checkpoints
    prefix: experiments
    grace_seconds: 30
```

Omit `grace_seconds` to leave worker signal handling unchanged. A positive
value opts into SIGTERM handling for the training lifecycle. The handler
requests urgent recovery at the next coordinated boundary, passes a monotonic
deadline and requests a stop. The time budget is user-supplied. The callback
cannot interrupt an in-flight SDK call or recover a dead rank. Test the
notification path and grace interval on the target compute before relying
on preemption recovery.

Rank zero mirrors locally committed files under
`experiments/<run_id>/checkpoints/`. It verifies each upload by reading it
back, then conditionally advances `latest.json` using the previous ETag.
Readers follow only this pointer. An interrupted publish can leave unreferenced
blobs. No automatic remote garbage collection runs. The pointer retains the
previous generation for fallback, and publication failures surface through
the checkpoint hook. Keep prefixes unique per run.

To stage a recovery locally, pass an authenticated Azure `ContainerClient`
and the checkpoint prefix. Use a fresh destination and pass the resulting
pointer to core's strict recovery loader with the same run and topology.

```python
from pathlib import Path
from dl_azure.storage import AzureBlobRecoveryStore

store = AzureBlobRecoveryStore(container, f"experiments/{run_id}/checkpoints")
pointer = store.download_latest(Path("restore/checkpoints"))
```

Offline tests cover checksum failures, interrupted uploads, conditional
updates, deadline expiration and retrieval through a storage double. Live
Blob guarantees, Azure signal delivery and multi-node timing require separate
verification on authorized infrastructure.
