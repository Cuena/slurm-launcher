# slurm-launcher

Stage a research project over rsync, submit selected SLURM jobs, and keep the launch
plan, source provenance, logs, and output locations together. Supports native commands,
virtualenvs, Singularity, and existing sbatch scripts. This is an orchestration and
traceability tool, not a complete experiment archive or an SSH security sandbox.
Project scripts own application and distributed-runtime logic.

## Install

Requires Python 3.10+, SSH and rsync locally; Bash, rsync and SLURM remotely.
Log inspection also needs remote `python3`; Git is optional for source provenance.
Image recording needs `sha256sum` and Singularity in the remote batch environment,
after any module/setup commands; neither is required on the local CLI machine.
Install once with uv for use across projects:

```bash
uv tool install --editable /path/to/slurm-launcher
slurm-launcher --version
slurm-launcher --help
```

For an agent, install the repository's `SKILL.md` as the `slurm-launcher-operator`
skill. Use a symlink for local editable installations; refresh copied skills when
updating the CLI. Do not maintain a second command catalog.

## First run: a real CPU experiment

The repository includes a deterministic synthetic linear-regression experiment.
It needs only Python's standard library on the compute node: no GPU, dataset,
YAML file, or remote installation of the launcher or Rich.

From this repository, try it locally first:

```bash
python3 -S examples/demo_train.py --output-dir outputs/demo
python3 -S examples/demo_eval.py --model outputs/demo/model.json \
  --output outputs/demo/evaluation.json
```

Training writes learned parameters to `outputs/demo/model.json` and training and
held-out errors to `outputs/demo/metrics.json`. Evaluation loads those saved
parameters and recomputes held-out error; it does not train again. With default
arguments, expect weight within 0.05 of 2.5, bias within 0.02 of -0.75, and held-out
mean squared error below 0.01. Evaluation of the saved model should reproduce the
training run's `evaluation_mse`. This demonstrates repeatability, not a research benchmark.

For the same experiment on your cluster:

```bash
slurm-launcher init --non-interactive
cp examples/remote_launcher_config.demo.py .slurm/remote_launcher_config.mn5.py
# Edit the private copy: CLUSTER_LOGIN, remote paths, and account/partition as needed.
# Leave RSYNC_LOGIN = None unless your cluster requires a separate transfer host.
slurm-launcher doctor --ssh --json
slurm-launcher validate --json
slurm-launcher run --only train --dry-run --json
slurm-launcher stage --only train --json
slurm-launcher preflight --run <returned-run-id> --json
slurm-launcher submit --run <returned-run-id> --json
```

Check each result before proceeding. Wait for `status --run <run-id> --json` to
report successful completion, then retrieve the actual artifacts:

```bash
slurm-launcher logs --run <run-id> --job train --json
slurm-launcher artifacts check --run <run-id> --json
slurm-launcher artifacts download --run <run-id> --output-dir downloaded --json
python3 -S examples/demo_eval.py \
  --model downloaded/train/<job-id>/outputs/demo/model.json \
  --output downloaded/evaluation.json
```

Use the scheduler job ID returned by submission in the download path, or use the
reported artifact destination. The demo submits only training; evaluation above is
local. It does not assume that a second per-run workspace contains the first run's
outputs. Each repetition stages a new run.

## Launch an experiment

In the project to launch:

```bash
slurm-launcher init --non-interactive
# Adapt .slurm/remote_launcher_config.mn5.py: cluster, runtime, JOBS, scripts and data.
slurm-launcher validate --json
slurm-launcher run --only train --dry-run --json
slurm-launcher run --only train --json
```

Bare invocation shows help. Execution requires selected job names, a nonempty
`RUN_JOBS`, or explicit `--all`; an empty default never submits the entire matrix.
Use validation after config changes and previews for unfamiliar or costly launches.
These are available checks, not a mandatory sequence before every established run.
`--json` selects output format; it never implies `--dry-run`.
Operational `--json` results use one stdout document without progress chatter.
Probe/transfer diagnostics are included in JSON; help and usage errors remain text.

Initialization adds Git ignores for private configs, dotenv secrets, `__pycache__/`,
and `slurm_output/`, keeping example configs shareable. Git ignores are not rsync
rules; see staging privacy below. Existing projects need these ignores before
enabling `REQUIRE_CLEAN_GIT`. Source provenance is captured once after preparation
and before creating launcher state, then reused for staging and tracking.

For an existing project-owned script:

```bash
slurm-launcher sbatch scripts/train.sbatch --dry-run --json
slurm-launcher sbatch scripts/train.sbatch --json
```

Use this split workflow when prerequisite checks must happen before submission.
Neither `run` nor `submit` automatically invokes preflight:

```bash
slurm-launcher stage --only train --json
slurm-launcher preflight --run <returned-run-id> --json
slurm-launcher submit --run <returned-run-id> --json
```

Each run saves a version-3 `plan.json`, one `.sbatch` snapshot per job, and
`jobs.json`. Submit/preflight use this frozen plan, not the current config.
Restage changed job definitions. `submit --only ...` can narrow the saved selection,
not add jobs. Relocated or renamed bundles save progress in the selected directory
while retaining their original run ID. Only the current plan and tracking formats
are supported; incompatible state is rejected rather than migrated.

## Inspect state and logs

```bash
slurm-launcher jobs --state running --json
slurm-launcher status --job-id 123 --json
slurm-launcher logs --job-id 123
slurm-launcher logs --job-id 123 --stream stderr --json
```

One log call resolves paths and reads content: **both streams**, at most **100
lines per initial file tail and 64 KiB total content per response**. JSON and text
read the same content. Per-file status distinguishes missing, empty, unreadable,
and successful reads; a scheduler-derived path does not prove existence.

```bash
slurm-launcher logs --run <run-id> --job train --lines 200 --json
slurm-launcher logs --run <run-id> --job train --search Traceback --context 20 --json
slurm-launcher logs --cursor <returned-cursor> --json
slurm-launcher logs --run <run-id> --path logs/application.err --json
```

Search is literal, bounded, and resumable. Continue the returned cursor and check
completion before concluding that no match exists. Cursors report replacement,
truncation, and rewrites touching sampled prefix/pre-offset regions—not every
possible rewrite. Malformed UTF-8 is represented rather than silently skipped.
Keep cursors private: they contain paths and SSH context, not authorization.

`--path` reads inside the tracked workspace; use SSH for application logs elsewhere.
`--path-only` stats files without reading content. Missing tracked paths are
resolved initially; saved non-null paths remain authoritative. Per-stream provenance
and `resolution_errors` persist in cursors.

`--follow` is an interactive text operation; agents should normally use bounded
reads. Use `job-show 123 --sbatch --json` for detailed scheduler metadata or the
original submitted batch script. Launcher attribution is restricted to the queried
cluster and rejects mismatching available submission identities.

Array status includes task IDs. `array_complete` requires the exact saved task set,
known task states, and a successful queue probe; it does not mean all tasks succeeded.
`DONE` additionally requires every task to succeed. A failed task takes precedence
over running/pending tasks. Direct scheduler inspection without a saved task expression
cannot prove completion. Scalar `COMPLETED` with a nonzero exit code or signal is `FAILED`.

### Run identity

Run-scoped commands accept `--run` with a folder ID, a path to `jobs.json`, or
`latest`. Inspection defaults to latest; submit/preflight require an explicit
selector. A returned run ID is local to the project; use the tracking path from
another directory. `slurm_output/latest_run.json` points to the canonical per-run
`jobs.json`; there is no duplicated latest tracking payload or directory-time guessing.

`status --job-id` and `logs --job-id` inspect a scheduler job directly. Add
`--cluster-login <ssh-alias-or-user@host>` if needed. An explicit login uses normal
SSH configuration unless `--config` is also explicit. Tracked inspection uses the
saved complete SSH context and does not import project configuration.

## Recover from submission failure

Tracking saves acknowledged IDs atomically before optional log enrichment. Failure
output retains earlier IDs and the failed/unknown attempt. Uncertain attempts save
`submission_stdout`, `submission_stderr`, and `submission_returncode` for recovery.

- `submitted`: an acknowledged scheduler ID; never automatically resubmitted.
- `failed`: an explicit unsuccessful scheduler attempt; inspect the error before retrying.
- `submitting` or `unknown`: the scheduler may have accepted it. Reconcile through
  scheduler inspection before launching anything again; no blind retry.

A disconnected SSH session is not evidence that `sbatch` did nothing. A process
interrupted while dispatching likewise requires reconciliation. This tool does
not promise exactly-once execution across a network failure. Do not edit away an
unknown outcome merely to bypass the guard.

Scheduler `UNKNOWN` is inconclusive, not a terminal state. Use `job-show` or SSH
to investigate. Inspection failure is distinct from experiment failure.

## Retrieve outputs only when requested

```bash
slurm-launcher artifacts list --run <run-id> --json
slurm-launcher artifacts check --run <run-id> --json
slurm-launcher artifacts download --run <run-id> --dry-run --json
slurm-launcher artifacts download --run <run-id> --path outputs/metrics.json --json
slurm-launcher download-logs --run <run-id> --json
slurm-launcher summary --run <run-id> --json
```

`list` reports declarations; `check` probes existence/type and filesystem metadata
size, not recursive directory usage. `download` copies to the reported destination;
repeating a directory download does not add another nested copy. Dry runs create no
directories or remote probes. Transfer failures retain return codes and bounded stderr.

Downloaded logs are separated under
`<destination>/<job-name>/<job-id>/<stdout|stderr>/<basename>`, so repeated job names
and identical stdout/stderr basenames do not overwrite each other. If both streams
refer to the same remote file, it is downloaded once.

A request to read logs does not authorize a download. `summary` reads tracking and
current scheduler state; it writes neither local nor remote files.

## Configuration

Default project config: `.slurm/remote_launcher_config.mn5.py`; override with
`--config PATH`. Direct cluster commands also use `~/.config/slurm-launcher/config.py`.
The MN5 filename is a convention, not a cluster restriction. Adapt the template's
hosts, account, paths, runtime and scripts before use; initialization is not a
working application configuration.

```python
from pathlib import Path

LOCAL_ROOT = Path(__file__).resolve().parent.parent
CLUSTER_LOGIN = "user@cluster"
WORKSPACE_MODE = "per-run"
REMOTE_WORKSPACE_BASE = "/scratch/user/project/runs"
REMOTE_LOG_BASE_PATH = "/scratch/user/project/logs"
RUNTIME_MODE = "native"
DEFAULT_ENV = {"PYTHONUNBUFFERED": "1"}
DEFAULT_SBATCH = {"time": "00:30:00", "cpus-per-task": 4}
RUN_JOBS = ["train"]
JOBS = [{
    "name": "train",
    "command": "python3 train.py",
    "requires": ["train.py", "/shared/datasets/training"],
    "artifacts": ["outputs/metrics.json"],
}]
```

Each job supplies exactly one of `command` or `sbatch_file`. Command jobs support
`setup`, `env`, and `sbatch` overrides. Existing-script jobs support `sbatch_args`
and own their runtime/directives. Both support `requires` and `artifacts`.
Prerequisites are paths/globs checked in the staged workspace; a job with no
prerequisites is reported as not configured, not as a passed check. Literal paths
can contain spaces, quotes, dollar signs, and pipes. Globs must match existing
targets, not merely dangling symlinks. An incomplete response or failed SSH process
cannot pass preflight; JSON retains transport status and bounded diagnostics.

Relevant settings:

- **Workspace:** `LOCAL_ROOT`, `PROJECT_NAME`, `WORKSPACE_MODE`,
  `REMOTE_WORKSPACE_BASE` (per-run) or `REMOTE_WORKSPACE_DIR` (fixed),
  `REMOTE_LOG_BASE_PATH`.
- **Runtime:** `RUNTIME_MODE` native/venv/singularity;
  `VENV_PYTHON_EXECUTABLE` for venv; `SINGULARITY_IMAGE_PATH`,
  `SINGULARITY_EXEC_FLAGS`, and optional `SINGULARITY_IMAGE_SHA256` for Singularity.
- **Transport:** `CLUSTER_LOGIN`, optional `RSYNC_LOGIN`, `SSH_CONFIG_FILE`,
  `SSH_OPTIONS`. Both SSH endpoints must access the same remote directories.
- **Staging:** `EXTRA_RSYNC_EXCLUDES`, `EXTRA_RSYNC_ARGS`, `SYNC_SYMLINKS`,
  `REQUIRE_CLEAN_GIT`. Keep datasets, checkpoints, secrets and caches out of code sync.
- **Outputs:** global `ARTIFACT_PATHS`, per-job `artifacts`, optional dashboard
  archive/view settings. Choose local download roots with `--output-dir`.

Explicit `ntasks` wins; otherwise Slurm determines task count from the other directives.
Singularity executes the whole `command` via `bash -euo pipefail -c` inside the image,
which must provide Bash. Job `setup` runs first in the host batch shell.

### Singularity image identity

No local Singularity installation is needed. For generated Singularity jobs, after
host `setup` (including module loading) and before container execution, the remote
batch job records the image's SHA-256, path, `singularity --version`, and
`singularity inspect -d` output in the existing stdout/stderr logs. Images must be
regular files, such as SIF images; sandbox directories are not supported.

`SINGULARITY_IMAGE_SHA256: str | None = None` is optional and has no wizard prompt.
Leave it unset to log identity only, or supply the expected 64-character hexadecimal
SHA-256 to reject a mismatch before inspection or workload execution. Obtain that
digest from the intended image on the HPC system, not an assumed local image.
The checksum is computed once per helper call at job runtime. Local validation,
render, dry-run and staging do not read or hash images; the CLI never invokes a
local container runtime. Explicit `validate --ssh --check-remote-paths` retains its
remote runtime/path checks.

Every real stage/run/sbatch stages the sourceable Bash helper at
`.slurm_run/record_image.sh` in the remote workspace, including for native jobs and
existing sbatch scripts. The CLI transfers this text file; its `sha256sum` and
Singularity commands run only when called inside the remote batch job.
Existing sbatch bytes and directives remain unchanged: no image paths are parsed
or inferred. Opt in explicitly after loading the required modules, once per image:

```bash
#!/bin/bash
#SBATCH --job-name=train-eval

module load singularity  # Adapt the module name to your cluster.
source "$SLURM_SUBMIT_DIR/.slurm_run/record_image.sh" || exit $?

IMAGE="/shared/containers/train.sif"
record_image "$IMAGE" || exit $?
singularity exec "$IMAGE" python train.py || exit $?

IMAGE="/shared/containers/eval.sif"
record_image "$IMAGE" || exit $?
singularity exec "$IMAGE" python evaluate.py || exit $?
```

To pin a handwritten call, set `EXPECTED_SHA256` to the real digest and use
`record_image "$IMAGE" "$EXPECTED_SHA256" || exit $?` before that image's workload.
Source the helper; it is not an executable command installed on `PATH`.
For manual non-Slurm use with no `SLURM_SUBMIT_DIR`, change to the staged workspace
root and use `source .slurm_run/record_image.sh`.

Unreadable/non-file images, failed hashing, invalid arguments, or checksum mismatches
fail the helper; callers must check its status as above (or use `set -e`) to stop
the workload. Version/definition inspection is best effort: failures emit visible
warnings and retain stderr and return-code information without blocking execution.
Definitions can contain sensitive information, so protect these logs. Retain the
original image separately, preferably read-only: a checksum and inspection output
are not an image archive, and recording does not lock a mutable image against changes.

### Preparation and trust

Python config import executes trusted code, including during validate/render/dry-run.
Keep import-time job generation pure. Define a module-level `prepare()` to write
resolved generated inputs: it runs only for real stage/run/sbatch, before sync.
Previews and frozen-plan submission skip it. Do not alter job selection inside the hook.

### Staging privacy and required inputs

Staging uses explicit rsync rules, **not `.gitignore`**. By default, private
`remote_launcher_config*.py` files, non-example `.slurm/*.py` configs, `.env` and
`.env.*` files are excluded. Shareable `*.example.py` configs and `.env.example`
remain eligible. Caches, virtualenvs, Git history, logs and outputs are also excluded.

Other secrets and arbitrarily named private configs need explicit
`EXTRA_RSYNC_EXCLUDES`, for example `["/credentials.json", "/private_config.py"]`.
Do not put credentials into shareable templates. Frozen plans and tracking contain
resolved environment values and SSH/path context; treat run bundles as private too.

Application scripts (including `slurm/*.sbatch`), datasets and model files are not
excluded merely because they are Git-ignored. Declare required inputs with `requires`
and inspect staging rules. Keep large shared datasets/checkpoints outside the code
tree or explicitly exclude them; reference their remote paths in the experiment.

### Fixed versus per-run

Per-run creates a separate code directory for each run, not a read-only snapshot.
Jobs within one run share that directory; give them distinct output paths and avoid
mutating shared inputs. Models, datasets and caches can stay shared outside it.
Fixed mode rsyncs into a mutable directory; queued or running jobs may see restaged
code, and stale files are not automatically deleted. Neither a Git hash nor a saved
plan makes that tree immutable. Use fixed mode deliberately for iteration, not as
an isolation guarantee.

## Reproducible experiment protocol

A frozen plan preserves resolved launch settings and scripts, not every input needed
to recreate a scientific result. Script hashes detect modified script snapshots;
they are not source-tree, dataset or output checksums. Runtime Singularity image
checksums are separate evidence in job logs, not captured image contents.

For experiments colleagues should reproduce:

1. Use `WORKSPACE_MODE = "per-run"` and `REQUIRE_CLEAN_GIT = True`. Preserve the
   exact source revision and resolved scientific configuration. Do not edit while
   staging: provenance capture and rsync are not an atomic source snapshot.
2. Preserve generated or ignored inputs separately. Clean Git does not mean every
   staged file is tracked; dirty provenance records filenames and a diff summary,
   not a recoverable patch. Preserved symlinks can target mutable external files.
3. Pin application dependencies or retain the container image with its checksum.
   Generated Singularity jobs log image identity at runtime; handwritten scripts
   must opt in as above. Neither those logs nor a saved virtualenv/image path preserve
   the environment's contents. The launcher's `uv.lock` does not define the
   experiment's compute-node environment.
4. Record dataset/checkpoint versions and content hashes. Preflight establishes
   existence or matching paths, not identity or preprocessing lineage.
5. Set seeds and determinism controls in the experiment. Record actual software,
   drivers and hardware where relevant, plus expected metrics and tolerances.
6. Check staged inputs with explicit preflight, then submit. Retain `plan.json`,
   script snapshots, `jobs.json`, source, logs, metrics and artifact hashes.
7. Have a colleague stage a new run from those preserved inputs and compare results.
   A saved run is an inspection/submission record, not a cross-cluster replay format.

Use `<command> --help` for current options. Only the current interface and on-disk
formats are supported; no migration aliases or old-format readers are maintained.

## Development

Runtime dependencies contain only Rich. Ruff and Vulture belong to the development
dependency group:

```bash
uv sync --locked --group dev
uv run python -m unittest discover -s tests
uv run ruff check .
uv run vulture launcher --min-confidence 100
uv build
git diff --check
```

Regression matrices reuse local SSH/scheduler fixtures; Bash and rsync execute locally.
No tests submit to a live cluster. Rsync-dependent cases skip if it is unavailable.
