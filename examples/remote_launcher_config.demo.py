"""CPU-only, stdlib-only numerical demonstration; replace cluster placeholders.

Render: slurm-launcher render --config examples/remote_launcher_config.demo.py --json
Run locally: python3 examples/demo_train.py --output-dir outputs/demo
The train job writes outputs/demo/model.json and metrics.json, including held-out
evaluation. After completion:
    slurm-launcher artifacts download --run RUN_ID --only train --output-dir downloaded
    python3 examples/demo_eval.py --model downloaded/train/JOB_ID/outputs/demo/model.json
Replace RUN_ID and JOB_ID with the actual tracked IDs. Evaluation is local and
separate; jobs have no automatic ordering or dependencies.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
LOCAL_ROOT = CONFIG_DIR.parent

CLUSTER_LOGIN = "your_user@mn5.bsc.es"
RSYNC_LOGIN: str | None = None  # Set a separate transfer host only if required.
WORKSPACE_MODE = "per-run"  # per-run | fixed
REMOTE_WORKSPACE_BASE = "/absolute/path/on/cluster/slurm-launcher-demo/work"
REMOTE_WORKSPACE_DIR: str | None = None
REMOTE_LOG_BASE_PATH = "/absolute/path/on/cluster/slurm-launcher-demo/logs"
REMOTE_SLURM_DASHBOARD_LOG_ARCHIVE_DIR: str | None = None
REMOTE_SLURM_DASHBOARD_LOG_VIEW_DIR: str | None = None

PROJECT_NAME = "slurm-launcher-demo"
ARTIFACT_PATHS: list[str] = ["outputs/demo"]
SYNC_SYMLINKS: str | None = "preserve"

RUNTIME_MODE = "native"  # native | venv | singularity
VENV_PYTHON_EXECUTABLE: str | None = None
SINGULARITY_IMAGE_PATH: str | None = None
SINGULARITY_EXEC_FLAGS: list[str] = []

DEFAULT_ENV = {
    "PYTHONUNBUFFERED": "1",
}
DEFAULT_SBATCH = {
    "account": "your_mn5_account",
    "qos": "gp_debug",
    "time": "00-00:05:00",
    "ntasks": 1,
    "cpus-per-task": 1,
}

EXTRA_RSYNC_EXCLUDES = [".git/", "slurm_output/", ".venv/"]
EXTRA_RSYNC_ARGS: list[str] = []

RUN_JOBS: list[str] = ["train"]

JOBS = [
    {
        "name": "train",
        "command": "python3 examples/demo_train.py --output-dir outputs/demo",
        "artifacts": ["outputs/demo"],
        "requires": ["examples/demo_train.py"],
    },
]
