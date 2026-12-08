"""Shareable MN5 CPU demo; replace account, SSH hosts, and absolute remote paths.

The default train job needs only python3's stdlib and writes real model.json and
metrics.json under outputs/demo. Its metrics include held-out evaluation; no
separate evaluation job or automatic job dependency is implied.

After completion, download and evaluate the saved model explicitly:
    slurm-launcher artifacts download --run RUN_ID --only train --output-dir downloaded
    python3 examples/demo_eval.py --model downloaded/train/JOB_ID/outputs/demo/model.json
Replace RUN_ID and JOB_ID with the actual tracked IDs.

GPU, container, and distributed training need project-owned workloads and site
resources; this runnable example deliberately does not request them.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
LOCAL_ROOT = CONFIG_DIR.parent

CLUSTER_LOGIN = "your_user@alogin1.bsc.es"
RSYNC_LOGIN: str | None = None  # Or "your_user@transfer1.bsc.es" if required.
SSH_CONFIG_FILE: str | None = None
SSH_OPTIONS: list[str] = []
WORKSPACE_MODE = "per-run"  # per-run | fixed
REMOTE_WORKSPACE_BASE = "/absolute/path/on/cluster/slurm-launcher/work"
REMOTE_WORKSPACE_DIR: str | None = None
REMOTE_LOG_BASE_PATH = "/absolute/path/on/cluster/slurm-launcher/logs"
REMOTE_SLURM_DASHBOARD_LOG_ARCHIVE_DIR: str | None = None
REMOTE_SLURM_DASHBOARD_LOG_VIEW_DIR: str | None = None

PROJECT_NAME = "slurm-launcher"
ARTIFACT_PATHS = ["outputs/demo"]

RUNTIME_MODE = "native"  # native | venv | singularity
VENV_PYTHON_EXECUTABLE: str | None = None
SINGULARITY_IMAGE_PATH: str | None = None
SINGULARITY_EXEC_FLAGS: list[str] = []

MN5_ACCOUNT = "your_mn5_account"


DEFAULT_ENV = {
    "PYTHONUNBUFFERED": "1",
}
DEFAULT_SBATCH = {
    "account": MN5_ACCOUNT,
    "qos": "gp_debug",
    "time": "00-00:05:00",
    "ntasks": 1,
    "cpus-per-task": 1,
}
EXTRA_RSYNC_EXCLUDES = [".git/", ".venv/", "slurm_output/"]
EXTRA_RSYNC_ARGS: list[str] = []

RUN_JOBS: list[str] = ["train"]

JOBS = [
    {
        "name": "train",
        "command": "python3 examples/demo_train.py --output-dir outputs/demo",
        "artifacts": ["outputs/demo"],
        "requires": ["examples/demo_train.py"],
        "sbatch": {"job-name": "mn5_demo_train"},
    },
]
