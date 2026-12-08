from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


class TrackingError(Exception):
    """Raised when a tracking file cannot be read or has invalid structure."""


@dataclass(frozen=True)
class JobRecord:
    """Single job entry inside a tracking payload."""

    job_name: str
    job_id: str
    stdout: str | None = None
    stderr: str | None = None
    sbatch_command: str | None = None
    remote_sbatch: str | None = None
    submitted_at: str | None = None
    launcher: dict[str, object] | None = None
    artifacts: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    state: str | None = None
    array_spec: str | None = None


@dataclass(frozen=True)
class TrackingPayload:
    """Parsed and validated tracking file (jobs.json)."""

    source_path: Path
    created_at: str | None
    cluster_login: str
    ssh_config_file: str | None
    ssh_options: list[str]
    run_id: str
    remote_workdir: str | None
    remote_logdir: str | None
    remote_slurm_output_dir: str | None
    remote_slurm_dashboard_log_archive_dir: str | None
    remote_slurm_dashboard_log_view_dir: str | None
    artifact_paths: list[str]
    sync_symlinks: str | None
    rsync_login: str = ""
    jobs: list[JobRecord] = field(default_factory=list)

    def filter_jobs(
        self,
        *,
        names: set[str] | None = None,
        ids: set[str] | None = None,
    ) -> list[JobRecord]:
        if not names and not ids:
            return list(self.jobs)
        return [
            job
            for job in self.jobs
            if (names and job.job_name in names) or (ids and job.job_id in ids)
        ]


def resolve_tracking_file(path_arg: str | None) -> Path:
    """Resolve a current run without importing config or loading its frozen plan."""
    if path_arg and path_arg != "latest":
        candidate = Path(path_arg).expanduser()
        if candidate.is_dir():
            candidate /= "jobs.json"
        elif len(candidate.parts) == 1 and candidate.suffix != ".json":
            candidate = Path("slurm_output") / candidate / "jobs.json"
    else:
        pointer_path = Path("slurm_output/latest_run.json")
        try:
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise TrackingError(
                f"Cannot read latest run pointer {pointer_path}: {exc}. "
                "Stage a run or pass --run ID or PATH."
            ) from exc
        target = pointer.get("tracking_file") if isinstance(pointer, dict) else None
        if (
            not isinstance(target, str)
            or "\x00" in target
            or len(Path(target).parts) != 2
            or Path(target).is_absolute()
            or Path(target).parts[0] in {".", ".."}
            or Path(target).name != "jobs.json"
        ):
            raise TrackingError(
                f"Invalid latest run pointer {pointer_path}: expected "
                "'tracking_file' naming <run-directory>/jobs.json."
            )
        candidate = pointer_path.parent / target
        try:
            contained = candidate.resolve().is_relative_to(pointer_path.parent.resolve())
        except (OSError, RuntimeError) as exc:
            raise TrackingError(
                f"Cannot resolve latest run pointer {pointer_path}: {exc}"
            ) from exc
        if not contained:
            raise TrackingError(
                f"Invalid latest run pointer {pointer_path}: target escapes slurm_output."
            )
    load_tracking_payload(candidate)
    return candidate


def resolve_run_directory(path_arg: str | None) -> Path:
    return resolve_tracking_file(path_arg).parent


def atomic_write(path: Path, content: str) -> None:
    """Replace one local state file without exposing a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write(path, json.dumps(payload, indent=2) + "\n")


def _str_or_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _str_list(value: object, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in value
    ):
        raise TrackingError(f"Invalid '{field_name}' field: expected a list of strings.")
    return [item for item in value if item.strip()]


def _parse_job_record(raw: object) -> JobRecord | None:
    if not isinstance(raw, dict):
        return None
    job_name = str(raw.get("job_name", "") or "")
    job_id = str(raw.get("job_id", "") or "")
    if not job_name and not job_id:
        return None
    launcher_raw = raw.get("launcher")
    launcher = launcher_raw if isinstance(launcher_raw, dict) else None
    return JobRecord(
        job_name=job_name,
        job_id=job_id,
        stdout=_str_or_none(raw.get("stdout")),
        stderr=_str_or_none(raw.get("stderr")),
        sbatch_command=_str_or_none(raw.get("sbatch_command")),
        remote_sbatch=_str_or_none(raw.get("remote_sbatch")),
        submitted_at=_str_or_none(raw.get("submitted_at")),
        launcher=launcher,
        artifacts=_str_list(raw.get("artifacts"), "artifacts"),
        requires=_str_list(raw.get("requires"), "requires"),
        state=_str_or_none(raw.get("state")),
        array_spec=_str_or_none(raw.get("array_spec")),
    )


def load_tracking_payload(path: Path) -> TrackingPayload:
    """Read and validate a jobs.json tracking file into typed structures.

    Raises TrackingError on I/O or structural problems.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TrackingError(f"Cannot read tracking file {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise TrackingError(f"Invalid tracking file format: {path}")
    if "job_folder" in raw:
        raise TrackingError(
            f"Unsupported tracking file {path}: obsolete 'job_folder' field. "
            "Stage a new run with this launcher."
        )

    run_id = raw.get("run_id")
    if (
        not isinstance(run_id, str)
        or not run_id.strip()
        or Path(run_id).name != run_id
        or run_id in {".", ".."}
    ):
        raise TrackingError(
            f"Unsupported or incomplete tracking file {path}: missing or invalid "
            "'run_id'. Stage a new run with this launcher."
        )

    cluster_login = _str_or_none(raw.get("cluster_login")) or ""

    raw_jobs = raw.get("jobs", [])
    if not isinstance(raw_jobs, list):
        raise TrackingError(f"Invalid 'jobs' field in tracking file: {path}")

    jobs = [rec for item in raw_jobs if (rec := _parse_job_record(item)) is not None]

    return TrackingPayload(
        source_path=path,
        created_at=_str_or_none(raw.get("created_at")),
        cluster_login=cluster_login,
        ssh_config_file=_str_or_none(raw.get("ssh_config_file")),
        ssh_options=_str_list(raw.get("ssh_options"), "ssh_options"),
        run_id=run_id,
        remote_workdir=_str_or_none(raw.get("remote_workdir")),
        remote_logdir=_str_or_none(raw.get("remote_logdir")),
        remote_slurm_output_dir=_str_or_none(raw.get("remote_slurm_output_dir")),
        remote_slurm_dashboard_log_archive_dir=_str_or_none(
            raw.get("remote_slurm_dashboard_log_archive_dir")
        ),
        remote_slurm_dashboard_log_view_dir=_str_or_none(
            raw.get("remote_slurm_dashboard_log_view_dir")
        ),
        artifact_paths=_str_list(raw.get("artifact_paths"), "artifact_paths"),
        sync_symlinks=_str_or_none(raw.get("sync_symlinks")),
        rsync_login=_str_or_none(raw.get("rsync_login")) or cluster_login,
        jobs=jobs,
    )


def all_tracking_files() -> list[Path]:
    """Return per-run tracking files for explicit launcher metadata discovery."""
    return sorted(
        Path("slurm_output").glob("*/jobs.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
