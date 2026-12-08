from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("rsync"), "rsync is required")
class StagingOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        # Execute the remote commands locally; rsync itself remains real.
        ssh = self.bin / "ssh"
        ssh.write_text(
            '#!/bin/sh\n[ "$1" = "local-smoke" ] || exit 99\n'
            'shift\nexec /bin/sh -c "$*"\n',
            encoding="utf-8",
        )
        ssh.chmod(0o755)
        self.environment = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}",
        }
        self.config = self.project / ".slurm" / "remote_launcher_config.local.py"
        self.config.parent.mkdir()
        self.config.write_text(
            f"LOCAL_ROOT = {str(self.project)!r}\n"
            "CLUSTER_LOGIN = 'local-smoke'\n"
            f"REMOTE_WORKSPACE_BASE = {str(self.root / 'remote-work')!r}\n"
            f"REMOTE_LOG_BASE_PATH = {str(self.root / 'remote-logs')!r}\n"
            "RUNTIME_MODE = 'native'\n"
            "RUN_JOBS = ['train']\n"
            "JOBS = [{'name': 'train', 'command': 'true'}]\n",
            encoding="utf-8",
        )
        (self.project / "input.dat").write_bytes(b"staged input\n")

    def stage(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "launcher",
                "stage",
                "--config",
                str(self.config),
                "--json",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=self.environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_success_keeps_progress_out_of_json_stdout(self) -> None:
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(
            (Path(payload["remote_workdir"]) / "input.dat").read_bytes(),
            b"staged input\n",
        )

    def test_staging_excludes_private_material_without_dropping_project_inputs(self) -> None:
        private_files = (
            ".env",
            ".env.local",
            ".env.production",
            ".env.example.local",
            "service/.env",
            "service/.env.production",
            ".slurm/private.py",
            "remote_launcher_config.py",
            "examples/remote_launcher_config.mn5.py",
        )
        public_files = (
            ".env.example",
            "service/.env.example",
            ".slurm/remote_launcher_config.mn5.example.py",
            ".slurm/team.example.py",
            "remote_launcher_config.example.py",
            "examples/remote_launcher_config.mn5.example.py",
            "examples/application.py",
            "scripts/train.py",
            "slurm/shared_train.sbatch",
            "data/generated.npy",
            "models/base.pt",
            "models/base.pth",
        )
        for name in (*private_files, *public_files):
            path = self.project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"contents of {name}\n", encoding="utf-8")
        # Generated or untracked application inputs may still be required remotely.
        (self.project / ".gitignore").write_text(
            "data/\nmodels/\nexamples/\n.env*\n", encoding="utf-8"
        )

        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stderr)
        destination = Path(json.loads(result.stdout)["remote_workdir"])
        for name in (*private_files, str(self.config.relative_to(self.project))):
            with self.subTest(private=name):
                self.assertFalse((destination / name).exists())
        for name in public_files:
            with self.subTest(public=name):
                self.assertEqual(
                    (destination / name).read_bytes(),
                    (self.project / name).read_bytes(),
                )

    def test_project_exclusions_can_omit_public_examples(self) -> None:
        (self.project / ".env.example").write_text("TOKEN=example\n", encoding="utf-8")
        (self.project / ".slurm" / "team.example.py").write_text(
            "# public example\n", encoding="utf-8"
        )
        with self.config.open("a", encoding="utf-8") as config:
            config.write(
                "EXTRA_RSYNC_EXCLUDES = ['.env.example', '/.slurm/*.example.py']\n"
            )
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stderr)
        destination = Path(json.loads(result.stdout)["remote_workdir"])
        self.assertFalse((destination / ".env.example").exists())
        self.assertFalse((destination / ".slurm" / "team.example.py").exists())
        self.assertTrue((destination / "input.dat").exists())

    def test_raw_sbatch_stages_and_sources_helper_without_local_image_tools(self) -> None:
        trap_marker = self.root / "unexpected-local-image-probe"
        for name in ("singularity", "sha256sum"):
            trap = self.bin / name
            trap.write_text(
                f"#!/bin/sh\nprintf invoked > '{trap_marker}'\nexit 96\n",
                encoding="utf-8",
            )
            trap.chmod(0o755)
        first = self.project / "first image.sif"
        second = self.project / "second.sif"
        first.write_bytes(b"first staged image\n")
        second.write_bytes(b"second staged image\n")
        digest = hashlib.sha256(second.read_bytes()).hexdigest()
        raw = self.project / "manual.sbatch"
        raw_bytes = (
            "#!/bin/bash\n#SBATCH --job-name=manual\n#SBATCH --time=00:03:00\n"
            "set -euo pipefail\n"
            'export PATH="$IMAGE_MODULE_BIN:$PATH"\n'
            'source "$SLURM_SUBMIT_DIR/.slurm_run/record_image.sh"\n'
            'record_image "$SLURM_SUBMIT_DIR/first image.sif" || exit $?\n'
            f'record_image "$SLURM_SUBMIT_DIR/second.sif" {digest} || exit $?\n'
            'printf completed > "$SLURM_SUBMIT_DIR/application-result"\n'
        ).encode()
        raw.write_bytes(raw_bytes)
        with self.config.open("a", encoding="utf-8") as config:
            config.write(
                "RUNTIME_MODE = 'singularity'\n"
                "SINGULARITY_IMAGE_PATH = '/cluster-only/not-present-locally.sif'\n"
                "JOBS = [{'name': 'train', 'sbatch_file': 'manual.sbatch'}]\n"
            )
        result = self.stage()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(trap_marker.exists())
        destination = Path(json.loads(result.stdout)["remote_workdir"])
        helper = destination / ".slurm_run/record_image.sh"
        packaged = Path(__file__).resolve().parents[1] / "launcher/templates/record_image.sh"
        self.assertEqual(helper.read_bytes(), packaged.read_bytes())
        self.assertEqual((destination / "manual.sbatch").read_bytes(), raw_bytes)

        module_bin = self.root / "loaded-module"
        module_bin.mkdir()
        singularity = module_bin / "singularity"
        singularity.write_text(
            "#!/bin/bash\n"
            'case "$1" in\n'
            '  --version) printf "singularity fixture\\n" ;;\n'
            '  inspect) [[ $2 == -d && $3 == -- && -f $4 ]] || exit 98; printf "Bootstrap: fixture\\n" ;;\n'
            '  *) exit 99 ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        singularity.chmod(0o755)
        execution = subprocess.run(
            ["bash", str(destination / "manual.sbatch")], cwd=destination,
            env={**os.environ, "SLURM_SUBMIT_DIR": str(destination), "IMAGE_MODULE_BIN": str(module_bin)},
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(execution.returncode, 0, execution.stderr)
        self.assertIn(hashlib.sha256(first.read_bytes()).hexdigest(), execution.stdout)
        self.assertIn(digest, execution.stdout)
        self.assertEqual(execution.stdout.count("Bootstrap: fixture"), 2)
        self.assertEqual((destination / "application-result").read_text(), "completed")
        self.assertFalse(trap_marker.exists())

    def test_failure_preserves_json_and_rsync_diagnostics(self) -> None:
        with self.config.open("a", encoding="utf-8") as config:
            config.write("EXTRA_RSYNC_ARGS = ['--slurm-launcher-invalid-option']\n")
        result = self.stage()
        self.assertEqual(result.returncode, 1)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("--slurm-launcher-invalid-option", result.stderr)
        self.assertEqual(
            json.loads(Path(payload["tracking_file"]).read_text())["stage_state"],
            "staging",
        )


if __name__ == "__main__":
    unittest.main()
