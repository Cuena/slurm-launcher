from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from launcher.core import JobSpec, RemotePaths, build_job_script
from tests.helpers import make_settings


HELPER = Path(__file__).resolve().parents[1] / "launcher/templates/record_image.sh"


class ImageProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.image = self.root / "image 'quoted.sif"
        self.image.write_bytes(b"small image fixture\x00\n")
        self.digest = hashlib.sha256(self.image.read_bytes()).hexdigest()
        self.staged = self.root / ".slurm_run/record_image.sh"
        self.staged.parent.mkdir()
        shutil.copyfile(HELPER, self.staged)
        self.bin = self.root / "module-bin"
        self.bin.mkdir()
        self.calls = self.root / "singularity-calls.jsonl"
        self.workload = self.root / "workload"
        singularity = self.bin / "singularity"
        singularity.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['IMAGE_CALLS'], 'a') as output:\n"
            "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if sys.argv[1:] == ['--version']:\n"
            "    print('singularity version fixture')\n"
            "    sys.exit(int(os.environ.get('VERSION_STATUS', '0')))\n"
            "if sys.argv[1:4] == ['inspect', '-d', '--']:\n"
            "    status = int(os.environ.get('INSPECT_STATUS', '0'))\n"
            "    print('definition unavailable' if status else 'Bootstrap: fixture', file=sys.stderr if status else sys.stdout)\n"
            "    sys.exit(status)\n"
            "if sys.argv[1] == 'exec':\n"
            "    os.execvp(sys.argv[3], sys.argv[3:])\n"
            "sys.exit(98)\n",
            encoding="utf-8",
        )
        singularity.chmod(0o755)
        self.environment = {**os.environ, "IMAGE_CALLS": str(self.calls)}
        self.environment.pop("BASH_ENV", None)
        self.environment["PATH"] = f"{self.bin}{os.pathsep}{self.environment.get('PATH', '')}"

    def run_shell(self, script: str, *args: str, **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-s", "--", *args], input=script, text=True,
            capture_output=True, cwd=self.root, env=self.environment, **kwargs,
        )

    def record(self, *args: str, **kwargs) -> subprocess.CompletedProcess[str]:
        return self.run_shell(
            f"set -euo pipefail\nsource {shlex.quote(str(self.staged))}\n"
            'record_image "$@" || exit $?\n'
            f"printf ran > {shlex.quote(str(self.workload))}\n",
            *args, **kwargs,
        )

    def invocations(self) -> list[list[str]]:
        return [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def test_optional_and_case_insensitive_expected_digest(self) -> None:
        self.environment["SINGULARITY_IMAGE_SHA256"] = "not-an-ambient-pinning-api"
        for expected in ((), (self.digest,), (self.digest.upper(),)):
            with self.subTest(expected=expected):
                result = self.record(str(self.image), *expected)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(self.digest, result.stdout)
                self.assertIn(str(self.image), result.stdout)
                self.assertIn("singularity version fixture", result.stdout)
                self.assertIn("Bootstrap: fixture", result.stdout)
                self.assertEqual(self.workload.read_text(), "ran")
        self.assertEqual(self.invocations(), [["--version"], ["inspect", "-d", "--", str(self.image)]] * 3)

    def test_mutated_image_blocks_generated_workload_before_inspection(self) -> None:
        script = build_job_script(
            JobSpec(name="train", command=f"printf ran > {shlex.quote(str(self.workload))}"),
            make_settings(runtime_mode="singularity", singularity_image_path=str(self.image),
                          singularity_image_sha256=self.digest),
            RemotePaths("run", str(self.root), str(self.root / "logs"), str(self.root / "logs/output")),
        )
        self.image.write_bytes(b"changed after configuration\n")
        result = self.run_shell(script)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(hashlib.sha256(self.image.read_bytes()).hexdigest(), result.stdout)
        self.assertIn("mismatch", result.stderr.lower())
        self.assertFalse(self.workload.exists())
        self.assertEqual(self.invocations(), [])

    def test_invalid_arguments_and_images_block_workload(self) -> None:
        for args in (
            (), (str(self.image), "",), (str(self.image), "g" * 64),
            (str(self.image), "a" * 63), (str(self.image), self.digest, "extra"),
            (str(self.root / "missing.sif"),), (str(self.root),),
        ):
            with self.subTest(args=args):
                result = self.record(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("[slurm-launcher image] ERROR:", result.stderr)
                self.assertFalse(self.workload.exists())
                self.assertEqual(self.invocations(), [])

    def test_unreadable_image_blocks_workload(self) -> None:
        self.root.chmod(0o755)
        self.image.chmod(0)
        options = {}
        if os.geteuid() == 0:
            def unprivileged() -> None:
                os.setgid(65534)
                os.setuid(65534)
            options["preexec_fn"] = unprivileged
        result = self.record(str(self.image), **options)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("readable regular file", result.stderr)
        self.assertFalse(self.workload.exists())
        self.assertEqual(self.invocations(), [])

    def test_hash_failure_preserves_diagnostics_and_blocks_inspection(self) -> None:
        checksum = self.bin / "sha256sum"
        checksum.write_text("#!/bin/sh\nprintf 'hash read failed\\n' >&2\nexit 23\n")
        checksum.chmod(0o755)
        result = self.record(str(self.image))
        self.assertEqual(result.returncode, 23)
        self.assertIn("hash read failed", result.stderr)
        self.assertIn("exit 23", result.stderr)
        self.assertEqual(self.invocations(), [])
        self.assertFalse(self.workload.exists())

    def test_inspection_and_version_failures_are_nonfatal_under_errexit(self) -> None:
        self.environment.update(INSPECT_STATUS="17", VERSION_STATUS="19")
        result = self.run_shell(
            f"set -euo pipefail\nsource {shlex.quote(str(self.staged))}\n"
            'record_image "$1" "$2"\n'
            f"printf ran > {shlex.quote(str(self.workload))}\n",
            str(self.image), self.digest,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("definition unavailable", result.stderr)
        self.assertIn("WARNING:", result.stderr)
        self.assertIn("exit 17", result.stderr)
        self.assertIn("exit 19", result.stderr)
        self.assertEqual(self.workload.read_text(), "ran")
        self.assertEqual(len(self.invocations()), 2)

    def test_setup_exposes_singularity_before_provenance_and_workload(self) -> None:
        # Even if the developer has Singularity installed, the batch environment
        # starts with a failing command until the module-like setup prepends ours.
        unavailable = self.root / "before-module"
        unavailable.mkdir()
        trap = unavailable / "singularity"
        trap.write_text("#!/bin/sh\nprintf 'singularity before setup\\n' >&2\nexit 97\n")
        trap.chmod(0o755)
        self.environment["PATH"] = f"{unavailable}{os.pathsep}{os.environ.get('PATH', '')}"
        script = build_job_script(
            JobSpec(name="train", command=f"printf ran > {shlex.quote(str(self.workload))}",
                    setup=[f"export PATH={shlex.quote(str(self.bin))}:\"$PATH\""]),
            make_settings(runtime_mode="singularity", singularity_image_path=str(self.image)),
            RemotePaths("run", str(self.root), str(self.root / "logs"), str(self.root / "logs/output")),
        )
        result = self.run_shell(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("singularity before setup", result.stderr)
        self.assertEqual(self.workload.read_text(), "ran")
        self.assertEqual([call[0] for call in self.invocations()], ["--version", "inspect", "exec"])

    def test_sourced_helper_records_multiple_awkward_paths_without_shell_leaks(self) -> None:
        relative = "-second 'image\n.sif"
        second = self.root / relative
        second.write_bytes(b"second image")
        second_digest = hashlib.sha256(second.read_bytes()).hexdigest()
        result = self.run_shell(
            f"source {shlex.quote(str(self.staged))}\n"
            'image=caller; expected=caller; checksum=caller; actual=caller; status=caller\n'
            'before=$-\n'
            'record_image "$1" || exit $?\n'
            'record_image "$2" "$3" || exit $?\n'
            '[[ $before == "$-" && $image == caller && $expected == caller && $checksum == caller && $actual == caller && $status == caller ]] || exit 91\n'
            f"printf ran > {shlex.quote(str(self.workload))}\n",
            str(self.image), relative, second_digest,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.digest, result.stdout)
        self.assertIn(second_digest, result.stdout)
        self.assertIn(relative, result.stdout)
        self.assertEqual(self.invocations()[3], ["inspect", "-d", "--", relative])
        self.assertEqual(self.workload.read_text(), "ran")


if __name__ == "__main__":
    unittest.main()
