from __future__ import annotations

import shlex
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from launcher.config_utils import build_settings, load_config
from launcher.core import RemotePaths, sync_project
from launcher.init_wizard import (
    _infer_project_name,
    _infer_project_name_from_pyproject,
    _normalize_project_name,
    init_config,
)


TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent
    / "launcher"
    / "templates"
    / "config.py.template"
)


class NormalizeProjectNameTests(unittest.TestCase):
    def test_spaces_replaced(self) -> None:
        self.assertEqual(_normalize_project_name("my project"), "my_project")

    def test_special_chars_stripped(self) -> None:
        self.assertEqual(_normalize_project_name("my@project!"), "my_project_")

    def test_empty_falls_back(self) -> None:
        self.assertEqual(_normalize_project_name(""), "project")


class InferProjectNameTests(unittest.TestCase):
    def test_infers_from_directory_name(self) -> None:
        with tempfile.TemporaryDirectory(suffix="_test-proj") as tmpdir:
            name = _infer_project_name(Path(tmpdir))
        self.assertIn("test-proj", name)

    def test_infers_from_pyproject_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pyproject = Path(tmpdir) / "pyproject.toml"
            pyproject.write_text(
                '[project]\nname = "my-cool-project"\nversion = "1.0"\n',
                encoding="utf-8",
            )
            name = _infer_project_name(Path(tmpdir))
        self.assertEqual(name, "my-cool-project")



class InferProjectNameFromPyprojectTests(unittest.TestCase):
    def test_parses_name(self) -> None:
        self.assertEqual(
            _infer_project_name_from_pyproject('[project]\nname = "foo"\n'),
            "foo",
        )

    def test_returns_none_without_project_section(self) -> None:
        self.assertIsNone(
            _infer_project_name_from_pyproject('[build-system]\nrequires = ["uv"]\n')
        )



class InitConfigTests(unittest.TestCase):
    def test_wizard_login_is_used_for_staging_unless_overridden(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cwd = Path(tmpdir)
            dest = cwd / ".slurm" / "remote_launcher_config.mn5.py"
            with patch(
                "launcher.init_wizard.console.input",
                side_effect=[
                    "my-project", "alice@chosen-cluster", "account", "", "", "", ""
                ],
            ):
                created, answers = init_config(
                    cwd=cwd,
                    template_path=TEMPLATE_PATH,
                    dest_path=dest,
                    force=False,
                    interactive=True,
                )
            self.assertIsNotNone(answers)
            settings = build_settings(load_config(created), created)
            paths = RemotePaths(
                "test-run", "/work/project", "/logs/project", "/logs/slurm"
            )
            for configured_settings, expected_login in (
                (settings, "alice@chosen-cluster"),
                (
                    replace(settings, rsync_login="alice@dedicated-transfer"),
                    "alice@dedicated-transfer",
                ),
            ):
                with self.subTest(login=expected_login):
                    commands = sync_project(configured_settings, paths, True, quiet=True)
                    rsync = next(
                        shlex.split(cmd) for cmd in commands if cmd.startswith("rsync ")
                    )
                    self.assertEqual(rsync[-1], f"{expected_login}:/work/project/")

    @unittest.skipUnless(shutil.which("git"), "git is required")
    def test_init_gitignore_protects_secrets_but_keeps_public_examples(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cwd = Path(tmpdir)
            subprocess.run(["git", "init", "--quiet", str(cwd)], check=True)
            init_config(
                cwd=cwd,
                template_path=TEMPLATE_PATH,
                dest_path=cwd / ".slurm" / "remote_launcher_config.mn5.py",
                force=False,
                interactive=False,
            )
            for path, ignored in (
                (".slurm/remote_launcher_config.mn5.py", True),
                (".slurm/remote_launcher_config.mn5.example.py", False),
                (".env", True),
                (".env.production", True),
                ("service/.env.local", True),
                (".env.example.local", True),
                (".env.example", False),
                ("service/.env.example", False),
                ("slurm_output/run/jobs.json", True),
                ("pkg/__pycache__/module.pyc", True),
                ("data/generated.npy", False),
            ):
                with self.subTest(path=path):
                    result = subprocess.run(
                        ["git", "check-ignore", "--no-index", "--quiet", path],
                        cwd=cwd,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0 if ignored else 1)


    def test_raises_on_existing_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cwd = Path(tmpdir)
            dest = cwd / ".slurm" / "remote_launcher_config.mn5.py"
            dest.parent.mkdir(parents=True)
            dest.write_text("existing", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                init_config(
                    cwd=cwd,
                    template_path=TEMPLATE_PATH,
                    dest_path=dest,
                    force=False,
                    interactive=False,
                )


    def test_raises_on_missing_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cwd = Path(tmpdir)
            dest = cwd / ".slurm" / "remote_launcher_config.mn5.py"

            with self.assertRaises(FileNotFoundError):
                init_config(
                    cwd=cwd,
                    template_path=Path("/nonexistent/template.py"),
                    dest_path=dest,
                    force=False,
                    interactive=False,
                )


if __name__ == "__main__":
    unittest.main()
