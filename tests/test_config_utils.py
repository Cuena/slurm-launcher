"""Tests for launcher configuration normalization."""

from __future__ import annotations

import argparse
from types import ModuleType
from unittest import TestCase

from launcher.config_utils import configured_run_only


class TestExplicitSelection(TestCase):
    def test_selection_requires_intent_and_respects_precedence(self) -> None:
        config = ModuleType("test_config")
        for run_jobs in (None, [], [" ", ""]):
            config.RUN_JOBS = run_jobs
            with self.subTest(run_jobs=run_jobs), self.assertRaises(ValueError):
                configured_run_only(config, argparse.Namespace())
        config.RUN_JOBS = ["train"]
        self.assertEqual(configured_run_only(config, argparse.Namespace()), ["train"])
        self.assertEqual(
            configured_run_only(config, argparse.Namespace(only=["eval"])), ["eval"]
        )
        self.assertIsNone(
            configured_run_only(config, argparse.Namespace(all_jobs=True))
        )
        with self.assertRaises(ValueError):
            configured_run_only(
                config, argparse.Namespace(all_jobs=True, only=["eval"])
            )
