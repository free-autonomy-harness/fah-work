#!/usr/bin/env python3
"""work-audit8b: output writes must not follow attacker-controlled symlinks.

out/ (artifact dir) is mounted into the untrusted Hermes container. Before the
fix, subagent_monitor wrote statistics/usage via a predictable ``<name>.tmp``
(Path.write_text follows a symlink planted there), and coding_worktree wrote
the patch artifact via ``Path.write_text`` (follows a symlink planted at the
final path, e.g. ``patch-subagent-<id>.patch``).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import coding_worktree  # noqa: E402
from scripts.subagent_monitor import SubagentMonitor  # noqa: E402


class MonitorWritesNoFollowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.workspace = self.root / "workspace"
        self.out = self.root / "out"
        self.workspace.mkdir()
        self.out.mkdir()
        self.victim = self.root / "victim.txt"
        self.victim.write_text("ORIGINAL\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_stats_tmp_symlink_is_not_followed(self) -> None:
        os.symlink(self.victim, self.out / "subagents.tmp")
        SubagentMonitor(
            workspace=self.workspace,
            api_key="k" * 12,
            models=["m/one"],
            stats_file=self.out / "subagents.json",
        )
        self.assertEqual(self.victim.read_text(encoding="utf-8"), "ORIGINAL\n")
        stats = self.out / "subagents.json"
        self.assertFalse(stats.is_symlink())
        self.assertEqual(json.loads(stats.read_text(encoding="utf-8"))["calls"], 0)

    def test_usage_tmp_symlink_is_not_followed(self) -> None:
        os.symlink(self.victim, self.out / "usage-subagent-m-one.tmp")
        monitor = SubagentMonitor(
            workspace=self.workspace,
            api_key="k" * 12,
            models=["m/one"],
            stats_file=self.out / "subagents.json",
            usage_dir=self.out,
        )
        monitor._record_usage("m/one", {"prompt_tokens": 3, "completion_tokens": 4})
        self.assertEqual(self.victim.read_text(encoding="utf-8"), "ORIGINAL\n")
        usage = self.out / "usage-subagent-m-one.json"
        self.assertFalse(usage.is_symlink())
        body = json.loads(usage.read_text(encoding="utf-8"))
        self.assertEqual(body["input_tokens"], 3)
        self.assertEqual(body["output_tokens"], 4)

    def test_existing_output_file_still_overwritten_atomically(self) -> None:
        monitor = SubagentMonitor(
            workspace=self.workspace,
            api_key="k" * 12,
            models=["m/one"],
            stats_file=self.out / "subagents.json",
            usage_dir=self.out,
        )
        monitor._record_usage("m/one", {"prompt_tokens": 1})
        monitor._record_usage("m/one", {"prompt_tokens": 2})
        usage = self.out / "usage-subagent-m-one.json"
        body = json.loads(usage.read_text(encoding="utf-8"))
        self.assertEqual(body["api_calls"], 2)
        self.assertEqual(body["input_tokens"], 3)
        self.assertEqual(list(self.out.glob(".*.tmp-*")), [])


class CollectPatchNoFollowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        subprocess.run(["git", "-C", str(self.base), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(self.base), "config", "user.name", "t"], check=True)
        subprocess.run(["git", "-C", str(self.base), "config", "user.email", "t@t"], check=True)
        (self.base / "a.txt").write_text("x\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.base), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(self.base), "commit", "-qm", "i"], check=True)
        self.sha = subprocess.run(
            ["git", "-C", str(self.base), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.victim = self.root / "victim.txt"
        self.victim.write_text("ORIGINAL\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _worktree(self) -> Path:
        wt = coding_worktree.create_worktree(
            self.base, self.sha, self.root / "wt", f"coding-{self.id().split('.')[-1]}"
        )
        (wt / "new.txt").write_text("hello\n", encoding="utf-8")
        return wt

    def test_patch_final_symlink_is_not_followed(self) -> None:
        wt = self._worktree()
        try:
            out = self.root / "patch.diff"
            os.symlink(self.victim, out)
            _, files = coding_worktree.collect_patch(wt, out)
            self.assertEqual(files, ["new.txt"])
            self.assertEqual(self.victim.read_text(encoding="utf-8"), "ORIGINAL\n")
            self.assertFalse(out.is_symlink())
            self.assertIn("+hello", out.read_text(encoding="utf-8"))
        finally:
            coding_worktree.remove_worktree(self.base, wt)

    def test_patch_dir_symlink_parent_not_followed(self) -> None:
        wt = self._worktree()
        try:
            target_dir = self.root / "elsewhere"
            target_dir.mkdir()
            linked_dir = self.root / "out"
            os.symlink(target_dir, linked_dir)
            with self.assertRaises(OSError):
                coding_worktree.collect_patch(wt, linked_dir / "patch.diff")
            self.assertEqual(list(target_dir.iterdir()), [])
        finally:
            coding_worktree.remove_worktree(self.base, wt)


if __name__ == "__main__":
    unittest.main()
