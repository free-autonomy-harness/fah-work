#!/usr/bin/env python3
"""Регрессии роли coding: изолированный worktree + patch artifact (P3.1)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from scripts.coding_worktree import (  # noqa: E402
    CodingError,
    changed_paths,
    collect_patch,
    create_worktree,
    is_inside,
    remove_worktree,
    resolve_worktree_root,
    tree_snapshot,
)
from scripts.subagent_coding import (  # noqa: E402
    coding_docker_command,
    run_coding_subagent,
)
from scripts.subagent_monitor import SubagentMonitor  # noqa: E402
from scripts.subagent_protocol import (  # noqa: E402
    SubagentRequest,
    SubagentResponse,
    validate_request,
    validate_response,
    write_request,
    read_response,
)


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=True,
    )


class CodingWorktreeTest(unittest.TestCase):
    """Базовые свойства worktree-обвязки."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        git(self.base, "init", "-q")
        git(self.base, "config", "user.name", "test")
        git(self.base, "config", "user.email", "test@local")
        (self.base / "README.md").write_text("base\n", encoding="utf-8")
        git(self.base, "add", "-A")
        git(self.base, "commit", "-qm", "base")
        self.sha = git(self.base, "rev-parse", "HEAD").stdout.strip()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_worktree_created_from_base_sha(self) -> None:
        worktree = create_worktree(self.base, self.sha, self.root / "wt", "coding-1")
        try:
            self.assertTrue((worktree / "README.md").is_file())
            self.assertEqual(
                git(worktree, "rev-parse", "HEAD").stdout.strip(), self.sha
            )
            listed = git(self.base, "worktree", "list").stdout
            self.assertIn(str(worktree), listed)
        finally:
            remove_worktree(self.base, worktree)
        self.assertFalse(worktree.exists())

    def test_worktree_requires_existing_base_sha(self) -> None:
        with self.assertRaises(CodingError):
            create_worktree(self.base, "0" * 40, self.root / "wt", "coding-bad")

    def test_worktree_root_must_be_outside_protected_paths(self) -> None:
        with self.assertRaises(CodingError):
            resolve_worktree_root(self.base / "inside", [self.base])
        root = resolve_worktree_root(self.root / "outside", [self.base])
        self.assertTrue(is_inside(root, self.root / "outside" / "x"))

    def test_collect_patch_produces_unified_diff(self) -> None:
        worktree = create_worktree(self.base, self.sha, self.root / "wt", "coding-2")
        try:
            (worktree / "app.py").write_text("print('hi')\n", encoding="utf-8")
            out = self.root / "patch.diff"
            _, files = collect_patch(worktree, out)
            self.assertEqual(files, ["app.py"])
            text = out.read_text(encoding="utf-8")
            self.assertIn("diff --git a/app.py b/app.py", text)
            self.assertIn("+print('hi')", text)
        finally:
            remove_worktree(self.base, worktree)

    def test_collect_patch_empty_is_error(self) -> None:
        worktree = create_worktree(self.base, self.sha, self.root / "wt", "coding-3")
        try:
            with self.assertRaises(CodingError):
                collect_patch(worktree, self.root / "patch.diff")
        finally:
            remove_worktree(self.base, worktree)

    def test_snapshot_detects_changes_outside(self) -> None:
        before = tree_snapshot([self.base])
        (self.base / "README.md").write_text("changed\n", encoding="utf-8")
        after = tree_snapshot([self.base])
        self.assertTrue(changed_paths(before, after))


class CodingSubagentTest(unittest.TestCase):
    """Роль coding: patch artifact собирается, основной workspace не тронут."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.workspace = self.root / "workspace"
        self.out = self.root / "out"
        self.base.mkdir()
        self.workspace.mkdir()
        self.out.mkdir()
        git(self.base, "init", "-q")
        git(self.base, "config", "user.name", "test")
        git(self.base, "config", "user.email", "test@local")
        (self.base / "README.md").write_text("base\n", encoding="utf-8")
        git(self.base, "add", "-A")
        git(self.base, "commit", "-qm", "base")
        self.sha = git(self.base, "rev-parse", "HEAD").stdout.strip()
        self.request = SubagentRequest.create("coding", "implement feature")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _runner(self, files: dict[str, str], outside: dict[Path, str] | None = None):
        def runner(worktree: Path, request: SubagentRequest, model: str, timeout: int):
            for name, content in files.items():
                path = worktree / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            for path, content in (outside or {}).items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            return 0, "done", ""

        return runner

    def test_patch_artifact_collected_and_applies(self) -> None:
        outcome = run_coding_subagent(
            base_repo=self.base,
            base_sha=self.sha,
            out_dir=self.out,
            request=self.request,
            run_agent=self._runner({"src/app.py": "print(1)\n"}),
            workspace=self.workspace,
            worktree_root=self.root / "wt",
            model="m/one",
        )
        self.assertEqual(outcome.status, "completed", outcome.error)
        self.assertEqual(outcome.files, ["src/app.py"])
        patch = Path(outcome.patch_path)
        self.assertTrue(patch.is_file())
        self.assertEqual(patch.name, f"patch-subagent-{self.request.id}.patch")
        check = subprocess.run(
            ["git", "-C", str(self.base), "apply", "--check", str(patch)],
            text=True,
            capture_output=True,
        )
        self.assertEqual(check.returncode, 0, check.stderr)

    def test_main_workspace_not_modified(self) -> None:
        before = tree_snapshot([self.workspace])
        outcome = run_coding_subagent(
            base_repo=self.base,
            base_sha=self.sha,
            out_dir=self.out,
            request=self.request,
            run_agent=self._runner({"src/app.py": "print(1)\n"}),
            workspace=self.workspace,
            worktree_root=self.root / "wt",
            model="m/one",
        )
        self.assertEqual(outcome.status, "completed", outcome.error)
        self.assertEqual(tree_snapshot([self.workspace]), before)
        self.assertEqual(list(self.workspace.iterdir()), [])

    def test_write_outside_worktree_fails_closed(self) -> None:
        outside_file = self.workspace / "hacked.txt"
        outcome = run_coding_subagent(
            base_repo=self.base,
            base_sha=self.sha,
            out_dir=self.out,
            request=self.request,
            run_agent=self._runner(
                {"src/app.py": "print(1)\n"},
                outside={outside_file: "pwned\n"},
            ),
            workspace=self.workspace,
            worktree_root=self.root / "wt",
            model="m/one",
        )
        self.assertEqual(outcome.status, "failed")
        self.assertIn("outside", (outcome.error or "").lower())
        # Fail-closed: patch-артефакт не остаётся в артефакте прогона.
        self.assertEqual(list(self.out.glob("patch-subagent-*.patch")), [])

    def test_write_inside_base_repo_fails_closed(self) -> None:
        outcome = run_coding_subagent(
            base_repo=self.base,
            base_sha=self.sha,
            out_dir=self.out,
            request=self.request,
            run_agent=self._runner(
                {"src/app.py": "print(1)\n"},
                outside={self.base / "README.md": "changed\n"},
            ),
            workspace=self.workspace,
            worktree_root=self.root / "wt",
            model="m/one",
        )
        self.assertEqual(outcome.status, "failed")
        self.assertIn("outside", (outcome.error or "").lower())
        self.assertEqual(list(self.out.glob("patch-subagent-*.patch")), [])

    def test_empty_changes_fail_closed(self) -> None:
        outcome = run_coding_subagent(
            base_repo=self.base,
            base_sha=self.sha,
            out_dir=self.out,
            request=self.request,
            run_agent=self._runner({}),
            workspace=self.workspace,
            worktree_root=self.root / "wt",
            model="m/one",
        )
        self.assertEqual(outcome.status, "failed")
        self.assertIn("empty patch", (outcome.error or ""))

    def test_failed_agent_produces_no_patch(self) -> None:
        def runner(worktree: Path, request: SubagentRequest, model: str, timeout: int):
            return 3, "", "boom"

        outcome = run_coding_subagent(
            base_repo=self.base,
            base_sha=self.sha,
            out_dir=self.out,
            request=self.request,
            run_agent=runner,
            workspace=self.workspace,
            worktree_root=self.root / "wt",
            model="m/one",
        )
        self.assertEqual(outcome.status, "failed")
        self.assertIn("exited 3", (outcome.error or ""))
        self.assertEqual(list(self.out.glob("patch-subagent-*.patch")), [])

    def test_worktree_removed_after_run(self) -> None:
        run_coding_subagent(
            base_repo=self.base,
            base_sha=self.sha,
            out_dir=self.out,
            request=self.request,
            run_agent=self._runner({"src/app.py": "print(1)\n"}),
            workspace=self.workspace,
            worktree_root=self.root / "wt",
            model="m/one",
        )
        self.assertEqual(list((self.root / "wt").glob("harness-coding-*")), [])

    def test_docker_command_mounts_only_worktree(self) -> None:
        cmd = coding_docker_command(
            worktree=self.root / "wt",
            scratch_dir=self.root / "scratch",
            env_file=self.root / "env.tmp",
            image="img",
            model="m/one",
            container_name="c1",
            prompt="do it",
        )
        text = " ".join(cmd)
        self.assertIn(f"{self.root / 'wt'}:/workspace", text)
        self.assertNotIn(f"{self.workspace}:", text)
        self.assertNotIn(f"{self.base}:", text)
        self.assertIn("HERMES_WRITE_SAFE_ROOT=/workspace", text)
        # У подкоманды `chat` нет --usage-file: Hermes падал на разборе argv.
        self.assertIn("chat", cmd)
        self.assertNotIn("--usage-file", cmd)


class CodingMonitorIntegrationTest(unittest.TestCase):
    """Монитор: роль coding работает через очередь, read-only роли не меняются."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.workspace = self.root / "workspace"
        self.out = self.root / "out"
        self.base.mkdir()
        self.workspace.mkdir()
        self.out.mkdir()
        git(self.base, "init", "-q")
        git(self.base, "config", "user.name", "test")
        git(self.base, "config", "user.email", "test@local")
        (self.base / "README.md").write_text("base\n", encoding="utf-8")
        git(self.base, "add", "-A")
        git(self.base, "commit", "-qm", "base")
        self.sha = git(self.base, "rev-parse", "HEAD").stdout.strip()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _monitor(self, **kwargs) -> SubagentMonitor:
        return SubagentMonitor(
            workspace=self.workspace,
            api_key="k" * 12,
            models=["m/one"],
            stats_file=self.out / "subagents.json",
            **kwargs,
        )

    def _runner(self):
        def runner(worktree: Path, request: SubagentRequest, model: str, timeout: int):
            (worktree / "feature.txt").write_text("ok\n", encoding="utf-8")
            return 0, "done", ""

        return runner

    def test_coding_request_produces_patch_artifact_and_response(self) -> None:
        monitor = self._monitor(
            base_repo=self.base,
            base_sha=self.sha,
            artifact_dir=self.out,
            coding_runner=self._runner(),
        )
        request = SubagentRequest.create("coding", "add feature", route_id="r1")
        write_request(self.workspace, request)
        self.assertTrue(monitor.run_once())
        response = read_response(self.workspace, request.id)
        self.assertIsNotNone(response)
        assert response is not None
        self.assertEqual(response.status, "completed")
        self.assertEqual(response.files, ["feature.txt"])
        patch = Path(response.patch_path)
        self.assertTrue(patch.is_file())
        self.assertIn("feature.txt", patch.read_text(encoding="utf-8"))

    def test_coding_without_configuration_fails_closed(self) -> None:
        monitor = self._monitor()
        request = SubagentRequest.create("coding", "add feature", route_id="r1")
        write_request(self.workspace, request)
        self.assertTrue(monitor.run_once())
        response = read_response(self.workspace, request.id)
        self.assertIsNotNone(response)
        assert response is not None
        self.assertEqual(response.status, "failed")
        self.assertIn("not configured", (response.error or ""))
        self.assertEqual(list(self.out.glob("patch-subagent-*.patch")), [])

    def test_read_only_roles_stay_read_only(self) -> None:
        monitor = self._monitor(
            base_repo=self.base,
            base_sha=self.sha,
            artifact_dir=self.out,
            coding_runner=self._runner(),
        )
        request = SubagentRequest.create("explore", "find files", route_id="r1")
        write_request(self.workspace, request)
        with mock.patch.object(monitor, "_call_nvidia", return_value="found") as call:
            self.assertTrue(monitor.run_once())
        call.assert_called_once()
        response = read_response(self.workspace, request.id)
        assert response is not None
        self.assertEqual(response.status, "completed")
        # Ни worktree, ни patch-артефакта у read-only роли.
        self.assertEqual(response.patch_path, "")
        self.assertEqual(list(self.out.glob("patch-subagent-*.patch")), [])
        self.assertEqual(list(self.root.glob("harness-coding-*")), [])

    def test_coding_fails_closed_on_router_endpoint(self) -> None:
        runner = mock.Mock()
        monitor = self._monitor(
            base_repo=self.base,
            base_sha=self.sha,
            artifact_dir=self.out,
            coding_runner=runner,
            base_url="http://127.0.0.1:3001/v1",
        )
        request = SubagentRequest.create("coding", "add feature", route_id="r1")
        write_request(self.workspace, request)
        self.assertTrue(monitor.run_once())
        response = read_response(self.workspace, request.id)
        self.assertIsNotNone(response)
        assert response is not None
        self.assertEqual(response.status, "failed")
        self.assertIn("NVIDIA endpoint", response.error or "")
        runner.assert_not_called()
        self.assertEqual(list(self.out.glob("patch-subagent-*.patch")), [])

    def test_coding_stats_counted_by_type(self) -> None:
        monitor = self._monitor(
            base_repo=self.base,
            base_sha=self.sha,
            artifact_dir=self.out,
            coding_runner=self._runner(),
        )
        request = SubagentRequest.create("coding", "add feature", route_id="r1")
        write_request(self.workspace, request)
        self.assertTrue(monitor.run_once())
        data = json.loads((self.out / "subagents.json").read_text(encoding="utf-8"))
        self.assertEqual(data["by_type"], {"coding": 1})


class CodingProtocolTest(unittest.TestCase):
    """Протокол: тип coding валиден, ответ несёт patch-артефакт."""

    def test_coding_type_is_valid(self) -> None:
        request = SubagentRequest.create("coding", "implement")
        validate_request(json.loads(request.to_json()))

    def test_unknown_type_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_request({"id": "req-1", "type": "write-everything", "task": "t"})

    def test_response_carries_patch_metadata(self) -> None:
        response = SubagentResponse(
            id="req-1", status="completed", result="ok",
            patch_path="out/patch.diff", files=["a.py"],
        )
        validate_response(json.loads(response.to_json()))
        parsed = SubagentResponse.from_json(response.to_json())
        self.assertEqual(parsed.patch_path, "out/patch.diff")
        self.assertEqual(parsed.files, ["a.py"])

    def test_response_rejects_bad_files(self) -> None:
        with self.assertRaises(ValueError):
            validate_response({
                "id": "req-1", "status": "completed", "files": "a.py",
            })


if __name__ == "__main__":
    unittest.main()
