"""HARNESS_CHAIN_BUDGET_ABORT: строгий abort вместо публикации partial-патча.

Мягкая остановка по бюджету отдавала exit=0 с patch.diff из незавершённой
работы, и task-runner мог запушить head в PR. Строгий режим (pr-fix) обязан
оставить только диагностический patch-partial-final.patch, без patch.diff --
в том числе когда бюджет съел последний маршрут (нет следующей итерации
цикла, где ловится исчерпание) и когда Harness² пропустил только assembler.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, text=True, capture_output=True
    )


class FakeClock:
    """Управляемые monotonic-часы: бюджет не проверяется реальным sleep."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_repo(root: Path) -> tuple[Path, Path, Path, list[str]]:
    base = root / "base"
    workspace = root / "workspace"
    out = root / "out"
    out.mkdir()
    workspace.mkdir()
    base.mkdir()
    git(base, "init", "-q")
    git(base, "config", "user.name", "test")
    git(base, "config", "user.email", "test@local")
    (base / "README.md").write_text("base\n", encoding="utf-8")
    git(base, "add", "-A")
    git(base, "commit", "-qm", "base")
    # Незавершённая работа модели -- ровно то, что уезжало в patch.diff.
    (workspace / "README.md").write_text("base\nunfinished\n", encoding="utf-8")
    prompt = root / "prompt.txt"
    prompt.write_text("do the task", encoding="utf-8")
    chain = root / "chain.json"
    chain.write_text(
        json.dumps(
            [
                {
                    "name": "only",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_NEMOTRON,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 3600,
                }
            ]
        ),
        encoding="utf-8",
    )
    argv = [
        "--chain", str(chain), "--prompt", str(prompt),
        "--base", str(base), "--workspace", str(workspace), "--out", str(out),
        "--target", "sandbox", "--issue", "13", "--base-sha", "a" * 40,
    ]
    return base, workspace, out, argv


class BudgetAbortFlagTest(unittest.TestCase):
    def test_flag_parsing(self) -> None:
        for raw in ("1", "true", "YES", " on "):
            self.assertTrue(run_chain.budget_abort_enabled(raw), raw)
        for raw in ("", "0", "false", "no", "off"):
            self.assertFalse(run_chain.budget_abort_enabled(raw), raw)

    def test_unknown_value_fails_fast(self) -> None:
        """Опечатка не отключает abort молча: явная ошибка на старте."""
        with self.assertRaises(ValueError):
            run_chain.budget_abort_enabled("ture")

    def test_flag_reads_env_by_default(self) -> None:
        with mock.patch.dict(os.environ, {run_chain.CHAIN_BUDGET_ABORT_ENV: "1"}):
            self.assertTrue(run_chain.budget_abort_enabled())
        with mock.patch.dict(os.environ, {run_chain.CHAIN_BUDGET_ABORT_ENV: "0"}):
            self.assertFalse(run_chain.budget_abort_enabled())


class BudgetAbortNoPublishTest(unittest.TestCase):
    def _run(
        self,
        root: Path,
        *,
        budget: int,
        abort: bool,
        clock: FakeClock | None = None,
        advance_on_route: float = 0.0,
    ) -> tuple[int, Path, dict, mock.Mock, mock.Mock]:
        _, workspace, out, argv = make_repo(root)

        def route(*args, **kwargs):
            # reset_workspace уже вернул чистый checkout: имитируем правки
            # модели, которые остаются в workspace после падения маршрута.
            target = Path(kwargs["workspace"])
            (target / "README.md").write_text("base\nunfinished\n", encoding="utf-8")
            if clock is not None and advance_on_route:
                clock.advance(advance_on_route)
            return {
                "kind": "route",
                "route": "only",
                "model": run_chain.NVIDIA_NEMOTRON,
                "exit": 1,
                "error": "route deadline",
            }

        clock_patch = (
            mock.patch.object(run_chain, "time", clock)
            if clock is not None
            else contextlib.nullcontext()
        )
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), \
                mock.patch.object(run_chain, "CHAIN_BUDGET_SECONDS", budget), \
                mock.patch.object(run_chain, "CHAIN_BUDGET_ABORT", abort), \
                mock.patch.object(
                    run_chain, "preflight_route", return_value={"exit": 0}
                ) as preflight, \
                mock.patch.object(
                    run_chain,
                    "call_orchestrated_subagent",
                    return_value={"status": "completed", "result": "evidence"},
                ), \
                mock.patch.object(run_chain, "run_route", side_effect=route) as runner, \
                clock_patch:
            code = run_chain._main(argv)
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        return code, out, meta, preflight, runner

    def test_budget_eaten_by_last_route_aborts(self) -> None:
        """Blocker ревью: последний маршрут съел остаток и упал по дедлайну."""
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            code, out, meta, _, runner = self._run(
                Path(tmp), budget=62, abort=True, clock=clock, advance_on_route=62.0
            )
            runner.assert_called_once()
            self.assertEqual(code, 1)
            self.assertFalse((out / "patch.diff").exists())
            self.assertEqual(meta["status"], "aborted")
            self.assertTrue(meta["budget_exhausted"])
            self.assertEqual(meta["partial_files"], ["README.md"])
            self.assertTrue((out / meta["partial_patch"]).exists())

    def test_partial_publish_when_budget_remains(self) -> None:
        """Без фактического исчерпания строгий флаг не превращается в abort."""
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as tmp:
            code, out, meta, _, runner = self._run(
                Path(tmp), budget=62, abort=True, clock=clock, advance_on_route=0.0
            )
            runner.assert_called_once()
            self.assertEqual(code, 0)
            self.assertTrue((out / "patch.diff").exists())
            self.assertEqual(meta["status"], "partial")
            self.assertNotIn("budget_exhausted", meta)

    def test_immediate_exhaustion_aborts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out, meta, preflight, runner = self._run(
                Path(tmp), budget=1, abort=True
            )
            preflight.assert_not_called()
            runner.assert_not_called()
            self.assertEqual(code, 1)
            self.assertFalse((out / "patch.diff").exists())
            self.assertEqual(meta["status"], "aborted")

    def test_zero_budget_disables_budget(self) -> None:
        """HARNESS_CHAIN_BUDGET_SECONDS=0 -- бюджета нет, abort сам не включается."""
        with tempfile.TemporaryDirectory() as tmp:
            code, out, meta, preflight, runner = self._run(
                Path(tmp), budget=0, abort=True
            )
            preflight.assert_called_once()
            runner.assert_called_once()
            # Прежняя мягкая семантика issue-режима: partial-патч публикуется.
            self.assertEqual(code, 0)
            self.assertTrue((out / "patch.diff").exists())
            self.assertEqual(meta["status"], "partial")
            self.assertNotIn("budget_exhausted", meta)


class Harness2BudgetAbortTest(unittest.TestCase):
    def test_assembler_only_skip_aborts_without_patch(self) -> None:
        """Harness²: исчерпание только на assembler всё равно отменяет публикацию."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            run_dir = out / run_chain.HARNESS2_RUN_DIR
            candidate_dir = run_dir / "candidate-a"
            candidate_dir.mkdir(parents=True)
            candidate_patch = candidate_dir / "patch.diff"
            candidate_patch.write_text("diff --git a/x b/x\n", encoding="utf-8")

            clock = FakeClock()
            candidate_result = {
                "name": "candidate-a",
                "dir": str(candidate_dir),
                "attempt": {"exit": 0, "error": None},
                "verify": {"verdict": "pass"},
                "model": "m1",
                "meta": {
                    "route": "r1",
                    "model": "m1",
                    "strategy": "s1",
                    "files": ["x"],
                    "verify": {"verdict": "pass"},
                },
            }
            plan = {
                "candidates": [
                    {
                        "name": "candidate-a",
                        "route": {"name": "r1", "model": "m1", "timeout_seconds": 10},
                        "strategy": "s1",
                    }
                ],
                "assembler": {
                    "name": "assembler",
                    "route": {"name": "ra", "model": "ma", "timeout_seconds": 10},
                    "strategy": "assemble",
                },
                "capabilities": {},
            }
            selection = {
                "decision": "candidate",
                "decision_source": "fallback",
                "fallback_decision": "candidate",
                "decision_raw": "",
                "rationale": "",
                "notes": [],
                "ranking": [],
                "final_patch_source": "candidate-a",
            }
            args = SimpleNamespace(timeout=3600, image="image", target="sandbox")
            meta = {"attempts": []}

            def candidate(*args, **kwargs):
                # Кандидат съел остаток: до assembler'а бюджет уже исчерпан.
                clock.advance(2)
                return candidate_result

            with mock.patch.object(run_chain, "CHAIN_BUDGET_SECONDS", 62), \
                    mock.patch.object(run_chain, "CHAIN_BUDGET_ABORT", True), \
                    mock.patch.object(run_chain, "time", clock), \
                    mock.patch.object(run_chain, "harness2_plan", return_value=plan), \
                    mock.patch.object(
                        run_chain, "preflight_route", return_value={"exit": 0}
                    ), \
                    mock.patch.object(
                        run_chain, "run_harness2_candidate", side_effect=candidate
                    ), \
                    mock.patch.object(run_chain, "run_harness2_assembler") as assembler, \
                    mock.patch.object(
                        run_chain, "harness2_cost_metrics", return_value={}
                    ), \
                    mock.patch.object(
                        run_chain,
                        "validate_harness2_run",
                        return_value={"candidates": [candidate_result]},
                    ), \
                    mock.patch.object(
                        run_chain, "select_harness2_final", return_value=selection
                    ), \
                    mock.patch.object(
                        run_chain, "run_harness2_report", return_value={}
                    ):
                code = run_chain.run_harness2(
                    args=args,
                    prompt="p",
                    base=root / "base",
                    workspace=root / "ws",
                    out_dir=out,
                    verify_checks=[],
                    seed=None,
                    meta=meta,
                    available_routes=[],
                )

            assembler.assert_not_called()
            self.assertEqual(code, 1)
            self.assertFalse((out / "patch.diff").exists())
            written = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(written["status"], "aborted")
            self.assertTrue(written["budget_exhausted"])
            self.assertTrue(written["harness2"]["budget_abort"])
            self.assertEqual(written["harness2"]["budget_skipped"], ["assembler"])
            # Диагностический патч кандидата остаётся, удаляется только копия.
            self.assertTrue(candidate_patch.exists())


if __name__ == "__main__":
    unittest.main()
