from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402
import smoke_model  # noqa: E402


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=True,
    )


class ChainTest(unittest.TestCase):
    def test_repository_chain_is_valid(self) -> None:
        chain = json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
        run_chain.validate_chain(chain)
        self.assertEqual(len(chain), 6)
        nvidia_routes = [r for r in chain if r["provider"] == "nvidia"]
        self.assertEqual(len(nvidia_routes), 6)
        self.assertEqual({r["key_env"] for r in chain}, {"NVIDIA_API_KEY"})
        # Порядок прогона и user-selected timeouts. Chain v2 (решение
        # владельца 2026-12-07): по убыванию способностей в кодинге,
        # Inkling 2 Small между MiniMax и Mistral.
        self.assertEqual(
            [r["model"] for r in chain],
            [
                run_chain.NVIDIA_KIMI_K31_PRO,
                run_chain.NVIDIA_GLM53_FLASH,
                run_chain.NVIDIA_MINIMAX_M31_FLASH,
                run_chain.NVIDIA_INKLING_2_SMALL,
                run_chain.NVIDIA_MISTRAL_LARGE_4,
                run_chain.NVIDIA_SUPER_VL,
            ],
        )
        self.assertEqual(
            [r["timeout_seconds"] for r in chain],
            [3300, 3300, 3300, 3300, 3300, 3300],
        )

    def test_route_budgets_fit_into_job_timeout(self) -> None:
        """Сумма бюджетов маршрутов должна влезать в лимит job'а.

        Иначе цепочка умирает по timeout-minutes, шаг Upload harness output не
        выполняется, и вся работа пропадает без артефакта.
        """
        chain = json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
        workflow = (ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8")
        match = re.search(r"timeout-minutes:\s*\$\{\{\s*vars\.HARNESS_AGENT_TIMEOUT_MINUTES\s*\|\|\s*(\d+)", workflow)
        self.assertIsNotNone(match, "agent.yml: не найден лимит job'а в минутах")
        job_minutes = int(match.group(1))
        total = sum(int(r["timeout_seconds"]) for r in chain)
        self.assertLess(
            total / 60,
            job_minutes,
            f"сумма бюджетов маршрутов {total / 60:.0f} мин >= лимита job'а {job_minutes} мин",
        )
        # Общий бюджет цепочки — тоже меньше лимита job'а: он нужен, чтобы
        # цепочка остановилась мягко и отдала артефакт.
        budget_match = re.search(r'HARNESS_CHAIN_BUDGET_SECONDS:\s*"(\d+)"', workflow)
        self.assertIsNotNone(budget_match, "agent.yml: не задан HARNESS_CHAIN_BUDGET_SECONDS")
        budget = int(budget_match.group(1))
        self.assertLess(budget / 60, job_minutes)
        self.assertGreaterEqual(
            budget,
            total,
            "бюджет цепочки меньше суммы маршрутов — лишние маршруты не доедут",
        )

    def test_chain_budget_stops_before_next_route(self) -> None:
        """Общий бюджет цепочки: маршрут за пределами бюджета не стартует."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("do the task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_GLM53_FLASH,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "13", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "CHAIN_BUDGET_SECONDS", 1), \
                    mock.patch.object(run_chain, "preflight_route") as preflight, \
                    mock.patch.object(run_chain, "run_route") as runner:
                self.assertEqual(run_chain._main(argv), 1)
            preflight.assert_not_called()
            runner.assert_not_called()
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "failed")

    def test_stream_json_transcript_is_parsed_and_summarized(self) -> None:
        stdout = "\n".join([
            json.dumps({"type": "system", "subtype": "init", "model": "m", "session_id": "s1"}),
            json.dumps({"type": "tool_use", "name": "write_file"}),
            json.dumps({"type": "tool_result", "name": "write_file", "output": "ok"}),
            json.dumps({"type": "tool_result", "name": "terminal", "output": "boom", "is_error": True}),
            json.dumps({"type": "result", "session_id": "s1", "exit_code": 1, "text": "готово частично",
                        "error": "Response remained truncated"}),
        ])
        events = run_chain.parse_stream_json(stdout)
        self.assertEqual(len(events), 5)
        self.assertTrue(run_chain.transcript_started(events))
        summary = run_chain.summarize_transcript(events)
        self.assertIn("write_file", summary)
        self.assertIn("tool error", summary)
        self.assertIn("Response remained truncated", summary)
        self.assertIn("готово частично", summary)

    def test_transcript_not_started_when_call_fails_before_agent(self) -> None:
        self.assertFalse(run_chain.transcript_started([]))
        self.assertFalse(
            run_chain.transcript_started([{"type": "text", "text": "partial"}])
        )

    def test_run_route_falls_back_to_legacy_when_transcript_mode_fails(self) -> None:
        """Образ без stream-json: маршрут не должен теряться."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if len(calls) == 1:
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="", stderr="",
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="OK", stderr="",
                )

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain.subprocess, "run", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(len(calls), 2)
            self.assertIn("--format", calls[0])
            self.assertIn("stream-json", calls[0])
            self.assertIn("-z", calls[1])
            self.assertEqual(attempt["exit"], 0)
            # Финальный ответ legacy-режима не потерян.
            self.assertIn("OK", (out / "route-r-answer.md").read_text())

    def test_run_route_does_not_retry_legacy_after_agent_started(self) -> None:
        """Если агент стартовал, повторять нельзя: работа уже идёт."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = json.dumps({"type": "system", "subtype": "init", "model": "m"})
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout=stdout, stderr="boom",
                )

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain.subprocess, "run", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(len(calls), 1)
            self.assertEqual(attempt["exit"], 1)
            # Выжимка транскрипта попадает в отчёт маршрута.
            self.assertIn("init", attempt["transcript"])
            self.assertTrue((out / "route-r.jsonl").exists())
            self.assertTrue((out / "route-r.log").exists())

    def test_handoff_carries_transcript_not_only_docker_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            run_chain.reset_workspace(base, workspace)
            (workspace / "README.md").write_text("partial\n", encoding="utf-8")
            (out / "route-first.log").write_text("docker noise only\n", encoding="utf-8")
            attempts = [{
                "route": "first",
                "model": "m",
                "exit": 2,
                "error": "exit 2: truncated",
                "transcript": "tools: write_filex2\nresult exit_code=1",
            }]
            handoff = run_chain.build_handoff(base, workspace, out, attempts)
            self.assertIn("write_file", handoff["transcript"])
            prompt = run_chain.prompt_with_handoff("task", handoff)
            self.assertIn("write_file", prompt)
            self.assertNotIn("docker noise only", prompt)

    def test_legacy_mode_answer_is_not_lost(self) -> None:
        """В legacy-режиме stdout — это финальный ответ, а не JSONL."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            summary = run_chain.write_route_outputs(
                out, "r",
                stdout="the final answer",
                stderr="",
                events=[],
                secrets=[],
            )
            self.assertIn("the final answer", summary)
            self.assertTrue((out / "route-r-answer.md").exists())
            self.assertIn("the final answer", (out / "route-r-answer.md").read_text())

    def test_transcript_mode_checked_once_per_image(self) -> None:
        """Образ без stream-json: проверка один раз, дальше сразу legacy."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="OK", stderr="",
                )

            def do_run() -> dict:
                with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                        mock.patch.object(run_chain, "reset_workspace"), \
                        mock.patch.object(run_chain.subprocess, "run", side_effect=fake_run):
                    return run_chain.run_route(
                        route, prompt="p", base=root / "base", workspace=root / "ws",
                        out_dir=out, timeout=10, image="img",
                    )

            do_run()
            first = len(calls)
            self.assertEqual(first, 2)  # transcript + legacy
            do_run()
            # Второй маршрут: transcript уже помечен как неподдерживаемый.
            self.assertEqual(len(calls) - first, 1)
            self.assertIn("-z", calls[-1])
            marker = run_chain.transcript_marker("img", out)
            self.assertTrue(marker.exists())
            self.assertFalse(run_chain.transcript_supported("img", out))

    def test_signal_hint_names_terminating_signal(self) -> None:
        self.assertIn("SIGTERM", run_chain.signal_hint(143))
        self.assertIn("SIGKILL", run_chain.signal_hint(137))
        self.assertEqual(run_chain.signal_hint(2), "")
        self.assertEqual(run_chain.signal_hint(None), "")

    def test_nvidia_allowed_models(self) -> None:
        allowed = run_chain.ALLOWED_NVIDIA_MODELS
        self.assertIn(run_chain.NVIDIA_KIMI_K31_PRO, allowed)
        self.assertIn(run_chain.NVIDIA_MISTRAL_LARGE_4, allowed)
        self.assertIn(run_chain.NVIDIA_GLM53_FLASH, allowed)
        self.assertIn(run_chain.NVIDIA_MINIMAX_M31_FLASH, allowed)
        self.assertIn(run_chain.NVIDIA_INKLING_2_SMALL, allowed)
        self.assertIn(run_chain.NVIDIA_SUPER_VL, allowed)
        self.assertNotIn("nvidia/nemotron-3-ultra-550b-a55b", allowed)
        self.assertEqual(len(allowed), 6)

    def test_nvidia_disallowed_model_rejected(self) -> None:
        chain = [
            {
                "name": "bad",
                "provider": "nvidia",
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",  # Kilo free model - not allowed
                "key_env": "NVIDIA_API_KEY",
            }
        ]
        with self.assertRaises(run_chain.ChainError):
            run_chain.validate_chain(chain)

    def test_route_environment_nvidia(self) -> None:
        route = {
            "name": "nvidia",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
        }
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=True):
            values = run_chain.route_environment(route)
        self.assertEqual(values["NVIDIA_API_KEY"], "secret")
        self.assertNotIn("CUSTOM_BASE_URL", values)

    def test_per_route_timeout_override(self) -> None:
        route = {"timeout_seconds": 3600}
        self.assertEqual(int(route.get("timeout_seconds") or 600), 3600)
        self.assertEqual(int({}.get("timeout_seconds") or 600), 600)

    def test_make_patch(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name) / "base"
        workspace = Path(tmp.name) / "workspace"
        base.mkdir()
        git(base, "init", "-q")
        git(base, "config", "user.name", "test")
        git(base, "config", "user.email", "test@local")
        (base / "README.md").write_text("base\n", encoding="utf-8")
        git(base, "add", "-A")
        git(base, "commit", "-qm", "base")

        run_chain.reset_workspace(base, workspace)
        self.assertFalse((workspace / ".git").exists())
        (workspace / "README.md").write_text("changed\n", encoding="utf-8")
        (workspace / "NEW.md").write_text("new\n", encoding="utf-8")
        # Сгенерированные каталоги не должны попадать в патч.
        (workspace / "node_modules" / "left-pad").mkdir(parents=True)
        (workspace / "node_modules" / "left-pad" / "index.js").write_text("x\n", encoding="utf-8")
        (workspace / "dist").mkdir()
        (workspace / "dist" / "bundle.js").write_text("y\n", encoding="utf-8")
        patch = Path(tmp.name) / "patch.diff"
        path, files = run_chain.make_patch(base, workspace, patch)
        self.assertTrue(path.stat().st_size > 0)
        self.assertIn("README.md", files)
        self.assertIn("NEW.md", files)
        self.assertNotIn("node_modules", " ".join(files))
        self.assertNotIn("dist", " ".join(files))
        self.assertIn("README.md", patch.read_text(encoding="utf-8"))
        tmp.cleanup()

    def test_docker_command_uses_hermes_uid(self) -> None:
        route = {
            "name": "nvidia",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
        }
        cmd = run_chain.docker_command(
            route,
            prompt="hi",
            workspace=Path("/tmp/ws"),
            out_dir=Path("/tmp/out"),
            env_file=Path("/tmp/env"),
            image="image@sha256:abc",
            container_name="harness-test",
        )
        joined = " ".join(cmd)
        self.assertNotIn("--user", joined)
        self.assertIn("HERMES_UID", joined)
        self.assertIn("--safe-mode", joined)
        self.assertIn("--toolsets file,terminal", joined)
        self.assertIn("image@sha256:abc", joined)
        # egress allowlist: entrypoint + NET_ADMIN
        self.assertIn("--entrypoint", joined)
        self.assertIn("--cap-add=NET_ADMIN", joined)

    def test_docker_command_allows_writes_to_workspace(self) -> None:
        route = {
            "name": "nvidia",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
        }
        cmd = run_chain.docker_command(
            route,
            prompt="hi",
            workspace=Path("/tmp/ws"),
            out_dir=Path("/tmp/out"),
            env_file=Path("/tmp/env"),
            image="image@sha256:abc",
            container_name="harness-test",
        )
        joined = " ".join(cmd)
        self.assertIn("HERMES_WRITE_SAFE_ROOT=/workspace", joined)
        self.assertIn("/opt/data", joined)

    def test_verify_uses_patch_not_ignored_workspace_files(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name) / "base"
        workspace = Path(tmp.name) / "workspace"
        base.mkdir()
        git(base, "init", "-q")
        git(base, "config", "user.name", "test")
        git(base, "config", "user.email", "test@local")
        (base / "README.md").write_text("base\n", encoding="utf-8")
        (base / ".gitignore").write_text("ignored.json\n", encoding="utf-8")
        git(base, "add", "-A")
        git(base, "commit", "-qm", "base")

        run_chain.reset_workspace(base, workspace)
        (workspace / "README.md").write_text("# Sandbox\n", encoding="utf-8")
        (workspace / "ignored.json").write_text("{}\n", encoding="utf-8")
        patch = Path(tmp.name) / "patch.diff"
        _, files = run_chain.make_patch(base, workspace, patch)
        self.assertNotIn("ignored.json", files)

        checks = [{"name": "ignored-not-in-patch", "run": "test ! -f ignored.json"}]
        results = run_chain.verify_patch(base, workspace, checks, patch=patch)
        self.assertTrue(results[0]["ok"])
        tmp.cleanup()

    def test_verify_patch_checks_workspace_files(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name) / "base"
        workspace = Path(tmp.name) / "workspace"
        base.mkdir()
        git(base, "init", "-q")
        git(base, "config", "user.name", "test")
        git(base, "config", "user.email", "test@local")
        (base / "no.md").write_text("ddd\n", encoding="utf-8")
        git(base, "add", "-A")
        git(base, "commit", "-qm", "base")

        run_chain.reset_workspace(base, workspace)
        checks = [{"name": "readme-exists", "run": "test -s README.md", "timeout_seconds": 60}]

        results = run_chain.verify_patch(base, workspace, checks)
        self.assertFalse(results[0]["ok"])

        (workspace / "README.md").write_text("# Sandbox\n", encoding="utf-8")
        results = run_chain.verify_patch(base, workspace, checks)
        self.assertTrue(results[0]["ok"])
        self.assertFalse((base / "README.md").exists())
        tmp.cleanup()

    def test_disabled_routes_safeguard(self) -> None:
        # Test that if all routes are disabled, we fall back to trying all
        chain = [
            {"name": "route1", "provider": "nvidia", "model": "m1", "key_env": "NVIDIA_API_KEY"},
            {"name": "route2", "provider": "nvidia", "model": "m2", "key_env": "NVIDIA_API_KEY"},
        ]
        disabled = {"route1", "route2"}
        available = [r for r in chain if r["name"] not in disabled]
        self.assertEqual(len(available), 0)
        # In run_chain.py, if available is empty, it falls back to all routes
        if not available:
            available = chain
        self.assertEqual(len(available), 2)
        self.assertEqual(available[0]["name"], "route1")
        self.assertEqual(available[1]["name"], "route2")

    def test_smoke_model_preflight_writes_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / "result.json"
            with mock.patch.object(
                smoke_model, "preflight_route", return_value={"exit": 0, "error": None}
            ):
                rc = smoke_model.main([
                    "--route", "kimi-k31-pro-nvidia", "--preflight",
                    "--json-out", str(result_path),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(result_path.read_text())["exit"], 0)

    def test_preflight_route_hard_timeout_and_skip(self) -> None:
        route = {
            "name": "slow",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
            "preflight_params": {"max_tokens": 128},
        }
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False):
            with mock.patch.object(
                run_chain.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=["x"], timeout=300),
            ):
                result = run_chain.preflight_route(route, timeout=300)
        self.assertIsNone(result["exit"])
        self.assertIn("preflight timeout after 300s", str(result["error"]))

    def test_preflight_route_invalid_model_output(self) -> None:
        route = {
            "name": "empty",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
        }
        completed = subprocess.CompletedProcess(
            args=[], returncode=1, stdout='{"ok": false, "error": "empty model output"}', stderr=""
        )
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
            run_chain.subprocess, "run", return_value=completed
        ):
            result = run_chain.preflight_route(route)
        self.assertEqual(result["exit"], 1)
        self.assertEqual(result["error"], "empty model output")

    def test_failed_route_keeps_workspace_for_next_model(self) -> None:
        """Fallback не должен стирать полезные правки предыдущей модели."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            run_chain.reset_workspace(base, workspace)
            (workspace / "README.md").write_text("fixed by previous model\n", encoding="utf-8")

            attempts = [
                {
                    "kind": "route",
                    "route": "previous",
                    "model": "previous-model",
                    "exit": None,
                    "error": "timeout after 5s",
                }
            ]
            handoff = run_chain.build_handoff(base, workspace, out, attempts)
            self.assertEqual(handoff["changed_files"], ["README.md"])
            self.assertIn("previous-model", json.dumps(handoff["attempts"]))
            self.assertIn("timeout after 5s", handoff["attempts"][0]["error"])
            self.assertTrue((out / "handoff.json").exists())
            prompt = run_chain.prompt_with_handoff("task", handoff)
            self.assertIn("Harness route handoff", prompt)
            self.assertIn("README.md", prompt)
            self.assertNotIn("secret", prompt.lower())

    def test_verify_rejects_route_but_workspace_kept_for_handoff(self) -> None:
        """Верификация патча не должна скрывать изменения от следующего маршрута."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            run_chain.reset_workspace(base, workspace)
            (workspace / "README.md").write_text("changed\n", encoding="utf-8")
            patch_path = out / "patch.diff"
            _, files = run_chain.make_patch(base, workspace, patch_path)
            patch_path.unlink(missing_ok=True)
            handoff = run_chain.build_handoff(
                base, workspace, out, [{"kind": "route", "route": "bad", "model": "m", "exit": 0}]
            )
            self.assertEqual(files, ["README.md"])
            self.assertEqual(handoff["changed_files"], ["README.md"])

    def test_preflight_failure_skips_main_model_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            (root / "base").mkdir()
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain = [
                {
                    "name": "down",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_KIMI_K31_PRO,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 7200,
                },
                {
                    "name": "alive",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_GLM53_FLASH,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 3600,
                },
            ]
            chain_file.write_text(json.dumps(chain), encoding="utf-8")

            def fake_preflight(route):
                if route["name"] == "down":
                    return {"exit": 503, "error": "NVIDIA API 503"}
                return {"exit": 0, "error": None}

            def fake_make_patch(base, workspace, patch_path):
                patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
                return patch_path, ["README.md"]

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(root / "base"), "--workspace", str(root / "workspace"),
                "--out", str(out), "--target", "sandbox", "--issue", "10",
                "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", side_effect=fake_preflight
            ), mock.patch.object(
                run_chain, "run_route", return_value={"route": "alive", "exit": 0, "error": None}
            ) as main_call, mock.patch.object(run_chain, "make_patch", side_effect=fake_make_patch), mock.patch.object(
                run_chain,
                "call_orchestrated_subagent",
                side_effect=lambda *args, **kwargs: {
                    "status": "completed",
                    "result": "PASS" if kwargs["kind"] == "review" else "findings",
                },
            ):
                self.assertEqual(run_chain._main(argv), 0)
            main_call.assert_called_once()
            self.assertEqual(main_call.call_args.args[0]["name"], "alive")
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["route"], "alive")
            self.assertEqual(len(meta["attempts"]), 3)
            self.assertEqual(meta["attempts"][0]["kind"], "preflight")
            self.assertEqual(meta["attempts"][0]["exit"], 503)

    def test_main_fallback_reuses_changes_and_handoff(self) -> None:
        """Сквозной chain: preflight → fail → handoff → success на accumulated diff."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("do the task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain = [
                {
                    "name": "first",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_KIMI_K31_PRO,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 7200,
                },
                {
                    "name": "second",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_GLM53_FLASH,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 3600,
                },
            ]
            chain_file.write_text(json.dumps(chain), encoding="utf-8")
            calls: list[dict] = []

            def fake_run_route(route, **kwargs):
                calls.append({"route": route["name"], **kwargs})
                if route["name"] == "first":
                    self.assertFalse(kwargs["reset"])
                    run_chain.reset_workspace(base, workspace)
                    (workspace / "README.md").write_text("partial\n", encoding="utf-8")
                    (workspace / "harness-state.json").write_text(
                        '{"iteration": 1, "finished": false, "next": "finish"}', encoding="utf-8"
                    )
                    return {"route": "first", "exit": 1, "error": "agent stopped"}
                self.assertFalse(kwargs["reset"])
                self.assertIn("Harness route handoff", kwargs["prompt"])
                self.assertIn("README.md", kwargs["prompt"])
                self.assertEqual((workspace / "README.md").read_text(encoding="utf-8"), "partial\n")
                (workspace / "README.md").write_text("finished\n", encoding="utf-8")
                return {"route": "second", "exit": 0, "error": None}

            argv = [
                "--chain", str(chain_file),
                "--prompt", str(prompt_file),
                "--base", str(base),
                "--workspace", str(workspace),
                "--out", str(out),
                "--target", "sandbox",
                "--issue", "10",
                "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(run_chain, "run_route", side_effect=fake_run_route), mock.patch.object(
                run_chain,
                "call_orchestrated_subagent",
                side_effect=lambda *args, **kwargs: {
                    "status": "completed",
                    "result": "PASS" if kwargs["kind"] == "review" else "findings",
                },
            ):
                self.assertEqual(run_chain._main(argv), 0)

            self.assertEqual([call["route"] for call in calls], ["first", "second"])
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "success")
            self.assertEqual(meta["route"], "second")
            self.assertEqual(meta["files"], ["README.md", "harness-state.json"])
            self.assertIn("finished", (out / "patch.diff").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["attempts"]), 4)  # 2 preflight + 2 main routes

    def test_failed_mandatory_explore_skips_main_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            out = root / "out"
            out.mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("task")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_GLM53_FLASH,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]))
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(root / "base"), "--workspace", str(root / "workspace"),
                "--out", str(out), "--target", "sandbox", "--issue", "10", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent", return_value={"status": "failed", "error": "deadline"}
            ), mock.patch.object(run_chain, "run_route") as main_call:
                self.assertEqual(run_chain._main(argv), 1)
            main_call.assert_not_called()
            meta = json.loads((out / "meta.json").read_text())
            self.assertIn("explore subagent failed", meta["attempts"][-1]["error"])

    def test_all_routes_failed_but_work_survives_as_partial_patch(self) -> None:
        """Цепочка не должна заканчиваться пустотой: правки упавшего маршрута
        отдаются как частичный результат, чтобы publish увидел PR."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("do the task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_GLM53_FLASH,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")

            def fake_run_route(route, **kwargs):
                run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("half done\n", encoding="utf-8")
                return {"route": route["name"], "exit": 1, "error": "Response remained truncated"}

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "13", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent",
                return_value={"status": "completed", "result": "findings"},
            ), mock.patch.object(run_chain, "run_route", side_effect=fake_run_route):
                self.assertEqual(run_chain._main(argv), 0)

            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "partial")
            self.assertTrue(meta["partial"])
            self.assertIn("README.md", meta["files"])
            self.assertTrue((out / "patch.diff").exists())
            self.assertIn("half done", (out / "patch.diff").read_text(encoding="utf-8"))
            # Частичный патч маршрута остаётся в артефакте отдельным файлом.
            self.assertTrue((out / "patch-partial-only.patch").exists())

    def test_failed_route_keeps_partial_patch_in_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            run_chain.reset_workspace(base, workspace)
            (workspace / "README.md").write_text("partial\n", encoding="utf-8")
            saved = run_chain.save_partial_patch(base, workspace, out, "mistral")
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved["files"], ["README.md"])
            self.assertTrue((out / "patch-partial-mistral.patch").exists())
            # Пустой workspace частичным патчем не считается.
            run_chain.reset_workspace(base, workspace)
            self.assertIsNone(run_chain.save_partial_patch(base, workspace, out, "clean"))

    def test_idle_route_is_killed_with_clear_reason(self) -> None:
        """Watchdog по простою: контейнер без изменений файлов снимается."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            out = root / "out"
            workspace.mkdir()
            out.mkdir()
            idle_state: dict = {}
            with mock.patch.object(run_chain, "kill_container", return_value=True) as killer, \
                    mock.patch.object(run_chain, "HEARTBEAT_SECONDS", 0.05), mock.patch.object(
                        run_chain, "activity_snapshot",
                        return_value={"last_activity": "2026-01-01T00:00:00+00:00", "last_activity_age_s": 999},
                    ):
                stop = run_chain.start_heartbeat(
                    "route-x", workspace, out, 0.0,
                    container_name="c1", idle_limit=1, idle_state=idle_state,
                )
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and not idle_state.get("killed"):
                    time.sleep(0.05)
                stop.set()
            killer.assert_called_once_with("c1")
            self.assertTrue(idle_state.get("killed"))
            self.assertEqual(idle_state.get("age_s"), 999)

    def test_notify_treats_partial_meta_as_publishable(self) -> None:
        """partial → publish должен стартовать, а не «agent failed»."""
        import notify

        source = Path(notify.__file__).read_text(encoding="utf-8")
        self.assertIn('meta_status in ("success", "partial")', source)
        # L6: без meta/патча success-путь publish не dispatch'ит.
        self.assertIn("or not has_patch", source)

    def test_review_rejection_removes_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            out = root / "out"
            out.mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("task")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_GLM53_FLASH,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]))
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(root / "base"), "--workspace", str(root / "workspace"),
                "--out", str(out), "--target", "sandbox", "--issue", "10", "--base-sha", "a" * 40,
            ]
            def subagent(*args, **kwargs):
                if kwargs["kind"] == "review":
                    return {"status": "completed", "result": "FAIL: deployment missing"}
                return {"status": "completed", "result": "explore done"}

            def fake_run_route(route, **kwargs):
                workspace_dir = root / "workspace"
                workspace_dir.mkdir(parents=True, exist_ok=True)
                (workspace_dir / "README.md").write_text("work\n", encoding="utf-8")
                return {"route": "only", "exit": 0, "error": None}

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent", side_effect=subagent
            ), mock.patch.object(
                run_chain, "run_route", side_effect=fake_run_route
            ), mock.patch.object(run_chain, "make_patch") as patch:
                def fake_patch(base, workspace, path):
                    # После gate-reject workspace сброшен: новых правок нет.
                    if not any(workspace.iterdir()):
                        raise run_chain.ChainError("empty patch")
                    path.write_text("diff", encoding="utf-8")
                    return path, ["README.md"]
                patch.side_effect = fake_patch
                self.assertEqual(run_chain._main(argv), 1)
            self.assertFalse((out / "patch.diff").exists())
            meta = json.loads((out / "meta.json").read_text())
            self.assertIn("independent review rejected", meta["attempts"][-1]["error"])

    def test_gate_rejected_patch_is_not_published_as_partial(self) -> None:
        """Отклонённый ревью патч не должен утекать в publish как partial."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("do the task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_GLM53_FLASH,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")

            def fake_run_route(route, **kwargs):
                run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("rejected work\n", encoding="utf-8")
                return {"route": route["name"], "exit": 0, "error": None}

            def subagent(*args, **kwargs):
                if kwargs["kind"] == "review":
                    return {"status": "completed", "result": "FAIL: broken"}
                return {"status": "completed", "result": "explore done"}

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "13", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent", side_effect=subagent
            ), mock.patch.object(
                run_chain, "run_route", side_effect=fake_run_route
            ):
                self.assertEqual(run_chain._main(argv), 1)
            self.assertFalse((out / "patch.diff").exists())
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(meta["status"], "failed")

    def test_route_uses_structured_429_from_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            (out / "usage-r.json").write_text(json.dumps({
                "failure": 'HTTP 429: {"status":429,"title":"Too Many Requests"}',
                "api_calls": 52,
                "completed": False,
                "failed": True,
                "turn_exit_reason": None,
            }))
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
                run_chain, "reset_workspace"
            ), mock.patch.object(run_chain.subprocess, "run") as proc:
                proc.return_value = subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="prompt tail")
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(attempt["exit"], 2)
            self.assertEqual(attempt["api_calls"], 52)
            self.assertTrue(attempt["failed"])
            self.assertIn("HTTP 429", attempt["error"])
            self.assertNotIn("prompt tail", attempt["error"])

    def test_run_route_redacts_secret_with_keyword_arg(self) -> None:
        """redact(extra_secrets=...) — позиционный вызов падал TypeError в прогоне."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {
                "name": "r",
                "provider": "nvidia",
                "model": "m",
                "key_env": "NVIDIA_API_KEY",
            }
            key = "secret-key-123456"
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": key}, clear=False), mock.patch.object(
                run_chain, "reset_workspace"
            ), mock.patch.object(run_chain.subprocess, "run") as proc:
                proc.return_value = subprocess.CompletedProcess(
                    args=[], returncode=1, stdout="", stderr=f"oops {key}"
                )
                attempt = run_chain.run_route(
                    route,
                    prompt="p",
                    base=root / "base",
                    workspace=root / "ws",
                    out_dir=out,
                    timeout=10,
                    image="img",
                )
            self.assertEqual(attempt["exit"], 1)
            body = (out / "route-r.log").read_text(encoding="utf-8")
            self.assertNotIn(key, body)
            self.assertIn("***", body)

    def test_remaining_timeout_recomputed_per_attempt(self) -> None:
        """M2: остаток бюджета считается от deadline, а не заново от fallback."""
        self.assertEqual(run_chain.remaining_timeout(None, 10, now=0.0), 10)
        self.assertEqual(run_chain.remaining_timeout(100.0, 10, now=99.0), 1)
        self.assertEqual(run_chain.remaining_timeout(100.0, 10, now=95.0), 5)
        self.assertEqual(run_chain.remaining_timeout(100.0, 10, now=100.0), 0)
        self.assertEqual(run_chain.remaining_timeout(100.0, 10, now=200.0), 0)

    def test_run_route_recomputes_timeout_for_legacy_attempt(self) -> None:
        """M2: legacy-попытка получает остаток, а не второй полный timeout."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            calls: list[int] = []
            real_monotonic = time.monotonic
            offset = {"value": 0.0}

            def fake_monotonic() -> float:
                return real_monotonic() + offset["value"]

            def fake_run(cmd, **kwargs):
                calls.append(int(kwargs["timeout"]))
                offset["value"] += 8  # время «прошло» между попытками
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain.time, "monotonic", fake_monotonic), \
                    mock.patch.object(run_chain.subprocess, "run", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                    deadline=time.monotonic() + 10,
                )
            self.assertEqual(attempt["exit"], 0)
            self.assertEqual(len(calls), 2)  # transcript + legacy
            self.assertLess(calls[1], calls[0])
            self.assertLessEqual(calls[1], 3)

    def test_route_summary_is_redacted_before_log(self) -> None:
        """M1: выжимка транскрипта редактируется до записи в лог/meta/handoff."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            secret = "sk-very-secret-123456"
            stdout = "\n".join([
                json.dumps({"type": "system", "subtype": "init", "model": "m"}),
                json.dumps({"type": "tool_result", "name": "terminal",
                            "output": f"boom {secret}", "is_error": True}),
                json.dumps({"type": "result", "exit_code": 1, "text": f"answer {secret}"}),
            ])
            summary = run_chain.write_route_outputs(
                out, "r",
                stdout=stdout,
                stderr=f"stderr {secret}",
                events=run_chain.parse_stream_json(stdout),
                secrets=[secret],
            )
            self.assertNotIn(secret, summary)
            self.assertIn("***", summary)
            for name in ("route-r.log", "route-r.jsonl", "route-r-answer.md"):
                self.assertNotIn(secret, (out / name).read_text(encoding="utf-8"), name)

    def test_run_route_transcript_in_attempt_is_redacted(self) -> None:
        """M1: attempt["transcript"] (meta/handoff) не уносит секрет."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            secret = "sk-very-secret-123456"
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = "\n".join([
                json.dumps({"type": "system", "subtype": "init", "model": "m"}),
                json.dumps({"type": "tool_result", "name": "terminal",
                            "output": f"boom {secret}", "is_error": True}),
                json.dumps({"type": "result", "exit_code": 1, "text": f"answer {secret}"}),
            ])
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain.subprocess, "run") as proc:
                proc.return_value = subprocess.CompletedProcess(
                    args=[], returncode=1, stdout=stdout, stderr="",
                )
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertNotIn(secret, attempt["transcript"])
            self.assertIn("***", attempt["transcript"])

    def test_subagent_monitor_flag(self) -> None:
        """C1: флаг монитора и обратная совместимость по HERMES_BASE_URL."""
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1"}, clear=True):
            self.assertFalse(run_chain.subagent_monitor_enabled())
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(run_chain.subagent_monitor_enabled())
        with mock.patch.dict(
            os.environ,
            {"HARNESS_SUBAGENT_MONITOR": "1", "HERMES_BASE_URL": "http://localhost:3001/v1"},
            clear=True,
        ):
            self.assertTrue(run_chain.subagent_monitor_enabled())
        with mock.patch.dict(os.environ, {"HARNESS_SUBAGENT_MONITOR": "off"}, clear=True):
            self.assertFalse(run_chain.subagent_monitor_enabled())

    def test_monitor_disabled_skips_explore_and_review(self) -> None:
        """C1: FreeLLMAPI без монитора не ждёт обязательных сабагентов."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            out = root / "out"
            out.mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "freellmapi-auto", "provider": "freellmapi", "model": "auto",
                "key_env": "FREELLMAPI_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(root / "base"), "--workspace", str(root / "workspace"),
                "--out", str(out), "--target", "sandbox", "--issue", "10", "--base-sha", "a" * 40,
            ]
            env = {
                "HERMES_BASE_URL": "http://localhost:3001/v1",
                "FREELLMAPI_KEY": "free-key-123",
                "HARNESS_SUBAGENT_MONITOR": "0",
            }

            def fake_patch(base_dir, workspace_dir, path):
                path.write_text("diff\n", encoding="utf-8")
                return path, ["README.md"]

            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "run_route",
                return_value={"route": "freellmapi-auto", "exit": 0, "error": None},
            ) as main_call, mock.patch.object(
                run_chain, "make_patch", side_effect=fake_patch
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent"
            ) as subagent:
                self.assertEqual(run_chain._main(argv), 0)
            main_call.assert_called_once()
            subagent.assert_not_called()
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["route"], "freellmapi-auto")

    def test_gate_reject_does_not_poison_next_route_partial(self) -> None:
        """M3: reject первого патча не блокирует partial следующего маршрута."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            prompt = root / "prompt.txt"
            prompt.write_text("task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([
                {"name": "first", "provider": "nvidia", "model": run_chain.NVIDIA_KIMI_K31_PRO,
                 "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600},
                {"name": "second", "provider": "nvidia", "model": run_chain.NVIDIA_GLM53_FLASH,
                 "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600},
            ]), encoding="utf-8")

            def fake_run_route(route, **kwargs):
                if route["name"] == "first":
                    (workspace / "README.md").write_text("rejected work\n", encoding="utf-8")
                    return {"route": "first", "exit": 0, "error": None}
                # gate-reject обязан сбросить workspace: второй маршрут видит base.
                self.assertEqual(
                    (workspace / "README.md").read_text(encoding="utf-8"), "base\n"
                )
                (workspace / "README.md").write_text("second partial\n", encoding="utf-8")
                return {"route": "second", "exit": 1, "error": "truncated"}

            def fake_patch(base_dir, workspace_dir, path):
                path.write_text(
                    (workspace_dir / "README.md").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                return path, ["README.md"]

            def subagent(*args, **kwargs):
                if kwargs["kind"] == "review":
                    return {"status": "completed", "result": "FAIL: broken"}
                return {"status": "completed", "result": "explore done"}

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "13", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                    mock.patch.object(run_chain, "run_route", side_effect=fake_run_route), \
                    mock.patch.object(run_chain, "make_patch", side_effect=fake_patch), \
                    mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=subagent):
                self.assertEqual(run_chain._main(argv), 0)
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "partial")
            self.assertIn("second partial", (out / "patch.diff").read_text(encoding="utf-8"))

    def test_timeout_error_reports_actual_attempt_timeout(self) -> None:
        """TimeoutExpired: в сообщении фактический лимит попытки, не исходный."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}

            def fake_run(cmd, **kwargs):
                if len(cmd) > 1 and cmd[1] == "run":
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain.subprocess, "run", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                    deadline=time.monotonic() + 5.5,
                )
            # Остаток бюджета (5s), а не полный timeout маршрута (10s).
            self.assertEqual(attempt["error"], "timeout after 5s")
            self.assertIn("timeout after 5s", (out / "route-r.log").read_text(encoding="utf-8"))

    def test_partial_disabled_routes(self) -> None:
        # Test that partial disabled routes still work
        chain = [
            {"name": "route1", "provider": "nvidia", "model": "m1", "key_env": "NVIDIA_API_KEY"},
            {"name": "route2", "provider": "nvidia", "model": "m2", "key_env": "NVIDIA_API_KEY"},
            {"name": "route3", "provider": "nvidia", "model": "m3", "key_env": "NVIDIA_API_KEY"},
        ]
        disabled = {"route1"}
        available = [r for r in chain if r["name"] not in disabled]
        self.assertEqual(len(available), 2)
        self.assertEqual(available[0]["name"], "route2")
        self.assertEqual(available[1]["name"], "route3")


if __name__ == "__main__":
    unittest.main()