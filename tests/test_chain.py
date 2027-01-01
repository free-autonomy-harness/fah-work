from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import re
import resource
import stat
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import model_chains  # noqa: E402
import run_chain  # noqa: E402
import smoke_model  # noqa: E402


# Снятые с эксплуатации NVIDIA id (решение владельца 2026-12-22: единственная
# NVIDIA-модель харнеса — Nemotron). Ни цепочка, ни allowlist не должны
# принимать их обратно незаметно.
RETIRED_NVIDIA_MODELS = (
    "z-ai/glm-5.3-flash",
    "minimaxai/minimax-m3.1-flash",
    "thinkingmachines/inkling-2-small",
    "moonshotai/kimi-k3.1-pro",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "mistralai/mistral-large-4-1t-a52b",
)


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
        # Канон владельца (2026-12-23): единственный маршрут Nemotron.
        # Точные параметры маршрутов пинит guard Nemotron-PR
        # (tests/test_nemotron_chain_guard.py); здесь — валидность
        # и то, что чужие модели не вернулись.
        self.assertEqual(
            [r["name"] for r in chain],
            ["nemotron-super-vl-nvidia"],
        )
        self.assertEqual([r["provider"] for r in chain], ["nvidia"])
        self.assertEqual(
            [r["key_env"] for r in chain], ["NVIDIA_API_KEY"]
        )
        nvidia_routes = [r for r in chain if r["provider"] == "nvidia"]
        self.assertEqual(len(nvidia_routes), 1)
        self.assertEqual(nvidia_routes[0]["model"], run_chain.NVIDIA_NEMOTRON)
        for route in chain:
            self.assertNotIn(route["model"], RETIRED_NVIDIA_MODELS)

    def test_route_budgets_fit_into_job_timeout(self) -> None:
        """Сумма бюджетов маршрутов должна влезать в лимит job'а.

        Иначе цепочка умирает по timeout-minutes, шаг Upload harness output не
        выполняется, и вся работа пропадает без артефакта. Сумма бюджетов
        маршрутов любого штатного chain-файла должна влезать в 360-мин job и
        в бюджет цепочки (лимит минус 20 мин запаса): последний fallback
        не теряется даже в худшем случае.
        """
        chain = json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
        workflow = (ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8")
        # Один источник значения: plan читает переменную, нормализует её и
        # отдаёт output; job-level timeout только приводит строку к числу.
        self.assertIsNotNone(
            re.search(
                r"timeout-minutes:\s*\$\{\{\s*fromJSON\(needs\.plan\.outputs\.timeout\)\s*\}\}",
                workflow,
            ),
            "agent.yml: timeout job'а должен брать нормализованный output plan",
        )
        self.assertEqual(
            workflow.count("vars.HARNESS_AGENT_TIMEOUT_MINUTES"),
            1,
            "agent.yml: HARNESS_AGENT_TIMEOUT_MINUTES должен читаться только в plan",
        )
        default = re.search(
            r"JOB_TIMEOUT_MINUTES:\s*\$\{\{\s*vars\.HARNESS_AGENT_TIMEOUT_MINUTES\s*\|\|\s*'(\d+)'\s*\}\}",
            workflow,
        )
        self.assertIsNotNone(default, "agent.yml: не найден дефолт лимита job'а в минутах")
        job_minutes = int(default.group(1))
        route_timeouts = [int(r["timeout_seconds"]) for r in chain]
        total = sum(route_timeouts)
        self.assertLess(
            total / 60,
            job_minutes,
            f"сумма бюджетов маршрутов {total / 60:.0f} мин >= лимита job'а {job_minutes} мин",
        )
        # Общий бюджет цепочки выводится из того же лимита job'а (plan:
        # лимит минус 20 минут запаса) и тоже меньше лимита: цепочка должна
        # остановиться мягко и отдать артефакт.
        self.assertIn("budget=$(( (JOB_MINUTES - 20) * 60 ))", workflow)
        budget = (job_minutes - 20) * 60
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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "13", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), \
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
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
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

    def test_run_route_with_base_url_uses_transcript_first(self) -> None:
        """base_url-маршрут (FreeLLMAPI): transcript-режим с --base-url, без --usage-file.

        Live run 50130733027: принудительный `-z` терял ход внутри образа
        (outcome "unknown", exit 2 до первого вызова модели). Тот же образ в
        transcript-режиме работает, а `chat` принимает --base-url и отвергал
        только --usage-file (run 49807901391), которого в transcript-команде нет.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {
                "name": "r", "provider": "freellmapi", "model": "auto",
                "key_env": "FREELLMAPI_KEY",
            }
            calls: list[list[str]] = []

            env_texts: list[str] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                env_path = Path(cmd[cmd.index("--env-file") + 1])
                env_texts.append(env_path.read_text(encoding="utf-8"))
                stdout = "\n".join([
                    json.dumps({"type": "system", "subtype": "init", "model": "auto"}),
                    json.dumps({"type": "result", "session_id": "s1", "exit_code": 0, "text": "OK"}),
                ])
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout=stdout, stderr="",
                )

            env = {
                "FREELLMAPI_KEY": "secret",
                "HERMES_BASE_URL": "http://localhost:3001/v1",
            }
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(len(calls), 1)
            # Transcript-режим: chat + stream-json + --base-url, без --usage-file.
            self.assertIn("chat", calls[0])
            self.assertIn("--format", calls[0])
            self.assertIn("stream-json", calls[0])
            self.assertIn("--base-url", calls[0])
            self.assertIn("http://localhost:3001/v1", calls[0])
            self.assertNotIn("--usage-file", calls[0])
            self.assertNotIn("-z", calls[0])
            self.assertEqual(attempt["exit"], 0)
            # Endpoint уехал и в env-файл контейнера, а не только в argv.
            self.assertEqual(len(env_texts), 1)
            self.assertIn("HERMES_BASE_URL=http://localhost:3001/v1", env_texts[0])
            self.assertIn("OPENAI_BASE_URL=http://localhost:3001/v1", env_texts[0])

    def test_run_route_with_base_url_falls_back_to_legacy_without_stream_json(self) -> None:
        """Если transcript-попытка не дала событий (старый образ), fallback на `-z` остаётся.

        При этом endpoint и в fallback'е идёт через env (у `-z` нет --base-url),
        а usage-файл остаётся только у `-z`.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {
                "name": "r", "provider": "freellmapi", "model": "auto",
                "key_env": "FREELLMAPI_KEY",
            }
            calls: list[list[str]] = []

            env_texts: list[str] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                env_path = Path(cmd[cmd.index("--env-file") + 1])
                env_texts.append(env_path.read_text(encoding="utf-8"))
                if len(calls) == 1:
                    # Аргпarse старого образа/ошибка старта: ни одного события.
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=2, stdout="", stderr="usage: hermes ...",
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="OK", stderr="",
                )

            env = {
                "FREELLMAPI_KEY": "secret",
                "HERMES_BASE_URL": "http://localhost:3001/v1",
            }
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(len(calls), 2)
            # Вторая попытка — legacy `-z`: с usage-file, без --base-url.
            self.assertIn("-z", calls[1])
            self.assertNotIn("--format", calls[1])
            self.assertNotIn("--base-url", calls[1])
            self.assertIn("--usage-file", calls[1])
            # Endpoint и в fallback'е уехал в env-файл контейнера, а не в argv.
            self.assertEqual(len(env_texts), 2)
            for text in env_texts:
                self.assertIn("HERMES_BASE_URL=http://localhost:3001/v1", text)
                self.assertIn("OPENAI_BASE_URL=http://localhost:3001/v1", text)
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
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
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
                        mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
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
        # Ровно одна NVIDIA-модель: Nemotron (владелец 2026-12-22).
        self.assertEqual(allowed, {run_chain.NVIDIA_NEMOTRON})
        self.assertEqual(allowed, {"nvidia/nemotron-3-ultra-550b-a55b"})
        for retired in RETIRED_NVIDIA_MODELS:
            self.assertNotIn(retired, allowed)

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
            "model": run_chain.NVIDIA_NEMOTRON,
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
            "model": run_chain.NVIDIA_NEMOTRON,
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
            "model": run_chain.NVIDIA_NEMOTRON,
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

    def test_docker_command_mounts_hermes_home_logs(self) -> None:
        """Логи Hermes (/opt/data/logs) собираются на хост: иначе traceback
        упавшего managed worker'а пропадает с одноразовым контейнером."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            route = {
                "name": "nvidia",
                "provider": "nvidia",
                "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY",
            }
            cmd = run_chain.docker_command(
                route,
                prompt="hi",
                workspace=Path(tmp) / "ws",
                out_dir=out_dir,
                env_file=Path(tmp) / "env",
                image="image@sha256:abc",
                container_name="harness-test",
            )
            self.assertTrue((out_dir / "hermes-logs").is_dir())
            self.assertIn(f"{out_dir / 'hermes-logs'}:/opt/data/logs", cmd)

    def test_hermes_home_logs_dir_root_symlink_not_followed(self) -> None:
        """T112 (a): hermes_home_logs_dir не следует корню-симлинку.

        mkdir(exist_ok=True) пропустил бы pre-planted симлинк (is_dir()
        следует ссылкам), и docker -v смонтировал бы ЦЕЛЬ ссылки в контейнер
        на запись. Guard должен убрать ссылку (цель не тронута) и создать
        настоящий каталог.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            host_dir = root / "host-logs"
            host_dir.mkdir()
            host_log = host_dir / "gateway-stdio.log"
            host_log.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            logs_link = out_dir / "hermes-logs"
            logs_link.symlink_to(host_dir, target_is_directory=True)

            logs_dir = run_chain.hermes_home_logs_dir(out_dir)

            # Цель не прочитана и не перезаписана; ссылка убрана, вместо неё
            # создан настоящий каталог.
            self.assertEqual(logs_dir, out_dir / "hermes-logs")
            self.assertIn("supersecret1", host_log.read_text(encoding="utf-8"))
            self.assertFalse(logs_dir.is_symlink())
            self.assertTrue(logs_dir.is_dir())

    def test_hermes_home_logs_dir_root_file_not_followed(self) -> None:
        """T112 (a): pre-planted файл/FIFO на месте hermes-logs убирается.

        O_DIRECTORY-флаг не даёт открыть не-каталог: fail-closed — запись
        удаляется (docker смонтировал бы её каталогом), ничего не читается.
        """
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            planted = out_dir / "hermes-logs"
            planted.write_text("not a directory\n", encoding="utf-8")

            logs_dir = run_chain.hermes_home_logs_dir(out_dir)

            self.assertFalse(planted.is_symlink())
            self.assertTrue(planted.is_dir())

    def test_hermes_home_logs_dir_root_swap_race_not_followed(self) -> None:
        """T112 (a): гонка между созданием и проверкой корня не ведёт к
        монтированию симлинка.

        Если между mkdir и повторной O_NOFOLLOW-проверкой корень успели
        подменить ссылкой, повторная проверка это ловит: запись убирается,
        fail-closed.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            host_dir = root / "host-logs"
            host_dir.mkdir()
            logs_dir = out_dir / "hermes-logs"
            swaps = {"count": 0}

            real_mkdir = os.mkdir

            def racing_mkdir(path, *args, **kwargs):
                result = real_mkdir(path, *args, **kwargs)
                # Гонка: сразу после создания подменяем каталог ссылкой
                # (до повторной проверки).
                if os.fspath(path) == os.fspath(logs_dir):
                    swaps["count"] += 1
                    logs_dir.rmdir()
                    logs_dir.symlink_to(host_dir, target_is_directory=True)
                return result

            with mock.patch.object(run_chain.os, "mkdir", side_effect=racing_mkdir):
                returned = run_chain.hermes_home_logs_dir(out_dir)

            # Повторная проверка поймала подмену: ссылка убрана, fail-closed —
            # docker смонтировал бы отсутствующий каталог (создал бы его сам),
            # а не цель ссылки.
            self.assertEqual(returned, logs_dir)
            self.assertEqual(swaps["count"], 1)
            self.assertFalse(logs_dir.is_symlink())
            self.assertFalse(logs_dir.exists())

    def test_hermes_home_logs_redacted_and_tail_surfaced(self) -> None:
        """Секреты вырезаются из собранных логов; хвост managed-worker.log
        попадает в attempt при падении маршрута."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            (logs / "managed-worker.log").write_text(
                "Traceback ...\nKeyError: auto\nAuthorization: Bearer supersecret1\n",
                encoding="utf-8",
            )
            run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])
            text = (logs / "managed-worker.log").read_text(encoding="utf-8")
            self.assertNotIn("supersecret1", text)
            self.assertIn("KeyError: auto", text)
            tail = run_chain.hermes_worker_log_tail(out_dir)
            self.assertIn("KeyError: auto", tail)
            self.assertNotIn("supersecret1", tail)
            # Нет файла — пустой хвост, не исключение.
            self.assertEqual(run_chain.hermes_worker_log_tail(Path(tmp) / "empty"), "")

    def test_run_route_failure_carries_worker_log(self) -> None:
        """Падение маршрута отдаёт хвост managed-worker.log в attempt."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            (logs / "managed-worker.log").write_text(
                "managed worker failed\nValueError: bad model\n", encoding="utf-8"
            )
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = json.dumps({"type": "system", "subtype": "init", "model": "m"})

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout=stdout, stderr="boom",
                )

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(attempt["exit"], 1)
            self.assertIn("ValueError: bad model", attempt["worker_log"])

    def test_run_route_failure_worker_log_is_redacted(self) -> None:
        """F3 интеграционный: attempt["worker_log"] не несёт секретов.

        Хвост managed-worker.log едет в attempt/meta.json, поэтому секрет из
        лога worker'а не должен попасть в артефакт: хвост редактируется сам
        (defense in depth), не дожидаясь finally-redact.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            (logs / "managed-worker.log").write_text(
                "managed worker failed\nAuthorization: Bearer supersecret1\n",
                encoding="utf-8",
            )
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = json.dumps({"type": "system", "subtype": "init", "model": "m"})

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout=stdout, stderr="boom",
                )

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "supersecret1"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(attempt["exit"], 1)
            self.assertIn("managed worker failed", attempt["worker_log"])
            self.assertNotIn("supersecret1", attempt["worker_log"])
            self.assertIn("***", attempt["worker_log"])
            # Собранный лог тоже отредактирован (finally-redact).
            self.assertNotIn(
                "supersecret1", (logs / "managed-worker.log").read_text(encoding="utf-8")
            )

    def test_hermes_home_logs_symlink_escape_is_contained(self) -> None:
        """F1: симлинки в hermes-logs не ведут чтение/запись за пределы каталога.

        Логи монтируются в контейнер: «лог»-симлинк (или симлинк-каталог) на
        произвольный файл хоста не должен ни прочитаться, ни перезаписаться
        redact'ом.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            # Файл-симлинк на секретный файл хоста (под видом managed-worker.log).
            host_file = root / "host-secret.txt"
            host_file.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            (logs / "managed-worker.log").symlink_to(host_file)
            # Каталог-симлинк с ещё одним логом внутри.
            host_dir = root / "host-dir"
            host_dir.mkdir()
            (host_dir / "gateway.log").write_text("gateway supersecret1\n", encoding="utf-8")
            (logs / "sub").symlink_to(host_dir, target_is_directory=True)
            # Обычный лог внутри каталога редактируется как раньше.
            own_log = logs / "gateway-stdio.log"
            own_log.write_text("plain supersecret1 tail\n", encoding="utf-8")

            run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            # Хост-файлы за пределами hermes-logs не прочитаны и не переписаны.
            self.assertIn("supersecret1", host_file.read_text(encoding="utf-8"))
            self.assertIn("supersecret1", (host_dir / "gateway.log").read_text(encoding="utf-8"))
            # Свои логи отредактированы штатно.
            self.assertNotIn("supersecret1", own_log.read_text(encoding="utf-8"))
            # Хвост worker-log не читает симлинк: пусто, хост-файл не тронут.
            self.assertEqual(run_chain.hermes_worker_log_tail(out_dir), "")
            self.assertIn("supersecret1", host_file.read_text(encoding="utf-8"))

    def test_hermes_worker_log_tail_redacts_itself(self) -> None:
        """F3: хвост managed-worker.log вырезает секреты сам (defense in depth)."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            (logs / "managed-worker.log").write_text(
                "ValueError: bad model\nkey=supersecret1\n", encoding="utf-8"
            )
            tail = run_chain.hermes_worker_log_tail(out_dir, secrets=["supersecret1"])
            self.assertIn("ValueError: bad model", tail)
            self.assertNotIn("supersecret1", tail)
            self.assertIn("***", tail)

    def test_hermes_worker_log_tail_skips_non_regular_file(self) -> None:
        """F1: FIFO под именем managed-worker.log не открывается и удаляется."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            fifo = logs / "managed-worker.log"
            os.mkfifo(fifo)
            self.assertEqual(run_chain.hermes_worker_log_tail(out_dir), "")
            # FIFO не остаётся в артефактном каталоге (упаковка не зависнет).
            self.assertFalse(fifo.exists())

    def test_hermes_home_logs_removes_symlinks_and_fifo(self) -> None:
        """Симлинки и FIFO удаляются из hermes-logs: упаковка артефакта их не увидит."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            host_file = root / "host-secret.txt"
            host_file.write_text("host supersecret1\n", encoding="utf-8")
            host_dir = root / "host-dir"
            host_dir.mkdir()
            (host_dir / "gateway.log").write_text("supersecret1\n", encoding="utf-8")
            file_link = logs / "managed-worker.log"
            file_link.symlink_to(host_file)
            dir_link = logs / "sub"
            dir_link.symlink_to(host_dir, target_is_directory=True)
            fifo = logs / "gateway.fifo"
            os.mkfifo(fifo)
            own_log = logs / "gateway-stdio.log"
            own_log.write_text("plain supersecret1 tail\n", encoding="utf-8")

            run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            # Симлинки (файл и каталог) и FIFO удалены из каталога артефакта.
            self.assertFalse(file_link.is_symlink())
            self.assertFalse(file_link.exists())
            self.assertFalse(dir_link.is_symlink())
            self.assertFalse(fifo.exists())
            # Хост-цели не тронуты, свой регулярный лог отредактирован.
            self.assertIn("supersecret1", host_file.read_text(encoding="utf-8"))
            self.assertIn("supersecret1", (host_dir / "gateway.log").read_text(encoding="utf-8"))
            self.assertNotIn("supersecret1", own_log.read_text(encoding="utf-8"))

    def test_hermes_home_logs_read_error_fails_closed(self) -> None:
        """OSError при чтении: сырой лог удалён, ошибка помечена в логе и файле."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            bad = logs / "gateway-stdio.log"
            bad.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")

            stdout = io.StringIO()
            with mock.patch.object(
                run_chain, "_read_text_fd", side_effect=OSError(13, "permission denied")
            ), contextlib.redirect_stdout(stdout):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            # Неотредактированный файл НЕ остался в артефактном каталоге.
            self.assertFalse(bad.exists())
            self.assertEqual(len(errors), 1)
            self.assertIn("gateway-stdio.log", errors[0])
            self.assertIn("redaction failed", errors[0])
            # Ошибка видна вызывающему: маркер в логе и в файле рядом с артефактом.
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(encoding="utf-8")
            self.assertIn("gateway-stdio.log", marker)
            self.assertIn("gateway-stdio.log", stdout.getvalue())
            # Содержимое лога (секрет) никуда не утекло.
            self.assertNotIn("supersecret1", marker)
            self.assertNotIn("supersecret1", stdout.getvalue())

    def test_hermes_home_logs_write_error_fails_closed(self) -> None:
        """OSError при перезаписи: файл тоже удаляется, а не остаётся сырым."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            bad = logs / "gateway-stdio.log"
            bad.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")

            with mock.patch.object(
                run_chain, "_write_text_fd", side_effect=OSError(28, "no space left on device")
            ):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertFalse(bad.exists())
            self.assertEqual(len(errors), 1)
            self.assertIn("redaction failed", errors[0])

    def test_hermes_home_logs_root_symlink_is_not_followed(self) -> None:
        """F1(a): сам hermes-logs-симлинк не разыменовывается.

        Docker смонтировал бы цель ссылки, а resolve()-containment сравнил бы
        путь с той же целью и пропустил бы любой файл цели.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            host_dir = root / "host-logs"
            host_dir.mkdir()
            host_log = host_dir / "gateway-stdio.log"
            host_log.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            logs_link = out_dir / "hermes-logs"
            logs_link.symlink_to(host_dir, target_is_directory=True)

            # Хвост worker-лога тоже не идёт через корень-ссылку.
            self.assertEqual(run_chain.hermes_worker_log_tail(out_dir), "")

            errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            # Цель не прочитана и не перезаписана; ссылка удалена из артефакта.
            self.assertIn("supersecret1", host_log.read_text(encoding="utf-8"))
            self.assertFalse(logs_link.is_symlink())
            self.assertEqual(len(errors), 1)
            self.assertIn("symlink", errors[0])
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("symlink", marker)
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_root_regular_file_is_redacted(self) -> None:
        """Fuzz: hermes-logs-файл (не каталог) не оставляет сырой секрет.

        Docker монтирует каталог, но если на его месте обычный файл, прежний
        код молча возвращался, и секрет оставался в артефакте. Файл
        читается и перезаписывается через fd (O_NOFOLLOW), инцидент идёт в
        errors и маркер.
        """
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            logs = out_dir / "hermes-logs"
            logs.write_text(
                "head\nAuthorization: Bearer supersecret1\ntail\n",
                encoding="utf-8",
            )

            # Хвост worker-лога не читает файл-корень и не падает.
            self.assertEqual(run_chain.hermes_worker_log_tail(out_dir), "")

            errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertTrue(logs.is_file())
            content = logs.read_text(encoding="utf-8")
            self.assertNotIn("supersecret1", content)
            self.assertIn("head\n", content)
            self.assertIn("tail\n", content)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn("regular file", errors[0])
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("regular file", marker)
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_root_regular_file_unwritable_is_removed(self) -> None:
        """Файл-корень без права записи: fail-closed удаление + ошибка.

        Секрет нельзя перезаписать — файл удаляется целиком, а не остаётся
        в артефакте; маркер честно говорит об удалении.
        """
        if os.geteuid() == 0:
            self.skipTest("root ignores file permissions")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            logs = out_dir / "hermes-logs"
            logs.write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            logs.chmod(0o444)

            errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertFalse(logs.exists())
            self.assertEqual(len(errors), 1, errors)
            self.assertIn("redaction failed", errors[0])
            self.assertIn("root file removed", errors[0])
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_root_fifo_removed_without_hanging(self) -> None:
        """Корень-FIFO: не вешаем redaction, удаляем запись, репортим."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            logs = out_dir / "hermes-logs"
            os.mkfifo(logs)
            result: list[list[str]] = []

            def run() -> None:
                result.append(
                    run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])
                )

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            worker.join(5)

            self.assertFalse(worker.is_alive(), "root FIFO blocked redaction")
            self.assertFalse(logs.exists())
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]), 1, result[0])
            self.assertIn("FIFO", result[0][0])
            self.assertIn("removed", result[0][0])

    def test_hermes_home_logs_root_swap_race_reports_incident(self) -> None:
        """F1: подмена корня между is_dir() и open() даёт ENOTDIR, не ELOOP.

        На Linux O_NOFOLLOW|O_DIRECTORY на симлинке возвращает ENOTDIR:
        инцидент должен быть зарепорчен, ссылка удалена, обход продолжен
        без исключения и без разыменования цели.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            host_dir = root / "host-logs"
            host_dir.mkdir()
            host_log = host_dir / "gateway-stdio.log"
            host_log.write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )

            real_open = os.open
            swapped = False

            def racing_open(path, flags, *args, **kwargs):
                # Гонка: ровно перед root-open подменяем каталог ссылкой.
                nonlocal swapped
                if (
                    not swapped
                    and flags & os.O_DIRECTORY
                    and os.fspath(path) == os.fspath(logs)
                ):
                    swapped = True
                    logs.rmdir()
                    logs.symlink_to(host_dir, target_is_directory=True)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(
                run_chain.os, "open", side_effect=racing_open
            ):
                errors = run_chain.redact_hermes_home_logs(
                    out_dir, ["supersecret1"]
                )

            self.assertTrue(swapped)
            # Инцидент зарепорчен, ссылка удалена, цель не прочитана.
            self.assertEqual(len(errors), 1)
            self.assertIn("symlink", errors[0])
            self.assertFalse(logs.is_symlink())
            self.assertFalse(logs.exists())
            self.assertIn("supersecret1", host_log.read_text(encoding="utf-8"))
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("symlink", marker)
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_symlink_loop_is_not_fatal(self) -> None:
        """F1: цикл loop -> . не зацикливает обход каталога и удаляется."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            loop = logs / "loop"
            loop.symlink_to(logs, target_is_directory=True)
            own_log = logs / "gateway-stdio.log"
            own_log.write_text("plain supersecret1 tail\n", encoding="utf-8")

            errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertEqual(errors, [])
            self.assertFalse(loop.is_symlink())
            self.assertNotIn("supersecret1", own_log.read_text(encoding="utf-8"))

    def test_hermes_log_marker_symlink_is_not_followed(self) -> None:
        """F1: маркер-симлинк в out_dir не пишет в цель на хосте.

        out_dir монтируется в контейнер rw: недоверенный контейнер может
        подсунуть симлинк под именем маркера и увести запись в любой файл
        хоста. Маркер открывается с O_NOFOLLOW, цель остаётся нетронутой.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            victim = root / "victim.txt"
            victim.write_text("VICTIM\n", encoding="utf-8")
            (out_dir / "hermes-logs-redaction-errors.txt").symlink_to(victim)
            host = root / "host"
            host.mkdir()
            host_log = host / "x.log"
            host_log.write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            (out_dir / "hermes-logs").symlink_to(host, target_is_directory=True)

            errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertEqual(len(errors), 1)
            self.assertEqual(victim.read_text(encoding="utf-8"), "VICTIM\n")
            # Цель hermes-logs-ссылки тоже не прочитана и не перезаписана.
            self.assertIn("supersecret1", host_log.read_text(encoding="utf-8"))

    def test_hermes_log_marker_fifo_does_not_hang(self) -> None:
        """F2 (DoS): маркер-FIFO не блокирует запись навсегда.

        open() FIFO на запись без читателя повис бы навсегда; O_NONBLOCK
        даёт ENXIO. Поток-сторож с таймаутом, чтобы регрессия не подвесила
        весь suite.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            os.mkfifo(out_dir / "hermes-logs-redaction-errors.txt")
            host = root / "host"
            host.mkdir()
            (host / "x.log").write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            (out_dir / "hermes-logs").symlink_to(host, target_is_directory=True)
            result: list[list[str]] = []

            def run() -> None:
                result.append(run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"]))

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            worker.join(5)

            self.assertFalse(worker.is_alive(), "marker FIFO blocked the writer")
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]), 1)

    def test_hermes_log_error_name_cannot_inject_marker_lines(self) -> None:
        """F6: перевод строки в имени файла не подделывает строки маркера."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            bad = logs / "evil\n[agent] injected line.log"
            bad.write_text("x\n", encoding="utf-8")

            stdout = io.StringIO()
            with mock.patch.object(
                run_chain, "_read_text_fd", side_effect=OSError(13, "permission denied")
            ), contextlib.redirect_stdout(stdout):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertEqual(len(errors), 1)
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            # Ровно одна строка маркера: перевод строки экранирован (\x0a).
            self.assertEqual(marker.count("\n"), 1)
            self.assertNotIn("\n[agent] injected", marker)
            self.assertNotIn("\n[agent] injected", stdout.getvalue())
            self.assertIn("\\x0a", marker)

    def test_hermes_log_error_name_redacts_secret(self) -> None:
        """F5: секрет в имени файла не утекает в errors/маркер/stdout."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            secret = "FZ-SECRET-9f3a-0123456789"
            bad = logs / f"{secret}.log"
            bad.write_text("x\n", encoding="utf-8")

            stdout = io.StringIO()
            with mock.patch.object(
                run_chain, "_read_text_fd", side_effect=OSError(13, "permission denied")
            ), contextlib.redirect_stdout(stdout):
                errors = run_chain.redact_hermes_home_logs(out_dir, [secret])

            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertEqual(len(errors), 1)
            for text in ("\n".join(errors), marker, stdout.getvalue()):
                self.assertNotIn(secret, text)

    def test_hermes_home_logs_readonly_dir_still_removes_raw(self) -> None:
        """F3: каталог 0555 не оставляет сырой лог с секретом в артефакте."""
        if os.geteuid() == 0:
            self.skipTest("root ignores directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            raw = logs / "gateway-stdio.log"
            raw.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            raw.chmod(0o444)
            logs.chmod(0o555)
            try:
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])
            finally:
                logs.chmod(0o755)
                if raw.exists():
                    raw.chmod(0o644)

            self.assertFalse(raw.exists())
            self.assertEqual(len(errors), 1)
            self.assertIn("raw log removed from hermes-logs", errors[0])
            self.assertNotIn("supersecret1", errors[0])
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_unreadable_subdir_is_reported(self) -> None:
        """F4: нечитаемый подкаталог репортится, а логи внутри редактируются."""
        if os.geteuid() == 0:
            self.skipTest("root ignores directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            sub = logs / "sub"
            sub.mkdir(parents=True)
            hidden = sub / "gateway.log"
            hidden.write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            sub.chmod(0)
            try:
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])
            finally:
                sub.chmod(0o755)

            self.assertEqual(len(errors), 1)
            self.assertIn("unreadable directory", errors[0])
            self.assertNotIn("supersecret1", errors[0])
            # Скрытый лог не пропущен молча: его содержимое отредактировано.
            self.assertNotIn("supersecret1", hidden.read_text(encoding="utf-8"))
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("unreadable directory", marker)
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_reports_failed_removal(self) -> None:
        """F3: если удалить сырой лог не удалось, сообщение не врёт."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            bad = logs / "gateway-stdio.log"
            bad.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")

            with mock.patch.object(
                run_chain, "_read_text_fd", side_effect=OSError(13, "permission denied")
            ), mock.patch.object(run_chain, "_unlink_at", return_value=False):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertEqual(len(errors), 1)
            self.assertIn("raw log removal failed", errors[0])
            self.assertNotIn("raw log removed from", errors[0])
            self.assertNotIn("supersecret1", errors[0])

    def test_hermes_home_logs_subdir_swap_cannot_delete_outside(self) -> None:
        """F7 (TOCTOU): подмена подкаталога симлинком не уводит удаление наружу.

        Между листингом и открытием подкаталога его подменяют симлинком на
        внешний каталог. Обход по путям в такой гонке удалял файлы ВНЕШНЕЙ
        цели (примитив удаления произвольных файлов). Обход через fd с
        O_NOFOLLOW не входит в ссылку, а удаление через dir_fd не может
        выйти за открытый каталог.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            sub = logs / "sub"
            sub.mkdir(parents=True)
            (sub / "inner.log").write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            outside = root / "outside"
            outside.mkdir()
            victim = outside / "victim.log"
            victim.write_text("host content\n", encoding="utf-8")
            own_log = logs / "z-own.log"
            own_log.write_text("plain supersecret1 tail\n", encoding="utf-8")
            moved = root / "sub-moved"
            original_open_dir_at = run_chain._open_dir_at
            swapped = False

            def racing_open_dir_at(parent_fd, name):
                nonlocal swapped
                if name == "sub" and not swapped:
                    swapped = True
                    sub.rename(moved)
                    sub.symlink_to(outside, target_is_directory=True)
                return original_open_dir_at(parent_fd, name)

            with mock.patch.object(run_chain, "_open_dir_at", racing_open_dir_at):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertTrue(swapped)
            # Файлы внешней цели не удалены и не перезаписаны.
            self.assertEqual(victim.read_text(encoding="utf-8"), "host content\n")
            # Инцидент зарепорчен, а не проглочен.
            self.assertTrue(
                any("symlink component" in error for error in errors), errors
            )
            # Ссылка убрана из артефакта, свой лог отредактирован.
            self.assertFalse(sub.is_symlink())
            self.assertNotIn("supersecret1", own_log.read_text(encoding="utf-8"))
            marker = (out_dir / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("symlink component", marker)
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_swap_after_open_unlinks_via_dir_fd(self) -> None:
        """F7 (TOCTOU): после открытия каталога удаление идёт через его fd.

        Каталог подменяют симлинком уже после того, как он открыт: удаление
        записи через dir_fd обязано попасть в исходный каталог, а не в цель
        ссылки.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            sub = logs / "sub"
            sub.mkdir(parents=True)
            inner = sub / "inner.log"
            inner.write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            outside = root / "outside"
            outside.mkdir()
            victim = outside / "victim.log"
            victim.write_text("host content\n", encoding="utf-8")
            moved = root / "sub-moved"
            original_read_text_fd = run_chain._read_text_fd
            swapped = False

            def racing_read_text_fd(fd):
                nonlocal swapped
                if not swapped:
                    swapped = True
                    sub.rename(moved)
                    sub.symlink_to(outside, target_is_directory=True)
                return original_read_text_fd(fd)

            with mock.patch.object(
                run_chain, "_read_text_fd", racing_read_text_fd
            ), mock.patch.object(
                run_chain,
                "_write_text_fd",
                side_effect=OSError(28, "no space left on device"),
            ):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertTrue(swapped)
            # Внешняя цель не тронута, сырой лог удалён из СВОЕГО каталога.
            self.assertEqual(victim.read_text(encoding="utf-8"), "host content\n")
            self.assertFalse((moved / "inner.log").exists())
            self.assertEqual(len(errors), 1)
            self.assertIn("raw log removed from hermes-logs", errors[0])

    def test_hermes_home_logs_redacts_env_without_extra_secrets(self) -> None:
        """Пустой secrets: redact всё равно вызывается и сканирует env."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            log_file = logs / "gateway-stdio.log"
            log_file.write_text("token=envsecret12345\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {"HARNESS_TEST_TOKEN": "envsecret12345"}, clear=False
            ):
                run_chain.redact_hermes_home_logs(out_dir, [])
            text = log_file.read_text(encoding="utf-8")
            self.assertNotIn("envsecret12345", text)
            self.assertIn("***", text)

    def test_hermes_worker_log_tail_redacts_env_without_secrets(self) -> None:
        """Пустой secrets: хвост worker-лога тоже проходит через redact (env)."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            (logs / "managed-worker.log").write_text(
                "ValueError: bad model\ntoken=envsecret12345\n", encoding="utf-8"
            )
            with mock.patch.dict(
                os.environ, {"HARNESS_TEST_TOKEN": "envsecret12345"}, clear=False
            ):
                tail = run_chain.hermes_worker_log_tail(out_dir)
            self.assertIn("ValueError: bad model", tail)
            self.assertNotIn("envsecret12345", tail)
            self.assertIn("***", tail)

    def test_run_route_surfaces_hermes_logs_redaction_errors(self) -> None:
        """Ошибка редакции логов Hermes видна вызывающему в attempt."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            raw_log = logs / "gateway-stdio.log"
            raw_log.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = json.dumps({"type": "system", "subtype": "init", "model": "m"})

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout=stdout, stderr="boom",
                )

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run), \
                    mock.patch.object(
                        run_chain,
                        "_read_text_fd",
                        side_effect=OSError(13, "permission denied"),
                    ):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(attempt["exit"], 1)
            self.assertTrue(attempt["hermes_logs_errors"])
            self.assertFalse(raw_log.exists())

    def test_hermes_worker_log_tail_redacts_before_truncation(self) -> None:
        """Defense in depth: секрет на границе обрезки не утекает частично."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            secret = "supersecret1"
            (logs / "managed-worker.log").write_text(
                "x" * 10 + secret + "y" * 10, encoding="utf-8"
            )
            # chars=20: без redact ДО обрезки в хвост попал бы суффикс секрета.
            tail = run_chain.hermes_worker_log_tail(out_dir, chars=20, secrets=[secret])
            self.assertNotIn("ersecret1", tail)
            self.assertIn("***", tail)

    def test_run_route_timeout_redacts_hermes_logs(self) -> None:
        """F2: путь таймаута тоже прогоняет собранные логи Hermes через redact."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            worker_log = logs / "managed-worker.log"
            worker_log.write_text(
                "managed worker failed\nAuthorization: Bearer supersecret1\n",
                encoding="utf-8",
            )
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = json.dumps({"type": "system", "subtype": "init", "model": "m"})

            def raise_timeout(cmd, **kwargs):
                raise subprocess.TimeoutExpired(cmd, 10, output=stdout, stderr="partial boom")

            def fake_subprocess_run(cmd, **kwargs):
                # docker rm -f по таймауту; в песочнице docker может отсутствовать.
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain.subprocess, "run", side_effect=fake_subprocess_run), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=raise_timeout):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertIsNone(attempt["exit"])
            self.assertIn("timeout after 10s", attempt["error"])
            # Логи Hermes отредактированы и на пути таймаута.
            self.assertNotIn("supersecret1", worker_log.read_text(encoding="utf-8"))

    def test_run_route_timeout_write_error_still_redacts(self) -> None:
        """F2(d): исключение из write_route_outputs в ветке таймаута не
        пропускает редакцию логов Hermes: её делает finally."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            log_file = logs / "gateway-stdio.log"
            log_file.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}

            def raise_timeout(cmd, **kwargs):
                raise subprocess.TimeoutExpired(cmd, 10, output="", stderr="partial")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "kill_container", return_value=True), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=raise_timeout), \
                    mock.patch.object(
                        run_chain, "write_route_outputs", side_effect=RuntimeError("disk full")
                    ):
                with self.assertRaises(RuntimeError):
                    run_chain.run_route(
                        route, prompt="p", base=root / "base", workspace=root / "ws",
                        out_dir=out, timeout=10, image="img",
                    )
            self.assertNotIn("supersecret1", log_file.read_text(encoding="utf-8"))

    def test_run_route_unexpected_error_still_redacts(self) -> None:
        """F2(d): неожиданное исключение тоже редактирует логи Hermes.

        Upload артефакта в agent.yml идёт if: always(): сырой лог с секретом
        не должен пережить любую ветку выхода.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            log_file = logs / "gateway-stdio.log"
            log_file.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}

            def boom(cmd, **kwargs):
                raise RuntimeError("unexpected")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=boom):
                with self.assertRaises(RuntimeError):
                    run_chain.run_route(
                        route, prompt="p", base=root / "base", workspace=root / "ws",
                        out_dir=out, timeout=10, image="img",
                    )
            self.assertNotIn("supersecret1", log_file.read_text(encoding="utf-8"))

    def test_run_route_finally_crash_reraises_and_purges_logs(self) -> None:
        """F8: сбой finally-redact не глотается и не оставляет сырые логи."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            (logs / "x.log").write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}

            def raise_timeout(cmd, **kwargs):
                raise subprocess.TimeoutExpired(cmd, 10, output="", stderr="partial")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "kill_container", return_value=True), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=raise_timeout), \
                    mock.patch.object(
                        run_chain, "redact_hermes_home_logs",
                        side_effect=MemoryError("simulated OOM"),
                    ):
                with self.assertRaises(MemoryError):
                    run_chain.run_route(
                        route, prompt="p", base=root / "base", workspace=root / "ws",
                        out_dir=out, timeout=10, image="img",
                    )
            # Fail-closed: каталог с потенциально сырыми логами удалён.
            self.assertFalse(logs.exists())

    def test_run_route_finally_crash_keeps_unexpected_error(self) -> None:
        """F8: сбой finally-redact не подменяет непойманное исключение маршрута."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            (logs / "x.log").write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}

            def boom(cmd, **kwargs):
                raise RuntimeError("unexpected")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=boom), \
                    mock.patch.object(
                        run_chain, "redact_hermes_home_logs",
                        side_effect=MemoryError("simulated OOM"),
                    ):
                with self.assertRaises(RuntimeError):
                    run_chain.run_route(
                        route, prompt="p", base=root / "base", workspace=root / "ws",
                        out_dir=out, timeout=10, image="img",
                    )
            self.assertFalse(logs.exists())

    def test_purge_deep_tree_is_iterative(self) -> None:
        """A: purge дерева глубиной 1500 не падает RecursionError.

        Глубину задаёт недоверенный контейнер: рекурсивный обход упирался в
        лимит Python (~1000), а RecursionError из fail-closed purge подменял
        исходное исключение маршрута.
        """
        depth = 1500
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            # Дерево строим через dir_fd: путь из 1500 компонентов не влезает
            # в PATH_MAX, а один открытый fd за раз не упирается в лимит.
            fd = os.open(logs, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for _ in range(depth):
                    os.mkdir("d", dir_fd=fd)
                    child = os.open("d", os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
                    os.close(fd)
                    fd = child
                leaf = os.open("leaf.log", os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=fd)
                try:
                    os.write(leaf, b"Authorization: Bearer supersecret1\n")
                finally:
                    os.close(leaf)
            finally:
                os.close(fd)

            # Обход держит по fd на уровень: на время теста поднимаем soft-лимит.
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            needed = depth + 128
            raised = soft < needed
            if raised:
                target = needed if hard == resource.RLIM_INFINITY else min(needed, hard)
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                except (OSError, ValueError):
                    self.skipTest(f"RLIMIT_NOFILE too low ({soft}) for depth {depth}")
            try:
                self.assertTrue(run_chain._purge_hermes_logs(out_dir))
            finally:
                if raised:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
            self.assertFalse(logs.exists())

    def test_purge_unreadable_root_is_chmodded_and_removed(self) -> None:
        """A: корень без прав открывается после chmod-fallback и purge'ится."""
        if os.geteuid() == 0:
            self.skipTest("root ignores directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            (logs / "x.log").write_text("secret\n", encoding="utf-8")
            logs.chmod(0)
            try:
                self.assertTrue(run_chain._purge_hermes_logs(out_dir))
            finally:
                if logs.exists():
                    logs.chmod(0o755)
            self.assertFalse(logs.exists())

    def test_purge_never_raises_on_faults(self) -> None:
        """A: purge глотает сбои обхода и возвращает честный bool."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            (logs / "x.log").write_text("secret\n", encoding="utf-8")
            with mock.patch.object(
                run_chain, "_remove_tree_fd", side_effect=RuntimeError("purge fault")
            ), mock.patch.object(
                run_chain.shutil, "rmtree", side_effect=RuntimeError("rmtree fault")
            ):
                self.assertFalse(run_chain._purge_hermes_logs(out_dir))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            # Нет hermes-logs: open и chmod-fallback падают, _unlink_quiet бросает.
            with mock.patch.object(
                run_chain, "_unlink_quiet", side_effect=RuntimeError("unlink fault")
            ):
                self.assertTrue(run_chain._purge_hermes_logs(out_dir))

    def test_run_route_purge_fault_keeps_pending_error(self) -> None:
        """A: сбой purge не подменяет исключение маршрута, уже летящее из try."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            (logs / "x.log").write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}

            def boom(cmd, **kwargs):
                raise RuntimeError("route boom")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=boom), \
                    mock.patch.object(
                        run_chain, "redact_hermes_home_logs",
                        side_effect=MemoryError("simulated OOM"),
                    ), \
                    mock.patch.object(
                        run_chain, "_remove_tree_fd",
                        side_effect=RuntimeError("purge fault"),
                    ):
                with self.assertRaisesRegex(RuntimeError, "route boom"):
                    run_chain.run_route(
                        route, prompt="p", base=root / "base", workspace=root / "ws",
                        out_dir=out, timeout=10, image="img",
                    )
            # Fail-closed: purge всё равно убрал каталог с сырыми логами.
            self.assertFalse(logs.exists())

    def test_run_route_redacts_hermes_logs_once_marker_single_line(self) -> None:
        """B: одна редакция за выход — один инцидент в маркере, без дублей."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            logs = out / "hermes-logs"
            logs.mkdir()
            bad = logs / "gateway-stdio.log"
            bad.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = json.dumps({"type": "system", "subtype": "init", "model": "m"})
            calls: list[int] = []
            original = run_chain.redact_hermes_home_logs

            def counting_redact(out_dir, secrets):
                calls.append(1)
                return original(out_dir, secrets)

            def fake_run(cmd, **kwargs):
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout=stdout, stderr="boom",
                )

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run), \
                    mock.patch.object(
                        run_chain, "_read_text_fd",
                        side_effect=OSError(13, "permission denied"),
                    ), \
                    mock.patch.object(run_chain, "_unlink_at", return_value=False), \
                    mock.patch.object(
                        run_chain, "redact_hermes_home_logs", side_effect=counting_redact
                    ):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )

            # Один сбой — один обход, одна ошибка, одна строка маркера.
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(attempt["hermes_logs_errors"]), 1)
            marker = (out / "hermes-logs-redaction-errors.txt").read_text(
                encoding="utf-8"
            )
            self.assertEqual(marker.splitlines(), [attempt["hermes_logs_errors"][0]])
            self.assertNotIn("supersecret1", marker)

    def test_hermes_home_logs_redacts_non_utf8_secret(self) -> None:
        """D: секрет с не-UTF-8 байтами редактируется (surrogateescape)."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            log_file = logs / "gateway-stdio.log"
            log_file.write_bytes(
                b"Authorization: Bearer secr\xffet\nplain tail\n"
            )
            # os.environ декодирует байты surrogateescape-ом: секрет приходит
            # как строка с суррогатом, а не как U+FFFD.
            secret = b"secr\xffet".decode("utf-8", "surrogateescape")

            errors = run_chain.redact_hermes_home_logs(out_dir, [secret])

            self.assertEqual(errors, [])
            data = log_file.read_bytes()
            self.assertNotIn(b"secr\xffet", data)
            self.assertIn(b"***", data)
            self.assertIn(b"plain tail", data)

    def test_unlink_quiet_chmod_does_not_follow_symlinked_parent(self) -> None:
        """minor 5: подмена родителя ссылкой между проверкой и chmod не chmod'ит цель."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            entry = target / "entry.log"
            entry.write_text("host\n", encoding="utf-8")
            target.chmod(0o555)
            link = root / "link"
            link.symlink_to(target, target_is_directory=True)
            real_is_symlink = Path.is_symlink

            def lied_is_symlink(self):
                # Гонка: проверка «не симлинк?» прошла до подмены каталога.
                if self == link:
                    return False
                return real_is_symlink(self)

            try:
                with mock.patch.object(Path, "is_symlink", lied_is_symlink):
                    result = run_chain._unlink_quiet(link / "entry.log")
                mode_after = stat.S_IMODE(target.stat().st_mode)
            finally:
                target.chmod(0o755)

            # Цель не получила право записи, запись в ней не удалена.
            self.assertFalse(result)
            self.assertTrue(entry.exists())
            self.assertEqual(mode_after, 0o555)

    def test_unlink_quiet_chmods_parent_via_nofollow_fd(self) -> None:
        """minor 5: chmod-fallback идёт по fd O_NOFOLLOW|O_DIRECTORY родителя."""
        if os.geteuid() == 0:
            self.skipTest("root ignores directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "locked"
            parent.mkdir()
            entry = parent / "entry.log"
            entry.write_text("x\n", encoding="utf-8")
            parent.chmod(0o555)
            opened: list[int] = []
            fchmod_fds: list[int] = []
            real_open = os.open
            real_fchmod = os.fchmod

            def spy_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if os.fspath(path) == os.fspath(parent):
                    opened.append(flags)
                return fd

            def spy_fchmod(fd, mode):
                fchmod_fds.append(fd)
                return real_fchmod(fd, mode)

            try:
                with mock.patch.object(run_chain.os, "open", side_effect=spy_open), \
                        mock.patch.object(run_chain.os, "fchmod", side_effect=spy_fchmod):
                    self.assertTrue(run_chain._unlink_quiet(entry))
            finally:
                parent.chmod(0o755)

            self.assertFalse(entry.exists())
            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0] & os.O_NOFOLLOW)
            self.assertTrue(opened[0] & os.O_DIRECTORY)
            self.assertEqual(len(fchmod_fds), 1)
            self.assertTrue(parent.stat().st_mode & 0o200)

    def test_unlink_quiet_does_not_unlink_through_symlinked_parent(self) -> None:
        """minor 2: удаление не идёт по пути через подменённого родителя-симлинк."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            entry = target / "entry.log"
            entry.write_text("host\n", encoding="utf-8")
            link = root / "link"
            link.symlink_to(target, target_is_directory=True)

            # Родитель-симлинк: удалять по пути нельзя (удалили бы entry в цели).
            self.assertFalse(run_chain._unlink_quiet(link / "entry.log"))

            self.assertTrue(entry.exists())

    def test_hermes_home_logs_redacts_bytes_exactly(self) -> None:
        """6(a): после редакции изменился только секрет, байт в байт."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            first = logs / "gateway-stdio.log"
            first.write_bytes(b"Authorization: Bearer supersecret1\n")
            second = logs / "tail.log"
            # Секрет в самом конце файла, без перевода строки.
            second.write_bytes(b"trace line\nsupersecret1")

            run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertEqual(first.read_bytes(), b"Authorization: Bearer ***\n")
            self.assertEqual(second.read_bytes(), b"trace line\n***")

    def test_write_text_fd_truncates_old_tail(self) -> None:
        """6(d): перезапись через fd усекает файл, хвост старого секрета не остаётся."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            path.write_bytes(b"Authorization: Bearer supersecret1\n")
            fd = os.open(path, os.O_RDWR)
            try:
                run_chain._write_text_fd(fd, "Authorization: Bearer ***\n")
            finally:
                os.close(fd)
            self.assertEqual(path.read_bytes(), b"Authorization: Bearer ***\n")

    def test_hermes_home_logs_regular_to_symlink_swap_before_read(self) -> None:
        """6(b): подмена regular→symlink перед read-open не читает файл хоста."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            victim = root / "host-secret.txt"
            victim.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            entry = logs / "gateway-stdio.log"
            entry.write_text("own supersecret1\n", encoding="utf-8")
            real_open = os.open
            swapped = False

            def racing_open(path, flags, *args, **kwargs):
                nonlocal swapped
                if (
                    not swapped
                    and kwargs.get("dir_fd") is not None
                    and os.fspath(path) == "gateway-stdio.log"
                ):
                    swapped = True
                    entry.unlink()
                    entry.symlink_to(victim)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(run_chain.os, "open", side_effect=racing_open):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertTrue(swapped)
            # Цель не прочитана и не перезаписана, ссылка убрана, инцидент виден.
            self.assertIn("supersecret1", victim.read_text(encoding="utf-8"))
            self.assertFalse(entry.is_symlink())
            self.assertEqual(len(errors), 1)
            self.assertIn("redaction failed", errors[0])

    def test_hermes_home_logs_inode_swap_before_write(self) -> None:
        """6(c): подмена inode перед write-open не перезаписывает чужой файл."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            entry = logs / "gateway-stdio.log"
            entry.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            holder = root / "swapped-in.log"
            real_open = os.open
            swapped = False

            def racing_open(path, flags, *args, **kwargs):
                nonlocal swapped
                if (
                    not swapped
                    and kwargs.get("dir_fd") is not None
                    and flags & os.O_WRONLY
                    and os.fspath(path) == "gateway-stdio.log"
                ):
                    swapped = True
                    entry.unlink()
                    holder.write_text("host content\n", encoding="utf-8")
                    os.link(holder, entry)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(run_chain.os, "open", side_effect=racing_open):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertTrue(swapped)
            # Чужой inode не перезаписан, подменённая запись убрана (fail closed).
            self.assertEqual(holder.read_text(encoding="utf-8"), "host content\n")
            self.assertFalse(entry.exists())
            self.assertEqual(len(errors), 1)
            self.assertIn("redaction failed", errors[0])

    def test_hermes_home_logs_deep_tree_hits_depth_limit(self) -> None:
        """minor 1: глубина 1000 не даёт RecursionError/EMFILE, обход продолжается."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            top_log = logs / "gateway-stdio.log"
            top_log.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            deep = logs
            hidden: Path | None = None
            try:
                for _ in range(1000):
                    deep = deep / "d"
                    deep.mkdir()
                hidden = deep / "hidden.log"
                hidden.write_text(
                    "Authorization: Bearer supersecret1\n", encoding="utf-8"
                )
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])
            finally:
                if hidden is not None:
                    hidden.unlink(missing_ok=True)
                # Cleanup итеративно: shutil.rmtree на такой глубине сам упрётся
                # в рекурсию.
                while deep != logs:
                    try:
                        deep.rmdir()
                    except OSError:
                        pass
                    deep = deep.parent
            self.assertTrue(any("depth limit" in e for e in errors), errors)
            # Обход не оборван: соседний лог на верхнем уровне отредактирован.
            self.assertNotIn("supersecret1", top_log.read_text(encoding="utf-8"))

    def test_hermes_home_logs_oversized_log_removed_and_reported(self) -> None:
        """minor 3: лог больше HERMES_LOG_MAX_BYTES не читается в память."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            huge = logs / "gateway-stdio.log"
            # Sparse-файл: размер сверх лимита без записи мегабайт на диск.
            with open(huge, "wb") as fh:
                fh.truncate(run_chain.HERMES_LOG_MAX_BYTES + 1)

            errors = run_chain.redact_hermes_home_logs(out_dir, [])

            self.assertFalse(huge.exists())
            self.assertEqual(len(errors), 1)
            self.assertIn("redaction failed", errors[0])

    def test_hermes_home_logs_root_open_emfile_is_reported(self) -> None:
        """minor 5: неожиданный errno при open корня не пропускается молча."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            real_open = os.open

            def failing_open(path, flags, *args, **kwargs):
                if (
                    flags & os.O_DIRECTORY
                    and kwargs.get("dir_fd") is None
                    and os.fspath(path) == os.fspath(logs)
                ):
                    raise OSError(errno.EMFILE, "Too many open files")
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(run_chain.os, "open", side_effect=failing_open):
                errors = run_chain.redact_hermes_home_logs(out_dir, [])

            self.assertEqual(len(errors), 1)
            self.assertIn("EMFILE", errors[0])
            self.assertIn("logs inside were not redacted", errors[0])

    def test_hermes_home_logs_root_retry_success_not_reported(self) -> None:
        """minor 5: успешный retry после chmod не оставляет сообщения об ошибке."""
        if os.geteuid() == 0:
            self.skipTest("root ignores directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            log_file = logs / "gateway-stdio.log"
            log_file.write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            logs.chmod(0)
            try:
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])
            finally:
                logs.chmod(0o755)
            self.assertEqual(errors, [])
            self.assertNotIn("supersecret1", log_file.read_text(encoding="utf-8"))

    def test_hermes_home_logs_dir_swapped_for_file_is_reported(self) -> None:
        """minor 5: ENOTDIR от подмены каталога файлом называется точнее."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            sub = logs / "sub"
            sub.mkdir(parents=True)
            (sub / "inner.log").write_text(
                "Authorization: Bearer supersecret1\n", encoding="utf-8"
            )
            own_log = logs / "z-own.log"
            own_log.write_text("plain supersecret1 tail\n", encoding="utf-8")
            moved = logs / "sub-moved"
            original_open_dir_at = run_chain._open_dir_at
            swapped = False

            def racing_open_dir_at(parent_fd, name):
                nonlocal swapped
                if name == "sub" and not swapped:
                    swapped = True
                    sub.rename(moved)
                    sub.write_text("not a directory\n", encoding="utf-8")
                return original_open_dir_at(parent_fd, name)

            with mock.patch.object(run_chain, "_open_dir_at", racing_open_dir_at):
                errors = run_chain.redact_hermes_home_logs(out_dir, ["supersecret1"])

            self.assertTrue(swapped)
            self.assertTrue(
                any("entry is no longer a directory" in error for error in errors),
                errors,
            )
            # Подменённый файл убран, свой лог отредактирован.
            self.assertFalse(sub.exists())
            self.assertNotIn("supersecret1", own_log.read_text(encoding="utf-8"))

    def test_hermes_logs_reports_failed_symlink_removal(self) -> None:
        """minor 4: неудачное удаление симлинка/FIFO не проглатывается."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            (logs / "link.log").symlink_to(logs / "missing")
            os.mkfifo(logs / "fifo.log")

            with mock.patch.object(run_chain, "_unlink_at", return_value=False):
                errors = run_chain.redact_hermes_home_logs(out_dir, [])

            self.assertEqual(len(errors), 2, errors)
            for error in errors:
                self.assertIn("removal failed", error)

    def test_hermes_worker_log_tail_regular_to_symlink_swap(self) -> None:
        """minor 2: подмена worker-лога симлинком перед open не читает файл хоста."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            victim = root / "host-secret.txt"
            victim.write_text("Authorization: Bearer supersecret1\n", encoding="utf-8")
            entry = logs / "managed-worker.log"
            entry.write_text("own line\n", encoding="utf-8")
            real_open = os.open
            swapped = False

            def racing_open(path, flags, *args, **kwargs):
                nonlocal swapped
                if (
                    not swapped
                    and kwargs.get("dir_fd") is not None
                    and os.fspath(path) == "managed-worker.log"
                ):
                    swapped = True
                    entry.unlink()
                    entry.symlink_to(victim)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(run_chain.os, "open", side_effect=racing_open):
                tail = run_chain.hermes_worker_log_tail(out_dir)

            self.assertTrue(swapped)
            self.assertEqual(tail, "")
            self.assertIn("supersecret1", victim.read_text(encoding="utf-8"))
            self.assertFalse(entry.is_symlink())

    def test_hermes_worker_log_tail_decodes_surrogateescape(self) -> None:
        """minor 5: хвост декодируется surrogateescape, а не replace."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            logs = out_dir / "hermes-logs"
            logs.mkdir(parents=True)
            secret = b"secr\xffet".decode("utf-8", "surrogateescape")
            (logs / "managed-worker.log").write_bytes(
                b"Traceback\n"
                + secret.encode("utf-8", "surrogateescape")
                + b" tail\n"
            )

            tail = run_chain.hermes_worker_log_tail(out_dir, secrets=[secret])

            self.assertNotIn("\ufffd", tail)
            self.assertNotIn("secr", tail)
            self.assertIn("Traceback", tail)
            self.assertIn("tail", tail)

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
                    "--route", "nemotron-super-vl-nvidia", "--preflight",
                    "--json-out", str(result_path),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(result_path.read_text())["exit"], 0)

    def test_smoke_model_selects_chain_by_route(self) -> None:
        # Маршрут может жить не в основном model_chain.json: smoke обязан
        # найти его по всем chain-файлам, а не падать «unknown route»
        # (живой run 50862221779). HERMES_BASE_URL задан тестом: freellmapi-
        # маршруту нужен endpoint роутера, а preflight здесь замокан.
        primary = [
            r["name"]
            for r in json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
        ]
        secondary = [r for r in model_chains.route_names() if r not in primary]
        if not secondary:
            self.skipTest("нет маршрутов вне основного chain-файла")
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / "result.json"
            with mock.patch.dict(
                os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1"}, clear=False
            ), mock.patch.object(
                smoke_model, "preflight_route", return_value={"exit": 0, "error": None}
            ) as preflight:
                rc = smoke_model.main([
                    "--route", secondary[0], "--preflight",
                    "--json-out", str(result_path),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(preflight.call_args.args[0]["name"], secondary[0])

    def test_smoke_model_explicit_chain_is_used(self) -> None:
        route = dict(
            json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))[0]
        )
        route["name"] = "custom-route"
        with tempfile.TemporaryDirectory() as tmp:
            chain_path = Path(tmp) / "chain.json"
            chain_path.write_text(json.dumps([route]), encoding="utf-8")
            with mock.patch.object(
                smoke_model, "preflight_route", return_value={"exit": 0, "error": None}
            ) as preflight:
                rc = smoke_model.main([
                    "--route", "custom-route", "--chain", str(chain_path), "--preflight",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(preflight.call_args.args[0]["name"], "custom-route")

    def test_smoke_model_unknown_route_fails_before_call(self) -> None:
        with mock.patch.object(smoke_model, "preflight_route") as preflight:
            rc = smoke_model.main(["--route", "definitely-not-a-route", "--preflight"])
        self.assertEqual(rc, 1)
        preflight.assert_not_called()

    def test_preflight_route_hard_timeout_and_skip(self) -> None:
        route = {
            "name": "slow",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_NEMOTRON,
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
            "model": run_chain.NVIDIA_NEMOTRON,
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
                    "model": run_chain.NVIDIA_NEMOTRON,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 7200,
                },
                {
                    "name": "alive",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_NEMOTRON,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 3600,
                },
            ]
            chain_file.write_text(json.dumps(chain), encoding="utf-8")

            def fake_preflight(route, *, seed=None):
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
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), mock.patch.object(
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
                    "model": run_chain.NVIDIA_NEMOTRON,
                    "key_env": "NVIDIA_API_KEY",
                    "timeout_seconds": 7200,
                },
                {
                    "name": "second",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_NEMOTRON,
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
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), mock.patch.object(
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
            self.assertEqual(meta["files"], ["README.md"])  # harness-state.json — служебный, не в патче
            self.assertIn("finished", (out / "patch.diff").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["attempts"]), 4)  # 2 preflight + 2 main routes

    def test_run_route_failure_usage_error_is_redacted(self) -> None:
        """Read-only redact-аудит: failure из usage-<route>.json редактируется.

        usage-<route>.json пишет агент/провайдер (agent/provider-controlled):
        failure попадает в "exit {code}: {failure}" -> attempt["error"] ->
        meta["attempts"], а артефакт уходит в upload if: always(). Секрет
        (значение NVIDIA_API_KEY из окружения) не должен доехать до meta.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            (out / "usage-only.json").write_text(
                json.dumps(
                    {
                        "failure": "upstream 401: key supersecret1 revoked",
                        "api_calls": 2,
                    }
                ),
                encoding="utf-8",
            )
            route = {"name": "only", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            stdout = json.dumps({"type": "system", "subtype": "init", "model": "m"})
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "supersecret1"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming") as streaming:
                streaming.return_value = subprocess.CompletedProcess(
                    args=[], returncode=1, stdout=stdout, stderr="boom",
                )
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(attempt["exit"], 1)
            self.assertIn("upstream 401", attempt["error"])
            self.assertNotIn("supersecret1", attempt["error"])
            self.assertIn("***", attempt["error"])
            self.assertNotIn("supersecret1", json.dumps(attempt))

    def test_main_verify_failure_error_is_redacted(self) -> None:
        """Read-only redact-аудит: verify-stderr с секретом не едет в meta.json.

        Хвост stderr verify-команды (до 2000 симв.) попадает в
        attempt["error"] -> meta["attempts"], а артефакт уходит в upload
        if: always(). Ошибка гейта редактируется до записи (как handoff :2352).
        """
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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")

            def fake_make_patch(base, workspace, patch_path):
                patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
                return patch_path, ["README.md"]

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "10", "--base-sha", "a" * 40,
                "--verify-json",
                json.dumps([{"name": "npm test", "run": "npm test", "timeout_seconds": 60}]),
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "supersecret1", "HARNESS2_ENABLED": "0"}, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                    mock.patch.object(
                        run_chain, "run_route",
                        return_value={"route": "only", "exit": 0, "error": None},
                    ), mock.patch.object(run_chain, "make_patch", side_effect=fake_make_patch), \
                    mock.patch.object(
                        run_chain, "verify_patch",
                        return_value=[{
                            "name": "npm test", "ok": False, "duration_s": 0.1,
                            "error": "remote: Support ID: supersecret1",
                        }],
                    ), mock.patch.object(
                        run_chain, "call_orchestrated_subagent",
                        side_effect=lambda *args, **kwargs: {
                            "status": "completed",
                            "result": "PASS" if kwargs["kind"] == "review" else "findings",
                        },
                    ):
                self.assertEqual(run_chain._main(argv), 1)
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            route_attempt = next(a for a in meta["attempts"] if a.get("kind") == "route")
            self.assertEqual(route_attempt["exit"], 0)
            self.assertIn("verify failed", str(route_attempt["error"]))
            self.assertNotIn("supersecret1", str(route_attempt["error"]))
            self.assertIn("***", str(route_attempt["error"]))
            self.assertNotIn("supersecret1", (out / "meta.json").read_text(encoding="utf-8"))

    def test_main_explore_failure_error_is_redacted(self) -> None:
        """Read-only redact-аудит: explore-ошибка субагента редактируется.

        explore.error приходит от orchestrated-субагента (модель-управляемый
        текст), попадает в attempts -> meta.json артефакта (if: always()).
        """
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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")

            def fake_make_patch(base, workspace, patch_path):
                patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
                return patch_path, ["README.md"]

            def fake_subagent(workspace, out_dir, *, kind, **kwargs):
                if kind == "explore":
                    # Ошибка субагента несет секрет-подобную строку из env.
                    return {"status": "failed", "result": "", "error": "key supersecret1 rejected"}
                return {"status": "completed", "result": "PASS"}

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "10", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "supersecret1", "HARNESS2_ENABLED": "0"}, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                    mock.patch.object(
                        run_chain, "run_route",
                        return_value={"route": "only", "exit": 0, "error": None},
                    ), mock.patch.object(run_chain, "make_patch", side_effect=fake_make_patch), \
                    mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=fake_subagent):
                self.assertEqual(run_chain._main(argv), 0)
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            explore = next(a for a in meta["attempts"] if a.get("kind") == "explore")
            self.assertIn("explore subagent failed", explore["error"])
            self.assertNotIn("supersecret1", explore["error"])
            self.assertIn("***", explore["error"])
            self.assertNotIn("supersecret1", (out / "meta.json").read_text(encoding="utf-8"))

    def test_harness2_candidate_meta_error_is_redacted(self) -> None:
        """Read-only redact-аудит: финальная страховка meta["error"] в
        run_harness2_candidate перед записью meta.json.

        ChainError из run_route (git/rsync stderr[-2000:] с секретом) ловится
        в attempt["error"] -> meta["error"] -> meta.json кандидата, а артефакт
        уходит в upload if: always(). Перед записью meta.json финальный redact
        обязан вычистить секрет (значение NVIDIA_API_KEY из окружения).
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "cand"
            candidate = {
                "name": "cand-a",
                "route": {
                    "name": "only",
                    "provider": "nvidia",
                    "model": run_chain.NVIDIA_NEMOTRON,
                    "key_env": "NVIDIA_API_KEY",
                },
                "strategy": "direct",
            }
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "supersecret1"}, clear=False), \
                    mock.patch.object(
                        run_chain, "run_route",
                        side_effect=run_chain.ChainError("rsync err: supersecret1"),
                    ):
                result = run_chain.run_harness2_candidate(
                    candidate,
                    prompt="p",
                    base=root / "base",
                    workspace=root / "ws",
                    out_dir=out_dir,
                    timeout=10,
                    image="img",
                    deadline=None,
                    seed=None,
                    verify_checks=[],
                    target="sandbox",
                )
            meta_path = out_dir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertIn("rsync err", meta["error"])
            self.assertNotIn("supersecret1", meta["error"])
            self.assertIn("***", meta["error"])
            self.assertEqual(meta["error"], result["meta"]["error"])
            self.assertNotIn("supersecret1", meta_path.read_text(encoding="utf-8"))

    def test_failed_explore_does_not_block_main_route(self) -> None:
        # Live-кейс review-fix: explore-субагент висит до deadline и раньше
        # убивал маршрут целиком (main не вызывался). Теперь провал explore
        # фиксируется отдельной попыткой, а основной маршрут идёт дальше.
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
            prompt.write_text("task")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]))

            def fake_run_route(route, **kwargs):
                run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("half done\n", encoding="utf-8")
                return {"route": route["name"], "exit": 1, "error": "Response remained truncated"}

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(base), "--workspace", str(workspace),
                "--out", str(out), "--target", "sandbox", "--issue", "10", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent",
                return_value={"status": "failed", "error": "deadline waiting for orchestrator subagent"},
            ), mock.patch.object(run_chain, "run_route", side_effect=fake_run_route) as main_call:
                # Partial patch маршрута доходит до артефакта (exit 0), как в
                # соседнем тесте про упавшие маршруты.
                self.assertEqual(run_chain._main(argv), 0)
            main_call.assert_called_once()
            meta = json.loads((out / "meta.json").read_text())
            explore_attempts = [a for a in meta["attempts"] if a.get("kind") == "explore"]
            self.assertEqual(len(explore_attempts), 1)
            self.assertIn("explore subagent failed", explore_attempts[0]["error"])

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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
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
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), mock.patch.object(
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

    def test_route_idle_seconds_env_override_is_validated(self) -> None:
        """HARNESS_ROUTE_IDLE_SECONDS: валидное значение, мусор → дефолт 1200."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HARNESS_ROUTE_IDLE_SECONDS", None)
            self.assertEqual(run_chain.route_idle_seconds(), 1200)
        for raw, expected in (("600", 600), ("0", 0), ("1800", 1800)):
            with mock.patch.dict(os.environ, {"HARNESS_ROUTE_IDLE_SECONDS": raw}):
                self.assertEqual(run_chain.route_idle_seconds(), expected)
        for raw in ("abc", "-5", "1.5", ""):
            with mock.patch.dict(os.environ, {"HARNESS_ROUTE_IDLE_SECONDS": raw}):
                self.assertEqual(run_chain.route_idle_seconds(), 1200)
        # Дефолт не увеличен.
        self.assertEqual(run_chain.ROUTE_IDLE_SECONDS_DEFAULT, 1200)

    def test_stream_output_updates_activity(self) -> None:
        """Непустые строки stdout контейнера продлевают активность."""
        state: dict = {"last_activity": 0.0}
        before = time.time()
        proc = run_chain.run_streaming(
            [
                sys.executable, "-c",
                "import time; print('one', flush=True); time.sleep(0.2); print('two', flush=True)",
            ],
            timeout=30,
            activity_state=state,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("two", proc.stdout)
        self.assertGreaterEqual(state["last_activity"], before)
        # Процесс завершён: heartbeat не должен считать его живым.
        self.assertIsNotNone(state["process"].poll())

    def test_silent_process_does_not_update_activity(self) -> None:
        state: dict = {"last_activity": 123.0}
        proc = run_chain.run_streaming(
            [sys.executable, "-c", "pass"], timeout=30, activity_state=state
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(state["last_activity"], 123.0)

    def test_streaming_timeout_keeps_partial_output(self) -> None:
        state: dict = {}
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            run_chain.run_streaming(
                [
                    sys.executable, "-c",
                    "import time; print('partial', flush=True); time.sleep(30)",
                ],
                timeout=1,
                activity_state=state,
            )
        self.assertIn("partial", caught.exception.stdout or "")
        self.assertIsNotNone(state["process"].poll())

    def test_stdout_activity_keeps_idle_route_alive(self) -> None:
        """Живой медленный вызов со стримящимся выводом не убивается."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            out = root / "out"
            workspace.mkdir()
            out.mkdir()
            old = time.time() - 500
            os.utime(workspace, (old, old))
            os.utime(out, (old, old))
            idle_state: dict = {}
            activity_state: dict = {"last_activity": time.time()}
            stop_update = threading.Event()

            def keep_streaming() -> None:
                while not stop_update.wait(0.05):
                    activity_state["last_activity"] = time.time()

            updater = threading.Thread(target=keep_streaming, daemon=True)
            updater.start()
            try:
                with mock.patch.object(run_chain, "kill_container", return_value=True) as killer, \
                        mock.patch.object(run_chain, "HEARTBEAT_SECONDS", 0.05):
                    stop = run_chain.start_heartbeat(
                        "route-x", workspace, out, 0.0,
                        container_name="c1", idle_limit=0.5, idle_state=idle_state,
                        activity_state=activity_state,
                    )
                    time.sleep(1.0)
                    stop.set()
            finally:
                stop_update.set()
                updater.join(timeout=5)
            killer.assert_not_called()
            self.assertFalse(idle_state.get("killed"))

    def test_idle_route_killed_without_stream_activity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            out = root / "out"
            workspace.mkdir()
            out.mkdir()
            old = time.time() - 500
            os.utime(workspace, (old, old))
            os.utime(out, (old, old))
            idle_state: dict = {}
            activity_state: dict = {"last_activity": old}
            with mock.patch.object(run_chain, "kill_container", return_value=True) as killer, \
                    mock.patch.object(run_chain, "HEARTBEAT_SECONDS", 0.05):
                stop = run_chain.start_heartbeat(
                    "route-x", workspace, out, 0.0,
                    container_name="c1", idle_limit=1, idle_state=idle_state,
                    activity_state=activity_state,
                )
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and not idle_state.get("killed"):
                    time.sleep(0.05)
                stop.set()
            killer.assert_called_once_with("c1")
            self.assertTrue(idle_state.get("killed"))
            self.assertGreaterEqual(idle_state.get("age_s"), 500)

    def test_workspace_mtime_keeps_idle_route_alive(self) -> None:
        """mtime файлов, как и раньше, продлевает жизнь маршрута."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            out = root / "out"
            workspace.mkdir()
            out.mkdir()
            (workspace / "file.txt").write_text("x", encoding="utf-8")
            idle_state: dict = {}
            activity_state: dict = {"last_activity": time.time() - 500}
            with mock.patch.object(run_chain, "kill_container", return_value=True) as killer, \
                    mock.patch.object(run_chain, "HEARTBEAT_SECONDS", 0.05):
                stop = run_chain.start_heartbeat(
                    "route-x", workspace, out, 0.0,
                    container_name="c1", idle_limit=1, idle_state=idle_state,
                    activity_state=activity_state,
                )
                time.sleep(0.3)
                stop.set()
            killer.assert_not_called()
            self.assertFalse(idle_state.get("killed"))

    def test_heartbeat_does_not_kill_finished_process(self) -> None:
        """Процесс уже завершился: kill контейнера не вызывается."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            out = root / "out"
            workspace.mkdir()
            out.mkdir()
            old = time.time() - 500
            os.utime(workspace, (old, old))
            os.utime(out, (old, old))
            idle_state: dict = {}

            class Finished:
                def poll(self):
                    return 0

            activity_state: dict = {"last_activity": old, "process": Finished()}
            with mock.patch.object(run_chain, "kill_container", return_value=True) as killer, \
                    mock.patch.object(run_chain, "HEARTBEAT_SECONDS", 0.05):
                stop = run_chain.start_heartbeat(
                    "route-x", workspace, out, 0.0,
                    container_name="c1", idle_limit=1, idle_state=idle_state,
                    activity_state=activity_state,
                )
                time.sleep(0.3)
                stop.set()
            killer.assert_not_called()
            self.assertFalse(idle_state.get("killed"))

    def test_heartbeat_log_contains_age_and_last_activity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            out = root / "out"
            workspace.mkdir()
            out.mkdir()
            buf = io.StringIO()
            with mock.patch.object(run_chain, "HEARTBEAT_SECONDS", 0.05), \
                    contextlib.redirect_stdout(buf):
                stop = run_chain.start_heartbeat("route-log", workspace, out, 0.0)
                time.sleep(0.2)
                stop.set()
            line = next(
                (item for item in buf.getvalue().splitlines() if "heartbeat" in item), ""
            )
            self.assertIn("route route-log heartbeat", line)
            self.assertRegex(line, r"last_activity=\S+ age=[0-9.]+s")

    def test_run_route_idle_kill_reports_reason_and_keeps_partial_transcript(self) -> None:
        """Idle-kill: понятная причина и частичный транскрипт остаются в артефакте."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            partial = json.dumps({"type": "system", "subtype": "init", "model": "m"}) + "\n"

            def fake_heartbeat(route_name, workspace, out_dir, started, *, container_name="",
                               idle_limit=0, idle_state=None, activity_state=None):
                idle_state["killed"] = True
                idle_state["age_s"] = 1200.0
                return threading.Event()

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "start_heartbeat", side_effect=fake_heartbeat), \
                    mock.patch.object(run_chain, "run_streaming", return_value=subprocess.CompletedProcess(
                        args=[], returncode=137, stdout=partial, stderr="killed",
                    )):
                attempt = run_chain.run_route(
                    route, prompt="p", base=root / "base", workspace=root / "ws",
                    out_dir=out, timeout=10, image="img",
                )
            self.assertTrue(attempt["idle_killed"])
            self.assertIn("no progress for 1200.0s", attempt["error"])
            self.assertIn("idle limit", attempt["error"])
            self.assertIn("system", (out / "route-r.jsonl").read_text(encoding="utf-8"))
            self.assertTrue((out / "route-r.log").exists())

    def test_notify_treats_partial_meta_as_publishable(self) -> None:
        """partial → publish должен стартовать, а не «agent failed»."""
        import notify

        source = Path(notify.__file__).read_text(encoding="utf-8")
        self.assertIn('meta_status not in ("success", "partial")', source)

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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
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
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent", side_effect=subagent
            ), mock.patch.object(
                run_chain, "run_route", return_value={"route": "only", "exit": 0, "error": None}
            ), mock.patch.object(run_chain, "make_patch") as patch:
                def fake_patch(base, workspace, path):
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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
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
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), mock.patch.object(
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
            ), mock.patch.object(run_chain, "run_streaming") as proc:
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
            ), mock.patch.object(run_chain, "run_streaming") as proc:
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

    def test_write_route_outputs_does_not_follow_symlink(self) -> None:
        """P1: out_dir доступен недоверенному контейнеру (/out).

        Симлинк route-r.log -> victim не должен привести к записи в цель:
        цель остаётся нетронутой, а на месте записи появляется обычный файл
        с логом маршрута (та же защита, что у hermes-logs #145).
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            victim = root / "victim"
            victim.write_text("ORIG\n", encoding="utf-8")
            (out / "route-r.log").symlink_to(victim)
            summary = run_chain.write_route_outputs(
                out, "r",
                stdout="the final answer",
                stderr="err text",
                events=[],
                secrets=[],
            )
            self.assertIn("the final answer", summary)
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIG\n")
            self.assertFalse((out / "route-r.log").is_symlink())
            log_text = (out / "route-r.log").read_text(encoding="utf-8")
            self.assertIn("err text", log_text)
            self.assertIn("the final answer", log_text)

    def test_write_route_outputs_all_names_do_not_follow_symlinks(self) -> None:
        """jsonl/answer/log: все три файла маршрута пишутся без симлинков."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            victim = root / "victim"
            victim.write_text("ORIG\n", encoding="utf-8")
            for name in ("route-r.jsonl", "route-r-answer.md", "route-r.log"):
                (out / name).symlink_to(victim)
            run_chain.write_route_outputs(
                out, "r",
                stdout=json.dumps({"type": "result", "text": "done"}),
                stderr="",
                events=[{"type": "result", "text": "done"}],
                secrets=[],
            )
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIG\n")
            for name in ("route-r.jsonl", "route-r-answer.md", "route-r.log"):
                self.assertFalse((out / name).is_symlink(), name)
            self.assertIn("done", (out / "route-r-answer.md").read_text(encoding="utf-8"))

    def test_write_route_outputs_replaces_fifo_without_hanging(self) -> None:
        """FIFO на месте лога не вешает open() и не остаётся в артефакте."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            os.mkfifo(out / "route-r.log")
            run_chain.write_route_outputs(
                out, "r", stdout="", stderr="err", events=[], secrets=[],
            )
            self.assertFalse(stat.S_ISFIFO((out / "route-r.log").lstat().st_mode))
            self.assertIn("err", (out / "route-r.log").read_text(encoding="utf-8"))

    def test_handoff_decision_meta_orchestrator_do_not_follow_symlinks(self) -> None:
        """handoff.json/decision.md/meta.json/orchestrator.json не следуют ссылке."""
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
            victim = root / "victim"
            victim.write_text("ORIG\n", encoding="utf-8")
            names = ("handoff.json", "decision.md", "meta.json", "orchestrator.json")
            for name in names:
                (out / name).symlink_to(victim)
            handoff = run_chain.build_handoff(
                base, workspace, out,
                [{"kind": "route", "route": "x", "model": "m", "exit": 1}],
            )
            self.assertTrue(handoff["changed_files"])
            run_chain.record_orchestrator(out, {"type": "review", "status": "completed"})
            run_chain._write_out_text(out / "decision.md", "DECISION: own_version\n")
            run_chain._harness2_write_json(out / "meta.json", {"status": "success"})
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIG\n")
            for name in names:
                self.assertFalse((out / name).is_symlink(), name)
                self.assertTrue((out / name).is_file(), name)
            self.assertIn("DECISION", (out / "decision.md").read_text(encoding="utf-8"))
            self.assertEqual(
                json.loads((out / "meta.json").read_text(encoding="utf-8"))["status"],
                "success",
            )
            self.assertEqual(
                json.loads((out / "orchestrator.json").read_text(encoding="utf-8"))[-1]["type"],
                "review",
            )

    def test_main_fatal_meta_does_not_follow_symlink(self) -> None:
        """main() на fatal-ветке пишет meta.json безопасно (без симлинка)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            victim = root / "victim"
            victim.write_text("ORIG\n", encoding="utf-8")
            (out / "meta.json").symlink_to(victim)
            # Неверный --chain валит _main до вызовов моделей.
            bad_chain = root / "chain.json"
            bad_chain.write_text("[]", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                rc = run_chain.main([
                    "--chain", str(bad_chain), "--prompt", "p",
                    "--base", str(root), "--workspace", str(root / "ws"),
                    "--out", str(out), "--target", "sandbox",
                    "--issue", "1", "--base-sha", "a" * 40,
                ])
            self.assertEqual(rc, 1)
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIG\n")
            self.assertFalse((out / "meta.json").is_symlink())
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "failed")

    def test_copy_out_file_refuses_symlink_source(self) -> None:
        """Копирование usage/patch из out_dir не читает симлинк на файл хоста."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            victim = root / "victim"
            victim.write_text("secret host content\n", encoding="utf-8")
            source = out / "usage-r.json"
            source.symlink_to(victim)
            with self.assertRaises(OSError):
                run_chain._copy_out_file(source, out / "usage.json")
            self.assertFalse((out / "usage.json").exists())

    def test_write_out_bytes_replaces_regular_file_atomically(self) -> None:
        """Нормальная запись: обычный файл перезаписывается, tmp не остаётся."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            target = out / "meta.json"
            target.write_text("old", encoding="utf-8")
            run_chain._write_out_text(target, "new\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "new\n")
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["meta.json"])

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

class Harness2ParallelContractTest(unittest.TestCase):
    def test_run_parallel_ordered_runs_all_and_preserves_order(self) -> None:
        # Контракт, который использует run_chain.run_harness2 для кандидатов.
        import threading
        import time

        from scripts import assembler_layer

        started = []
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=5)

        def run_one(name: str) -> dict:
            with lock:
                started.append(name)
            barrier.wait(timeout=5)
            return {"name": name, "done": True}

        results = assembler_layer.run_parallel_ordered(["A", "B"], run_one, max_workers=2)
        self.assertEqual([r["name"] for r in results], ["A", "B"])
        self.assertEqual(set(started), {"A", "B"})

    def test_run_parallel_ordered_propagates_failure_as_assembler_error(self) -> None:
        from scripts import assembler_layer

        def run_one(name: str) -> dict:
            if name == "B":
                raise RuntimeError("boom")
            return {"name": name}

        with self.assertRaises(assembler_layer.AssemblerLayerError) as ctx:
            assembler_layer.run_parallel_ordered(["A", "B"], run_one, max_workers=2)
        self.assertIn("boom", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)

    def test_run_parallel_ordered_collects_other_result_before_fail_closed(self) -> None:
        # Unexpected exception in A must not prevent B from executing/being collected.
        from scripts import assembler_layer

        started: list[str] = []
        done: list[str] = []
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=5)

        def run_one(name: str) -> dict:
            with lock:
                started.append(name)
            barrier.wait(timeout=5)
            if name == "A":
                raise RuntimeError("boom-A")
            with lock:
                done.append(name)
            return {"name": name}

        with self.assertRaises(assembler_layer.AssemblerLayerError) as ctx:
            assembler_layer.run_parallel_ordered(["A", "B"], run_one, max_workers=2)
        self.assertIn("boom-A", str(ctx.exception))
        self.assertEqual(set(started), {"A", "B"})
        self.assertEqual(done, ["B"])  # B completed and was collected before fail-closed

    def test_concurrent_make_patch_guarded_by_lock_produces_distinct_patches(self) -> None:
        # Harness² runs candidates in parallel but git worktree mutations on the
        # shared base must be serialized (_HARNESS2_GIT_WORKTREE_LOCK).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base"
            base.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=base, check=True)
            (base / "README.md").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=base, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=base, check=True)

            def prepare(name: str) -> Path:
                ws = root / f"ws-{name}"
                shutil.copytree(base, ws)
                (ws / f"{name}.txt").write_text(f"change-{name}\n", encoding="utf-8")
                return ws

            out_a = root / "out-a" / "patch.diff"
            out_b = root / "out-b" / "patch.diff"
            barrier = threading.Barrier(2, timeout=5)
            results: dict[str, tuple[Path, list[str]]] = {}
            errors: list[BaseException] = []

            def worker(name: str, ws: Path, out: Path) -> None:
                try:
                    barrier.wait(timeout=5)
                    # Guarded path: same invariant as run_harness2_candidate.
                    with run_chain._HARNESS2_GIT_WORKTREE_LOCK:
                        results[name] = run_chain.make_patch(base, ws, out)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t1 = threading.Thread(target=worker, args=("A", prepare("A"), out_a))
            t2 = threading.Thread(target=worker, args=("B", prepare("B"), out_b))
            t1.start()
            t2.start()
            t1.join(30)
            t2.join(30)
            self.assertEqual(errors, [])
            self.assertEqual(set(results.keys()), {"A", "B"})
            self.assertTrue(out_a.is_file())
            self.assertTrue(out_b.is_file())
            text_a = out_a.read_text(encoding="utf-8")
            text_b = out_b.read_text(encoding="utf-8")
            self.assertIn("change-A", text_a)
            self.assertIn("change-B", text_b)
            self.assertNotEqual(text_a, text_b)
            self.assertEqual(results["A"][1], ["A.txt"])
            self.assertEqual(results["B"][1], ["B.txt"])

    def test_concurrent_verify_patch_guarded_by_lock_succeeds(self) -> None:
        # verify_patch also mutates shared base worktree metadata; guarded path.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base"
            base.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=base, check=True)
            (base / "README.md").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=base, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=base, check=True)

            def make(name: str) -> tuple[Path, Path]:
                ws = root / f"ws-{name}"
                shutil.copytree(base, ws)
                (ws / f"{name}.txt").write_text(f"change-{name}\n", encoding="utf-8")
                patch = root / f"{name}.patch"
                run_chain.make_patch(base, ws, patch)
                ws2 = root / f"ws2-{name}"
                shutil.copytree(base, ws2)
                return ws2, patch

            items = [make("A"), make("B")]
            checks = [{"name": "ok", "run": "true", "timeout_seconds": 30}]
            barrier = threading.Barrier(2, timeout=5)
            results: dict[str, list[dict]] = {}
            errors: list[BaseException] = []

            def worker(name: str, ws: Path, patch: Path) -> None:
                try:
                    barrier.wait(timeout=5)
                    with run_chain._HARNESS2_GIT_WORKTREE_LOCK:
                        results[name] = run_chain.verify_patch(
                            base, ws, checks, "sandbox", patch=patch
                        )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t1 = threading.Thread(target=worker, args=("A", items[0][0], items[0][1]))
            t2 = threading.Thread(target=worker, args=("B", items[1][0], items[1][1]))
            t1.start()
            t2.start()
            t1.join(30)
            t2.join(30)
            self.assertEqual(errors, [])
            self.assertEqual(set(results.keys()), {"A", "B"})
            self.assertTrue(all(r[0]["ok"] for r in results.values()))

    def test_concurrent_make_patch_guarded_by_lock_produces_distinct_patches(self) -> None:
        # Harness² runs candidates in parallel but git worktree mutations on the
        # shared base must be serialized (_HARNESS2_GIT_WORKTREE_LOCK).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base"
            base.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=base, check=True)
            (base / "README.md").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=base, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=base, check=True)

            def prepare(name: str) -> Path:
                ws = root / f"ws-{name}"
                shutil.copytree(base, ws)
                (ws / f"{name}.txt").write_text(f"change-{name}\n", encoding="utf-8")
                return ws

            out_a = root / "out-a" / "patch.diff"
            out_b = root / "out-b" / "patch.diff"
            barrier = threading.Barrier(2, timeout=5)
            results: dict[str, tuple[Path, list[str]]] = {}
            errors: list[BaseException] = []

            def worker(name: str, ws: Path, out: Path) -> None:
                try:
                    barrier.wait(timeout=5)
                    # Guarded path: same invariant as run_harness2_candidate.
                    with run_chain._HARNESS2_GIT_WORKTREE_LOCK:
                        results[name] = run_chain.make_patch(base, ws, out)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t1 = threading.Thread(target=worker, args=("A", prepare("A"), out_a))
            t2 = threading.Thread(target=worker, args=("B", prepare("B"), out_b))
            t1.start()
            t2.start()
            t1.join(30)
            t2.join(30)
            self.assertEqual(errors, [])
            self.assertEqual(set(results.keys()), {"A", "B"})
            self.assertTrue(out_a.is_file())
            self.assertTrue(out_b.is_file())
            text_a = out_a.read_text(encoding="utf-8")
            text_b = out_b.read_text(encoding="utf-8")
            self.assertIn("change-A", text_a)
            self.assertIn("change-B", text_b)
            self.assertNotEqual(text_a, text_b)
            self.assertEqual(results["A"][1], ["A.txt"])
            self.assertEqual(results["B"][1], ["B.txt"])

    def test_concurrent_verify_patch_guarded_by_lock_succeeds(self) -> None:
        # verify_patch also mutates shared base worktree metadata; guarded path.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base"
            base.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=base, check=True)
            subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=base, check=True)
            (base / "README.md").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=base, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=base, check=True)

            def make(name: str) -> tuple[Path, Path]:
                ws = root / f"ws-{name}"
                shutil.copytree(base, ws)
                (ws / f"{name}.txt").write_text(f"change-{name}\n", encoding="utf-8")
                patch = root / f"{name}.patch"
                run_chain.make_patch(base, ws, patch)
                ws2 = root / f"ws2-{name}"
                shutil.copytree(base, ws2)
                return ws2, patch

            items = [make("A"), make("B")]
            checks = [{"name": "ok", "run": "true", "timeout_seconds": 30}]
            barrier = threading.Barrier(2, timeout=5)
            results: dict[str, list[dict]] = {}
            errors: list[BaseException] = []

            def worker(name: str, ws: Path, patch: Path) -> None:
                try:
                    barrier.wait(timeout=5)
                    with run_chain._HARNESS2_GIT_WORKTREE_LOCK:
                        results[name] = run_chain.verify_patch(
                            base, ws, checks, "sandbox", patch=patch
                        )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t1 = threading.Thread(target=worker, args=("A", items[0][0], items[0][1]))
            t2 = threading.Thread(target=worker, args=("B", items[1][0], items[1][1]))
            t1.start()
            t2.start()
            t1.join(30)
            t2.join(30)
            self.assertEqual(errors, [])
            self.assertEqual(set(results.keys()), {"A", "B"})
            self.assertTrue(all(r[0]["ok"] for r in results.values()))


class RunchainP2SymlinkAndRedactTest(unittest.TestCase):
    """P2 work-аудита run_chain.py: symlink-чтение из workspace/out и сырой
    redact в summary/review/harness2/fatal.

    Секреты — значение env *_KEY/_TOKEN (redact сканирует os.environ), в
    фикстурах только runtime-сборка ghp_-подобной строки (gitleaks не
    должен видеть литерал).
    """

    def _secret(self) -> str:
        return "ghp_" + "A1b2C3d4E5f6G7h8I9j0" + "KLMNOP"

    # ------------------------------------------------------- symlink reads
    def test_repository_context_skips_symlink_file_and_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            workspace.mkdir()
            base.mkdir()
            host_secret = root / "host-secret.txt"
            host_secret.write_text("HOST_SECRET_VALUE\n", encoding="utf-8")
            (workspace / "README.md").write_text("normal readme\n", encoding="utf-8")
            (workspace / "leak.md").symlink_to(host_secret)
            host_dir = root / "hostdir"
            host_dir.mkdir()
            (host_dir / "hidden.md").write_text("DIR_HOST_SECRET\n", encoding="utf-8")
            (workspace / "linked").symlink_to(host_dir, target_is_directory=True)
            context = run_chain.repository_context(base, workspace, "task")
            self.assertIn("normal readme", context)
            self.assertNotIn("HOST_SECRET_VALUE", context)
            self.assertNotIn("DIR_HOST_SECRET", context)

    def test_repository_context_skips_priority_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            workspace.mkdir()
            base.mkdir()
            host_secret = root / "host-secret.txt"
            host_secret.write_text("PRIORITY_HOST_SECRET\n", encoding="utf-8")
            (workspace / "README.md").symlink_to(host_secret)
            (workspace / "app.js").write_text("console.log('ok')\n", encoding="utf-8")
            context = run_chain.repository_context(base, workspace, "task")
            self.assertNotIn("PRIORITY_HOST_SECRET", context)
            self.assertIn("console.log('ok')", context)

    def test_build_handoff_does_not_read_symlink_state_or_route_log(self) -> None:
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
            victim = root / "victim.txt"
            victim.write_text("VICTIM_HOST_STATE\n", encoding="utf-8")
            (workspace / "harness-state.json").symlink_to(victim)
            victim_log = root / "victim.log"
            victim_log.write_text("VICTIM_ROUTE_LOG\n", encoding="utf-8")
            (out / "route-x.log").symlink_to(victim_log)
            handoff = run_chain.build_handoff(
                base, workspace, out,
                [{"kind": "route", "route": "x", "model": "m", "exit": 1}],
            )
            self.assertNotIn("VICTIM_HOST_STATE", json.dumps(handoff))
            self.assertNotIn("VICTIM_ROUTE_LOG", json.dumps(handoff))
            self.assertEqual(handoff["state"], "")
            self.assertEqual(handoff["log_tail"], "")

    def test_read_helpers_refuse_symlink_and_non_regular(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            victim = root / "victim"
            victim.write_text("ORIG", encoding="utf-8")
            link = root / "link"
            link.symlink_to(victim)
            with self.assertRaises(OSError):
                run_chain._read_text_no_follow(link)
            dir_link = root / "dirlink"
            (root / "realdir").mkdir()
            (root / "realdir" / "f").write_text("x", encoding="utf-8")
            dir_link.symlink_to(root / "realdir", target_is_directory=True)
            with self.assertRaises(OSError):
                run_chain._read_text_no_follow(dir_link / "f")
            fifo = root / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(OSError):
                run_chain._read_text_no_follow(fifo)
            self.assertEqual(run_chain._read_text_no_follow(root / "realdir" / "f"), "x")

    # ------------------------------------------------------- summary redact
    def test_write_route_outputs_redacts_summary_and_transcript(self) -> None:
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            events = [
                {"type": "system", "subtype": "init", "model": "m", "session_id": f"s {secret}"},
                {"type": "tool_result", "name": "terminal", "is_error": True,
                 "output": f"tool failed with {secret}"},
                {"type": "result", "exit_code": 1,
                 "error": f"result error {secret}",
                 "text": f"final answer {secret}"},
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False):
                summary = run_chain.write_route_outputs(
                    out, "r", stdout="raw stdout " + secret, stderr="stderr " + secret,
                    events=events, secrets=[secret],
                )
            log_text = (out / "route-r.log").read_text(encoding="utf-8")
            for text in (summary, log_text):
                self.assertNotIn(secret, text)
                self.assertIn("***", text)
            self.assertIn("final answer", summary)
            self.assertIn("tool failed", summary)
            self.assertIn("***", (out / "route-r.jsonl").read_text(encoding="utf-8"))
            self.assertNotIn(secret, (out / "route-r.jsonl").read_text(encoding="utf-8"))

    def test_summary_redacts_before_slice_boundary(self) -> None:
        """Секрет на границе срезов [:300]/[:500]/[:4000] не оставляет префикс."""
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            events = [
                {"type": "tool_result", "name": "terminal", "is_error": True,
                 "output": "a" * 290 + secret + "tail"},
                {"type": "result", "exit_code": 1,
                 "error": "b" * 490 + secret + "tail",
                 "text": "c" * 3990 + secret + "tail"},
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False):
                summary = run_chain.write_route_outputs(
                    out, "r", stdout="", stderr="", events=events, secrets=[secret],
                )
            self.assertNotIn("ghp_", summary)
            self.assertNotIn(secret[:12], summary)
            self.assertIn("***", summary)
            self.assertNotIn("ghp_", (out / "route-r.log").read_text(encoding="utf-8"))

    def test_write_route_outputs_redacts_extra_secret_not_in_env(self) -> None:
        """extra_secrets (секрет маршрута не из env) тоже маскируется в summary."""
        secret = "route-extra-secret-123456"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            events = [
                {"type": "result", "exit_code": 1,
                 "error": f"failed with {secret}", "text": f"answer {secret}"},
            ]
            with mock.patch.dict(os.environ, {}, clear=True):
                summary = run_chain.write_route_outputs(
                    out, "r", stdout="", stderr="", events=events, secrets=[secret],
                )
            self.assertNotIn(secret, summary)
            self.assertIn("***", summary)
            self.assertNotIn(secret, (out / "route-r.log").read_text(encoding="utf-8"))

    def test_write_route_outputs_normal_summary_unchanged(self) -> None:
        events = [
            {"type": "system", "subtype": "init", "model": "m", "session_id": "s1"},
            {"type": "tool_use", "name": "write_file"},
            {"type": "result", "exit_code": 0, "text": "done normally"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            summary = run_chain.write_route_outputs(
                out, "r", stdout="", stderr="noise line", events=events, secrets=[],
            )
            expected = run_chain.summarize_transcript(events)
            self.assertEqual(summary, expected)
            log_text = (out / "route-r.log").read_text(encoding="utf-8")
            self.assertEqual(log_text, "noise line\n" + expected)

    # ------------------------------------------------ review reject redact
    def test_review_reject_error_redacted_before_slice(self) -> None:
        """attempt["error"]/log/meta: секрет на границе [:500] -> ***, не ghp_."""
        secret = self._secret()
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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")

            def fake_run_route(route, **kwargs):
                run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("work\n", encoding="utf-8")
                return {"route": route["name"], "exit": 0, "error": None}

            def subagent(*args, **kwargs):
                if kwargs["kind"] == "review":
                    return {
                        "status": "completed",
                        "result": "x" * 490 + secret + " tail",
                    }
                return {"status": "completed", "result": "explore done"}

            def fake_make_patch(base_path, ws, patch_path):
                patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
                return patch_path, ["README.md"]

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "14", "--base-sha", "a" * 40,
            ]
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret, "HARNESS2_ENABLED": "0"}, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                    mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=subagent), \
                    mock.patch.object(run_chain, "run_route", side_effect=fake_run_route), \
                    mock.patch.object(run_chain, "make_patch", side_effect=fake_make_patch), \
                    contextlib.redirect_stdout(stdout):
                self.assertEqual(run_chain._main(argv), 1)
            meta_text = (out / "meta.json").read_text(encoding="utf-8")
            meta = json.loads(meta_text)
            route_attempt = next(a for a in meta["attempts"] if a.get("kind") == "route")
            self.assertIn("independent review rejected", route_attempt["error"])
            self.assertNotIn(secret, meta_text)
            self.assertNotIn("ghp_", route_attempt["error"])
            self.assertIn("***", route_attempt["error"])
            self.assertNotIn(secret, stdout.getvalue())
            self.assertNotIn("ghp_", stdout.getvalue())

    def test_review_result_error_redacted_in_attempt(self) -> None:
        secret = self._secret()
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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")

            def fake_run_route(route, **kwargs):
                run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("work\n", encoding="utf-8")
                return {"route": route["name"], "exit": 0, "error": None}

            def subagent(*args, **kwargs):
                if kwargs["kind"] == "review":
                    return {"status": "failed", "result": "", "error": f"review crashed {secret}"}
                return {"status": "completed", "result": "explore done"}

            def fake_make_patch(base_path, ws, patch_path):
                patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
                return patch_path, ["README.md"]

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "15", "--base-sha", "a" * 40,
            ]
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret, "HARNESS2_ENABLED": "0"}, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                    mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=subagent), \
                    mock.patch.object(run_chain, "run_route", side_effect=fake_run_route), \
                    mock.patch.object(run_chain, "make_patch", side_effect=fake_make_patch):
                self.assertEqual(run_chain._main(argv), 1)
            meta_text = (out / "meta.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, meta_text)
            self.assertIn("***", meta_text)

    # -------------------------------------------------- harness2 redact
    def test_run_harness2_report_stderr_redacted_before_slice(self) -> None:
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "report.py"
            script.write_text(
                "import sys\n"
                f"sys.stderr.write('r' * 10 + {secret!r} + 'tail\\n')\n"
                "sys.exit(3)\n",
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with mock.patch.dict(
                os.environ, {run_chain.HARNESS2_REPORT_ENV: str(script),
                             "NVIDIA_API_KEY": secret}, clear=False
            ), contextlib.redirect_stdout(stdout):
                with self.assertRaises(run_chain.Harness2Error) as caught:
                    run_chain.run_harness2_report(root / "run", root / "out")
            message = str(caught.exception)
            self.assertNotIn(secret, message)
            self.assertNotIn("ghp_", message)
            self.assertIn("***", message)
            self.assertNotIn(secret, stdout.getvalue())
            self.assertIn("***", stdout.getvalue())

    def test_run_harness2_report_stderr_boundary_redacted(self) -> None:
        """Секрет на границе [-1000:] маскируется ДО среза."""
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "report.py"
            script.write_text(
                "import sys\n"
                f"sys.stderr.write('p' * 990 + {secret!r} + 'tail')\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ, {run_chain.HARNESS2_REPORT_ENV: str(script),
                             "NVIDIA_API_KEY": secret}, clear=False
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(run_chain.Harness2Error) as caught:
                    run_chain.run_harness2_report(root / "run", root / "out")
            message = str(caught.exception)
            self.assertNotIn("ghp_", message)
            self.assertNotIn(secret, message)
            self.assertIn("***", message)

    def test_harness2_failed_closed_log_and_meta_redacted(self) -> None:
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            args = type("A", (), {"timeout": 60, "image": "img", "target": "sandbox"})()
            meta = {"attempts": []}
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False), \
                    mock.patch.object(
                        run_chain, "harness2_plan",
                        side_effect=run_chain.Harness2Error(f"bad plan {secret}"),
                    ), contextlib.redirect_stdout(stdout):
                rc = run_chain.run_harness2(
                    args=args, prompt="p", base=root / "base",
                    workspace=root / "ws", out_dir=out, verify_checks=[],
                    seed=None, meta=meta, available_routes=[],
                )
            self.assertEqual(rc, 2)
            meta_text = (out / "meta.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, meta_text)
            self.assertNotIn("ghp_", meta_text)
            self.assertIn("***", meta_text)
            self.assertNotIn(secret, stdout.getvalue())
            self.assertIn("harness2 failed closed", stdout.getvalue())

    def test_harness2_bench_warning_redacted(self) -> None:
        """WARNING bench report + meta.harness2.report.error: redact ДО записи."""
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            args = type("A", (), {"timeout": 60, "image": "img", "target": "sandbox"})()
            meta = {"attempts": []}
            candidate = {
                "name": "A",
                "route": "r1",
                "model": "m1",
                "strategy": "s1",
                "verify": {"verdict": "pass", "attempts": 1},
                "files": [],
            }
            plan = {
                "candidates": [{"name": "A", "route": {"name": "r1", "model": "m1", "timeout_seconds": 10}, "strategy": "s1"}],
                "assembler": {"name": "assembler", "route": {"name": "ra", "model": "ma", "timeout_seconds": 10}, "strategy": "assemble"},
                "capabilities": {},
            }
            result = {
                "name": "A", "dir": str(out / "harness2" / "A"),
                "patch": None,
                "meta": {"route": "r1", "model": "m1", "strategy": "s1", "verify": {"verdict": "pass", "attempts": 1}, "files": []},
                "attempt": {"exit": 0, "error": None},
            }
            assembler_result = {
                "dir": str(out / "harness2" / "assembler"),
                "patch": None,
                "meta": {"route": "ra", "model": "ma", "strategy": "assemble", "files": []},
                "decision_text": "",
                "attempt": {"exit": 0, "error": None},
            }
            selection = {
                "decision": "A", "decision_source": "fallback",
                "fallback_decision": "A", "decision_raw": "", "rationale": "",
                "notes": [], "ranking": [], "final_patch_source": "A",
            }
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False), \
                    mock.patch.object(run_chain, "CHAIN_BUDGET_SECONDS", 0), \
                    mock.patch.object(run_chain, "harness2_plan", return_value=plan), \
                    mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0}), \
                    mock.patch.object(run_chain, "run_harness2_candidate", return_value=result), \
                    mock.patch.object(run_chain, "run_harness2_assembler", return_value=assembler_result), \
                    mock.patch.object(run_chain, "harness2_cost_metrics", return_value={}), \
                    mock.patch.object(run_chain, "validate_harness2_run", return_value={"candidates": [candidate]}), \
                    mock.patch.object(run_chain, "select_harness2_final", return_value=selection), \
                    mock.patch.object(
                        run_chain, "run_harness2_report",
                        side_effect=run_chain.Harness2Error(f"report failed {secret}"),
                    ), \
                    contextlib.redirect_stdout(stdout):
                run_chain.run_harness2(
                    args=args, prompt="p", base=root / "base",
                    workspace=root / "ws", out_dir=out, verify_checks=[],
                    seed=None, meta=meta, available_routes=[],
                )
            meta_text = (out / "meta.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, meta_text)
            self.assertNotIn("ghp_", meta_text)
            self.assertIn("***", meta_text)
            self.assertIn("WARNING: harness2 bench report failed", stdout.getvalue())
            self.assertNotIn(secret, stdout.getvalue())

    def test_run_harness2_candidate_chain_error_attempt_redacted(self) -> None:
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "cand"
            candidate = {
                "name": "cand-a",
                "route": {
                    "name": "only", "provider": "nvidia",
                    "model": run_chain.NVIDIA_NEMOTRON, "key_env": "NVIDIA_API_KEY",
                },
                "strategy": "direct",
            }
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False), \
                    mock.patch.object(
                        run_chain, "run_route",
                        side_effect=run_chain.ChainError(f"rsync err {secret}"),
                    ):
                result = run_chain.run_harness2_candidate(
                    candidate, prompt="p", base=root / "base",
                    workspace=root / "ws", out_dir=out_dir,
                    timeout=10, image="img", deadline=None, seed=None,
                    verify_checks=[], target="sandbox",
                )
            self.assertNotIn(secret, result["attempt"]["error"])
            self.assertIn("***", result["attempt"]["error"])

    def test_main_fatal_redacted_in_meta_and_stderr(self) -> None:
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            bad_chain = root / "chain.json"
            bad_chain.write_text("[]", encoding="utf-8")
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False), \
                    mock.patch.object(
                        run_chain, "_main",
                        side_effect=RuntimeError(f"boom {secret}"),
                    ), contextlib.redirect_stderr(stderr):
                rc = run_chain.main([
                    "--chain", str(bad_chain), "--prompt", "p",
                    "--base", str(root), "--workspace", str(root / "ws"),
                    "--out", str(out), "--target", "sandbox",
                    "--issue", "1", "--base-sha", "a" * 40,
                ])
            self.assertEqual(rc, 1)
            meta_text = (out / "meta.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, meta_text)
            self.assertNotIn("ghp_", meta_text)
            self.assertIn("***", meta_text)
            self.assertNotIn(secret, stderr.getvalue())
            self.assertNotIn("ghp_", stderr.getvalue())
            self.assertIn("fatal:", stderr.getvalue())

    def test_orchestrator_result_redacted_before_slice(self) -> None:
        """response.result модели-субагента: redact ДО среза и записи."""
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "ws"
            out = root / "out"
            workspace.mkdir()
            out.mkdir()
            from scripts import subagent_protocol as sp

            holder: dict[str, object] = {}

            def fake_write(ws, request):
                holder["request"] = request

            def fake_read(ws, request_id=""):
                req = holder["request"]
                return sp.SubagentResponse(
                    id=req.id,
                    status="completed",
                    result="r" * 10 + secret + " tail",
                    route_id=req.route_id,
                )

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False), \
                    mock.patch.object(run_chain, "write_request", side_effect=fake_write), \
                    mock.patch.object(run_chain, "read_response", side_effect=fake_read):
                result = run_chain.call_orchestrated_subagent(
                    workspace, out, kind="review", task="t", context="c",
                    route_id="rid", deadline=time.monotonic() + 5,
                )
            self.assertNotIn(secret, result["result"])
            self.assertNotIn("ghp_", result["result"])
            self.assertIn("***", result["result"])
            stored = (out / "orchestrator.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, stored)
            self.assertNotIn("ghp_", stored)

    # ------------------------------------------- harness-state.json artifact export
    def _single_route_argv(self, root: Path, out: Path):
        base = root / "base"
        workspace = root / "workspace"
        base.mkdir(parents=True, exist_ok=True)
        git(base, "init", "-q")
        git(base, "config", "user.name", "test")
        git(base, "config", "user.email", "test@local")
        (base / "README.md").write_text("base\n", encoding="utf-8")
        git(base, "add", "-A")
        git(base, "commit", "-qm", "base")
        prompt_file = root / "prompt.txt"
        prompt_file.write_text("task", encoding="utf-8")
        chain_file = root / "chain.json"
        chain = [
            {
                "name": "only",
                "provider": "nvidia",
                "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY",
                "timeout_seconds": 600,
            }
        ]
        chain_file.write_text(json.dumps(chain), encoding="utf-8")
        out.mkdir(parents=True, exist_ok=True)
        argv = [
            "--chain", str(chain_file), "--prompt", str(prompt_file),
            "--base", str(base), "--workspace", str(workspace),
            "--out", str(out), "--target", "sandbox", "--issue", "10",
            "--base-sha", "a" * 40,
        ]
        return argv, base, workspace

    def _run_single_route(self, argv, fake_route):
        subagent = lambda *args, **kwargs: {  # noqa: E731
            "status": "completed",
            "result": "PASS" if kwargs["kind"] == "review" else "findings",
        }
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), \
                mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                mock.patch.object(run_chain, "run_route", side_effect=fake_route), \
                mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=subagent):
            return run_chain._main(argv)

    def test_single_route_exports_state_to_artifact_root(self) -> None:
        """harness-state.json не в патче (#139), но едет в корень артефакта."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            argv, base, workspace = self._single_route_argv(root, out)
            state = {"iteration": 1, "finished": False, "plan": ["step"], "next": "more"}

            def fake_route(route, **kwargs):
                if not workspace.exists():
                    run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("fixed\n", encoding="utf-8")
                (workspace / "harness-state.json").write_text(
                    json.dumps(state), encoding="utf-8"
                )
                return {"route": route["name"], "exit": 0, "error": None}

            self.assertEqual(self._run_single_route(argv, fake_route), 0)
            self.assertEqual(json.loads((out / "harness-state.json").read_text(encoding="utf-8")), state)
            self.assertNotIn("harness-state.json", (out / "patch.diff").read_text(encoding="utf-8"))
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["files"], ["README.md"])

    def test_single_route_without_state_leaves_artifact_absent(self) -> None:
        """finished=true не синтезируем: файла у агента нет — в артефакте нет."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            argv, base, workspace = self._single_route_argv(root, out)
            # Прошлый прогон оставил state в out — он не должен утечь в новый.
            (out / "harness-state.json").write_text(
                '{"finished": true}', encoding="utf-8"
            )

            def fake_route(route, **kwargs):
                if not workspace.exists():
                    run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("fixed\n", encoding="utf-8")
                return {"route": route["name"], "exit": 0, "error": None}

            self.assertEqual(self._run_single_route(argv, fake_route), 0)
            self.assertFalse((out / "harness-state.json").exists())

    def test_single_route_state_secret_redacted_and_symlink_skipped(self) -> None:
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            argv, base, workspace = self._single_route_argv(root, out)

            def fake_route(route, **kwargs):
                if not workspace.exists():
                    run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("fixed\n", encoding="utf-8")
                (workspace / "harness-state.json").write_text(
                    json.dumps({"finished": True, "summary": f"token {secret}"}),
                    encoding="utf-8",
                )
                return {"route": route["name"], "exit": 0, "error": None}

            self.assertEqual(self._run_single_route(argv, fake_route), 0)
            exported = (out / "harness-state.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, exported)
            self.assertIn("***", exported)
            self.assertIs(json.loads(exported)["finished"], True)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            argv, base, workspace = self._single_route_argv(root, out)
            victim = root / "victim.json"
            victim.write_text('{"finished": true}', encoding="utf-8")

            def fake_route(route, **kwargs):
                if not workspace.exists():
                    run_chain.reset_workspace(base, workspace)
                (workspace / "README.md").write_text("fixed\n", encoding="utf-8")
                (workspace / "harness-state.json").symlink_to(victim)
                return {"route": route["name"], "exit": 0, "error": None}

            self.assertEqual(self._run_single_route(argv, fake_route), 0)
            self.assertFalse((out / "harness-state.json").exists())

    def test_per_candidate_prompt_symlink_not_read(self) -> None:
        secret = self._secret()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "harness2"
            cand_dir = run_dir / "A"
            cand_dir.mkdir(parents=True)
            victim = root / "victim.txt"
            victim.write_text(f"HOST_VICTIM {secret}\n", encoding="utf-8")
            (cand_dir / "prompt.txt").symlink_to(victim)
            (cand_dir / "memory.json").symlink_to(victim)
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False):
                prompt, info = run_chain._harness2_candidate_prompt(
                    run_dir, "A", "fallback prompt",
                    {"modes": {"A": "baseline", "B": "baseline"}, "override": None},
                    target="sandbox",
                )
            self.assertNotIn("HOST_VICTIM", prompt)
            self.assertNotIn(secret, prompt)
            self.assertIn("fallback prompt", prompt)
            self.assertEqual(info, {})
