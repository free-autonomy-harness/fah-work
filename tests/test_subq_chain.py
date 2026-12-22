"""Прямой SubQ как провайдер цепочки (решение владельца 2026-12-18).

Контракт (в части цепочки репозитория актуализирован 2026-12-22:
целевой стек владельца: minimax → inkling → mistral → glm,
SubQ в цепочке нет):
- в ``model_chain.json`` SubQ-маршрута нет (убран 2026-12-21);
  прямой mistral использует тот же OpenAI-compatible механизм;
  cheapllm отдельным провайдером не является (факт владельца 2026-12-22):
  deepseek доступен только через FreeLLMAPI-агрегатор (model auto);
- provider ``subq`` не требует ``HERMES_BASE_URL``: endpoint свой
  (``HARNESS_SUBQ_BASE_URL`` или ``https://api.subq.ai/v1``) и не подменяется
  роутером;
- ключ берётся только из ``key_env`` маршрута (``SUBQ_API_KEY``) и едет только
  в env-file контейнера этого маршрута;
- preflight ходит на тот же endpoint с ``preflight_params`` маршрута
  (``reasoning_effort=max``), без ``temperature=0`` и ``max_tokens``;
- нет ключа — маршрут быстро падает, цепочка идёт к следующему, а не встаёт.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402

SUBQ_BASE = "https://api.subq.ai/v1"


def subq_route(**overrides):
    base = {
        "name": "subq-savant-1.4-direct",
        "provider": "subq",
        "model": "subq-savant-1.4",
        "key_env": "SUBQ_API_KEY",
        "timeout_seconds": 3300,
        "preflight_params": {"reasoning_effort": "max"},
    }
    base.update(overrides)
    return base


def nvidia_route(**overrides):
    base = {
        "name": "nvidia-fallback",
        "provider": "nvidia",
        "model": run_chain.NVIDIA_GLM53_FLASH,
        "key_env": "NVIDIA_API_KEY",
        "timeout_seconds": 3300,
    }
    base.update(overrides)
    return base


class RepositoryChainTest(unittest.TestCase):
    def setUp(self) -> None:
        self.chain = json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))

    def test_repository_chain_matches_owner_stack(self) -> None:
        # Целевой стек владельца (2026-12-21): minimax → inkling → mistral →
        # glm (glm — последний, «пока не используем», резерв).
        # SubQ/Savant-маршрута в цепочке нет; cheapllm не провайдер харнеса
        # (факт владельца 2026-12-22) — deepseek только через FreeLLMAPI.
        first = self.chain[0]
        self.assertEqual(first["name"], "minimax-m3.1-flash-nvidia")
        self.assertEqual(first["provider"], "nvidia")
        self.assertEqual(first["key_env"], "NVIDIA_API_KEY")
        self.assertEqual(self.chain[-1]["name"], "glm-5.3-flash-nvidia")
        self.assertEqual([r["provider"] for r in self.chain].count("subq"), 0)
        self.assertEqual([r["provider"] for r in self.chain].count("cheapllm"), 0)

    def test_chain_order(self) -> None:
        self.assertEqual(
            [r["model"] for r in self.chain],
            [
                run_chain.NVIDIA_MINIMAX_M31_FLASH,
                run_chain.NVIDIA_INKLING_2_SMALL,
                "mistral-large-4",
                run_chain.NVIDIA_GLM53_FLASH,
            ],
        )
        self.assertEqual(
            [r["provider"] for r in self.chain],
            ["nvidia", "nvidia", "mistral", "nvidia"],
        )

    def test_repository_chain_valid_with_and_without_router(self) -> None:
        for env in (
            {"HERMES_BASE_URL": "", "HARNESS_SUBQ_BASE_URL": ""},
            {"HERMES_BASE_URL": "http://localhost:3001/v1", "HARNESS_SUBQ_BASE_URL": ""},
        ):
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=False):
                run_chain.validate_chain(self.chain)


class SubqEndpointTest(unittest.TestCase):
    def test_default_base_url(self) -> None:
        with mock.patch.dict(os.environ, {"HARNESS_SUBQ_BASE_URL": ""}, clear=False):
            self.assertEqual(run_chain.subq_base_url(), SUBQ_BASE)

    def test_override_is_normalized(self) -> None:
        with mock.patch.dict(
            os.environ, {"HARNESS_SUBQ_BASE_URL": "http://127.0.0.1:4000/v1/"}, clear=False
        ):
            self.assertEqual(run_chain.subq_base_url(), "http://127.0.0.1:4000/v1")

    def test_whitespace_override_falls_back_to_default(self) -> None:
        """Пробелы вокруг/вместо URL не дают пустой endpoint."""
        for raw, expected in (
            ("   ", SUBQ_BASE),
            ("\t\n", SUBQ_BASE),
            ("  http://127.0.0.1:4000/v1  ", "http://127.0.0.1:4000/v1"),
        ):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ, {"HARNESS_SUBQ_BASE_URL": raw}, clear=False
            ):
                self.assertEqual(run_chain.subq_base_url(), expected)

    def test_invalid_override_rejected(self) -> None:
        for bad in ("api.subq.ai/v1", "ftp://x/v1", "http://host with space/v1"):
            with self.subTest(bad=bad), mock.patch.dict(
                os.environ, {"HARNESS_SUBQ_BASE_URL": bad}, clear=False
            ):
                with self.assertRaises(run_chain.ChainError):
                    run_chain.subq_base_url()

    def test_hermes_base_url_does_not_hijack_subq(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"HERMES_BASE_URL": "http://localhost:3001/v1", "HARNESS_SUBQ_BASE_URL": ""},
            clear=False,
        ):
            self.assertEqual(run_chain.route_base_url(subq_route()), SUBQ_BASE)
            self.assertEqual(
                run_chain.route_base_url(nvidia_route()), "http://localhost:3001/v1"
            )


class ValidateChainTest(unittest.TestCase):
    def test_subq_accepted_without_hermes_base_url(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": ""}, clear=False):
            run_chain.validate_chain([subq_route()])

    def test_subq_requires_its_own_key_env(self) -> None:
        with self.assertRaises(run_chain.ChainError):
            run_chain.validate_chain([subq_route(key_env="NVIDIA_API_KEY")])

    def test_subq_route_rules_still_apply(self) -> None:
        with self.assertRaises(run_chain.ChainError):
            run_chain.validate_chain([subq_route(timeout_seconds=0)])
        with self.assertRaises(run_chain.ChainError):
            run_chain.validate_chain([subq_route(preflight_params={"evil": 1})])
        with self.assertRaises(run_chain.ChainError):
            run_chain.validate_chain([subq_route(model="")])


class DockerCommandTest(unittest.TestCase):
    def _cmd(self, route, env):
        with mock.patch.dict(os.environ, env, clear=False):
            return run_chain.docker_command(
                route,
                prompt="hi",
                workspace=Path("/tmp/ws"),
                out_dir=Path("/tmp/out"),
                env_file=Path("/tmp/env"),
                image="image@sha256:abc",
                container_name="harness-test",
            )

    def test_subq_uses_custom_provider_and_direct_endpoint(self) -> None:
        cmd = self._cmd(subq_route(), {"HERMES_BASE_URL": "", "HARNESS_SUBQ_BASE_URL": ""})
        joined = " ".join(cmd)
        self.assertIn("--provider custom", joined)
        self.assertIn(f"--base-url {SUBQ_BASE}", joined)
        self.assertNotIn("--provider subq", joined)
        self.assertIn("-m subq-savant-1.4", joined)

    def test_subq_base_url_override_reaches_hermes(self) -> None:
        cmd = self._cmd(
            subq_route(), {"HARNESS_SUBQ_BASE_URL": "http://127.0.0.1:4000/v1"}
        )
        self.assertIn("--base-url http://127.0.0.1:4000/v1", " ".join(cmd))

    def test_nvidia_route_unchanged(self) -> None:
        cmd = self._cmd(nvidia_route(), {"HERMES_BASE_URL": ""})
        joined = " ".join(cmd)
        self.assertIn("--provider nvidia", joined)
        self.assertNotIn("--base-url", joined)


class RouteContainerEnvTest(unittest.TestCase):
    def test_subq_key_goes_only_to_its_route_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            env_texts: list[str] = []

            def fake_run(cmd, **kwargs):
                env_path = Path(cmd[cmd.index("--env-file") + 1])
                env_texts.append(env_path.read_text(encoding="utf-8"))
                # Валидное stream-json событие: transcript-режим принят с первой
                # попытки и legacy-ретрай не запускается (иначе env-file два).
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout='{"type": "system", "subtype": "init"}\n',
                    stderr="",
                )

            env = {
                "SUBQ_API_KEY": "subq-secret",
                "NVIDIA_API_KEY": "nvidia-secret",
                "HERMES_BASE_URL": "",
                "HARNESS_SUBQ_BASE_URL": "",
            }
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
                attempt = run_chain.run_route(
                    subq_route(), prompt="p", base=root / "base",
                    workspace=root / "ws", out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(attempt["exit"], 0)
            self.assertEqual(len(env_texts), 1)
            text = env_texts[0]
            self.assertIn("SUBQ_API_KEY=subq-secret", text)
            self.assertIn(f"HERMES_BASE_URL={SUBQ_BASE}", text)
            self.assertIn(f"OPENAI_BASE_URL={SUBQ_BASE}", text)
            self.assertIn("OPENAI_API_KEY=subq-secret", text)
            # Ключ другого провайдера в контейнер SubQ-маршрута не попадает.
            self.assertNotIn("nvidia-secret", text)
            self.assertNotIn("NVIDIA_API_KEY", text)


class PreflightTest(unittest.TestCase):
    def test_payload_uses_reasoning_effort_max_without_sampling_limits(self) -> None:
        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"ok": true, "error": null}', stderr=""
        )
        env = {
            "SUBQ_API_KEY": "subq-secret",
            "HERMES_BASE_URL": "",
            "HARNESS_SUBQ_BASE_URL": "",
        }
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            run_chain.subprocess, "run", return_value=completed
        ) as proc:
            result = run_chain.preflight_route(subq_route(), timeout=30)
        self.assertEqual(result["exit"], 0)
        kwargs = proc.call_args.kwargs
        payload = json.loads(kwargs["input"])
        self.assertEqual(payload["model"], "subq-savant-1.4")
        self.assertEqual(payload["reasoning_effort"], "max")
        self.assertNotIn("temperature", payload)
        self.assertNotIn("max_tokens", payload)
        child_env = kwargs["env"]
        self.assertEqual(child_env["HERMES_BASE_URL"], SUBQ_BASE)
        self.assertEqual(child_env["HARNESS_PREFLIGHT_KEY_ENV"], "SUBQ_API_KEY")
        self.assertEqual(child_env["SUBQ_API_KEY"], "subq-secret")

    def test_preflight_hits_subq_chat_completions_with_route_key(self) -> None:
        seen = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                seen["path"] = self.path
                seen["auth"] = self.headers.get("Authorization")
                seen["body"] = json.loads(body)
                data = json.dumps({"choices": [{"message": {"content": "4"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # noqa: A002
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            env = {
                "SUBQ_API_KEY": "subq-secret",
                "HERMES_BASE_URL": "",
                "HARNESS_SUBQ_BASE_URL": base,
            }
            with mock.patch.dict(os.environ, env, clear=False):
                result = run_chain.preflight_route(subq_route(), timeout=30)
            self.assertEqual(result["exit"], 0, result)
            self.assertEqual(seen["path"], "/v1/chat/completions")
            self.assertEqual(seen["auth"], "Bearer subq-secret")
            self.assertEqual(seen["body"]["model"], "subq-savant-1.4")
            self.assertEqual(seen["body"]["reasoning_effort"], "max")
            self.assertNotIn("temperature", seen["body"])
            self.assertNotIn("max_tokens", seen["body"])
        finally:
            server.shutdown()
            server.server_close()


class FailoverTest(unittest.TestCase):
    def test_missing_subq_key_fails_over_to_next_route(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            out = root / "out"
            out.mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(
                json.dumps([subq_route(), nvidia_route()]), encoding="utf-8"
            )
            real_preflight = run_chain.preflight_route
            tried: list[str] = []

            def preflight(route, *, seed=None):
                tried.append(route["name"])
                if route["provider"] == "subq":
                    # Настоящая проверка: ключа нет → ChainError.
                    return real_preflight(route, seed=seed)
                return {"exit": 0, "error": None}

            def fake_patch(base, workspace, path):
                path.write_text("diff", encoding="utf-8")
                return path, ["README.md"]

            def subagent(*args, **kwargs):
                if kwargs["kind"] == "review":
                    return {"status": "completed", "result": "PASS"}
                return {"status": "completed", "result": "explore done"}

            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(root / "base"), "--workspace", str(root / "workspace"),
                "--out", str(out), "--target", "sandbox", "--issue", "10",
                "--base-sha", "a" * 40,
            ]
            env = {
                "SUBQ_API_KEY": "",
                "NVIDIA_API_KEY": "secret",
                "HERMES_BASE_URL": "",
                "HARNESS_SUBQ_BASE_URL": "",
            }
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", side_effect=preflight), \
                    mock.patch.object(
                        run_chain, "run_route",
                        return_value={"route": "nvidia-fallback", "exit": 0, "error": None},
                    ), \
                    mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=subagent), \
                    mock.patch.object(run_chain, "make_patch", side_effect=fake_patch):
                self.assertEqual(run_chain._main(argv), 0)
            self.assertEqual(tried, ["subq-savant-1.4-direct", "nvidia-fallback"])
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "success")
            self.assertEqual(meta["route"], "nvidia-fallback")
            subq_attempt = meta["attempts"][0]
            self.assertEqual(subq_attempt["route"], "subq-savant-1.4-direct")
            self.assertIn("SUBQ_API_KEY", str(subq_attempt["error"]))


class CheckModelsWorkflowTest(unittest.TestCase):
    """check-models: секрет выдаётся только маршруту своего провайдера."""

    def _smoke_env(self) -> dict:
        workflow = (
            Path(__file__).resolve().parents[1]
            / ".github" / "workflows" / "check-models.yml"
        )
        doc = yaml.safe_load(workflow.read_text(encoding="utf-8")) or {}
        step = next(
            s for s in doc["jobs"]["smoke"]["steps"]
            if str(s.get("name", "")).startswith("Smoke")
        )
        return step["env"]

    def test_keys_are_scoped_to_their_route(self) -> None:
        """SUBQ_API_KEY в smoke-env нет вовсе (SubQ убран 2026-12-21)."""
        env = self._smoke_env()
        self.assertNotIn("SUBQ_API_KEY", env)
        # NVIDIA_API_KEY остаётся прежним (как в main): его env не меняем.
        self.assertEqual(env["NVIDIA_API_KEY"], "${{ secrets.NVIDIA_API_KEY }}")


if __name__ == "__main__":
    unittest.main()
