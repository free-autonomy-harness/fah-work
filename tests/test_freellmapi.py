"""FreeLLMAPI / OpenAI-compatible endpoint support (opt-in через HERMES_BASE_URL).

Контракт:
- без HERMES_BASE_URL поведение прежнее: принимаются только nvidia-маршруты;
- с HERMES_BASE_URL валиден non-nvidia provider (`openai`/`freellmapi`)
  с любым model и key_env из манифеста;
- docker_command отдаёт Hermes `--provider custom --base-url <url>`;
- preflight ходит на <base>/chat/completions с FREELLMAPI_KEY (или NVIDIA_API_KEY).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import preflight_once  # noqa: E402
import run_chain  # noqa: E402


def route(**overrides):
    base = {
        "name": "freellmapi-auto",
        "provider": "freellmapi",
        "model": "auto",
        "key_env": "FREELLMAPI_KEY",
        "timeout_seconds": 3300,
        "preflight_params": {"max_tokens": 256},
    }
    base.update(overrides)
    return base


class ValidateChainTest(unittest.TestCase):
    def test_non_nvidia_rejected_without_base_url(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": ""}, clear=False):
            with self.assertRaises(run_chain.ChainError):
                run_chain.validate_chain([route()])

    def test_freellmapi_accepted_with_base_url(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1"}, clear=False):
            run_chain.validate_chain([route()])
            run_chain.validate_chain([route(provider="openai", key_env="OPENAI_API_KEY")])

    def test_unsupported_provider_rejected_even_with_base_url(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1"}, clear=False):
            with self.assertRaises(run_chain.ChainError):
                run_chain.validate_chain([route(provider="acme")])

    def test_invalid_base_url_rejected(self) -> None:
        for bad in ("localhost:3001/v1", "ftp://x/v1", "http://host with space/v1"):
            with mock.patch.dict(os.environ, {"HERMES_BASE_URL": bad}, clear=False):
                with self.assertRaises(run_chain.ChainError, msg=bad):
                    run_chain.validate_chain([route()])

    def test_freellmapi_route_validation_rules_still_apply(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1"}, clear=False):
            with self.assertRaises(run_chain.ChainError):
                run_chain.validate_chain([route(timeout_seconds=0)])
            with self.assertRaises(run_chain.ChainError):
                run_chain.validate_chain([route(preflight_params={"evil": 1})])
            with self.assertRaises(run_chain.ChainError):
                run_chain.validate_chain([route(model="")])

    def test_example_chain_file_is_valid(self) -> None:
        chain = json.loads((SCRIPTS / "model_chain.freellmapi.json").read_text(encoding="utf-8"))
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1"}, clear=False):
            run_chain.validate_chain(chain)

    def test_nvidia_chain_unchanged_without_base_url(self) -> None:
        chain = json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": ""}, clear=False):
            run_chain.validate_chain(chain)


class DockerCommandTest(unittest.TestCase):
    def _cmd(self, env: dict[str, str], rt=None):
        rt = rt or route()
        with mock.patch.dict(os.environ, env, clear=False):
            return run_chain.docker_command(
                rt,
                prompt="hi",
                workspace=Path("/tmp/ws"),
                out_dir=Path("/tmp/out"),
                env_file=Path("/tmp/env"),
                image="image@sha256:abc",
                container_name="harness-test",
            )

    def test_base_url_goes_to_hermes_as_custom_provider(self) -> None:
        cmd = self._cmd({"HERMES_BASE_URL": "http://localhost:3001/v1"})
        joined = " ".join(cmd)
        self.assertIn("--provider custom", joined)
        self.assertIn("--base-url http://localhost:3001/v1", joined)
        self.assertNotIn("--provider freellmapi", joined)

    def test_trailing_slash_normalized(self) -> None:
        cmd = self._cmd({"HERMES_BASE_URL": "http://localhost:3001/v1/"})
        self.assertIn("--base-url http://localhost:3001/v1", " ".join(cmd))
        self.assertNotIn("http://localhost:3001/v1/ ", " ".join(cmd))

    def test_without_base_url_command_unchanged(self) -> None:
        nvidia = {
            "name": "n",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
        }
        cmd = self._cmd({"HERMES_BASE_URL": ""}, nvidia)
        joined = " ".join(cmd)
        self.assertIn("--provider nvidia", joined)
        self.assertNotIn("--base-url", joined)
        self.assertNotIn("--add-host", joined)

    def test_nvidia_route_ignores_base_url(self) -> None:
        nvidia = {
            "name": "n",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
        }
        cmd = self._cmd({"HERMES_BASE_URL": "http://localhost:3001/v1"}, nvidia)
        joined = " ".join(cmd)
        self.assertIn("--provider nvidia", joined)
        self.assertNotIn("--base-url", joined)

    def test_host_docker_internal_gets_add_host(self) -> None:
        cmd = self._cmd({"HERMES_BASE_URL": "http://host.docker.internal:3001/v1"})
        self.assertIn("--add-host=host.docker.internal:host-gateway", cmd)


class PreflightEndpointTest(unittest.TestCase):
    def test_resolve_endpoint_defaults_to_nvidia(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": ""}, clear=False):
            url, keys = preflight_once.resolve_endpoint()
        self.assertEqual(url, "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(keys, ["NVIDIA_API_KEY"])

    def test_resolve_endpoint_uses_base_url(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1/"}, clear=False):
            url, keys = preflight_once.resolve_endpoint()
        self.assertEqual(url, "http://localhost:3001/v1/chat/completions")
        self.assertEqual(keys, ["FREELLMAPI_KEY", "NVIDIA_API_KEY"])

    def test_resolve_endpoint_rejects_garbage(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "localhost:3001"}, clear=False):
            with self.assertRaises(RuntimeError):
                preflight_once.resolve_endpoint()

    def test_preflight_against_local_router(self) -> None:
        seen = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                seen["path"] = self.path
                seen["auth"] = self.headers.get("Authorization")
                seen["body"] = json.loads(body)
                payload = {"choices": [{"message": {"content": "4"}}]}
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # noqa: A002
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            env = {
                "HERMES_BASE_URL": base,
                "FREELLMAPI_KEY": "free-key-123",
                "NVIDIA_API_KEY": "",
                "NVIDIA_PREFLIGHT_HTTP_TIMEOUT": "10",
            }
            stdin = io.StringIO(json.dumps({"model": "auto", "messages": [{"role": "user", "content": "hi"}]}))
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch("sys.stdin", stdin), \
                    mock.patch("sys.stdout", stdout):
                code = preflight_once.main()
            self.assertEqual(code, 0, stdout.getvalue())
            self.assertEqual(seen["path"], "/v1/chat/completions")
            self.assertEqual(seen["auth"], "Bearer free-key-123")
            self.assertEqual(seen["body"]["model"], "auto")
            self.assertEqual(json.loads(stdout.getvalue())["ok"], True)
        finally:
            server.shutdown()
            server.server_close()


class AgentWorkflowTest(unittest.TestCase):
    def test_agent_yml_has_llm_input_and_env(self) -> None:
        text = (ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8")
        self.assertIn("llm:", text)
        self.assertIn("HERMES_BASE_URL", text)
        self.assertIn("FREELLMAPI_KEY", text)
        self.assertIn("secrets.FREELLMAPI_KEY", text)


class RunAgentMonitorTest(unittest.TestCase):
    """run_agent.sh: с HERMES_BASE_URL монитор субагентов не стартует."""

    def _run_agent(self, env_extra: dict[str, str]) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            log = root / "python.log"
            fake = bin_dir / "python3"
            fake.write_text(
                "#!/bin/sh\n"
                f'printf "%s\\n" "$*" >> "{log}"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            base = root / "base"
            base.mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("task", encoding="utf-8")
            env = dict(os.environ)
            env.pop("HERMES_BASE_URL", None)
            env.pop("NVIDIA_API_KEY", None)
            env.pop("HARNESS_COMPLEXITY_GRADING", None)
            env.update({
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                **env_extra,
            })
            proc = subprocess.run(
                [
                    "bash", str(SCRIPTS / "run_agent.sh"),
                    str(base), str(root / "workspace"), str(root / "out"),
                    str(prompt), "sandbox", "13", "a" * 40,
                ],
                env=env, text=True, capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for _ in range(100):
                if log.exists() and "run_chain.py" in log.read_text(encoding="utf-8"):
                    break
                time.sleep(0.02)
            return log.read_text(encoding="utf-8")

    def test_monitor_disabled_with_hermes_base_url(self) -> None:
        log = self._run_agent({
            "HERMES_BASE_URL": "http://localhost:3001/v1",
            "NVIDIA_API_KEY": "nvidia-key",
        })
        self.assertIn("run_chain.py", log)
        self.assertNotIn("subagent_monitor.py", log)

    def test_monitor_enabled_without_base_url(self) -> None:
        log = self._run_agent({"NVIDIA_API_KEY": "nvidia-key"})
        self.assertIn("subagent_monitor.py", log)


class ComplexityWithFreellmapiTest(unittest.TestCase):
    """P5.2 + FreeLLMAPI: градация сложности не должна ломать чужую цепочку."""

    @unittest.expectedFailure
    def test_complexity_grading_does_not_break_freellmapi_chain(self) -> None:
        """БАГ: --complexity на freellmapi-цепочке валит прогон.

        graded_chain требует capability-уровень для каждой модели из
        NVIDIA-лестницы, а у маршрутов ``auto`` его нет: ValueError →
        meta failed, ни один маршрут не запускается. Градация должна
        мягко пропускаться для цепочки без лестницы.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([route()]), encoding="utf-8")
            out = root / "out"
            out.mkdir()
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(root / "base"), "--workspace", str(root / "workspace"),
                "--out", str(out), "--target", "sandbox", "--issue", "13",
                "--base-sha", "a" * 40, "--complexity", "3",
            ]

            def fake_patch(base_dir, workspace_dir, path):
                path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
                return path, ["README.md"]

            env = {
                "HERMES_BASE_URL": "http://localhost:3001/v1",
                "FREELLMAPI_KEY": "free-key",
            }
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                    mock.patch.object(
                        run_chain, "run_route",
                        return_value={"route": "freellmapi-auto", "exit": 0, "error": None},
                    ), \
                    mock.patch.object(run_chain, "make_patch", side_effect=fake_patch), \
                    mock.patch.object(
                        run_chain, "call_orchestrated_subagent",
                        side_effect=lambda *a, **kw: {
                            "status": "completed",
                            "result": "PASS" if kw["kind"] == "review" else "explore done",
                        },
                    ):
                code = run_chain._main(argv)
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(meta["status"], "success")


if __name__ == "__main__":
    unittest.main()
