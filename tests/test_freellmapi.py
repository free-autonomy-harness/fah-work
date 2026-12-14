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
import sys
import threading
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


class ContainerBaseUrlTest(unittest.TestCase):
    """Loopback внутри контейнера не указывает на хост: URL переписывается."""

    def test_loopback_rewritten_to_host_gateway(self) -> None:
        cases = {
            "http://localhost:3001/v1": "http://host.docker.internal:3001/v1",
            "http://127.0.0.1:3001/v1": "http://host.docker.internal:3001/v1",
            "http://0.0.0.0:3001/v1": "http://host.docker.internal:3001/v1",
            "http://[::1]:3001/v1": "http://host.docker.internal:3001/v1",
            "http://localhost": "http://host.docker.internal",
            "https://localhost:8443": "https://host.docker.internal:8443",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(run_chain.container_base_url(raw), expected)

    def test_non_loopback_and_empty_unchanged(self) -> None:
        for raw in (
            "http://host.docker.internal:3001/v1",
            "https://api.example.com/v1",
            "http://10.0.0.5:3001/v1",
            "",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(run_chain.container_base_url(raw), raw)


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
        # Loopback из контейнера недостижим: URL переписывается на host-gateway.
        self.assertIn("--base-url http://host.docker.internal:3001/v1", joined)
        self.assertIn("--add-host=host.docker.internal:host-gateway", cmd)
        self.assertNotIn("--provider freellmapi", joined)

    def test_trailing_slash_normalized(self) -> None:
        cmd = self._cmd({"HERMES_BASE_URL": "http://localhost:3001/v1/"})
        joined = " ".join(cmd)
        self.assertIn("--base-url http://host.docker.internal:3001/v1", joined)
        self.assertNotIn("http://host.docker.internal:3001/v1/ ", joined)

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

    def test_resolve_endpoint_maps_host_gateway_to_host_loopback(self) -> None:
        """Preflight идёт с хоста, где host.docker.internal на Linux не резолвится."""
        with mock.patch.dict(
            os.environ,
            {"HERMES_BASE_URL": "http://host.docker.internal:3001/v1"},
            clear=False,
        ):
            url, keys = preflight_once.resolve_endpoint()
        self.assertEqual(url, "http://127.0.0.1:3001/v1/chat/completions")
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

    def test_agent_yml_default_base_url_is_host_local(self) -> None:
        """Дефолт workflow — localhost: preflight идёт С ХОСТА, а контейнерный
        URL (host.docker.internal) делает run_chain при запуске маршрута."""
        text = (ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8")
        self.assertIn("|| 'http://localhost:3001/v1'", text)

    def test_egress_script_rewrites_loopback_and_allows_port(self) -> None:
        """Egress разрешает именно порт роутера на host-gateway."""
        text = (SCRIPTS / "egress-allowlist.sh").read_text(encoding="utf-8")
        self.assertIn('bu_host="host.docker.internal"', text)
        self.assertIn('--dport "$BASE_URL_PORT"', text)


if __name__ == "__main__":
    unittest.main()
