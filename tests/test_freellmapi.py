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
import shlex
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
ROOT = Path(__file__).resolve().parents[1]
EGRESS_SCRIPT = SCRIPTS / "egress-allowlist.sh"
sys.path.insert(0, str(SCRIPTS))

import preflight_once  # noqa: E402
import run_chain  # noqa: E402
import subagent_once  # noqa: E402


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


class SubagentEndpointTest(unittest.TestCase):
    """subagent_once: тот же router-контракт, что у preflight_once."""

    def test_resolve_endpoint_defaults_to_nvidia(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": ""}, clear=False):
            url, keys = subagent_once.resolve_endpoint()
        self.assertEqual(url, "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(keys, ["NVIDIA_API_KEY"])

    def test_resolve_endpoint_uses_base_url_with_key_priority(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1/"}, clear=False):
            url, keys = subagent_once.resolve_endpoint()
        self.assertEqual(url, "http://localhost:3001/v1/chat/completions")
        self.assertEqual(keys, ["FREELLMAPI_KEY", "NVIDIA_API_KEY"])

    def test_resolve_endpoint_rejects_garbage(self) -> None:
        for bad in ("localhost:3001", "ftp://x/v1", "http://"):
            with mock.patch.dict(os.environ, {"HERMES_BASE_URL": bad}, clear=False):
                with self.assertRaises(RuntimeError, msg=bad):
                    subagent_once.resolve_endpoint()

    def test_missing_key_is_json_error_not_keyerror(self) -> None:
        stdin = io.StringIO(json.dumps({"model": "auto", "messages": []}))
        stdout = io.StringIO()
        env = {"HERMES_BASE_URL": "", "NVIDIA_API_KEY": ""}
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch("sys.stdin", stdin), \
                mock.patch("sys.stdout", stdout):
            code = subagent_once.main()
        self.assertEqual(code, 1)
        data = json.loads(stdout.getvalue())
        self.assertFalse(data["ok"])
        self.assertIn("missing API key", data["error"])
        self.assertIn("NVIDIA_API_KEY", data["error"])

    def test_subagent_against_local_router(self) -> None:
        seen = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                seen["path"] = self.path
                seen["auth"] = self.headers.get("Authorization")
                seen["body"] = json.loads(body)
                payload = {
                    "choices": [{"message": {"content": "router answer"}}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                }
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
                "NVIDIA_SUBAGENT_HTTP_TIMEOUT": "10",
            }
            stdin = io.StringIO(json.dumps({"model": "auto", "messages": [{"role": "user", "content": "hi"}]}))
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch("sys.stdin", stdin), \
                    mock.patch("sys.stdout", stdout):
                code = subagent_once.main()
            self.assertEqual(code, 0, stdout.getvalue())
            self.assertEqual(seen["path"], "/v1/chat/completions")
            self.assertEqual(seen["auth"], "Bearer free-key-123")
            self.assertEqual(seen["body"]["model"], "auto")
            data = json.loads(stdout.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual(data["content"], "router answer")
            self.assertEqual(data["usage"], {"prompt_tokens": 7, "completion_tokens": 3})
        finally:
            server.shutdown()
            server.server_close()


class EgressAllowlistTest(unittest.TestCase):
    """egress-allowlist.sh: разбор HERMES_BASE_URL и эмиссия правил.

    Скрипт нельзя тестировать целиком без root/netfilter (apt, stage2-hook,
    настоящие iptables, exec main-wrapper), поэтому тесты source-ят его
    (source-guard в начале скрипта), подменяют resolve_domain стабом DNS
    и ставят фейковые iptables/ip6tables в PATH, записывающие свои
    аргументы в лог. Прод-поведение при запуске entrypoint не меняется.

    Контракт, закреплённый тестами:
    - https без порта -> allow resolved host:443, http без порта -> :80;
    - http://host:3001/v1 -> allow resolved host:3001 (путь /v1 не ломает
      извлечение host:port);
    - loopback-хосты (localhost/127.0.0.1/[::1]) не резолвятся в IP:
      внутри контейнера это lo, и allow идёт общим правилом `-o lo`;
      хост-роутер при этом доступен как host.docker.internal:3001;
    - политика OUTPUT — DROP (и для ip6tables): любой другой хост не
      разрешён; нерезолвящийся base URL не добавляет ни одного правила;
    - DNS (udp+tcp/53) разрешён без адресного ограничения — это явный
      контракт скрипта («needed for resolution inside container»).
    """

    # IP из стаба DNS для «чужих» имён: ни одно правило не должно его содержать.
    EVIL_IP = "198.51.100.99"
    BASE_IP = "203.0.113.10"
    HOST_GATEWAY_IP = "192.0.2.1"

    def _run_bash(self, body: str, *, base_url: str | None = None):
        with tempfile.TemporaryDirectory() as tmp:
            stub_dir = Path(tmp) / "bin"
            stub_dir.mkdir()
            log_path = Path(tmp) / "iptables.log"
            for name in ("iptables", "ip6tables"):
                stub = stub_dir / name
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    f"printf '{name} %s\\n' \"$*\" >> \"$EGRESS_STUB_LOG\"\n",
                    encoding="utf-8",
                )
                stub.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = str(stub_dir) + os.pathsep + env.get("PATH", "")
            env["EGRESS_STUB_LOG"] = str(log_path)
            if base_url is None:
                env.pop("HERMES_BASE_URL", None)
            else:
                env["HERMES_BASE_URL"] = base_url
            proc = subprocess.run(
                ["bash", "-c", body], env=env, text=True, capture_output=True, check=False
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rules = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
            return proc.stdout, rules

    def _parse_base_url(self, url: str) -> tuple[str, str]:
        body = (
            f"source {shlex.quote(str(EGRESS_SCRIPT))}\n"
            f"egress_parse_base_url {shlex.quote(url)}\n"
        )
        stdout, _ = self._run_bash(body)
        host, port = stdout.strip().split()
        return host, port

    def _collect_and_apply(self, url: str, allowed_ips: list[str]):
        for ip in allowed_ips:
            self.assertRegex(ip, r"^[0-9.]+$")
        body = (
            f"source {shlex.quote(str(EGRESS_SCRIPT))}\n"
            # Стаб DNS: base-домены резолвятся в BASE_IP, host-gateway — в свой IP,
            # всё остальное (включая loopback-имена, если collect их вдруг
            # резолвит) — в EVIL_IP, чтобы тест заметил лишнее правило.
            "resolve_domain() {\n"
            '    case "$1" in\n'
            "        unresolvable.example.test) ;;\n"
            f"        *.example.test) printf '%s\\n' '{self.BASE_IP}' ;;\n"
            f"        host.docker.internal) printf '%s\\n' '{self.HOST_GATEWAY_IP}' ;;\n"
            f"        *) printf '%s\\n' '{self.EVIL_IP}' ;;\n"
            "    esac\n"
            "}\n"
            "egress_collect_base_url\n"
            "printf 'BASE_URL_PORT=%s\\n' \"${BASE_URL_PORT:-}\"\n"
            "printf 'BASE_URL_IPS=%s\\n' \"${BASE_URL_IPS[*]:-}\"\n"
            f"ALLOWED_IPS=({' '.join(allowed_ips)})\n"
            "egress_apply_iptables\n"
        )
        stdout, rules = self._run_bash(body, base_url=url)
        info = dict(line.split("=", 1) for line in stdout.strip().splitlines() if "=" in line)
        return info, rules

    @staticmethod
    def _accept_destinations(rules: list[str]) -> set[str]:
        dests = set()
        for rule in rules:
            tokens = rule.split()
            if "-d" in tokens and "ACCEPT" in tokens:
                dests.add(tokens[tokens.index("-d") + 1])
        return dests

    def test_parse_host_port_defaults_and_v1_path(self) -> None:
        cases = {
            # https без порта -> 443, путь /v1 не протекает в host:port.
            "https://api.example.test/v1": ("api.example.test", "443"),
            "https://api.example.test": ("api.example.test", "443"),
            "https://api.example.test:8443/v1": ("api.example.test", "8443"),
            # http без порта -> 80, кастомный порт сохраняется.
            "http://api.example.test": ("api.example.test", "80"),
            "http://api.example.test:3001/v1": ("api.example.test", "3001"),
            "http://localhost:3001/v1": ("localhost", "3001"),
            "http://127.0.0.1:3001/v1": ("127.0.0.1", "3001"),
            # Bracketed IPv6: хост — целиком [::1], а не «[» до первого двоеточия.
            "http://[::1]:3001/v1": ("[::1]", "3001"),
            "http://[2001:db8::5]/v1": ("[2001:db8::5]", "80"),
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(self._parse_base_url(url), expected)

    def test_https_base_url_allows_resolved_host_on_443(self) -> None:
        info, rules = self._collect_and_apply("https://freellmapi.example.test/v1", [])
        self.assertEqual(info["BASE_URL_PORT"], "443")
        self.assertEqual(info["BASE_URL_IPS"], self.BASE_IP)
        self.assertIn(
            f"iptables -A OUTPUT -d {self.BASE_IP} -p tcp --dport 443 -j ACCEPT",
            rules,
        )

    def test_http_custom_port_allows_resolved_host_on_custom_port(self) -> None:
        for url, ip in (
            ("http://freellmapi.example.test:3001/v1", self.BASE_IP),
            ("http://host.docker.internal:3001/v1", self.HOST_GATEWAY_IP),
        ):
            with self.subTest(url=url):
                info, rules = self._collect_and_apply(url, [])
                self.assertEqual(info["BASE_URL_PORT"], "3001")
                self.assertEqual(info["BASE_URL_IPS"], ip)
                self.assertIn(
                    f"iptables -A OUTPUT -d {ip} -p tcp --dport 3001 -j ACCEPT",
                    rules,
                )
                self.assertNotIn(
                    f"iptables -A OUTPUT -d {ip} -p tcp --dport 443 -j ACCEPT",
                    rules,
                )

    def test_localhost_custom_port_uses_loopback_allow_not_resolution(self) -> None:
        for url in (
            "http://localhost:3001/v1",
            "http://127.0.0.1:3001/v1",
            "http://[::1]:3001/v1",
        ):
            with self.subTest(url=url):
                info, rules = self._collect_and_apply(url, [])
                # Loopback внутри контейнера — это lo: IP-правило не строится,
                # порт покрывается общим `-o lo -j ACCEPT` ниже.
                self.assertEqual(info["BASE_URL_PORT"], "")
                self.assertEqual(info["BASE_URL_IPS"], "")
                self.assertIn("iptables -A OUTPUT -o lo -j ACCEPT", rules)
                self.assertNotIn(self.EVIL_IP, "\n".join(rules))
                self.assertEqual(self._accept_destinations(rules), set())

    def test_other_host_not_allowed_and_default_policy_drop(self) -> None:
        info, rules = self._collect_and_apply(
            "https://freellmapi.example.test/v1", [self.BASE_IP]
        )
        self.assertEqual(info["BASE_URL_IPS"], self.BASE_IP)
        self.assertIn("iptables -P OUTPUT DROP", rules)
        self.assertIn("ip6tables -P OUTPUT DROP", rules)
        self.assertTrue(any("[EGRESS-DROP]" in rule for rule in rules))
        # Ни одного ACCEPT на адрес, которого нет в allowlist (EVIL_IP стаба DNS).
        self.assertNotIn(self.EVIL_IP, "\n".join(rules))
        self.assertEqual(self._accept_destinations(rules), {self.BASE_IP})

    def test_unresolvable_or_missing_base_url_fails_closed(self) -> None:
        for url in ("https://unresolvable.example.test/v1", ""):
            with self.subTest(url=url):
                info, rules = self._collect_and_apply(url, [])
                self.assertEqual(info["BASE_URL_PORT"], "")
                self.assertEqual(info["BASE_URL_IPS"], "")
                self.assertIn("iptables -P OUTPUT DROP", rules)
                self.assertEqual(self._accept_destinations(rules), set())

    def test_dns_and_loopback_are_the_documented_contract(self) -> None:
        _, rules = self._collect_and_apply("https://freellmapi.example.test/v1", [])
        # DNS разрешён именно так, как записано в скрипте (udp+tcp/53 без
        # привязки к адресу резолвера): без него контейнер не резолвит имена.
        self.assertIn("iptables -A OUTPUT -p udp --dport 53 -j ACCEPT", rules)
        self.assertIn("iptables -A OUTPUT -p tcp --dport 53 -j ACCEPT", rules)
        self.assertIn("iptables -A OUTPUT -o lo -j ACCEPT", rules)
        self.assertIn(
            "iptables -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT",
            rules,
        )


class AgentWorkflowTest(unittest.TestCase):
    def test_agent_yml_has_llm_input_and_env(self) -> None:
        text = (ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8")
        self.assertIn("llm:", text)
        self.assertIn("HERMES_BASE_URL", text)
        self.assertIn("FREELLMAPI_KEY", text)
        self.assertIn("secrets.FREELLMAPI_KEY", text)


class AgentRouterWorkflowTest(unittest.TestCase):
    """Start/stop шаги FreeLLMAPI-роутера в work / agent (llm=freellmapi)."""

    PROVIDER_ENV = [
        "ANYAPI_API_KEY_1", "CHEAPLLM_API_KEY_1", "KIWI_API_KEY_1",
        "TOKENREPLY_API_KEY_1", "TAVILY_API_KEY_1", "EXA_API_KEY_1",
        "COHERE_API_KEY_1", "GROQ_API_KEY_1", "MISTRAL_API_KEY_1",
        "ZAI_API_KEY_1", "FIRECRAWL_API_KEY_1", "OPENCODE_API_KEY_1",
        "AGNES_API_KEY_1", "ROUTEWAY_API_KEY_1", "BAZAARLINK_API_KEY_1",
        "NVIDIA_API_KEY_1",
    ]
    PLATFORM_MAPPING = [
        ("ANYAPI_API_KEY_1", "anyapi"),
        ("CHEAPLLM_API_KEY_1", "cheapllm"),
        ("KIWI_API_KEY_1", "llmkiwi"),
        ("TOKENREPLY_API_KEY_1", "tokenreply"),
        ("TAVILY_API_KEY_1", "tavily"),
        ("EXA_API_KEY_1", "exa"),
        ("COHERE_API_KEY_1", "cohere"),
        ("GROQ_API_KEY_1", "groq"),
        ("MISTRAL_API_KEY_1", "mistral"),
        ("ZAI_API_KEY_1", "zhipu"),
        ("FIRECRAWL_API_KEY_1", "firecrawl"),
        ("OPENCODE_API_KEY_1", "opencode"),
        ("AGNES_API_KEY_1", "agnes"),
        ("ROUTEWAY_API_KEY_1", "routeway"),
        ("BAZAARLINK_API_KEY_1", "bazaarlink"),
        ("NVIDIA_API_KEY_1", "nvidia"),
    ]

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load((ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8"))
        cls.steps = cls.doc["jobs"]["agent"]["steps"]
        cls.names = [s.get("name") for s in cls.steps]

    def _step(self, name: str) -> dict:
        return next(s for s in self.steps if s.get("name") == name)

    def test_router_steps_are_in_place(self) -> None:
        self.assertLess(self.names.index("Resolve key slot"), self.names.index("Start FreeLLMAPI router"))
        self.assertLess(self.names.index("Start FreeLLMAPI router"), self.names.index("Run Hermes model chain"))
        self.assertLess(self.names.index("Run Hermes model chain"), self.names.index("Stop FreeLLMAPI router"))
        self.assertLess(self.names.index("Stop FreeLLMAPI router"), self.names.index("Install gitleaks"))
        self.assertLess(self.names.index("Stop FreeLLMAPI router"), self.names.index("Upload harness output"))

    def test_start_step_condition_and_timeout(self) -> None:
        start = self._step("Start FreeLLMAPI router")
        self.assertEqual(start.get("id"), "router")
        self.assertEqual(start.get("timeout-minutes"), 15)
        cond = start.get("if", "")
        self.assertIn("inputs.llm == 'freellmapi'", cond)
        # Пустой или loopback внешний URL — поднимаем локальный роутер;
        # внешний не-loopback приоритетнее, шаг пропускается.
        self.assertIn("vars.HARNESS_FREELLMAPI_BASE_URL == ''", cond)
        self.assertIn("startsWith(vars.HARNESS_FREELLMAPI_BASE_URL, 'http://localhost')", cond)
        self.assertIn("startsWith(vars.HARNESS_FREELLMAPI_BASE_URL, 'http://127.0.0.1')", cond)

    def test_stop_step_condition(self) -> None:
        stop = self._step("Stop FreeLLMAPI router")
        self.assertEqual(stop.get("if"), "always() && inputs.llm == 'freellmapi'")

    def test_start_step_env_has_all_provider_secrets(self) -> None:
        start = self._step("Start FreeLLMAPI router")
        self.assertEqual(list(start["env"].keys()), self.PROVIDER_ENV)
        for env_name in self.PROVIDER_ENV:
            self.assertEqual(start["env"][env_name], "${{ secrets.%s }}" % env_name)

    def test_start_script_contract(self) -> None:
        script = self._step("Start FreeLLMAPI router")["run"]
        self.assertIn("set -euo pipefail", script)
        self.assertNotIn("set -x", script)
        self.assertIn("docker network inspect bridge", script)
        self.assertIn("ip route default | awk '{print $3; exit}'", script)
        self.assertIn('DIR="$RUNNER_TEMP/freellmapi"', script)
        self.assertIn("umask 077", script)
        self.assertIn("openssl rand -hex 24", script)
        self.assertIn("openssl rand -hex 32", script)
        self.assertIn("ci@freellmapi.local", script)
        self.assertIn('"strategy": "balanced"', script)
        self.assertIn("if value:", script)
        for env_name, platform in self.PLATFORM_MAPPING:
            self.assertIn('("%s", "%s")' % (env_name, platform), script)
        self.assertIn("chmod 600", script)
        self.assertIn("FREEAPI_CONFIG_PATH=/run/freellmapi.config.json", script)
        self.assertIn("NODE_ENV=production", script)
        self.assertIn("ghcr.io/tashfeenahmed/freellmapi:v0.16.72", script)
        self.assertNotIn("ghcr.io/tashfeenahmed/freellmapi:latest", script)
        self.assertIn("--name freellmapi-runner", script)
        self.assertIn('-p "${GW}:3001:3001"', script)
        self.assertIn("-v freellmapi-data:/app/server/data", script)
        self.assertIn("http://$GW:3001/api/ping", script)
        self.assertIn("http://$GW:3001/api/auth/login", script)
        self.assertIn("http://$GW:3001/api/settings/api-key", script)
        self.assertIn('echo "::add-mask::$UNIFIED"', script)
        self.assertIn('echo "base_url=http://$GW:3001/v1" >> "$GITHUB_OUTPUT"', script)
        self.assertIn('echo "unified_key=$UNIFIED" >> "$GITHUB_OUTPUT"', script)

    def test_stop_script_contract(self) -> None:
        script = self._step("Stop FreeLLMAPI router")["run"]
        self.assertIn("docker logs freellmapi-runner > out/freellmapi.log", script)
        self.assertIn("tail -c 204800 out/freellmapi.log", script)
        self.assertIn("docker rm -f freellmapi-runner || true", script)
        self.assertIn("docker volume rm -f freellmapi-data || true", script)

    def test_hermes_env_prefers_router_outputs(self) -> None:
        env = self._step("Run Hermes model chain")["env"]
        self.assertEqual(
            env["HERMES_BASE_URL"],
            "${{ inputs.llm == 'freellmapi' && (steps.router.outputs.base_url || vars.HARNESS_FREELLMAPI_BASE_URL || 'http://localhost:3001/v1') || '' }}",
        )
        self.assertEqual(
            env["FREELLMAPI_KEY"],
            "${{ inputs.llm == 'freellmapi' && (steps.router.outputs.unified_key || secrets.FREELLMAPI_KEY) || '' }}",
        )

    def test_config_generation_filters_empty_and_maps_platforms(self) -> None:
        script = self._step("Start FreeLLMAPI router")["run"]
        code = script.split("python3 - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "config.json")
            env = dict(os.environ)
            for env_name in self.PROVIDER_ENV:
                env[env_name] = ""
            env.update({
                "FREELLMAPI_ADMIN_PASSWORD": "dummy-admin-password",
                "FREELLMAPI_CONFIG_OUT": out,
                "ANYAPI_API_KEY_1": "dummy-anyapi",
                "KIWI_API_KEY_1": "dummy-kiwi",
                "ZAI_API_KEY_1": "dummy-zai",
                "NVIDIA_API_KEY_1": "dummy-nvidia",
            })
            result = subprocess.run(
                [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads(Path(out).read_text(encoding="utf-8"))
        self.assertEqual(config["admin"], {"email": "ci@freellmapi.local", "password": "dummy-admin-password"})
        self.assertEqual(config["routing"], {"strategy": "balanced"})
        self.assertEqual(
            [(k["platform"], k["key"], k["label"]) for k in config["keys"]],
            [
                ("anyapi", "dummy-anyapi", "ci"),
                ("llmkiwi", "dummy-kiwi", "ci"),
                ("zhipu", "dummy-zai", "ci"),
                ("nvidia", "dummy-nvidia", "ci"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
