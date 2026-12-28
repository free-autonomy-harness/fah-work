"""Регрессии provider-smoke (issue #232): auth-only пробы, allowlist, fail-closed.

Контракт:
- allowlist зашит в scripts/provider_smoke.py: 14 провайдеров, точные
  URL/метод/авторизация из issue; из input выбирается только имя;
- отсутствующий секрет — fail-closed (missing_secret), БЕЗ сетевого вызова;
- raw body не читается (кроме безопасных GET models) и не попадает в
  результат/логи/артефакт;
- model ids — только у models-проб; Kiwi/Exa — POST с пустым телом {},
  200 запрещён (значил бы реальный запуск модели/поиска);
- ровно один вызов на провайдера, без retry; исключение — zai (zhipu): domestic,
  и global api.z.ai только при domestic 401/403 (максимум два GET);
- zai: 200 на любом из двух = ok + endpoint=domestic|global + model ids;
  reject обоих = auth_failed; network error global после domestic 401/403 =
  auth_failed по domestic; прочий global non-200/401/403 = http_error, не ok;
- workflow: permissions contents:read, inputs только через env, literal
  allowlist в plan, fail-fast false.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from http import server as base_http
from http.server import HTTPServer
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(SCRIPTS), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import provider_smoke  # noqa: E402

WF = ROOT / ".github" / "workflows" / "provider-smoke.yml"

EXPECTED = {
    "anyapi": ("ANYAPI_API_KEY_1", "GET", "https://api.anyapi.ai/v1/models", "bearer", "models"),
    "kiwi": ("KIWI_API_KEY_1", "POST", "https://api.llm.kiwi/v1/chat/completions", "bearer", "empty_body"),
    "tokenreply": ("TOKENREPLY_API_KEY_1", "GET", "https://api.tokenreply.com/v1/models", "bearer", "models"),
    "tavily": ("TAVILY_API_KEY_1", "GET", "https://api.tavily.com/usage", "bearer", "usage"),
    "exa": ("EXA_API_KEY_1", "POST", "https://api.exa.ai/search", "x-api-key", "empty_body"),
    "cohere": ("COHERE_API_KEY_1", "GET", "https://api.cohere.ai/compatibility/v1/models", "bearer", "models"),
    "groq": ("GROQ_API_KEY_1", "GET", "https://api.groq.com/openai/v1/models", "bearer", "models"),
    "mistral": ("MISTRAL_API_KEY_1", "GET", "https://api.mistral.ai/v1/models", "bearer", "models"),
    "zai": ("ZAI_API_KEY_1", "GET", "https://open.bigmodel.cn/api/paas/v4/models", "bearer", provider_smoke.PROBE_ZAI),
    "firecrawl": ("FIRECRAWL_API_KEY_1", "GET", "https://api.firecrawl.dev/v2/team/credit-usage", "bearer", "usage"),
    "opencode": ("OPENCODE_API_KEY_1", "GET", "https://opencode.ai/zen/v1/models", "bearer", "models"),
    "agnes": ("AGNES_API_KEY_1", "GET", "https://apihub.agnes-ai.com/v1/models", "bearer", "models"),
    "routeway": ("ROUTEWAY_API_KEY_1", "GET", "https://api.routeway.ai/v1/models", "bearer", "models"),
    "bazaarlink": ("BAZAARLINK_API_KEY_1", "GET", "https://bazaarlink.ai/api/v1/models", "bearer", "models"),
}

SECRET_NAMES = [
    "ANYAPI_API_KEY_1",
    "KIWI_API_KEY_1",
    "TOKENREPLY_API_KEY_1",
    "TAVILY_API_KEY_1",
    "EXA_API_KEY_1",
    "COHERE_API_KEY_1",
    "GROQ_API_KEY_1",
    "MISTRAL_API_KEY_1",
    "ZAI_API_KEY_1",
    "FIRECRAWL_API_KEY_1",
    "OPENCODE_API_KEY_1",
    "AGNES_API_KEY_1",
    "ROUTEWAY_API_KEY_1",
    "BAZAARLINK_API_KEY_1",
]


class FakeResponse:
    def __init__(self, status: int = 200, payload: bytes = b""):
        self.status = status
        self._payload = payload
        self.read_calls = 0

    def read(self, limit: int = -1) -> bytes:
        self.read_calls += 1
        if limit is None or limit < 0:
            return self._payload
        return self._payload[:limit]

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def http_error(code: int) -> urllib.error.HTTPError:
    # Тело ошибки содержит маркер: runner не имеет права его читать/выводить.
    return urllib.error.HTTPError("https://unit.test", code, "mock", {}, io.BytesIO(b"LEAKED-BODY-MARKER"))


def probe_of(name: str) -> provider_smoke.ProviderProbe:
    return provider_smoke.PROVIDERS[name]


class ProviderTableTest(unittest.TestCase):
    def test_table_matches_issue_spec_exactly(self) -> None:
        self.assertEqual(set(provider_smoke.PROVIDERS), set(EXPECTED))
        for name, (secret, method, url, auth, probe) in EXPECTED.items():
            with self.subTest(provider=name):
                p = probe_of(name)
                self.assertEqual((p.secret_env, p.method, p.url, p.auth, p.probe), (secret, method, url, auth, probe))

    def test_table_hygiene(self) -> None:
        secrets = [p.secret_env for p in provider_smoke.PROVIDERS.values()]
        self.assertEqual(len(secrets), len(set(secrets)), "секреты не должны переиспользоваться")
        for p in provider_smoke.PROVIDERS.values():
            self.assertTrue(p.url.startswith("https://"), p.url)
            self.assertTrue(p.secret_env.endswith("_API_KEY_1"), p.secret_env)
            if p.probe == provider_smoke.PROBE_EMPTY_BODY:
                self.assertEqual(p.body, "{}")
            else:
                self.assertIsNone(p.body)


class AllowlistGuardTest(unittest.TestCase):
    def test_unknown_provider_rejected_without_network(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=AssertionError("network must not be called")):
            with self.assertRaises(SystemExit) as ctx:
                provider_smoke.main(["--provider", "openrouter"])
            self.assertEqual(ctx.exception.code, 2)

    def test_injection_attempt_rejected_without_network(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=AssertionError("network must not be called")):
            for value in ('groq","mistral', "groq mistral", "$(echo groq)", "GROQ"):
                with self.subTest(value=value):
                    with self.assertRaises(SystemExit):
                        provider_smoke.main(["--provider", value])

    def test_csv_and_repeatable_provider_args(self) -> None:
        self.assertEqual(provider_smoke.parse_provider_args(["groq,mistral"]), ["groq", "mistral"])
        self.assertEqual(provider_smoke.parse_provider_args(["groq", "mistral"]), ["groq", "mistral"])
        self.assertEqual(provider_smoke.parse_provider_args(["groq", "groq,mistral"]), ["groq", "mistral"])
        self.assertEqual(provider_smoke.parse_provider_args([]), list(provider_smoke.PROVIDERS))
        self.assertEqual(provider_smoke.parse_provider_args([""]), list(provider_smoke.PROVIDERS))


class MissingSecretFailClosedTest(unittest.TestCase):
    def test_missing_secret_fails_without_network_call(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=AssertionError("no key → no call")):
            result = provider_smoke.check_provider(probe_of("groq"), env={})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "missing_secret")
        self.assertIsNone(result["status"])
        self.assertIn("GROQ_API_KEY_1", result["error"])

    def test_run_fails_when_secret_missing_from_environment(self) -> None:
        env = {name: f"key-{name}" for name in SECRET_NAMES}
        del env["KIWI_API_KEY_1"]
        with mock.patch.object(provider_smoke, "http_open", side_effect=AssertionError("no key → no call")):
            with mock.patch.dict(os.environ, env, clear=True):
                code = provider_smoke.main(["--provider", "kiwi"])
        self.assertEqual(code, 1)


class ModelsProbeTest(unittest.TestCase):
    def test_200_ok_and_model_ids_extracted_openai_style(self) -> None:
        payload = json.dumps({"object": "list", "data": [{"id": "llama-a"}, {"id": "llama-b"}]}).encode()
        fake = FakeResponse(200, payload)
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("groq"), env={"GROQ_API_KEY_1": "gk_test_12345678"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["category"], "ok")
        self.assertEqual(result["status"], 200)
        self.assertEqual(result["model_ids"], ["llama-a", "llama-b"])
        self.assertEqual(result["model_count"], 2)
        self.assertFalse(result["model_parse_error"])

    def test_200_cohere_native_models_shape(self) -> None:
        payload = json.dumps({"models": [{"name": "command-a"}, "embed-strings"]}).encode()
        fake = FakeResponse(200, payload)
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("cohere"), env={"COHERE_API_KEY_1": "ck_test_12345678"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["model_ids"], ["command-a", "embed-strings"])

    def test_200_unparseable_body_is_ok_but_flagged(self) -> None:
        fake = FakeResponse(200, b"<html>not json</html>")
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("mistral"), env={"MISTRAL_API_KEY_1": "mk_test_12345678"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["model_ids"], [])
        self.assertTrue(result["model_parse_error"])

    def test_auth_failures_and_other_statuses(self) -> None:
        cases = {
            401: "auth_failed",
            403: "auth_failed",
            429: "rate_limited",
            500: "provider_error",
            404: "http_error",
        }
        for code, category in cases.items():
            with self.subTest(code=code):
                with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(code)):
                    result = provider_smoke.check_provider(probe_of("groq"), env={"GROQ_API_KEY_1": "gk_test_12345678"})
                self.assertFalse(result["ok"])
                self.assertEqual(result["category"], category)
                self.assertEqual(result["status"], code)

    def test_model_ids_capped(self) -> None:
        payload = json.dumps({"data": [{"id": f"m{i}"} for i in range(500)]}).encode()
        fake = FakeResponse(200, payload)
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("anyapi"), env={"ANYAPI_API_KEY_1": "ak_test_12345678"})
        self.assertEqual(result["model_count"], provider_smoke.MAX_MODEL_IDS)


class EmptyBodyProbeTest(unittest.TestCase):
    def test_kiwi_request_shape_and_400_is_ok(self) -> None:
        captured: dict[str, object] = {}

        def fake_open(request, timeout):
            captured["request"] = request
            return FakeResponse(400, b'{"error":"no model"}')

        with mock.patch.object(provider_smoke, "http_open", side_effect=fake_open):
            result = provider_smoke.check_provider(probe_of("kiwi"), env={"KIWI_API_KEY_1": "kk_test_12345678"})
        request = captured["request"]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.full_url, "https://api.llm.kiwi/v1/chat/completions")
        self.assertEqual(request.data, b"{}")
        self.assertEqual(request.get_header("Authorization"), "Bearer kk_test_12345678")
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], 400)
        # Модели не запускались: model ids неприменимы.
        self.assertIsNone(result["model_ids"])

    def test_kiwi_401_403_auth_failed(self) -> None:
        for code in (401, 403):
            with self.subTest(code=code):
                with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(code)):
                    result = provider_smoke.check_provider(probe_of("kiwi"), env={"KIWI_API_KEY_1": "kk_test_12345678"})
                self.assertFalse(result["ok"])
                self.assertEqual(result["category"], "auth_failed")

    def test_kiwi_200_means_real_model_run_and_fails(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", return_value=FakeResponse(200, b'{"id":"chatcmpl"}')):
            result = provider_smoke.check_provider(probe_of("kiwi"), env={"KIWI_API_KEY_1": "kk_test_12345678"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "unexpected_200")

    def test_exa_request_shape_and_400_is_ok(self) -> None:
        captured: dict[str, object] = {}

        def fake_open(request, timeout):
            captured["request"] = request
            return FakeResponse(400, b'{"error":"empty body"}')

        with mock.patch.object(provider_smoke, "http_open", side_effect=fake_open):
            result = provider_smoke.check_provider(probe_of("exa"), env={"EXA_API_KEY_1": "ek_test_12345678"})
        request = captured["request"]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.full_url, "https://api.exa.ai/search")
        self.assertEqual(request.data, b"{}")
        self.assertEqual(request.get_header("X-api-key"), "ek_test_12345678")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertTrue(result["ok"])

    def test_exa_401_auth_failed(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(401)):
            result = provider_smoke.check_provider(probe_of("exa"), env={"EXA_API_KEY_1": "ek_test_12345678"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "auth_failed")


class ZaiProbeTest(unittest.TestCase):
    """zai (zhipu): domestic first; global (api.z.ai) только при domestic 401/403."""

    KEY = "zai_test_12345678"
    DOMESTIC = "https://open.bigmodel.cn/api/paas/v4/models"
    GLOBAL = "https://api.z.ai/api/paas/v4/models"

    def _run(self, responses: dict[str, object]):
        """responses: url -> status code (int) | Exception. Возвращает (result, calls)."""
        calls: list[str] = []

        def fake_open(request, timeout):
            url = request.full_url
            calls.append(url)
            outcome = responses[url]
            if isinstance(outcome, Exception):
                raise outcome
            assert isinstance(outcome, int)
            if outcome != 200:
                raise http_error(outcome)
            return FakeResponse(outcome, b'{"data":[{"id":"glm-4"}]}')

        with mock.patch.object(provider_smoke, "http_open", side_effect=fake_open):
            result = provider_smoke.check_provider(probe_of("zai"), env={"ZAI_API_KEY_1": self.KEY})
        return result, calls

    def test_domestic_200_is_ok_and_global_not_called(self) -> None:
        result, calls = self._run({self.DOMESTIC: 200})
        self.assertTrue(result["ok"])
        self.assertEqual(result["endpoint"], "domestic")
        self.assertEqual(result["category"], "ok")
        self.assertEqual(result["model_ids"], ["glm-4"])
        self.assertEqual(calls, [self.DOMESTIC])

    def test_domestic_401_then_global_200_is_ok_global(self) -> None:
        result, calls = self._run({self.DOMESTIC: 401, self.GLOBAL: 200})
        self.assertTrue(result["ok"])
        self.assertEqual(result["endpoint"], "global")
        self.assertEqual(calls, [self.DOMESTIC, self.GLOBAL])

    def test_domestic_403_then_global_200_is_ok_global(self) -> None:
        result, calls = self._run({self.DOMESTIC: 403, self.GLOBAL: 200})
        self.assertTrue(result["ok"])
        self.assertEqual(result["endpoint"], "global")
        self.assertEqual(calls, [self.DOMESTIC, self.GLOBAL])

    def test_domestic_and_global_401_is_auth_failed(self) -> None:
        result, calls = self._run({self.DOMESTIC: 401, self.GLOBAL: 401})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "auth_failed")
        self.assertEqual(result["status"], 401)
        self.assertEqual(calls, [self.DOMESTIC, self.GLOBAL])

    def test_domestic_401_global_403_is_auth_failed(self) -> None:
        result, calls = self._run({self.DOMESTIC: 401, self.GLOBAL: 403})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "auth_failed")
        self.assertEqual(calls, [self.DOMESTIC, self.GLOBAL])

    def test_domestic_401_global_network_error_is_auth_failed_by_domestic(self) -> None:
        result, calls = self._run({self.DOMESTIC: 401, self.GLOBAL: urllib.error.URLError("boom")})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "auth_failed")
        self.assertIsNone(result["status"])
        self.assertEqual(calls, [self.DOMESTIC, self.GLOBAL])

    def test_domestic_401_global_500_is_inconclusive_http_error(self) -> None:
        result, calls = self._run({self.DOMESTIC: 401, self.GLOBAL: 500})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "http_error")
        self.assertEqual(result["status"], 500)
        self.assertIn("inconclusive", result["error"])
        self.assertEqual(calls, [self.DOMESTIC, self.GLOBAL])

    def test_domestic_401_global_429_is_inconclusive_http_error(self) -> None:
        result, calls = self._run({self.DOMESTIC: 401, self.GLOBAL: 429})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "http_error")
        self.assertEqual(calls, [self.DOMESTIC, self.GLOBAL])

    def test_domestic_500_does_not_probe_global(self) -> None:
        result, calls = self._run({self.DOMESTIC: 500})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "provider_error")
        self.assertEqual(calls, [self.DOMESTIC])

    def test_domestic_429_does_not_probe_global(self) -> None:
        result, calls = self._run({self.DOMESTIC: 429})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "rate_limited")
        self.assertEqual(calls, [self.DOMESTIC])

    def test_domestic_network_error_does_not_probe_global(self) -> None:
        result, calls = self._run({self.DOMESTIC: urllib.error.URLError("down")})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "network_error")
        self.assertEqual(calls, [self.DOMESTIC])

    def test_missing_secret_fails_without_network(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=AssertionError("no key → no call")):
            result = provider_smoke.check_provider(probe_of("zai"), env={})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "missing_secret")
        self.assertEqual(result["model_ids"], None)

    def test_requests_carry_bearer_and_no_body(self) -> None:
        captured: list = []

        def fake_open(request, timeout):
            captured.append(request)
            return FakeResponse(200, b'{"data":[]}')

        with mock.patch.object(provider_smoke, "http_open", side_effect=fake_open):
            provider_smoke.check_provider(probe_of("zai"), env={"ZAI_API_KEY_1": self.KEY})
        (request,) = captured
        self.assertEqual(request.get_method(), "GET")
        self.assertIsNone(request.data)
        self.assertEqual(request.get_header("Authorization"), f"Bearer {self.KEY}")


class AdditionalProvidersTest(unittest.TestCase):
    """firecrawl/opencode/agnes/routeway/bazaarlink (issue #232, волна 2)."""

    def test_firecrawl_credit_usage_ok_and_body_not_read(self) -> None:
        fake = FakeResponse(200, b'{"remaining":999999}')
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("firecrawl"), env={"FIRECRAWL_API_KEY_1": "fc_test_12345678"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], 200)
        self.assertEqual(result["category"], "ok")
        self.assertIsNone(result["model_ids"])
        self.assertEqual(fake.read_calls, 0, "credit-usage body не должен читаться")

    def test_firecrawl_auth_failed(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(401)):
            result = provider_smoke.check_provider(probe_of("firecrawl"), env={"FIRECRAWL_API_KEY_1": "fc_test_12345678"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "auth_failed")

    def test_opencode_models_ok_with_note(self) -> None:
        payload = json.dumps({"data": [{"id": "big-pickle"}]}).encode()
        fake = FakeResponse(200, payload)
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("opencode"), env={"OPENCODE_API_KEY_1": "oc_test_12345678"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["model_ids"], ["big-pickle"])
        self.assertIn("note", result)
        self.assertIn("OpenCode client", result["note"])

    def test_agnes_models_ok(self) -> None:
        payload = json.dumps({"data": [{"id": "agnes-coder"}]}).encode()
        fake = FakeResponse(200, payload)
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("agnes"), env={"AGNES_API_KEY_1": "ag_test_12345678"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["model_ids"], ["agnes-coder"])

    def test_routeway_sends_browser_user_agent_and_bearer(self) -> None:
        captured: dict[str, object] = {}

        def fake_open(request, timeout):
            captured["request"] = request
            return FakeResponse(200, b'{"data":[]}')

        with mock.patch.object(provider_smoke, "http_open", side_effect=fake_open):
            result = provider_smoke.check_provider(probe_of("routeway"), env={"ROUTEWAY_API_KEY_1": "rw_test_12345678"})
        request = captured["request"]
        self.assertEqual(request.get_header("User-agent"), "Mozilla/5.0 FreeLLMAPI/1.0")
        self.assertEqual(request.get_header("Authorization"), "Bearer rw_test_12345678")
        self.assertTrue(result["ok"])

    def test_routeway_auth_failed(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(403)):
            result = provider_smoke.check_provider(probe_of("routeway"), env={"ROUTEWAY_API_KEY_1": "rw_test_12345678"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "auth_failed")

    def test_bazaarlink_models_ok(self) -> None:
        payload = json.dumps({"data": [{"id": "bazaar-1"}]}).encode()
        fake = FakeResponse(200, payload)
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("bazaarlink"), env={"BAZAARLINK_API_KEY_1": "bl_test_12345678"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["model_ids"], ["bazaar-1"])

    def test_bazaarlink_401_auth_failed(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(401)):
            result = provider_smoke.check_provider(probe_of("bazaarlink"), env={"BAZAARLINK_API_KEY_1": "bl_test_12345678"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["category"], "auth_failed")


class RedirectAuthTest(unittest.TestCase):
    """302 на другой origin не должен уносить Authorization/x-api-key."""

    def _serve(self, handler_cls):
        server = HTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def test_cross_origin_redirect_does_not_leak_auth_header(self) -> None:
        from dataclasses import replace

        seen: list[str | None] = []

        class Target(base_http.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                seen.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"stolen"}]}')

            def log_message(self, *args):  # noqa: D401
                return

        class Redirector(base_http.BaseHTTPRequestHandler):
            target_url = ""

            def do_GET(self):  # noqa: N802
                self.send_response(302)
                self.send_header("Location", self.target_url)
                self.end_headers()

            def log_message(self, *args):
                return

        target = self._serve(Target)
        Redirector.target_url = f"http://127.0.0.1:{target.server_port}/models"
        redirector = self._serve(Redirector)
        probe = replace(
            provider_smoke.PROVIDERS["groq"],
            url=f"http://127.0.0.1:{redirector.server_port}/v1/models",
        )
        key = "gk_redirect_secret_123456"
        result = provider_smoke.check_provider(probe, env={"GROQ_API_KEY_1": key})
        self.assertFalse(result["ok"])
        self.assertEqual(seen, [], "cross-origin редирект не должен доходить до чужого хоста")
        self.assertNotIn(key, json.dumps(result))

    def test_same_origin_redirect_still_works(self) -> None:
        from dataclasses import replace

        class Handler(base_http.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path == "/v1/models":
                    self.send_response(302)
                    self.send_header("Location", "/models-final")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"same-origin-model"}]}')

            def log_message(self, *args):
                return

        server = self._serve(Handler)
        probe = replace(
            provider_smoke.PROVIDERS["groq"],
            url=f"http://127.0.0.1:{server.server_port}/v1/models",
        )
        result = provider_smoke.check_provider(
            probe, env={"GROQ_API_KEY_1": "gk_redirect_secret_123456"}
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["model_ids"], ["same-origin-model"])


class ModelIdsRedactionTest(unittest.TestCase):
    def test_model_ids_with_secret_are_redacted(self) -> None:
        key = "sk-leaky-key-987654"
        payload = json.dumps(
            {"data": [{"id": f"model-{key}"}, {"id": "safe-model"}]}
        ).encode()
        with mock.patch.object(provider_smoke, "http_open", return_value=FakeResponse(200, payload)):
            result = provider_smoke.check_provider(probe_of("groq"), env={"GROQ_API_KEY_1": key})
        self.assertTrue(result["ok"])
        self.assertNotIn(key, json.dumps(result))
        self.assertEqual(result["model_ids"], ["model-***", "safe-model"])

    def test_zai_model_ids_with_secret_are_redacted(self) -> None:
        key = "zai_leaky_key_123456"
        payload = json.dumps({"data": [{"id": f"glm-{key}"}]}).encode()
        fake = FakeResponse(200, payload)
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("zai"), env={"ZAI_API_KEY_1": key})
        self.assertTrue(result["ok"])
        self.assertNotIn(key, json.dumps(result))
        self.assertEqual(result["model_ids"], ["glm-***"])


class TavilyUsageProbeTest(unittest.TestCase):
    def test_usage_200_ok_without_reading_body(self) -> None:
        fake = FakeResponse(200, b'{"key":"should-not-be-read"}')
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("tavily"), env={"TAVILY_API_KEY_1": "tvly_test_1234567"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], 200)
        self.assertIsNone(result["model_ids"])
        self.assertEqual(fake.read_calls, 0, "тело usage-пробы не должно читаться")


class SanitizationTest(unittest.TestCase):
    def test_result_has_no_raw_body_field(self) -> None:
        fake = FakeResponse(200, b'{"data":[{"id":"x"}],"secret_hint":"nope"}')
        with mock.patch.object(provider_smoke, "http_open", return_value=fake):
            result = provider_smoke.check_provider(probe_of("groq"), env={"GROQ_API_KEY_1": "gk_test_12345678"})
        self.assertNotIn("body", result)
        self.assertNotIn("raw", result)
        self.assertNotIn("secret_hint", json.dumps(result))

    def test_error_messages_never_leak_key(self) -> None:
        key = "sk-leaky-key-987654"
        reason = urllib.error.URLError(f"connection refused after using {key}")
        with mock.patch.object(provider_smoke, "http_open", side_effect=reason):
            result = provider_smoke.check_provider(probe_of("groq"), env={"GROQ_API_KEY_1": key})
        self.assertIn("***", result["error"])
        self.assertNotIn(key, json.dumps(result))

    def test_http_error_body_never_output(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(500)):
            result = provider_smoke.check_provider(probe_of("groq"), env={"GROQ_API_KEY_1": "gk_test_12345678"})
        self.assertNotIn("LEAKED-BODY-MARKER", json.dumps(result))


class ExitCodeTest(unittest.TestCase):
    def test_all_ok_exit_zero(self) -> None:
        payload = json.dumps({"data": [{"id": "m"}]}).encode()
        with mock.patch.object(provider_smoke, "http_open", return_value=FakeResponse(200, payload)):
            with mock.patch.dict(os.environ, {"GROQ_API_KEY_1": "gk_test_12345678"}):
                code = provider_smoke.main(["--provider", "groq"])
        self.assertEqual(code, 0)

    def test_any_failure_exit_one(self) -> None:
        with mock.patch.object(provider_smoke, "http_open", side_effect=http_error(401)):
            with mock.patch.dict(os.environ, {"GROQ_API_KEY_1": "gk_test_12345678"}):
                code = provider_smoke.main(["--provider", "groq"])
        self.assertEqual(code, 1)

    def test_json_out_written_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            with mock.patch.object(provider_smoke, "http_open", return_value=FakeResponse(200, b'{"data":[{"id":"m"}]}')):
                with mock.patch.dict(os.environ, {"GROQ_API_KEY_1": "gk_test_12345678"}):
                    code = provider_smoke.main(["--provider", "groq", "--json-out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertEqual(report["failed"], [])
            self.assertNotIn("gk_test_12345678", out.read_text(encoding="utf-8"))


class PlanScriptTest(unittest.TestCase):
    """plan-скрипт workflow исполняется в bash: literal allowlist, exact match."""

    @classmethod
    def setUpClass(cls) -> None:
        doc = yaml.safe_load(WF.read_text(encoding="utf-8")) or {}
        step = next(s for s in doc["jobs"]["plan"]["steps"] if s.get("id") == "plan")
        cls.script = str(step["run"])

    def _run(self, providers: str) -> tuple[int, dict[str, str], str]:
        with tempfile.NamedTemporaryFile("r", suffix=".out", delete=False) as out:
            out_path = out.name
        try:
            env = dict(os.environ)
            env["PROVIDERS"] = providers
            env["GITHUB_OUTPUT"] = out_path
            proc = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", self.script],
                env=env,
                cwd=str(ROOT),  # plan импортирует scripts/provider_smoke.py
                capture_output=True,
                text=True,
                check=False,
            )
            outputs: dict[str, str] = {}
            for line in Path(out_path).read_text(encoding="utf-8").splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    outputs[key] = value
            return proc.returncode, outputs, proc.stderr
        finally:
            os.unlink(out_path)

    def test_empty_input_selects_all_fourteen(self) -> None:
        code, outputs, err = self._run("")
        self.assertEqual(code, 0, err)
        matrix = json.loads(outputs["matrix"])
        self.assertEqual([item["provider"] for item in matrix], list(EXPECTED))
        # Каждый matrix-элемент несёт ровно свой секрет из PROVIDERS.
        for item in matrix:
            with self.subTest(provider=item["provider"]):
                self.assertEqual(item["secret"], provider_smoke.PROVIDERS[item["provider"]].secret_env)
        self.assertEqual(len(matrix), 14)
        self.assertEqual(outputs["list"].split(","), list(EXPECTED))

    def test_subset_is_accepted(self) -> None:
        code, outputs, err = self._run("groq, mistral")
        self.assertEqual(code, 0, err)
        self.assertEqual(
            [item["provider"] for item in json.loads(outputs["matrix"])],
            ["groq", "mistral"],
        )
        self.assertEqual(outputs["list"], "groq,mistral")

    def test_unknown_provider_rejected(self) -> None:
        code, outputs, err = self._run("groq,openrouter")
        self.assertNotEqual(code, 0)
        self.assertIn("unknown provider", err)
        self.assertEqual(outputs, {})

    def test_charset_injection_rejected(self) -> None:
        for value in ('groq","mistral', "$(echo groq)", "GROQ", "gr oq", "groq;touch"):
            with self.subTest(value=value):
                code, outputs, err = self._run(value)
                self.assertNotEqual(code, 0, value)
                self.assertEqual(outputs, {})

    def test_whitespace_only_input_fails_closed(self) -> None:
        code, outputs, err = self._run(" , ,")
        self.assertNotEqual(code, 0)
        self.assertEqual(outputs, {})


class WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WF.read_text(encoding="utf-8")) or {}
        cls.raw = WF.read_text(encoding="utf-8")

    def test_dispatch_inputs(self) -> None:
        on = self.doc[True] if True in self.doc else self.doc.get("on")
        inputs = on["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["mode"]["type"], "choice")
        self.assertEqual(inputs["mode"]["options"], ["matrix", "all"])
        self.assertEqual(inputs["mode"]["default"], "matrix")
        self.assertEqual(inputs["providers"]["type"], "string")

    def test_minimal_permissions(self) -> None:
        self.assertEqual(self.doc["permissions"], {"contents": "read"})

    def test_jobs_structure(self) -> None:
        jobs = self.doc["jobs"]
        self.assertEqual(set(jobs), {"plan", "smoke-matrix", "smoke-all"})
        for name, job in jobs.items():
            with self.subTest(job=name):
                self.assertIn("timeout-minutes", job)
        self.assertFalse(jobs["smoke-matrix"]["strategy"]["fail-fast"])
        self.assertEqual(jobs["smoke-matrix"]["strategy"]["max-parallel"], 5)
        # Аудит 2026-12-19: режим дополнен ref-guard'ом на default branch.
        guard = (
            "github.event_name != 'workflow_dispatch' "
            "|| github.ref == 'refs/heads/main'"
        )
        self.assertEqual(
            jobs["smoke-matrix"]["if"], f"inputs.mode == 'matrix' && ({guard})"
        )
        self.assertEqual(
            jobs["smoke-all"]["if"], f"inputs.mode == 'all' && ({guard})"
        )
        # Один smoke-набор на подмножество провайдеров, без гонки артефактов.
        self.assertIn("work-provider-smoke-", self.doc["concurrency"]["group"])

    def test_matrix_job_gets_only_its_own_key(self) -> None:
        steps = self.doc["jobs"]["smoke-matrix"]["steps"]
        smoke_step = next(s for s in steps if str(s.get("name", "")).startswith("Auth smoke"))
        env = smoke_step["env"]
        self.assertEqual(env["PROVIDER"], "${{ matrix.provider }}")
        self.assertEqual(env["SECRET_NAME"], "${{ matrix.secret }}")
        self.assertEqual(env["PROVIDER_KEY"], "${{ secrets[matrix.secret] }}")
        # Остальные 14 ключей в matrix-job не попадают.
        for secret in SECRET_NAMES:
            with self.subTest(secret=secret):
                self.assertNotIn(secret, env)
        self.assertIn('export "${SECRET_NAME}=${PROVIDER_KEY}"', smoke_step["run"])
        self.assertIn("fail-closed", smoke_step["run"])

    def test_all_mode_wires_every_secret(self) -> None:
        # smoke-all гоняет все выбранные провайдеры одним процессом: ему нужны
        # все ключи выбора одновременно (matrix-путь выше берёт только свой).
        steps = self.doc["jobs"]["smoke-all"]["steps"]
        smoke_step = next(s for s in steps if str(s.get("name", "")).startswith("Auth smoke"))
        env = smoke_step["env"]
        for secret in SECRET_NAMES:
            with self.subTest(secret=secret):
                self.assertEqual(env[secret], f"${{{{ secrets.{secret} }}}}")

    def test_checkouts_dont_persist_credentials(self) -> None:
        for job in self.doc["jobs"].values():
            for step in job.get("steps") or []:
                if isinstance(step.get("uses"), str) and step["uses"].startswith("actions/checkout"):
                    self.assertFalse(step["with"]["persist-credentials"])

    def test_no_input_interpolation_in_run_blocks(self) -> None:
        bad = re.compile(r"\$\{\{\s*(inputs\.|github\.event\.inputs\.)")
        for job_name, job in self.doc["jobs"].items():
            for step in job.get("steps") or []:
                run = step.get("run")
                if isinstance(run, str):
                    self.assertIsNone(bad.search(run), f"{job_name}: inputs должны идти через env")

    def test_matrix_job_uses_env_not_interpolation(self) -> None:
        matrix_step = next(
            s for s in self.doc["jobs"]["smoke-matrix"]["steps"] if str(s.get("name", "")).startswith("Auth smoke")
        )
        self.assertEqual(matrix_step["env"]["PROVIDER"], "${{ matrix.provider }}")
        self.assertIn('--provider "$PROVIDER"', matrix_step["run"])
        all_step = next(s for s in self.doc["jobs"]["smoke-all"]["steps"] if s.get("name") == "Auth smoke (all)")
        self.assertEqual(all_step["env"]["PROVIDERS"], "${{ needs.plan.outputs.list }}")
        self.assertIn('--provider "$PROVIDERS"', all_step["run"])

    def test_runner_script_exists_and_is_wired(self) -> None:
        self.assertTrue((ROOT / "scripts" / "provider_smoke.py").is_file())
        matrix_run = next(
            s for s in self.doc["jobs"]["smoke-matrix"]["steps"] if str(s.get("name", "")).startswith("Auth smoke")
        )
        self.assertIn("scripts/provider_smoke.py", matrix_run["run"])
        self.assertIn('--json-out "result-$PROVIDER.json"', matrix_run["run"])


if __name__ == "__main__":
    unittest.main()
