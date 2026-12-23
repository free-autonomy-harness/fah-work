"""Канон цепочки владельца (2026-12-22): subq-savant-1.4-direct + nemotron.

Контракт:
- в харнесе два агрегатора, NVIDIA и FreeLLMAPI; сторонние upstream'ы
  подключаются только внутри FreeLLMAPI, отдельными провайдерами харнеса не
  бывают. deepseek через FreeLLMAPI (model auto) — отдельное решение:
  scripts/model_chain.freellmapi.json при llm: freellmapi;
- порядок цепочки закреплён владельцем: сначала прямой SubQ
  (subq-savant-1.4-direct), затем единственный NVIDIA-маршрут
  nemotron-super-vl-nvidia; kilo не подключён (см. ниже);
- прямой провайдер mistral остаётся поддержанным в run_chain
  (DIRECT_PROVIDER_ENDPOINTS) и ходит на свой endpoint, а не на
  HERMES_BASE_URL и не через FreeLLMAPI; в боевой цепочке его больше нет;
- нет ключа маршрута → preflight падает, цепочка идёт к следующему маршруту,
  чужой ключ не подставляется (key_env зафиксирован в валидаторе);
- kilo (kilo/nvidia/nemotron-3.5-super-vl:free) осознанно НЕ в цепочке:
  в контуре нет endpoint'а kilo (нет провайдера в provider_smoke.py, нет
  секретов в workflow). Включение — отдельное решение: нужен endpoint
  (сейчас его нет, выдумывать нельзя) + секрет KILO_API_KEY.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402

CHAIN = json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
FREELMAPI_CHAIN = json.loads(
    (SCRIPTS / "model_chain.freellmapi.json").read_text(encoding="utf-8")
)


def mistral_route(**overrides):
    base = {
        "name": "mistral-large-4",
        "provider": "mistral",
        "model": "mistral-large-4",
        "key_env": "MISTRAL_API_KEY_1",
        "timeout_seconds": 2400,
        "preflight_params": {"max_tokens": 1024, "temperature": 0.6},
    }
    base.update(overrides)
    return base


class OwnerStackOrderTest(unittest.TestCase):
    """Порядок цепочки — решение владельца, а не стиль кода."""

    def test_exact_order_providers_and_keys(self) -> None:
        self.assertEqual(
            [(r["name"], r["provider"], r["key_env"]) for r in CHAIN],
            [
                ("subq-savant-1.4-direct", "subq", "SUBQ_API_KEY"),
                ("nemotron-super-vl-nvidia", "nvidia", "NVIDIA_API_KEY"),
            ],
        )

    def test_single_nvidia_route_is_nemotron(self) -> None:
        nvidia = [r for r in CHAIN if r["provider"] == "nvidia"]
        self.assertEqual(len(nvidia), 1)
        self.assertEqual(nvidia[0]["name"], "nemotron-super-vl-nvidia")
        self.assertEqual(nvidia[0]["model"], run_chain.NVIDIA_NEMOTRON)

    def test_no_nvidia_mistral_route(self) -> None:
        """NVIDIA-хост mistral-large-4 мёртв (410 Gone) — обратно не добавлять."""
        for r in CHAIN:
            self.assertNotEqual(str(r["model"]).startswith("mistralai/"), True)

    def test_kilo_kilo_nemotron_not_wired(self) -> None:
        """Kilo осознанно не подключён: нет endpoint'а в контуре."""
        blob = json.dumps(CHAIN, ensure_ascii=False).lower()
        self.assertNotIn("kilo", blob)
        self.assertNotIn("nemotron-3.5-super-vl:free", blob)
        self.assertNotIn("kilo", {k.lower() for k in run_chain.DIRECT_PROVIDER_ENDPOINTS})

    def test_direct_provider_allowlist_is_exactly_mistral(self) -> None:
        """Никаких выдуманных direct-провайдеров: только реальный mistral."""
        self.assertEqual(
            run_chain.DIRECT_PROVIDER_ENDPOINTS,
            {"mistral": "https://api.mistral.ai/v1"},
        )
        self.assertEqual(
            run_chain.DIRECT_PROVIDER_KEY_ENVS,
            {"mistral": "MISTRAL_API_KEY_1"},
        )
        # В цепочке нет провайдеров сверх известных: nvidia/subq плюс
        # задекларированные direct-провайдеры.
        self.assertLessEqual(
            {r["provider"] for r in CHAIN} - {"nvidia", "subq"},
            set(run_chain.DIRECT_PROVIDER_ENDPOINTS),
        )

    def test_router_models_go_through_freellmapi_chain(self) -> None:
        """deepseek через FreeLLMAPI (model auto) — отдельное решение, не direct-маршрут."""
        self.assertEqual(
            [(r["provider"], r["model"], r["key_env"]) for r in FREELMAPI_CHAIN],
            [("freellmapi", "auto", "FREELLMAPI_KEY")],
        )


class DirectProviderTest(unittest.TestCase):
    def test_endpoints_are_fixed_and_ignore_router(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://localhost:3001/v1"}, clear=False):
            self.assertEqual(run_chain.route_base_url(mistral_route()), "https://api.mistral.ai/v1")

    def test_validate_chain_accepts_direct_providers(self) -> None:
        run_chain.validate_chain([mistral_route()])

    def test_direct_provider_rejects_foreign_key_env(self) -> None:
        for bad_key in ("NVIDIA_API_KEY", "MISTRAL_API_KEY", "MISTRAL_API_KEY_2", ""):
            with self.subTest(route="mistral", bad_key=bad_key):
                with self.assertRaises(run_chain.ChainError):
                    run_chain.validate_chain([mistral_route(key_env=bad_key)])

    def test_direct_provider_without_key_env_mapping_is_chain_error(self) -> None:
        """Endpoint объявлен, а key_env для провайдера нет → ChainError, не KeyError."""
        with mock.patch.dict(run_chain.DIRECT_PROVIDER_KEY_ENVS, {}, clear=True):
            with self.assertRaises(run_chain.ChainError) as exc:
                run_chain.validate_chain([mistral_route()])
        self.assertIn("mistral", str(exc.exception))

    def test_missing_direct_key_skips_to_next_route(self) -> None:
        """Нет ключа у direct-маршрута → preflight-skip, следующий маршрут реально выполняется."""
        nvidia = {
            "name": "nemotron-super-vl-nvidia",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_NEMOTRON,
            "key_env": "NVIDIA_API_KEY",
            "timeout_seconds": 60,
            "preflight_params": {"max_tokens": 16},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            (base / "README.md").write_text("base\n", encoding="utf-8")
            out = root / "out"
            out.mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("do the task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([mistral_route(), nvidia]), encoding="utf-8")
            tried: list[str] = []

            def fake_run_route(route, **kwargs):
                tried.append(str(route["name"]))
                return {"route": route["name"], "exit": 0, "error": None}

            def fake_subagent(*args, **kwargs):
                if kwargs["kind"] == "review":
                    return {"status": "completed", "result": "PASS"}
                return {"status": "completed", "result": "explore done"}

            def fake_patch(base_dir, workspace_dir, path):
                path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
                return path, ["README.md"]

            real_preflight = run_chain.preflight_route

            def fake_preflight(route, **kwargs):
                # Direct-маршрут идёт через настоящий preflight: ключа нет →
                # ChainError → маршрут пропускается. NVIDIA-маршрут «живой».
                if route["provider"] == "nvidia":
                    return {"exit": 0, "error": None}
                return real_preflight(route, **kwargs)

            env = {"NVIDIA_API_KEY": "nvidia-secret", "MISTRAL_API_KEY_1": ""}
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(run_chain, "preflight_route", side_effect=fake_preflight), \
                    mock.patch.object(run_chain, "run_route", side_effect=fake_run_route), \
                    mock.patch.object(run_chain, "make_patch", side_effect=fake_patch), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=fake_subagent):
                code = run_chain._main([
                    "--chain", str(chain_file),
                    "--prompt", str(prompt),
                    "--base", str(base),
                    "--workspace", str(root / "workspace"),
                    "--out", str(out),
                    "--target", "sandbox",
                    "--issue", "10",
                    "--base-sha", "a" * 40,
                ])
            self.assertEqual(code, 0)
            self.assertEqual(tried, ["nemotron-super-vl-nvidia"])
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["route"], "nemotron-super-vl-nvidia")
            preflights = [a for a in meta["attempts"] if a.get("kind") == "preflight"]
            self.assertEqual(preflights[0]["route"], "mistral-large-4")
            self.assertIn("MISTRAL_API_KEY_1", str(preflights[0].get("error")))

    def test_missing_key_fails_preflight_without_foreign_fallback(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"MISTRAL_API_KEY_1": "", "NVIDIA_API_KEY": "nvidia-secret"},
            clear=False,
        ):
            with self.assertRaises(run_chain.ChainError) as mistral_exc:
                run_chain.preflight_route(mistral_route(), timeout=10)
            self.assertIn("MISTRAL_API_KEY_1", str(mistral_exc.exception))

    def test_preflight_uses_route_endpoint_and_key_env(self) -> None:
        env = {
            "MISTRAL_API_KEY_1": "mistral-secret",
            "HERMES_BASE_URL": "http://localhost:3001/v1",  # роутер не должен подменяться
            "NVIDIA_API_KEY": "nvidia-secret",
        }
        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"ok": true, "error": null}', stderr=""
        )
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            run_chain.subprocess, "run", return_value=completed
        ) as proc:
            result = run_chain.preflight_route(mistral_route(), timeout=30)
        self.assertEqual(result["exit"], 0)
        kwargs = proc.call_args.kwargs
        payload = json.loads(kwargs["input"])
        self.assertEqual(payload["model"], "mistral-large-4")
        child_env = kwargs["env"]
        self.assertEqual(child_env["HERMES_BASE_URL"], "https://api.mistral.ai/v1")
        self.assertEqual(child_env["HARNESS_PREFLIGHT_KEY_ENV"], "MISTRAL_API_KEY_1")
        self.assertEqual(child_env["MISTRAL_API_KEY_1"], "mistral-secret")

    def test_run_route_env_file_contains_only_own_key_and_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            env_texts: list[str] = []

            def fake_run(cmd, **kwargs):
                env_path = Path(cmd[cmd.index("--env-file") + 1])
                env_texts.append(env_path.read_text(encoding="utf-8"))
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout='{"type": "system", "subtype": "init"}\n',
                    stderr="",
                )

            env = {
                "MISTRAL_API_KEY_1": "mistral-secret",
                "NVIDIA_API_KEY": "nvidia-secret",
                "HERMES_BASE_URL": "",
            }
            with mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=fake_run):
                attempt = run_chain.run_route(
                    mistral_route(), prompt="p", base=root / "base",
                    workspace=root / "ws", out_dir=out, timeout=10, image="img",
                )
            self.assertEqual(attempt["exit"], 0)
            text = env_texts[0]
            self.assertIn("MISTRAL_API_KEY_1=mistral-secret", text)
            self.assertIn("HERMES_BASE_URL=https://api.mistral.ai/v1", text)
            self.assertIn("OPENAI_BASE_URL=https://api.mistral.ai/v1", text)
            self.assertIn("OPENAI_API_KEY=mistral-secret", text)
            # Чужие ключи в контейнер маршрута не попадают.
            self.assertNotIn("nvidia-secret", text)
            self.assertNotIn("NVIDIA_API_KEY", text)

    def test_docker_command_uses_custom_provider_and_route_endpoint(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_BASE_URL": ""}, clear=False):
            cmd = run_chain.docker_command(
                mistral_route(),
                prompt="hi",
                workspace=Path("/tmp/ws"),
                out_dir=Path("/tmp/out"),
                env_file=Path("/tmp/env"),
                image="image@sha256:abc",
                container_name="harness-test",
            )
        joined = " ".join(cmd)
        self.assertIn("--provider custom", joined)
        self.assertIn("--base-url https://api.mistral.ai/v1", joined)
        self.assertIn("-m mistral-large-4", joined)
        self.assertNotIn("--provider mistral", joined)


if __name__ == "__main__":
    unittest.main()
