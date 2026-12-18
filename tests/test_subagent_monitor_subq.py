#!/usr/bin/env python3
"""Монитор субагентов: маршрут chain задаёт endpoint и ключ (follow-up #53).

Контракт:
- subq-маршрут ходит на SubQ endpoint (HARNESS_SUBQ_BASE_URL или
  https://api.subq.ai/v1) с ключом из своего key_env (SUBQ_API_KEY), а не на
  NVIDIA endpoint с чужим ключом;
- nvidia-маршрут не меняется: прежний env и прежний ключ монитора;
- нет ключа маршрута → попытка не делается, монитор идёт к следующему.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Голые mock.patch("subagent_monitor...") резолвят модуль по имени: без
# scripts/ в sys.path файл проходит только после другого теста (см.
# tests/test_subagent.py). Держим standalone-прогон рабочим.
sys.path.insert(0, str(ROOT / "scripts"))

from scripts import subagent_monitor  # noqa: E402
from scripts.subagent_monitor import (  # noqa: E402
    SUBQ_BASE_URL_DEFAULT,
    SubagentMonitor,
    load_chain_specs,
)
from scripts.subagent_protocol import SubagentRequest  # noqa: E402

SUBQ_MODEL = "subq-savant-1.4"
NVIDIA_MODEL = "z-ai/glm-5.3-flash"
SUBQ_SPEC = {SUBQ_MODEL: {"provider": "subq", "key_env": "SUBQ_API_KEY"}}
SUBQ_SPEC_MAX = {
    SUBQ_MODEL: {
        "provider": "subq",
        "key_env": "SUBQ_API_KEY",
        "preflight_params": {"reasoning_effort": "max"},
    }
}
NVIDIA_SPEC = {NVIDIA_MODEL: {"provider": "nvidia", "key_env": "NVIDIA_API_KEY"}}


def ok_proc() -> mock.Mock:
    return mock.Mock(
        returncode=0,
        stdout=json.dumps({"ok": True, "content": "done"}),
        stderr="",
    )


class MonitorRouteEndpointTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _monitor(self, models, specs, api_key="nvidia-key", **kwargs):
        return SubagentMonitor(
            workspace=self.workspace,
            api_key=api_key,
            models=models,
            route_specs=specs,
            **kwargs,
        )

    def _env_for(self, monitor: SubagentMonitor, model: str) -> dict[str, str]:
        with mock.patch("subagent_monitor.subprocess.run", return_value=ok_proc()) as run:
            monitor._call_nvidia("p", "s", 30, model=model)
        return run.call_args.kwargs["env"]

    def _payload_for(self, monitor: SubagentMonitor, model: str) -> dict:
        with mock.patch("subagent_monitor.subprocess.run", return_value=ok_proc()) as run:
            monitor._call_nvidia("p", "s", 30, model=model)
        return json.loads(run.call_args.kwargs["input"])

    def test_subq_route_uses_subq_endpoint_and_its_key(self) -> None:
        monitor = self._monitor([SUBQ_MODEL], SUBQ_SPEC)
        with mock.patch.dict(
            os.environ,
            {"SUBQ_API_KEY": "subq-key", "HARNESS_SUBQ_BASE_URL": ""},
            clear=False,
        ):
            env = self._env_for(monitor, SUBQ_MODEL)
        self.assertEqual(env["HERMES_BASE_URL"], SUBQ_BASE_URL_DEFAULT)
        self.assertEqual(env["FREELLMAPI_KEY"], "subq-key")
        self.assertEqual(env["SUBQ_API_KEY"], "subq-key")
        # Чужой NVIDIA-ключ на SubQ-маршрут не попадает.
        self.assertNotIn("NVIDIA_API_KEY", env)

    def test_subq_base_url_override_is_normalized(self) -> None:
        monitor = self._monitor([SUBQ_MODEL], SUBQ_SPEC)
        with mock.patch.dict(
            os.environ,
            {"SUBQ_API_KEY": "subq-key", "HARNESS_SUBQ_BASE_URL": "http://127.0.0.1:4000/v1/"},
            clear=False,
        ):
            env = self._env_for(monitor, SUBQ_MODEL)
        self.assertEqual(env["HERMES_BASE_URL"], "http://127.0.0.1:4000/v1")

    def test_subq_route_ignores_router_base_url(self) -> None:
        monitor = self._monitor(
            [SUBQ_MODEL], SUBQ_SPEC, base_url="http://127.0.0.1:3001/v1"
        )
        with mock.patch.dict(
            os.environ,
            {"SUBQ_API_KEY": "subq-key", "HARNESS_SUBQ_BASE_URL": ""},
            clear=False,
        ):
            env = self._env_for(monitor, SUBQ_MODEL)
        self.assertEqual(env["HERMES_BASE_URL"], SUBQ_BASE_URL_DEFAULT)

    def test_nvidia_route_env_is_unchanged(self) -> None:
        monitor = self._monitor([NVIDIA_MODEL], NVIDIA_SPEC)
        env = self._env_for(monitor, NVIDIA_MODEL)
        self.assertEqual(
            set(env),
            {"PATH", "HOME", "NVIDIA_API_KEY", "NVIDIA_SUBAGENT_HTTP_TIMEOUT"},
        )
        self.assertEqual(env["NVIDIA_API_KEY"], "nvidia-key")
        self.assertNotIn("HERMES_BASE_URL", env)

    def test_router_mode_still_applies_to_non_subq(self) -> None:
        monitor = self._monitor(
            [NVIDIA_MODEL], NVIDIA_SPEC, base_url="http://127.0.0.1:3001/v1"
        )
        env = self._env_for(monitor, NVIDIA_MODEL)
        self.assertEqual(env["HERMES_BASE_URL"], "http://127.0.0.1:3001/v1")
        self.assertEqual(env["FREELLMAPI_KEY"], "nvidia-key")
        self.assertEqual(env["NVIDIA_API_KEY"], "nvidia-key")

    def test_subq_payload_has_reasoning_effort_without_sampling(self) -> None:
        monitor = self._monitor([SUBQ_MODEL], SUBQ_SPEC_MAX)
        with mock.patch.dict(
            os.environ,
            {"SUBQ_API_KEY": "subq-key", "HARNESS_SUBQ_BASE_URL": ""},
            clear=False,
        ):
            payload = self._payload_for(monitor, SUBQ_MODEL)
        # SubQ: temperature только 1 или отсутствует, max_tokens не шлём.
        self.assertEqual(
            set(payload), {"model", "messages", "reasoning_effort", "stream"}
        )
        self.assertEqual(payload["model"], SUBQ_MODEL)
        self.assertEqual(payload["reasoning_effort"], "max")
        self.assertNotIn("temperature", payload)
        self.assertNotIn("max_tokens", payload)

    def test_subq_payload_defaults_reasoning_effort_to_max(self) -> None:
        monitor = self._monitor([SUBQ_MODEL], SUBQ_SPEC)
        with mock.patch.dict(
            os.environ,
            {"SUBQ_API_KEY": "subq-key", "HARNESS_SUBQ_BASE_URL": ""},
            clear=False,
        ):
            payload = self._payload_for(monitor, SUBQ_MODEL)
        self.assertEqual(payload["reasoning_effort"], "max")

    def test_nvidia_payload_is_unchanged(self) -> None:
        monitor = self._monitor([NVIDIA_MODEL], NVIDIA_SPEC)
        payload = self._payload_for(monitor, NVIDIA_MODEL)
        self.assertEqual(
            set(payload),
            {"model", "messages", "temperature", "max_tokens", "stream"},
        )
        self.assertEqual(payload["temperature"], 0.2)
        self.assertEqual(payload["max_tokens"], 8192)
        self.assertNotIn("reasoning_effort", payload)

    def test_missing_subq_key_falls_back_to_next_route(self) -> None:
        monitor = self._monitor(
            [SUBQ_MODEL, NVIDIA_MODEL], {**SUBQ_SPEC, **NVIDIA_SPEC}
        )
        request = SubagentRequest.create("general", "task")
        with mock.patch.dict(
            os.environ,
            {"SUBQ_API_KEY": "", "HARNESS_SUBQ_BASE_URL": ""},
            clear=False,
        ), mock.patch("subagent_monitor.time.sleep"), mock.patch(
            "subagent_monitor.subprocess.run", return_value=ok_proc()
        ) as run:
            response = monitor._execute_subagent(request)
        self.assertEqual(response.status, "completed")
        # subq-маршрут без ключа не делал HTTP-попыток: сразу nvidia.
        self.assertEqual(run.call_count, 1)
        payload = json.loads(run.call_args.kwargs["input"])
        self.assertEqual(payload["model"], NVIDIA_MODEL)
        self.assertEqual(run.call_args.kwargs["env"]["NVIDIA_API_KEY"], "nvidia-key")

    def test_invalid_subq_base_url_falls_back_to_next_route(self) -> None:
        monitor = self._monitor(
            [SUBQ_MODEL, NVIDIA_MODEL], {**SUBQ_SPEC, **NVIDIA_SPEC}
        )
        request = SubagentRequest.create("general", "task")
        with mock.patch.dict(
            os.environ,
            {"SUBQ_API_KEY": "subq-key", "HARNESS_SUBQ_BASE_URL": "ftp://x/v1"},
            clear=False,
        ), mock.patch("subagent_monitor.time.sleep"), mock.patch(
            "subagent_monitor.subprocess.run", return_value=ok_proc()
        ) as run:
            response = monitor._execute_subagent(request)
        self.assertEqual(response.status, "completed")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(
            json.loads(run.call_args.kwargs["input"])["model"], NVIDIA_MODEL
        )

    def test_coding_route_skips_subq_model(self) -> None:
        runner = mock.Mock()
        monitor = self._monitor(
            [SUBQ_MODEL],
            SUBQ_SPEC,
            base_repo=self.workspace,
            base_sha="0" * 40,
            artifact_dir=self.workspace,
            coding_runner=runner,
        )
        response = monitor._execute_coding(SubagentRequest.create("coding", "do it"))
        self.assertEqual(response.status, "failed")
        self.assertIn("requires the NVIDIA endpoint", response.error or "")
        runner.assert_not_called()


class ChainSpecsTest(unittest.TestCase):
    def test_specs_loaded_per_route(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chain = Path(tmp) / "chain.json"
            chain.write_text(
                json.dumps(
                    [
                        {
                            "name": "subq", "provider": "subq",
                            "model": SUBQ_MODEL, "key_env": "SUBQ_API_KEY",
                            "timeout_seconds": 1,
                        },
                        {
                            "name": "nv", "provider": "nvidia",
                            "model": NVIDIA_MODEL, "key_env": "NVIDIA_API_KEY",
                            "timeout_seconds": 1,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                load_chain_specs(chain),
                {
                    SUBQ_MODEL: {
                        "provider": "subq",
                        "key_env": "SUBQ_API_KEY",
                        "preflight_params": {},
                    },
                    NVIDIA_MODEL: {
                        "provider": "nvidia",
                        "key_env": "NVIDIA_API_KEY",
                        "preflight_params": {},
                    },
                },
            )

    def test_specs_preserve_preflight_params(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chain = Path(tmp) / "chain.json"
            chain.write_text(
                json.dumps(
                    [
                        {
                            "name": "subq", "provider": "subq",
                            "model": SUBQ_MODEL, "key_env": "SUBQ_API_KEY",
                            "timeout_seconds": 1,
                            "preflight_params": {
                                "reasoning_effort": "high", "max_tokens": 4096,
                            },
                        },
                    ]
                ),
                encoding="utf-8",
            )
            specs = load_chain_specs(chain)
        self.assertEqual(
            specs[SUBQ_MODEL]["preflight_params"],
            {"reasoning_effort": "high", "max_tokens": 4096},
        )

    def test_subq_route_with_nvidia_key_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chain = Path(tmp) / "chain.json"
            chain.write_text(
                json.dumps(
                    [
                        {
                            "name": "subq-nvidia-key", "provider": "subq",
                            "model": SUBQ_MODEL, "key_env": "NVIDIA_API_KEY",
                            "timeout_seconds": 1,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_chain_specs(chain)
        self.assertIn("SUBQ_API_KEY", str(ctx.exception))

    def test_nvidia_route_with_subq_key_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chain = Path(tmp) / "chain.json"
            chain.write_text(
                json.dumps(
                    [
                        {
                            "name": "nvidia-subq-key", "provider": "nvidia",
                            "model": NVIDIA_MODEL, "key_env": "SUBQ_API_KEY",
                            "timeout_seconds": 1,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_chain_specs(chain)
        self.assertIn("NVIDIA_API_KEY", str(ctx.exception))

    def test_cli_passes_chain_specs_to_monitor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chain = Path(tmp) / "chain.json"
            chain.write_text(
                json.dumps(
                    [
                        {
                            "name": "subq", "provider": "subq",
                            "model": SUBQ_MODEL, "key_env": "SUBQ_API_KEY",
                            "timeout_seconds": 1,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch("scripts.subagent_monitor.SubagentMonitor") as cls:
                code = subagent_monitor.main(
                    [
                        "--workspace", tmp, "--api-key", "k",
                        "--chain", str(chain),
                    ]
                )
        self.assertEqual(code, 0)
        self.assertEqual(
            cls.call_args.kwargs["route_specs"][SUBQ_MODEL],
            {
                "provider": "subq",
                "key_env": "SUBQ_API_KEY",
                "preflight_params": {},
            },
        )


class StandaloneRunTest(unittest.TestCase):
    def test_module_runs_standalone(self) -> None:
        """Regression: bare mock.patch("subagent_monitor...") needs scripts/ on sys.path.

        Свежий интерпретатор без ранее импортированных тестов: при отсутствии
        scripts/ в sys.path класс падает с ModuleNotFoundError.
        """
        proc = subprocess.run(
            [
                sys.executable, "-m", "unittest",
                "tests.test_subagent_monitor_subq.MonitorRouteEndpointTest",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])


if __name__ == "__main__":
    unittest.main()
