#!/usr/bin/env python3
"""Тесты канонических индексированных key_env в subagent_monitor.load_chain_specs."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.subagent_monitor import (  # noqa: E402
    SUBQ_BASE_URL_DEFAULT,
    SubagentMonitor,
    load_chain_specs,
)


def _write_chain(tmp: str, routes: list[dict]) -> Path:
    path = Path(tmp) / "chain.json"
    path.write_text(json.dumps(routes), encoding="utf-8")
    return path


class LoadChainSpecsMultiKeyTest(unittest.TestCase):
    def test_canonical_nvidia_keys_accepted(self) -> None:
        valid = ["NVIDIA_API_KEY", "NVIDIA_API_KEY_1", "NVIDIA_API_KEY_2", "NVIDIA_API_KEY_16"]
        for key_env in valid:
            with self.subTest(key_env=key_env), tempfile.TemporaryDirectory() as tmp:
                chain = _write_chain(
                    tmp,
                    [
                        {
                            "name": "nv",
                            "provider": "nvidia",
                            "model": "nv-model",
                            "key_env": key_env,
                        }
                    ],
                )
                specs = load_chain_specs(chain)
                self.assertEqual(specs["nv-model"]["key_env"], key_env)

    def test_canonical_subq_keys_accepted(self) -> None:
        valid = ["SUBQ_API_KEY", "SUBQ_API_KEY_2", "SUBQ_API_KEY_3", "SUBQ_API_KEY_16"]
        for key_env in valid:
            with self.subTest(key_env=key_env), tempfile.TemporaryDirectory() as tmp:
                chain = _write_chain(
                    tmp,
                    [
                        {
                            "name": "sq",
                            "provider": "subq",
                            "model": "sq-model",
                            "key_env": key_env,
                        }
                    ],
                )
                specs = load_chain_specs(chain)
                self.assertEqual(specs["sq-model"]["key_env"], key_env)

    def test_invalid_subq_keys_rejected(self) -> None:
        invalid = [
            "",
            "SUBQ_API_KEY_0",
            "SUBQ_API_KEY_1",
            "SUBQ_API_KEY_02",
            "SUBQ_API_KEY_17",
            "SUBQ_API_KEY_²",
            "SUBQ_API_KEY_foo",
            "SUBQ_API_KEY_",
            "OTHER_KEY",
            "NVIDIA_API_KEY",
            "NVIDIA_API_KEY_2",
        ]
        for key_env in invalid:
            with self.subTest(key_env=key_env), tempfile.TemporaryDirectory() as tmp:
                chain = _write_chain(
                    tmp,
                    [
                        {
                            "name": "sq",
                            "provider": "subq",
                            "model": "sq-model",
                            "key_env": key_env,
                        }
                    ],
                )
                with self.assertRaises(ValueError) as ctx:
                    load_chain_specs(chain)
                self.assertIn("SUBQ_API_KEY", str(ctx.exception))

    def test_invalid_nvidia_keys_rejected(self) -> None:
        invalid = [
            "",
            "NVIDIA_API_KEY_0",
            "NVIDIA_API_KEY_02",
            "NVIDIA_API_KEY_17",
            "NVIDIA_API_KEY_²",
            "NVIDIA_API_KEY_foo",
            "NVIDIA_API_KEY_",
            "OTHER_KEY",
            "SUBQ_API_KEY",
            "SUBQ_API_KEY_2",
        ]
        for key_env in invalid:
            with self.subTest(key_env=key_env), tempfile.TemporaryDirectory() as tmp:
                chain = _write_chain(
                    tmp,
                    [
                        {
                            "name": "nv",
                            "provider": "nvidia",
                            "model": "nv-model",
                            "key_env": key_env,
                        }
                    ],
                )
                with self.assertRaises(ValueError) as ctx:
                    load_chain_specs(chain)
                self.assertIn("NVIDIA_API_KEY", str(ctx.exception))

    def test_monitor_uses_indexed_subq_key_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chain = _write_chain(
                tmp,
                [
                    {
                        "name": "sq2",
                        "provider": "subq",
                        "model": "subq-savant-1.4",
                        "key_env": "SUBQ_API_KEY_2",
                    }
                ],
            )
            specs = load_chain_specs(chain)
            monitor = SubagentMonitor(
                workspace=Path(tmp),
                api_key="nvidia-key",
                models=["subq-savant-1.4"],
                route_specs=specs,
            )
            ok = mock.Mock(
                returncode=0,
                stdout=json.dumps({"ok": True, "content": "done"}),
                stderr="",
            )
            with mock.patch.dict(
                os.environ,
                {"SUBQ_API_KEY_2": "subq-key-2", "HARNESS_SUBQ_BASE_URL": ""},
                clear=False,
            ), mock.patch("subagent_monitor.subprocess.run", return_value=ok) as run:
                monitor._call_nvidia("p", "s", 30, model="subq-savant-1.4")
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["HERMES_BASE_URL"], SUBQ_BASE_URL_DEFAULT)
            self.assertEqual(env["SUBQ_API_KEY_2"], "subq-key-2")
            self.assertEqual(env["FREELLMAPI_KEY"], "subq-key-2")
            self.assertNotIn("NVIDIA_API_KEY", env)


if __name__ == "__main__":
    unittest.main()
