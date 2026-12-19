"""T32 seed-plumbing: HERMES_SEED из workflow в run_chain, meta и контейнер.

Контракт: один явный источник seed на прогон (env HERMES_SEED, без нового
workflow input); обе ноги A/B читают одно значение; без переменной поведение
прежнее (seed не задаётся, никакого случайного дефолта); мусор — явная
ошибка до вызова моделей; seed не считается секретом и не участвует в
redact логов.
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

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "agent.yml"


def agent_doc() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def chain_step(doc: dict) -> dict:
    for step in doc["jobs"]["agent"]["steps"]:
        if step.get("name") == "Run Hermes model chain":
            return step
    raise AssertionError("agent.yml: нет шага Run Hermes model chain")


class SeedWorkflowTest(unittest.TestCase):
    """agent.yml: seed идёт через env-переменную, не через 13-й input."""

    def test_seed_source_is_env_not_a_new_dispatch_input(self) -> None:
        doc = agent_doc()
        on = doc.get("on", doc.get(True))
        inputs = on["workflow_dispatch"]["inputs"]
        # Input не добавляем: inputs уже 12 при норме ≤10, а пин модели A/B
        # и так живёт в переменной (HERMES_DISABLED_ROUTES).
        self.assertFalse([name for name in inputs if "seed" in name.lower()])
        env = chain_step(doc).get("env") or {}
        self.assertEqual(env.get("HERMES_SEED"), "${{ vars.HERMES_SEED || '' }}")

    def test_seed_reaches_chain_only_through_env(self) -> None:
        run = chain_step(agent_doc()).get("run") or ""
        self.assertNotIn("${{", run)


class SeedPinTest(unittest.TestCase):
    """run_chain.seed_pin: один пин на прогон, 0/минус валидны, мусор — ошибка."""

    def test_absent_or_empty_means_no_pin(self) -> None:
        with mock.patch.dict(os.environ, {"HERMES_SEED": ""}, clear=False):
            self.assertIsNone(run_chain.seed_pin())
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HERMES_SEED", None)
            self.assertIsNone(run_chain.seed_pin())

    def test_integer_values_including_zero_and_negative(self) -> None:
        for raw, expected in (("42", 42), ("0", 0), ("-7", -7), (" 42 ", 42)):
            with mock.patch.dict(os.environ, {"HERMES_SEED": raw}, clear=False):
                self.assertEqual(run_chain.seed_pin(), expected)

    def test_garbage_is_explicit_error_not_silent_default(self) -> None:
        for raw in ("abc", "1.5", "42x", "true"):
            with mock.patch.dict(os.environ, {"HERMES_SEED": raw}, clear=False):
                with self.assertRaises(run_chain.ChainError) as ctx:
                    run_chain.seed_pin()
                self.assertIn("HERMES_SEED", str(ctx.exception))
                self.assertIn(raw, str(ctx.exception))


class SeedPreflightTest(unittest.TestCase):
    """Пин важнее per-route preflight seed; без пина payload прежний."""

    def _route(self, **params: object) -> dict:
        route = {
            "name": "r",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
        }
        if params:
            route["preflight_params"] = params
        return route

    def test_pin_overrides_route_seed_for_every_route(self) -> None:
        payloads: list[dict] = []
        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"ok": true}', stderr=""
        )

        def fake_run(cmd, **kwargs):
            payloads.append(json.loads(kwargs["input"]))
            return completed

        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), mock.patch.object(
            run_chain.subprocess, "run", side_effect=fake_run
        ):
            run_chain.preflight_route(self._route(max_tokens=128, seed=0), seed=42)
            run_chain.preflight_route(self._route(max_tokens=256), seed=42)
            run_chain.preflight_route(self._route(max_tokens=128, seed=0))

        self.assertEqual([p["seed"] for p in payloads], [42, 42, 0])


class SeedMainTest(unittest.TestCase):
    """_main: seed пишется в meta и уходит во все стадии маршрута."""

    def _setup(self, root: Path) -> tuple[Path, list[str]]:
        out = root / "out"
        out.mkdir()
        (root / "base").mkdir()
        prompt_file = root / "prompt.txt"
        prompt_file.write_text("task", encoding="utf-8")
        chain_file = root / "chain.json"
        chain = [
            {
                "name": "only",
                "provider": "nvidia",
                "model": run_chain.NVIDIA_GLM53_FLASH,
                "key_env": "NVIDIA_API_KEY",
                "timeout_seconds": 3600,
            }
        ]
        chain_file.write_text(json.dumps(chain), encoding="utf-8")
        argv = [
            "--chain", str(chain_file),
            "--prompt", str(prompt_file),
            "--base", str(root / "base"),
            "--workspace", str(root / "workspace"),
            "--out", str(out),
            "--target", "sandbox",
            "--issue", "10",
            "--base-sha", "a" * 40,
        ]
        return out, argv

    def _run_main(self, argv: list[str]) -> None:
        def fake_make_patch(base, workspace, patch_path):
            patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
            return patch_path, ["README.md"]

        with mock.patch.object(
            run_chain, "preflight_route", return_value={"exit": 0, "error": None}
        ) as preflight, mock.patch.object(
            run_chain, "run_route", return_value={"route": "only", "exit": 0, "error": None}
        ) as main_call, mock.patch.object(
            run_chain, "make_patch", side_effect=fake_make_patch
        ), mock.patch.object(
            run_chain,
            "call_orchestrated_subagent",
            side_effect=lambda *args, **kwargs: {
                "status": "completed",
                "result": "PASS" if kwargs["kind"] == "review" else "findings",
            },
        ):
            self.assertEqual(run_chain._main(argv), 0)
        self._preflight = preflight
        self._main_call = main_call

    def test_seed_recorded_and_passed_to_all_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out, argv = self._setup(Path(tmp))
            with mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "secret", "HERMES_SEED": "42"}, clear=False
            ):
                self._run_main(argv)
            self.assertEqual(self._preflight.call_args.kwargs.get("seed"), 42)
            self.assertEqual(self._main_call.call_args.kwargs.get("seed"), 42)
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["seed"], 42)

    def test_two_ab_legs_with_one_source_get_identical_seed(self) -> None:
        """Две ноги A/B = два прогона с одной переменной: seed в meta одинаков."""
        seeds = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                out, argv = self._setup(Path(tmp))
                with mock.patch.dict(
                    os.environ, {"NVIDIA_API_KEY": "secret", "HERMES_SEED": "42"}, clear=False
                ):
                    self._run_main(argv)
                meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
                seeds.append(meta["seed"])
        self.assertEqual(seeds, [42, 42])

    def test_without_seed_meta_and_calls_keep_old_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out, argv = self._setup(Path(tmp))
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False):
                os.environ.pop("HERMES_SEED", None)
                self._run_main(argv)
            self.assertIsNone(self._preflight.call_args.kwargs.get("seed"))
            self.assertIsNone(self._main_call.call_args.kwargs.get("seed"))
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertNotIn("seed", meta)

    def test_invalid_seed_fails_before_any_model_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out, argv = self._setup(Path(tmp))
            with mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "secret", "HERMES_SEED": "42x"}, clear=False
            ), mock.patch.object(run_chain, "preflight_route") as preflight, mock.patch.object(
                run_chain, "run_route"
            ) as main_call:
                self.assertEqual(run_chain.main(argv), 1)
            preflight.assert_not_called()
            main_call.assert_not_called()
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "failed")
            self.assertIn("HERMES_SEED", meta["error"])
            self.assertIn("42x", meta["error"])


class SeedContainerEnvTest(unittest.TestCase):
    """Пин уходит в контейнер, но не в redact-список секретов."""

    def test_env_file_carries_seed_and_seed_is_not_redacted(self) -> None:
        route = {
            "name": "r",
            "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY",
            "timeout_seconds": 60,
        }
        captured: dict[str, str] = {}

        def fake_docker_command(route, **kwargs):
            env_file = Path(kwargs["env_file"])
            captured["env"] = env_file.read_text(encoding="utf-8")
            return ["true"]

        completed = subprocess.CompletedProcess(
            args=["true"], returncode=0, stdout="sampled with 4242\n", stderr=""
        )
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            workspace.mkdir()
            out = Path(tmp) / "out"
            out.mkdir()
            with mock.patch.dict(
                os.environ,
                {"NVIDIA_API_KEY": "secret", "RUNNER_TEMP": tmp, "HERMES_SEED": "4242"},
                clear=False,
            ), mock.patch.object(
                run_chain, "docker_command", side_effect=fake_docker_command
            ), mock.patch.object(run_chain, "run_streaming", return_value=completed):
                result = run_chain.run_route(
                    route,
                    prompt="x",
                    base=Path(tmp),
                    workspace=workspace,
                    out_dir=out,
                    timeout=60,
                    image="img",
                    reset=False,
                    seed=4242,
                )
            log_text = (out / "route-r.log").read_text(encoding="utf-8")
        self.assertEqual(result["exit"], 0)
        self.assertIn("HERMES_SEED=4242", captured["env"])
        # 4242 не секрет: если бы он попал в extra_secrets, redact вырезал бы
        # его из лога (len >= 4).
        self.assertIn("4242", log_text)


if __name__ == "__main__":
    unittest.main()
