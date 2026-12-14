"""P5.2: градация сложности 1–6 → минимально достаточная модель.

Покрывает: эвристику (простая/сложная задача, детерминированность),
ручной оверрайд лейблом `complexity:N`, выбор стартовой модели по уровню,
fallback только к более способным, обратную совместимость (без
--complexity цепочка прежняя) и shadow-отчёт `complexity.json` в fetch_issue.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import complexity  # noqa: E402
import fetch_issue  # noqa: E402
import run_chain  # noqa: E402


def full_chain() -> list[dict]:
    """Baseline-цепочка из репозитория (kimi → … → nemotron)."""
    return json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))


class EstimateComplexityTest(unittest.TestCase):
    def test_simple_issue_is_level_1(self) -> None:
        report = complexity.resolve_complexity(
            "Fix typo in README",
            "Small fix: rename variable and correct a typo in the docs.",
            [],
        )
        self.assertEqual(report["level"], 1)
        self.assertEqual(report["source"], "heuristic")
        self.assertIn("typo", report["simple_markers"])

    def test_complex_issue_reaches_top_level(self) -> None:
        body = (
            "Refactor the architecture of the data layer: split the integration "
            "module, add security checks and a data migration for the new schema. "
            "Touch src/db/schema.ts, src/db/migrate.py, src/api/handlers.ts, "
            "src/api/routes.ts, src/services/auth.ts, src/services/store.ts, "
            "tests/test_db.py, tests/test_api.py, docs/architecture.md "
            "and update the deployment scripts. The migration must be safe to "
            "re-run under concurrency; document the race condition handling."
        )
        report = complexity.resolve_complexity("Big refactor of data architecture", body, [])
        self.assertEqual(report["level"], 6)
        self.assertGreaterEqual(len(report["files"]), 5)
        self.assertIn("refactor", report["complex_markers"])
        self.assertIn("data-migration", report["complex_markers"])

    def test_estimate_is_deterministic(self) -> None:
        body = "Integrate the billing module with src/billing.ts and src/api.ts"
        first = complexity.estimate_complexity("Integration task", body)
        second = complexity.estimate_complexity("Integration task", body)
        self.assertEqual(first, second)
        self.assertEqual(first["level"], second["level"])

    def test_level_is_clamped_to_range(self) -> None:
        huge = "security security refactor refactor " + " ".join(
            f"src/file{index}.ts" for index in range(15)
        )
        report = complexity.estimate_complexity("x" * 2000, huge)
        self.assertLessEqual(report["level"], complexity.MAX_LEVEL)
        empty = complexity.estimate_complexity("", "")
        self.assertGreaterEqual(empty["level"], complexity.MIN_LEVEL)


class LabelOverrideTest(unittest.TestCase):
    def test_label_overrides_heuristic(self) -> None:
        report = complexity.resolve_complexity(
            "Fix typo", "small typo fix", ["bug", "complexity:5"]
        )
        self.assertEqual(report["level"], 5)
        self.assertEqual(report["source"], "label")
        self.assertEqual(report["label"], "complexity:5")
        # Разбор эвристики сохраняется — A/B видит расхождение с человеком.
        self.assertEqual(report["simple_markers"], ["typo"])

    def test_label_is_case_insensitive_with_spaces(self) -> None:
        self.assertEqual(complexity.override_from_labels(["Complexity: 3"]), (3, "Complexity: 3"))

    def test_label_without_value_falls_back_to_heuristic(self) -> None:
        report = complexity.resolve_complexity("Fix typo", "typo", ["complexity"])
        self.assertEqual(report["source"], "heuristic")

    def test_invalid_label_value_fails_loud(self) -> None:
        for label in ("complexity:9", "complexity:0", "complexity:abc"):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    complexity.override_from_labels([label])


class GradedChainTest(unittest.TestCase):
    def test_level_one_starts_from_weakest_and_escalates(self) -> None:
        graded = complexity.graded_chain(full_chain(), 1)
        self.assertEqual(
            [route["model"] for route in graded],
            [
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "thinkingmachines/inkling-2-small",
                "mistralai/mistral-large-4-1t-a52b",
                "minimaxai/minimax-m3.1-flash",
                "z-ai/glm-5.3-flash",
                "moonshotai/kimi-k3.1-pro",
            ],
        )

    def test_level_three_skips_weaker_models(self) -> None:
        graded = complexity.graded_chain(full_chain(), 3)
        self.assertEqual(
            [route["model"] for route in graded],
            [
                "mistralai/mistral-large-4-1t-a52b",
                "minimaxai/minimax-m3.1-flash",
                "z-ai/glm-5.3-flash",
                "moonshotai/kimi-k3.1-pro",
            ],
        )
        # Fallback не содержит моделей слабее стартовой.
        self.assertNotIn("thinkingmachines/inkling-2-small", [r["model"] for r in graded])
        self.assertNotIn("nvidia/nemotron-3.5-super-vl-120b-a12b", [r["model"] for r in graded])

    def test_level_six_is_single_most_capable_route(self) -> None:
        graded = complexity.graded_chain(full_chain(), 6)
        self.assertEqual([route["model"] for route in graded], ["moonshotai/kimi-k3.1-pro"])

    def test_invalid_level_rejected(self) -> None:
        for level in (0, 7, -1, "3"):
            with self.subTest(level=level):
                with self.assertRaises(ValueError):
                    complexity.graded_chain(full_chain(), level)

    def test_unknown_model_rejected(self) -> None:
        chain = [{"name": "x", "provider": "nvidia", "model": "nobody/new-model", "key_env": "NVIDIA_API_KEY"}]
        with self.assertRaises(ValueError):
            complexity.graded_chain(chain, 3)

    def test_missing_capability_level_rejected(self) -> None:
        chain = [r for r in full_chain() if r["model"] != "z-ai/glm-5.3-flash"]
        with self.assertRaises(ValueError):
            complexity.graded_chain(chain, 1)

    def test_ladder_covers_allowed_nvidia_models(self) -> None:
        """Лестница способностей и ALLOWED_NVIDIA_MODELS — одно и то же множество."""
        self.assertEqual(
            set(complexity.MODEL_CAPABILITY_LEVELS), set(run_chain.ALLOWED_NVIDIA_MODELS)
        )
        self.assertEqual(
            sorted(complexity.MODEL_CAPABILITY_LEVELS.values()),
            list(range(complexity.MIN_LEVEL, complexity.MAX_LEVEL + 1)),
        )

    def test_ungraded_route_names(self) -> None:
        """M5: свободные маршруты (FreeLLMAPI auto) вне лестницы способностей."""
        self.assertEqual(complexity.ungraded_route_names(full_chain()), [])
        mixed = full_chain() + [{"name": "freellmapi-auto", "model": "auto"}]
        self.assertEqual(complexity.ungraded_route_names(mixed), ["freellmapi-auto"])

    def test_repository_chain_covers_all_levels(self) -> None:
        graded = complexity.graded_chain(full_chain(), 1)
        self.assertEqual(len(graded), 6)
        for level in range(1, 7):
            self.assertTrue(complexity.graded_chain(full_chain(), level))


class RunChainComplexityTest(unittest.TestCase):
    """run_chain: --complexity режет цепочку; без него — прежнее поведение."""

    def run_chain_with(
        self,
        tmp: Path,
        extra_args: list[str],
        *,
        disabled_routes: str = "",
    ) -> tuple[int, dict, list[str]]:
        base = tmp / "base"
        workspace = tmp / "workspace"
        out = tmp / "out"
        out.mkdir(parents=True, exist_ok=True)
        base.mkdir(exist_ok=True)
        (base / "README.md").write_text("base\n", encoding="utf-8")
        import subprocess

        subprocess.run(["git", "-C", str(base), "init", "-q"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(base), "config", "user.name", "t"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(base), "config", "user.email", "t@local"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(base), "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(base), "commit", "-qm", "base"], check=True, capture_output=True)
        prompt = tmp / "prompt.txt"
        prompt.write_text("do the task", encoding="utf-8")
        chain_file = tmp / "chain.json"
        chain_file.write_text(json.dumps(full_chain()), encoding="utf-8")
        tried: list[str] = []

        def fake_run_route(route, **kwargs):
            tried.append(str(route["name"]))
            return {"route": route["name"], "exit": 0, "error": None}

        argv = [
            "--chain", str(chain_file),
            "--prompt", str(prompt),
            "--base", str(base),
            "--workspace", str(workspace),
            "--out", str(out),
            "--target", "sandbox",
            "--issue", "10",
            "--base-sha", "a" * 40,
            "--disabled-routes", disabled_routes,
            *extra_args,
        ]

        def fake_subagent(*args, **kwargs):
            if kwargs["kind"] == "review":
                return {"status": "completed", "result": "PASS"}
            return {"status": "completed", "result": "explore done"}

        def fake_patch(base_dir, workspace_dir, path):
            path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
            return path, ["README.md"]

        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0, "error": None}), \
                mock.patch.object(run_chain, "run_route", side_effect=fake_run_route), \
                mock.patch.object(run_chain, "make_patch", side_effect=fake_patch), \
                mock.patch.object(run_chain, "call_orchestrated_subagent", side_effect=fake_subagent):
            code = run_chain._main(argv)
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        return code, meta, tried

    def test_without_complexity_chain_is_unchanged(self) -> None:
        """Обратная совместимость: нет --complexity → baseline-цепочка."""
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(Path(tmp), [])
            self.assertEqual(code, 0)
            # Baseline-цепочка стартует с самой способной модели.
            self.assertEqual(tried, ["kimi-k31-pro-nvidia"])
            self.assertNotIn("complexity_level", meta)

    def test_complexity_selects_start_route_and_falls_forward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(Path(tmp), ["--complexity", "3"])
            self.assertEqual(code, 0)
            # Уровень 3 стартует с mistral; к слабым моделям цепочка не идёт.
            self.assertEqual(tried, ["mistral-large-4-nvidia"])
            self.assertEqual(meta["complexity_level"], 3)

    def test_freellmapi_chain_skips_grading_instead_of_failing(self) -> None:
        """M5: --complexity не должен ломать цепочку без capability-уровней."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            out = root / "out"
            out.mkdir()
            prompt = root / "prompt.txt"
            prompt.write_text("task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "freellmapi-auto", "provider": "freellmapi", "model": "auto",
                "key_env": "FREELLMAPI_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt),
                "--base", str(root / "base"), "--workspace", str(root / "workspace"),
                "--out", str(out), "--target", "sandbox", "--issue", "10",
                "--base-sha", "a" * 40, "--complexity", "3",
            ]
            env = {
                "HERMES_BASE_URL": "http://localhost:3001/v1",
                "FREELLMAPI_KEY": "free-key-123",
                "HARNESS_SUBAGENT_MONITOR": "0",
            }

            def fake_patch(base_dir, workspace_dir, path):
                path.write_text("diff\n", encoding="utf-8")
                return path, ["README.md"]

            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                run_chain, "preflight_route", return_value={"exit": 0, "error": None}
            ), mock.patch.object(
                run_chain, "run_route",
                return_value={"route": "freellmapi-auto", "exit": 0, "error": None},
            ), mock.patch.object(
                run_chain, "make_patch", side_effect=fake_patch
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent"
            ):
                code = run_chain._main(argv)
            self.assertEqual(code, 0)
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertNotIn("complexity_level", meta)
            self.assertIn("not applied", meta["complexity_skipped"])
            self.assertIn("freellmapi-auto", meta["complexity_skipped"])

    def test_disabled_start_route_falls_to_more_capable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(
                Path(tmp), ["--complexity", "3"],
                disabled_routes="mistral-large-4-nvidia",
            )
            self.assertEqual(code, 0)
            self.assertEqual(tried, ["minimax-m3.1-flash-nvidia"])
            self.assertEqual(meta["complexity_level"], 3)

    def test_invalid_complexity_fails_loud(self) -> None:
        """Битый --complexity — громкая ошибка (как parse_verify_json):
        run_chain.main пишет meta.json с ошибкой и возвращает 1."""
        for value in ("0", "7", "abc"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "out").mkdir()
                (root / "base").mkdir()
                (root / "prompt.txt").write_text("do the task", encoding="utf-8")
                chain_file = root / "chain.json"
                chain_file.write_text(json.dumps(full_chain()), encoding="utf-8")
                argv = [
                    "--chain", str(chain_file),
                    "--prompt", str(root / "prompt.txt"),
                    "--base", str(root / "base"),
                    "--workspace", str(root / "workspace"),
                    "--out", str(root / "out"),
                    "--target", "sandbox",
                    "--issue", "10",
                    "--base-sha", "a" * 40,
                    "--complexity", value,
                ]
                code = run_chain.main(argv)
                self.assertEqual(code, 1)
                meta = json.loads((root / "out" / "meta.json").read_text(encoding="utf-8"))
                self.assertIn("invalid --complexity", str(meta.get("error")))


class FetchIssueComplexityTest(unittest.TestCase):
    """fetch_issue пишет complexity.json; промпт не меняется (shadow)."""

    def run_main(self, tmp: Path, labels: list[str], title: str = "Задача", body: str = "Сделай X.") -> tuple[int, Path, str]:
        import fetch_issue  # noqa: E402 — как в тестах ниже

        template = tmp / "prompt.md"
        template.write_text("TITLE={{TITLE}}\nBODY={{BODY}}\n", encoding="utf-8")
        out_dir = tmp / "out"
        issue = {
            "number": 7,
            "title": title,
            "body": body,
            # GitHub API отдаёт лейблы объектами {"name": ...}.
            "labels": [{"name": label} for label in labels],
        }

        def fake_get(path: str, token: str) -> dict:
            if path.endswith("/issues/7"):
                return issue
            if path.endswith("/comments?per_page=100&page=1"):
                return []
            return {}

        env = {
            "GH_TOKEN": "t",
            "HARNESS_MEMORY_ENABLED": "false",
            "HARNESS_MEMORY_SHADOW": "false",
            "HARNESS_MEMORY_PLAYBOOK": "false",
            "HARNESS_BOT_LOGIN": "free-autonomy-harness-bot[bot]",
        }
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            fetch_issue, "api_get", fake_get
        ), contextlib.redirect_stderr(stderr):
            code = fetch_issue.main(
                [
                    "--repo", "org/harness-core",
                    "--issue", "7",
                    "--target", "sandbox",
                    "--base-sha", "abc",
                    "--template", str(template),
                    "--out-dir", str(out_dir),
                ]
            )
        return code, out_dir, stderr.getvalue()

    def test_complexity_report_written_and_prompt_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out_dir, err = self.run_main(
                Path(tmp), ["complexity:4"], body="Сделай X."
            )
            self.assertEqual(code, 0, err)
            report = json.loads((out_dir / "complexity.json").read_text(encoding="utf-8"))
            self.assertEqual(report["level"], 4)
            self.assertEqual(report["source"], "label")
            self.assertEqual(report["label"], "complexity:4")
            self.assertIn("simple_markers", report)
            # Shadow: уровень не попадает в промпт (baseline не меняется).
            prompt = (out_dir / "prompt.txt").read_text(encoding="utf-8")
            self.assertNotIn("complexity", prompt.lower())

    def test_heuristic_used_without_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out_dir, err = self.run_main(Path(tmp), [])
            self.assertEqual(code, 0, err)
            report = json.loads((out_dir / "complexity.json").read_text(encoding="utf-8"))
            self.assertEqual(report["source"], "heuristic")
            self.assertTrue(1 <= report["level"] <= 6)

    def test_invalid_label_fails_loud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out_dir, err = self.run_main(Path(tmp), ["complexity:9"])
            self.assertEqual(code, 1)
            self.assertIn("complexity label out of range", err)
            self.assertFalse((out_dir / "prompt.txt").exists())


class RunAgentShComplexityTest(unittest.TestCase):
    """run_agent.sh передаёт --complexity только при включённой градации."""

    def setUp(self) -> None:
        self.source = (ROOT / "scripts" / "run_agent.sh").read_text(encoding="utf-8")

    def test_grading_is_gated_by_flag(self) -> None:
        self.assertIn("HARNESS_COMPLEXITY_GRADING", self.source)
        self.assertIn('--complexity "${COMPLEXITY_LEVEL}"', self.source)

    def test_complexity_args_expand_in_invocation(self) -> None:
        self.assertIn('"${COMPLEXITY_ARGS[@]}"', self.source)


if __name__ == "__main__":
    unittest.main()
