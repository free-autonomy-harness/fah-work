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
    """Baseline-цепочка из репозитория (deepseek → minimax → inkling → mistral → glm)."""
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
    # Лестница способностей в порядке возрастания (уровень 1 = слабейшая,
    # уровень 6 = самая способная) — как в main, не зависит от SubQ.
    # Целевой стек владельца (2026-12-21): nemotron и kimi убраны из
    # лестницы вместе с цепочкой; glm — вершина лестницы (уровень 6).
    LADDER = [
        "thinkingmachines/inkling-2-small",
        "minimaxai/minimax-m3.1-flash",
        "z-ai/glm-5.3-flash",
    ]
    SUBQ_NAME = complexity.SUBQ_ROUTE_NAME

    @staticmethod
    def nvidia_models(routes: list[dict]) -> list[str]:
        return [str(r["model"]) for r in routes if r.get("provider") == "nvidia"]

    @staticmethod
    def subq_indexes(routes: list[dict]) -> list[int]:
        return [i for i, r in enumerate(routes) if r.get("name") == complexity.SUBQ_ROUTE_NAME]

    def test_level_one_starts_from_weakest_and_escalates(self) -> None:
        graded = complexity.graded_chain(full_chain(), 1)
        # Уровень 1 стартует со слабейшей модели лестницы.
        self.assertEqual(graded[0]["model"], self.LADDER[0])
        # Вся NVIDIA-градация в порядке возрастания (уровни без пропусков).
        self.assertEqual(self.nvidia_models(graded), self.LADDER)

    def test_level_three_skips_weaker_models(self) -> None:
        graded = complexity.graded_chain(full_chain(), 3)
        self.assertEqual(self.nvidia_models(graded), self.LADDER[1:])
        # Fallback не содержит моделей слабее стартовой.
        self.assertNotIn("thinkingmachines/inkling-2-small", [r["model"] for r in graded])
        self.assertNotIn("nvidia/nemotron-3.5-super-vl-120b-a12b", [r["model"] for r in graded])

    def test_level_six_is_single_most_capable_route(self) -> None:
        # Контракт уровня 6 из main: ровно одна самая способная модель.
        graded = complexity.graded_chain(full_chain(), 6)
        self.assertEqual([route["model"] for route in graded], [self.LADDER[-1]])

    @staticmethod
    def start_index(level: int) -> int:
        """Индекс первой модели лестницы со способностью >= level (уровни с пропуском)."""
        for i, model in enumerate(GradedChainTest.LADDER):
            if complexity.MODEL_CAPABILITY_LEVELS[model] >= level:
                return i
        raise AssertionError(f"no ladder route for level {level}")

    def test_every_level_keeps_exact_nvidia_gradation(self) -> None:
        for level in range(1, 7):
            with self.subTest(level=level):
                graded = complexity.graded_chain(full_chain(), level)
                self.assertEqual(self.nvidia_models(graded), self.LADDER[self.start_index(level):])

    def test_subq_route_is_promoted_exactly_one_step(self) -> None:
        """Только SubQ и только на шаг вперёд: за стартом, не перед ним.

        Синтетический SubQ-маршрут: в репозиторной цепочке его больше нет
        (убран 2026-12-21), но механика promotion в коде остаётся.
        """
        subq_route = {
            "name": self.SUBQ_NAME,
            "provider": "subq",
            "model": "subq/subq-savant-1.4",
            "key_env": "SUBQ_API_KEY",
            "timeout_seconds": 600,
        }
        chain = full_chain() + [subq_route]
        # SubQ вставляется только там, где после старта есть осмысленный
        # fallback (≥2 маршрута): лестница inkling(1) → minimax(3) → glm(6).
        for level in (1, 2, 3):
            with self.subTest(level=level):
                graded = complexity.graded_chain(chain, level)
                self.assertEqual(self.subq_indexes(graded), [1])
                self.assertEqual(graded[0]["model"], self.LADDER[self.start_index(level)])
                self.assertEqual(graded[1]["name"], self.SUBQ_NAME)
        # Уровни 4..6: остаётся только glm — SubQ не вставляется перед
        # единственной стартовой моделью.
        for level in (4, 5, 6):
            with self.subTest(level=level):
                self.assertEqual(self.subq_indexes(complexity.graded_chain(chain, level)), [])

    def test_other_non_nvidia_routes_are_not_promoted(self) -> None:
        """Не-NVIDIA маршрут, кроме SubQ, не поднимается (и не подменяет старт)."""
        other = {
            "name": "other-provider-route",
            "provider": "openrouter",
            "model": "someone/other-model",
            "key_env": "OPENROUTER_API_KEY",
            "timeout_seconds": 60,
        }
        # Чужой маршрут стоит первым во входной цепочке, SubQ в середине:
        # порядок входа не даёт ни одному из них права на подъём.
        chain = [other] + [r for r in full_chain() if r["name"] != self.SUBQ_NAME]
        subq = {
            "name": self.SUBQ_NAME,
            "provider": "subq",
            "model": "subq/subq-savant-1.4",
            "key_env": "SUBQ_API_KEY",
            "timeout_seconds": 600,
        }
        chain.insert(3, subq)
        graded = complexity.graded_chain(chain, 1)
        names = [r["name"] for r in graded]
        self.assertNotIn("other-provider-route", names)
        self.assertEqual(self.subq_indexes(graded), [1])
        self.assertEqual(graded[0]["model"], self.LADDER[0])

    def test_chain_without_subq_is_pure_ladder(self) -> None:
        chain = [r for r in full_chain() if r["name"] != self.SUBQ_NAME]
        for level in range(1, 7):
            with self.subTest(level=level):
                graded = complexity.graded_chain(chain, level)
                self.assertEqual(
                    [route["model"] for route in graded], self.LADDER[self.start_index(level):]
                )

    def test_invalid_level_rejected(self) -> None:
        for level in (0, 7, -1, "3"):
            with self.subTest(level=level):
                with self.assertRaises(ValueError):
                    complexity.graded_chain(full_chain(), level)

    def test_unknown_model_rejected(self) -> None:
        chain = [{"name": "x", "provider": "nvidia", "model": "nobody/new-model", "key_env": "NVIDIA_API_KEY"}]
        with self.assertRaises(ValueError):
            complexity.graded_chain(chain, 3)

    def test_missing_top_capability_level_rejected(self) -> None:
        chain = [r for r in full_chain() if r["model"] != "z-ai/glm-5.3-flash"]
        with self.assertRaises(ValueError):
            complexity.graded_chain(chain, 6)

    def test_gap_in_ladder_is_skipped(self) -> None:
        """Снятая модель уровня N не ломает остальные уровни.

        Уровень просто пропускается: перенумерация остальных сменила бы
        решение владельца о способностях моделей.
        """
        chain = [r for r in full_chain() if r["model"] != "minimaxai/minimax-m3.1-flash"]
        self.assertEqual(
            self.nvidia_models(complexity.graded_chain(chain, 1)),
            [
                "thinkingmachines/inkling-2-small",
                "z-ai/glm-5.3-flash",
            ],
        )
        # Пропуск среднего уровня: level 3 стартует сразу с glm (уровень 6).
        self.assertEqual(
            [r["model"] for r in complexity.graded_chain(chain, 3)],
            ["z-ai/glm-5.3-flash"],
        )

    def test_ladder_covers_allowed_nvidia_models(self) -> None:
        """Лестница способностей и ALLOWED_NVIDIA_MODELS — одно и то же множество."""
        self.assertEqual(
            set(complexity.MODEL_CAPABILITY_LEVELS), set(run_chain.ALLOWED_NVIDIA_MODELS)
        )
        levels = sorted(complexity.MODEL_CAPABILITY_LEVELS.values())
        self.assertEqual(len(levels), len(set(levels)))
        self.assertEqual(levels[0], complexity.MIN_LEVEL)
        self.assertEqual(levels[-1], complexity.MAX_LEVEL)
        for level in levels:
            self.assertTrue(complexity.MIN_LEVEL <= level <= complexity.MAX_LEVEL)

    def test_repository_chain_covers_all_routes(self) -> None:
        graded = complexity.graded_chain(full_chain(), 1)
        # 3 NVIDIA-уровня (deepseek/mistral/cheapllm не градируются — не NVIDIA);
        # SubQ-маршрута нет (убран 2026-12-21).
        self.assertEqual(len(graded), len(complexity.MODEL_CAPABILITY_LEVELS))
        for level in range(1, 7):
            with self.subTest(level=level):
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
            # Baseline-цепочка стартует с deepseek (целевой стек 2026-12-21).
            self.assertEqual(tried, ["deepseek-v4.1-flash-cheapllm"])
            self.assertNotIn("complexity_level", meta)

    def test_complexity_selects_start_route_and_falls_forward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(Path(tmp), ["--complexity", "3"])
            self.assertEqual(code, 0)
            # Уровень 3 стартует с minimax; к слабым моделям цепочка не идёт.
            self.assertEqual(tried, ["minimax-m3.1-flash-nvidia"])
            self.assertEqual(meta["complexity_level"], 3)

    def test_disabled_start_route_falls_to_next_capable(self) -> None:
        """Стартовая модель отключена → следующая по лестнице (glm)."""
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(
                Path(tmp), ["--complexity", "3"],
                disabled_routes="minimax-m3.1-flash-nvidia",
            )
            self.assertEqual(code, 0)
            self.assertEqual(tried, ["glm-5.3-flash-nvidia"])
            self.assertEqual(meta["complexity_level"], 3)

    def test_disabled_start_route_falls_to_more_capable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(
                Path(tmp), ["--complexity", "3"],
                disabled_routes="minimax-m3.1-flash-nvidia,subq-savant-1.4-direct",
            )
            self.assertEqual(code, 0)
            self.assertEqual(tried, ["glm-5.3-flash-nvidia"])
            self.assertEqual(meta["complexity_level"], 3)

    def test_level_six_tries_only_the_most_capable(self) -> None:
        """Уровень 6 = одна самая способная модель (glm)."""
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(Path(tmp), ["--complexity", "6"])
            self.assertEqual(code, 0)
            self.assertEqual(tried, ["glm-5.3-flash-nvidia"])
            self.assertEqual(meta["complexity_level"], 6)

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
