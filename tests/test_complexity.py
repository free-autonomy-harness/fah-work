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
    """Baseline-цепочка из репозитория: единственный маршрут Nemotron."""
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
    # Канон (2026-12-23): в лестнице способностей одна NVIDIA-модель
    # Nemotron (уровень 1); уровни 1..6 отображаются на неё.
    LADDER = ["nvidia/nemotron-3.5-super-vl-120b-a12b"]
    NEMOTRON_ROUTE = "nemotron-super-vl-nvidia"
    # Синтетическая лестница для проверки самого алгоритма градации: в боевой
    # конфигурации уровней больше нет, но start-выбор и пропуски обязаны
    # работать корректно.
    SYNTHETIC_LADDER = {"test/weak": 1, "test-mid": 3, "test/strong": 6}

    @staticmethod
    def nvidia_models(routes: list[dict]) -> list[str]:
        return [str(r["model"]) for r in routes if r.get("provider") == "nvidia"]

    @staticmethod
    def subq_route() -> dict:
        return {
            "name": "subq-savant-1.4-direct",
            "provider": "subq",
            "model": "subq-savant-1.4",
            "key_env": "SUBQ_API_KEY",
            "timeout_seconds": 600,
        }

    @staticmethod
    def synthetic_chain() -> list[dict]:
        return [
            {
                "name": model.rsplit("/", 1)[-1],
                "provider": "nvidia",
                "model": model,
                "key_env": "NVIDIA_API_KEY",
            }
            for model in GradedChainTest.SYNTHETIC_LADDER
        ]

    def test_level_one_starts_from_weakest_and_escalates(self) -> None:
        graded = complexity.graded_chain(full_chain(), 1)
        # Уровень 1 стартует с единственной NVIDIA-модели лестницы.
        self.assertEqual(graded[0]["model"], self.LADDER[0])
        self.assertEqual(self.nvidia_models(graded), self.LADDER)

    def test_all_levels_resolve_to_the_single_route(self) -> None:
        # Модели везде Nemotron (2026-12-23): любому уровню соответствует
        # один и тот же маршрут, fallback'а вверх больше нет.
        for level in range(1, 7):
            with self.subTest(level=level):
                self.assertEqual(
                    [r["name"] for r in complexity.graded_chain(full_chain(), level)],
                    [self.NEMOTRON_ROUTE],
                )

    def test_synthetic_ladder_start_and_gap(self) -> None:
        """Общий алгоритм: старт от ближайшего уровня снизу, пропуски не ломают."""
        with mock.patch.dict(
            complexity.MODEL_CAPABILITY_LEVELS, self.SYNTHETIC_LADDER, clear=True
        ):
            chain = self.synthetic_chain()
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(chain, 1)),
                ["test/weak", "test-mid", "test/strong"],
            )
            # Уровень 2 между ступенями 1 и 3: старт от ближайшей снизу (1).
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(chain, 2)),
                ["test/weak", "test-mid", "test/strong"],
            )
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(chain, 3)),
                ["test-mid", "test/strong"],
            )
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(chain, 5)),
                ["test-mid", "test/strong"],
            )
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(chain, 6)),
                ["test/strong"],
            )
            # Пропуск среднего уровня: остальные ступени сохраняют смысл,
            # старт ищется от ближайшего уровня снизу (для 3 это weak(1)).
            gapped = [r for r in chain if r["model"] != "test-mid"]
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(gapped, 1)),
                ["test/weak", "test/strong"],
            )
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(gapped, 3)),
                ["test/weak", "test/strong"],
            )
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(gapped, 6)),
                ["test/strong"],
            )

    def test_non_nvidia_routes_are_not_promoted(self) -> None:
        """SubQ и прочие не-NVIDIA маршруты не поднимаются и не подменяют старт."""
        other = {
            "name": "other-provider-route",
            "provider": "openrouter",
            "model": "someone/other-model",
            "key_env": "OPENROUTER_API_KEY",
            "timeout_seconds": 60,
        }
        # Чужие маршруты стоят перед NVIDIA-маршрутом: порядок входа не даёт
        # им права на подъём.
        chain = [other, self.subq_route()] + full_chain()
        graded = complexity.graded_chain(chain, 1)
        self.assertEqual([r["name"] for r in graded], [self.NEMOTRON_ROUTE])

    def test_invalid_level_rejected(self) -> None:
        for level in (0, 7, -1, "3"):
            with self.subTest(level=level):
                with self.assertRaises(ValueError):
                    complexity.graded_chain(full_chain(), level)

    def test_unknown_model_rejected(self) -> None:
        chain = [{"name": "x", "provider": "nvidia", "model": "nobody/new-model", "key_env": "NVIDIA_API_KEY"}]
        with self.assertRaises(ValueError):
            complexity.graded_chain(chain, 3)

    def test_missing_top_capability_level_starts_at_highest_available(self) -> None:
        """Снятая вершина не роняет градацию: старт от самой способной из оставшихся."""
        with mock.patch.dict(
            complexity.MODEL_CAPABILITY_LEVELS,
            {"test/weak": 1, "test-mid": 3},
            clear=True,
        ):
            chain = [r for r in self.synthetic_chain() if r["model"] != "test/strong"]
            self.assertEqual(
                self.nvidia_models(complexity.graded_chain(chain, 6)), ["test-mid"]
            )

    def test_chain_without_nemotron_is_loud(self) -> None:
        """SubQ-only цепочка не градируется, а пустая входная — ValueError."""
        for level in (1, 6):
            with self.subTest(level=level):
                with self.assertRaises(ValueError):
                    complexity.graded_chain([self.subq_route()], level)
        with self.assertRaises(ValueError):
            complexity.graded_chain([], 1)

    def test_ladder_covers_allowed_nvidia_models(self) -> None:
        """Лестница способностей и ALLOWED_NVIDIA_MODELS — одно и то же множество."""
        self.assertEqual(
            set(complexity.MODEL_CAPABILITY_LEVELS), set(run_chain.ALLOWED_NVIDIA_MODELS)
        )
        self.assertEqual(set(complexity.MODEL_CAPABILITY_LEVELS), {run_chain.NVIDIA_NEMOTRON})
        levels = sorted(complexity.MODEL_CAPABILITY_LEVELS.values())
        self.assertEqual(len(levels), len(set(levels)))
        self.assertEqual(levels[0], complexity.MIN_LEVEL)
        for level in levels:
            self.assertTrue(complexity.MIN_LEVEL <= level <= complexity.MAX_LEVEL)
        # Отдельной SubQ-вершины в лестнице больше нет (2026-12-23).
        self.assertFalse(hasattr(complexity, "SUBQ_CAPABILITY_LEVEL"))

    def test_repository_chain_covers_all_routes(self) -> None:
        chain = full_chain()
        route_names = {r["name"] for r in chain}
        for level in range(1, 7):
            with self.subTest(level=level):
                graded = complexity.graded_chain(chain, level)
                self.assertTrue(graded)
                # Градация не выдумывает маршрутов: только из входной цепочки.
                self.assertLessEqual({r["name"] for r in graded}, route_names)
        # Уровень 1 покрывает единственный маршрут цепочки.
        self.assertEqual(
            [r["name"] for r in complexity.graded_chain(chain, 1)],
            [self.NEMOTRON_ROUTE],
        )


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

        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret", "HARNESS2_ENABLED": "0"}, clear=False), \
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
            # Baseline-цепочка (канон 2026-12-23) — единственный маршрут Nemotron.
            self.assertEqual(tried, ["nemotron-super-vl-nvidia"])
            self.assertNotIn("complexity_level", meta)

    def test_complexity_selects_start_route_and_falls_forward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(Path(tmp), ["--complexity", "3"])
            self.assertEqual(code, 0)
            # Уровень 3 отображается на единственный маршрут Nemotron.
            self.assertEqual(tried, ["nemotron-super-vl-nvidia"])
            self.assertEqual(meta["complexity_level"], 3)

    def test_disabled_single_route_tries_all_instead_of_empty_chain(self) -> None:
        """Дизейбл единственного маршрута не оставляет цепочку пустой."""
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(
                Path(tmp), ["--complexity", "6"],
                disabled_routes="nemotron-super-vl-nvidia",
            )
            self.assertEqual(code, 0)
            # run_chain игнорирует disabled-список, если он выключает все
            # маршруты (явный WARNING, не тихий пустой прогон).
            self.assertEqual(tried, ["nemotron-super-vl-nvidia"])
            self.assertEqual(meta["complexity_level"], 6)

    def test_level_six_tries_the_single_capable_route(self) -> None:
        """Уровень 6 = единственная способная модель (Nemotron)."""
        with tempfile.TemporaryDirectory() as tmp:
            code, meta, tried = self.run_chain_with(Path(tmp), ["--complexity", "6"])
            self.assertEqual(code, 0)
            self.assertEqual(tried, ["nemotron-super-vl-nvidia"])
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
