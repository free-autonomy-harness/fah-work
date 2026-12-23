"""Guard: единственная NVIDIA-модель харнеса — Nemotron (владелец 2026-12-22).

Узкий Nemotron-PR: цепочка fah-work состоит ровно из двух маршрутов
(``subq-savant-1.4-direct`` + ``nemotron-super-vl-nvidia``), лестница
сложности отображает уровни 1..6 на эти две модели, test-user ходит той же
канонической цепочкой (SubQ первым при наличии ключа, Nemotron fallback).
Существующие пины (test_chain/test_complexity/test_model_stack и
др.) этим тестом не правятся — их обновляет параллельная фаза 2.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import complexity  # noqa: E402
import test_user  # noqa: E402

NEMOTRON = "nvidia/nemotron-3.5-super-vl-120b-a12b"
SUBQ_ROUTE = "subq-savant-1.4-direct"
NEMOTRON_ROUTE = "nemotron-super-vl-nvidia"
# Чужие NVIDIA model id, которые обязаны исчезнуть из цепочки.
FOREIGN_NVIDIA_PREFIXES = (
    "moonshotai/kimi",
    "z-ai/glm",
    "minimaxai/minimax",
    "thinkingmachines/inkling",
    "mistralai/mistral",
)


def repo_chain() -> list[dict]:
    return json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))


class ModelChainGuardTest(unittest.TestCase):
    def test_exactly_two_routes(self) -> None:
        chain = repo_chain()
        self.assertEqual(len(chain), 2)
        self.assertEqual([route["name"] for route in chain], [SUBQ_ROUTE, NEMOTRON_ROUTE])

    def test_single_nvidia_model_is_nemotron(self) -> None:
        nvidia_models = [
            str(route["model"]) for route in repo_chain() if route.get("provider") == "nvidia"
        ]
        self.assertEqual(nvidia_models, [NEMOTRON])

    def test_nemotron_route_contract(self) -> None:
        route = next(r for r in repo_chain() if r["name"] == NEMOTRON_ROUTE)
        self.assertEqual(route["provider"], "nvidia")
        self.assertEqual(route["model"], NEMOTRON)
        self.assertEqual(route["key_env"], "NVIDIA_API_KEY")
        self.assertEqual(route["timeout_seconds"], 3300)
        # preflight-параметры Nemotron сохранены как были.
        self.assertEqual(route["preflight_params"], {"temperature": 1, "top_p": 0.95})

    def test_subq_route_is_unchanged(self) -> None:
        route = next(r for r in repo_chain() if r["name"] == SUBQ_ROUTE)
        self.assertEqual(route["provider"], "subq")
        self.assertEqual(route["model"], "subq-savant-1.4")
        self.assertEqual(route["key_env"], "SUBQ_API_KEY")
        self.assertEqual(route["timeout_seconds"], 600)
        self.assertEqual(route["preflight_params"], {"reasoning_effort": "max"})

    def test_no_foreign_nvidia_ids_in_file(self) -> None:
        raw = (SCRIPTS / "model_chain.json").read_text(encoding="utf-8")
        for foreign in FOREIGN_NVIDIA_PREFIXES:
            self.assertNotIn(foreign, raw)


class ComplexityLadderGuardTest(unittest.TestCase):
    def test_levels_1_to_6_resolve_to_the_two_models(self) -> None:
        chain = repo_chain()
        subq_model = next(r["model"] for r in chain if r["name"] == SUBQ_ROUTE)
        for level in range(complexity.MIN_LEVEL, complexity.MAX_LEVEL + 1):
            with self.subTest(level=level):
                graded = complexity.graded_chain(chain, level)
                self.assertTrue(graded, f"level {level}: empty chain")
                models = [str(route["model"]) for route in graded]
                if level == complexity.MAX_LEVEL:
                    # Вершина: только самая способная модель.
                    self.assertEqual(models, [subq_model])
                else:
                    # Старт с нижнего уровня, fallback только вверх.
                    self.assertEqual(models, [NEMOTRON, subq_model])
                # Детерминированность: один вход — один выход.
                self.assertEqual(graded, complexity.graded_chain(chain, level))

    def test_no_foreign_nvidia_model_in_gradation(self) -> None:
        chain = repo_chain()
        for level in range(complexity.MIN_LEVEL, complexity.MAX_LEVEL + 1):
            with self.subTest(level=level):
                for route in complexity.graded_chain(chain, level):
                    model = str(route["model"])
                    for foreign in FOREIGN_NVIDIA_PREFIXES:
                        self.assertNotIn(foreign, model)

    def test_ladder_is_nemotron_plus_subq_top(self) -> None:
        self.assertEqual(set(complexity.MODEL_CAPABILITY_LEVELS), {NEMOTRON})
        for model, level in complexity.MODEL_CAPABILITY_LEVELS.items():
            with self.subTest(model=model):
                self.assertTrue(complexity.MIN_LEVEL <= level <= complexity.MAX_LEVEL)
        self.assertTrue(
            complexity.MIN_LEVEL
            <= complexity.SUBQ_CAPABILITY_LEVEL
            <= complexity.MAX_LEVEL
        )
        self.assertEqual(complexity.SUBQ_CAPABILITY_LEVEL, complexity.MAX_LEVEL)


class TestUserModelGuardTest(unittest.TestCase):
    def test_default_model_chain_is_only_nemotron(self) -> None:
        # DEFAULT_MODEL_CHAIN -- legacy-дефолт: явный HARNESS_TEST_USER_MODELS
        # и недоступный chain-файл. Основной путь -- canonical_review_routes.
        self.assertEqual(test_user.DEFAULT_MODEL_CHAIN, NEMOTRON)
        models = [m.strip() for m in test_user.DEFAULT_MODEL_CHAIN.split(",") if m.strip()]
        self.assertEqual(models, [NEMOTRON])

    def test_canonical_review_routes_start_with_subq(self) -> None:
        routes = test_user.canonical_review_routes(
            environ={"SUBQ_API_KEY": "s", "NVIDIA_API_KEY": "n"}
        )
        self.assertEqual(
            [route.model for route in routes], ["subq-savant-1.4", NEMOTRON]
        )


if __name__ == "__main__":
    unittest.main()
