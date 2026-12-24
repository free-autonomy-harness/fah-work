"""Guard: единственный маршрут харнеса — Nemotron (владелец 2026-12-23).

Канон: модели везде Nemotron 3.5 Super NVIDIA (A_TODO 2026-12-23: SubQ-ключ
в харнес не возвращается, #114 закрыт). Цепочка fah-work состоит ровно из
одного маршрута (``nemotron-super-vl-nvidia``), лестница сложности отображает
уровни 1..6 на него, test-user ходит только в Nemotron. Существующие пины
(test_chain/test_complexity/test_model_stack/test_subq_chain и др.) этим
тестом не правятся.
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
    def test_exactly_one_route(self) -> None:
        chain = repo_chain()
        self.assertEqual(len(chain), 1)
        self.assertEqual([route["name"] for route in chain], [NEMOTRON_ROUTE])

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

    def test_no_foreign_nvidia_ids_in_file(self) -> None:
        raw = (SCRIPTS / "model_chain.json").read_text(encoding="utf-8")
        for foreign in FOREIGN_NVIDIA_PREFIXES:
            self.assertNotIn(foreign, raw)
        # SubQ-маршрут убран из цепочки (ключ в харнес не возвращается).
        self.assertNotIn("subq-savant-1.4", raw)


class ComplexityLadderGuardTest(unittest.TestCase):
    def test_levels_1_to_6_resolve_to_the_single_model(self) -> None:
        chain = repo_chain()
        for level in range(complexity.MIN_LEVEL, complexity.MAX_LEVEL + 1):
            with self.subTest(level=level):
                graded = complexity.graded_chain(chain, level)
                self.assertEqual([str(route["model"]) for route in graded], [NEMOTRON])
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

    def test_ladder_is_single_nemotron(self) -> None:
        self.assertEqual(
            complexity.MODEL_CAPABILITY_LEVELS,
            {NEMOTRON: 1},
        )
        # Отдельной SubQ-вершины в лестнице больше нет.
        self.assertFalse(hasattr(complexity, "SUBQ_ROUTE_NAME"))
        self.assertFalse(hasattr(complexity, "SUBQ_CAPABILITY_LEVEL"))


class TestUserModelGuardTest(unittest.TestCase):
    def test_default_model_chain_is_only_nemotron(self) -> None:
        self.assertEqual(test_user.DEFAULT_MODEL_CHAIN, NEMOTRON)
        models = [m.strip() for m in test_user.DEFAULT_MODEL_CHAIN.split(",") if m.strip()]
        self.assertEqual(models, [NEMOTRON])


if __name__ == "__main__":
    unittest.main()
