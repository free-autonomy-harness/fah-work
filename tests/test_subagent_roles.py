#!/usr/bin/env python3
"""P5.3: роли субагентов с валидными тегами.

Покрывает:
- тег роли → модель (маршрутизация по тегу, а не по общей цепочке);
- запрет self-call (агент не зовёт модель текущего прогона);
- неизвестный тег — fail-closed (запрос не уходит провайдеру);
- обратная совместимость: без тега — старая общая цепочка.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.subagent_monitor import SubagentMonitor  # noqa: E402
from scripts.subagent_protocol import (  # noqa: E402
    ROLE_FALLBACKS,
    ROLE_MODELS,
    VALID_ROLES,
    RoleError,
    SelfCallError,
    SubagentRequest,
    call_subagent,
    invalid_requests,
    role_models,
    roles_prompt,
    validate_role,
    validate_request,
    write_request,
)

# Решение владельца 2026-12-23: всё на Nemotron (единственная
# NVIDIA-модель харнеса), включая все роли субагентов.
NEMOTRON_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
CODER_MODEL = NEMOTRON_MODEL
READER_MODEL = NEMOTRON_MODEL
REVIEWER_MODEL = NEMOTRON_MODEL

ALL_ROLE_MODELS = (
    CODER_MODEL,
    READER_MODEL,
    REVIEWER_MODEL,
)

# Неролевая модель для проверок «чужой vs свой»: не входит в ROLE_MODELS.
NON_ROLE_MODEL = "chain/first"

# Общая цепочка монитора — allow-list для ролевых вызовов. Роли обязаны
# найти свои модели в этом списке, иначе роль отклонится fail-closed.
# Первой стоит неролевая модель: тест порядка цепочки проверяет, что
# reviewer идёт не в первую модель цепочки, а в свою (Nemotron).
CHAIN_MODELS = (
    NON_ROLE_MODEL,
    NEMOTRON_MODEL,
)


class RoleTagsTest(unittest.TestCase):
    """Теги ролей → модели."""

    def test_exact_role_model_mapping(self) -> None:
        self.assertEqual(
            ROLE_MODELS,
            {
                "coder": CODER_MODEL,
                "reader": READER_MODEL,
                "reviewer": REVIEWER_MODEL,
            },
        )

    def test_role_defaults_are_nemotron(self) -> None:
        # Решение владельца 2026-12-23: в дефолтах ролей и резервов только
        # Nemotron — никаких строк прежнего стека.
        defaults = list(ROLE_MODELS.values()) + [
            model for fallbacks in ROLE_FALLBACKS.values() for model in fallbacks
        ]
        for model in defaults:
            with self.subTest(model=model):
                self.assertEqual(model, NEMOTRON_MODEL)

    def test_valid_roles_exactly_three(self) -> None:
        self.assertEqual(set(VALID_ROLES), {"coder", "reader", "reviewer"})

    def test_role_models_returns_role_model(self) -> None:
        for tag, model in ROLE_MODELS.items():
            with self.subTest(tag=tag):
                self.assertEqual(role_models(tag)[0], model)

    def test_role_models_without_caller_keeps_primary_first(self) -> None:
        models = role_models("reader")
        self.assertEqual(models[0], READER_MODEL)
        for fallback in ROLE_FALLBACKS.get("reader", ()):
            self.assertIn(fallback, models)

    def test_validate_role_accepts_known_and_empty(self) -> None:
        self.assertEqual(validate_role("reader"), "reader")
        # Пустой тег — legacy-вызов без роли (общая цепочка).
        self.assertEqual(validate_role(""), "")

    def test_validate_role_rejects_unknown(self) -> None:
        with self.assertRaises(RoleError):
            validate_role("hacker")
        with self.assertRaises(RoleError):
            validate_role("READER")
        # Старые теги NVIDIA-стека не алиасятся на новые роли: они
        # неизвестны и отклоняются fail-closed.
        for legacy_tag in ("docs", "simple", "code", "review"):
            with self.subTest(tag=legacy_tag):
                with self.assertRaises(RoleError):
                    validate_role(legacy_tag)

    def test_roles_prompt_lists_all_tags(self) -> None:
        text = roles_prompt()
        for tag, model in ROLE_MODELS.items():
            self.assertIn(tag, text)
            self.assertIn(model, text)


class RoleRequestTest(unittest.TestCase):
    """Запрос с тегом роли живёт в очереди как обычный запрос."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_call_subagent_builds_request_with_role(self) -> None:
        request = call_subagent("reader", "read the code", caller_model=CODER_MODEL)
        self.assertEqual(request.role, "reader")
        self.assertEqual(request.caller_model, CODER_MODEL)
        data = json.loads(request.to_json())
        self.assertEqual(data["role"], "reader")
        validate_request(data)

    def test_call_subagent_rejects_unknown_role(self) -> None:
        with self.assertRaises(RoleError):
            call_subagent("unknown-role", "task")

    def test_call_subagent_without_role_is_legacy(self) -> None:
        request = call_subagent("", "task")
        self.assertEqual(request.role, "")
        validate_request(json.loads(request.to_json()))

    def test_request_json_with_unknown_role_is_invalid(self) -> None:
        request = SubagentRequest.create("general", "task")
        data = json.loads(request.to_json())
        data["role"] = "not-a-role"
        with self.assertRaises(ValueError):
            validate_request(data)

    def test_invalid_requests_reports_unknown_role(self) -> None:
        folder = self.workspace / ".harness-subagents" / "req-badrole01"
        folder.mkdir(parents=True)
        (folder / "request.json").write_text(
            json.dumps({
                "id": "req-badrole01",
                "type": "general",
                "task": "task",
                "role": "not-a-role",
            }),
            encoding="utf-8",
        )
        broken = invalid_requests(self.workspace)
        self.assertEqual(len(broken), 1)
        self.assertIn("not-a-role", broken[0][2])


class SelfCallGuardTest(unittest.TestCase):
    """Агент не может вызвать субагента на своей же модели."""

    def test_self_call_without_same_role_alternative_fails_closed(self) -> None:
        # Все роли на одной модели Nemotron: у роли нет второй одноролевой
        # модели, своя же модель — единственный кандидат, вызова быть не должно.
        with self.assertRaises(SelfCallError):
            role_models("reader", caller_model=READER_MODEL)

    def test_self_call_picks_another_model_of_role_when_fallback_exists(self) -> None:
        # Механизм резервов сохранён: если у роли появится резервная
        # модель той же роли, self-call переключится на неё.
        with mock.patch.dict(ROLE_FALLBACKS, {"reader": ("fallback/reader-model",)}):
            models = role_models("reader", caller_model=READER_MODEL)
        self.assertEqual(models, ["fallback/reader-model"])
        self.assertNotIn(READER_MODEL, models)

    def test_self_call_excluded_from_fallbacks_too(self) -> None:
        # Роль, у которой и основная, и резервная модель — текущая:
        # вызова быть не должно вовсе.
        with mock.patch.dict(ROLE_FALLBACKS, {"reviewer": (REVIEWER_MODEL,)}):
            with self.assertRaises(SelfCallError):
                role_models("reviewer", caller_model=REVIEWER_MODEL)

    def test_self_call_without_any_alternative_fails_closed(self) -> None:
        # Allow-list сузился до одной модели — и это текущая модель агента.
        with self.assertRaises(SelfCallError):
            role_models("reader", caller_model=READER_MODEL, allowed=[READER_MODEL])

    def test_other_model_allowed(self) -> None:
        models = role_models("reader", caller_model=NON_ROLE_MODEL)
        self.assertEqual(models[0], READER_MODEL)


class MonitorRoleRoutingTest(unittest.TestCase):
    """Монитор выбирает модель по тегу, а не по общей цепочке."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        self.monitor = SubagentMonitor(
            workspace=self.workspace,
            api_key="k",
            models=list(CHAIN_MODELS),
            routes={"route-a": CODER_MODEL},
            stats_file=self.workspace / "subagents.json",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _request(self, **kwargs) -> SubagentRequest:
        return SubagentRequest.create("general", "task", **kwargs)

    def test_role_request_uses_role_model(self) -> None:
        request = self._request(role="reader")
        models = self.monitor._models_for(request)
        self.assertEqual(models[0], READER_MODEL)

    def test_role_request_does_not_use_shared_chain_order(self) -> None:
        # Общая цепочка начинается с неролевой модели; роль "reviewer"
        # обязана пойти в свою модель (Nemotron), а не в первую цепочки.
        request = self._request(role="reviewer")
        models = self.monitor._models_for(request)
        self.assertEqual(models[0], REVIEWER_MODEL)
        self.assertNotEqual(models[0], self.monitor.models[0])

    def test_without_role_uses_shared_chain(self) -> None:
        request = self._request()
        self.assertEqual(self.monitor._models_for(request), list(self.monitor.models))

    def test_self_call_model_is_not_called(self) -> None:
        # У роли нет одноролевого резерва: self-call отклоняется до
        # провайдера, а не переключается на модель другой роли.
        request = self._request(role="reader", caller_model=READER_MODEL)
        with mock.patch.object(self.monitor, "_call_nvidia") as call:
            response = self.monitor._execute_subagent(request)
        self.assertEqual(response.status, "failed")
        self.assertIn("self-call", response.error or "")
        call.assert_not_called()

    def test_self_call_detected_by_route_id(self) -> None:
        # route_id маршрута, чья модель совпадает с моделью роли.
        self.monitor.routes = {"route-reader": READER_MODEL}
        request = self._request(role="reader", route_id="route-reader-1234")
        with mock.patch.object(self.monitor, "_call_nvidia") as call:
            response = self.monitor._execute_subagent(request)
        self.assertEqual(response.status, "failed")
        self.assertIn("self-call", response.error or "")
        call.assert_not_called()

    def test_self_call_without_alternative_fails_closed(self) -> None:
        self.monitor.allowed_models = [READER_MODEL]
        request = self._request(role="reader", caller_model=READER_MODEL)
        with mock.patch.object(self.monitor, "_call_nvidia") as call:
            response = self.monitor._execute_subagent(request)
        self.assertEqual(response.status, "failed")
        self.assertIn("self-call", response.error or "")
        call.assert_not_called()

    def test_unknown_role_fails_closed_without_provider_call(self) -> None:
        # Запрос с неизвестным тегом невалиден: он не должен дойти до провайдера.
        request = SubagentRequest(
            id="req-bogusrole1", type="general", task="task", role="bogus"
        )
        with mock.patch.object(self.monitor, "_call_nvidia") as call:
            response = self.monitor._execute_subagent(request)
        self.assertEqual(response.status, "failed")
        self.assertIn("bogus", response.error or "")
        call.assert_not_called()

    def test_role_call_reaches_provider_with_role_model(self) -> None:
        request = self._request(role="coder")
        seen: list[str] = []

        def fake_call(prompt, system, timeout, model="", usage_cb=None):
            seen.append(model)
            return "ok"

        with mock.patch.object(self.monitor, "_call_nvidia", side_effect=fake_call):
            response = self.monitor._execute_subagent(request)
        self.assertEqual(response.status, "completed")
        self.assertEqual(seen, [CODER_MODEL])

    def test_stats_record_role(self) -> None:
        request = self._request(role="reader")
        with mock.patch.object(self.monitor, "_call_nvidia", return_value="ok"):
            self.monitor._process_claimed(request)
        stats = json.loads((self.workspace / "subagents.json").read_text(encoding="utf-8"))
        self.assertEqual(stats.get("by_role", {}).get("reader"), 1)
        self.assertEqual(stats["requests"][0]["role"], "reader")


class MonitorLegacyCompatibilityTest(unittest.TestCase):
    """Без тега поведение монитора прежнее: общая цепочка."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)
        self.monitor = SubagentMonitor(
            workspace=self.workspace,
            api_key="k",
            models=["m/one", "m/two"],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_legacy_request_walks_chain(self) -> None:
        request = SubagentRequest.create("explore", "task")
        seen: list[str] = []

        def fake_call(prompt, system, timeout, model="", usage_cb=None):
            seen.append(model)
            raise RuntimeError("nope")

        with mock.patch.object(self.monitor, "_call_nvidia", side_effect=fake_call):
            self.monitor._execute_subagent(request)
        # Каждая модель цепочки пробуется (с ретраями), порядок прежний.
        self.assertEqual(seen[0], "m/one")
        self.assertEqual(seen[-1], "m/two")
        self.assertEqual(sorted(set(seen)), ["m/one", "m/two"])

    def test_legacy_request_json_without_role_is_valid(self) -> None:
        request = SubagentRequest.create("explore", "task")
        data = json.loads(request.to_json())
        data.pop("role", None)
        validate_request(data)


if __name__ == "__main__":
    unittest.main()
