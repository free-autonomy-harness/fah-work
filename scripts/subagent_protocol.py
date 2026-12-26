#!/usr/bin/env python3
"""Atomic Hermes↔Harness subagent queue with route/deadline isolation."""
from __future__ import annotations

import json
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional

try:  # imported as ``scripts.subagent_protocol`` from the repo root
    from scripts.redact import redact
except ImportError:  # pragma: no cover - direct script execution
    from redact import redact

QUEUE_DIR = ".harness-subagents"
ID_PATTERN = re.compile(r"req-[A-Za-z0-9-]{1,64}")

# --- Роли субагентов (P5.3, стек 2026-12-14) -------------------------------
# Явный список моделей, которые агент может звать субагентами, с тегами
# ролей. Текущий стек — только пара Savant (читатель) + Muse (кодер),
# точные ID — из core/AGENTS.md. Валидны ТОЛЬКО эти теги: неизвестный тег —
# fail-closed (ValueError), модель по нему не подбирается и запрос не
# уходит провайдеру. Старые теги (docs/simple/code/review) не алиасятся:
# они неизвестны и отклоняются так же.
ROLE_MODELS: dict[str, str] = {
    "coder": "opencode/muse-ember-1.1-free",
    "reader": "opencode/subq-savant-1.4-free",
    "reviewer": "opencode/subq-savant-1.4-free",
}
# Резервные модели роли: берутся, когда основная модель роли совпала с
# моделью текущего прогона (сам себя дёргать нельзя) или основная упала.
# Резерв — тоже модель той же роли (не «любая модель цепочки» и не модель
# другой роли), поэтому смысл вызова не меняется. В стеке из двух моделей
# второй одноролевой модели нет, поэтому резервы пусты: вызов роли со
# своей же моделью (или при падении единственной модели роли) завершается
# fail-closed (SelfCallError / failed), а не уходит другой роли. Механизм
# резервов в role_models() сохранён и снова заработает, если у роли
# появится вторая модель.
ROLE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "coder": (),
    "reader": (),
    "reviewer": (),
}
VALID_ROLES: tuple[str, ...] = tuple(sorted(ROLE_MODELS))


class RoleError(ValueError):
    """Неизвестный тег роли: подбирать модель по нему нельзя (fail-closed)."""


class SelfCallError(ValueError):
    """Роль указывает только на модель текущего прогона — self-call запрещён."""


def validate_role(role: str) -> str:
    """Проверить тег роли. Пустая строка — legacy-вызов без тега (общая цепочка)."""
    if not isinstance(role, str):
        raise RoleError(f"role must be string: {role!r}")
    if not role:
        return ""
    if role not in ROLE_MODELS:
        raise RoleError(f"Unknown role tag: {role!r}. Allowed: {list(VALID_ROLES)}")
    return role


def roles_prompt() -> str:
    """Список ролей для prompt'а агента (тег → модель).

    Формат общий для RU/EN шаблонов промпта: теги и модели — единый источник
    истины (`ROLE_MODELS`).
    """
    return "\n".join(f"- `{tag}` → `{model}`" for tag, model in ROLE_MODELS.items())


def role_models(role: str, caller_model: str = "", allowed: object = ()) -> list[str]:
    """Модели для вызова по тегу роли (НЕ общая цепочка).

    Основная модель роли — из ROLE_MODELS, дальше её резерв(ы). Модель
    текущего прогона исключается из кандидатов ЛЮБОГО вида: субагент не
    должен звать ту же модель, что и сам агент (перегрузка провайдера и
    бессмысленный повтор). Если после исключения кандидатов не осталось —
    SelfCallError (fail-closed), модель не вызывается.

    `allowed` — модели, которые харнес вообще готов звать (обычно цепочка):
    роль не может вывести вызов за этот allow-list.
    """
    validate_role(role)
    if not role:
        raise RoleError("empty role has no models: use the default chain instead")
    primary = ROLE_MODELS[role]
    fallbacks = [model for model in ROLE_FALLBACKS.get(role, ()) if model != primary]
    candidates = [primary, *fallbacks]
    if allowed:
        allowed_set = set(allowed)  # type: ignore[arg-type]
        restricted = [model for model in candidates if model in allowed_set]
        if not restricted:
            raise RoleError(
                f"role {role!r} has no allowed model (allowed: {sorted(allowed_set)})"
            )
        candidates = restricted
    if caller_model:
        without_caller = [model for model in candidates if model != caller_model]
        if not without_caller:
            raise SelfCallError(
                f"role {role!r} maps only to the current model {caller_model!r}: self-call forbidden"
            )
        candidates = without_caller
    return candidates


def call_subagent(
    role: str,
    task: str,
    context: str = "",
    timeout: int | None = None,
    *,
    type_: str = "general",
    caller_model: str = "",
    route_id: str = "",
    deadline_epoch: float | None = None,
) -> "SubagentRequest":
    """Создать запрос субагента по роли (тег).

    Модель выбирается по тегу, а не по общей цепочке: это делает монитор
    (`subagent_monitor.py`). Пустая роль — legacy-поведение (общая цепочка).
    Неизвестный тег — fail-closed (RoleError), запрос не создаётся.
    """
    validate_role(role)
    return SubagentRequest.create(
        type_,  # type: ignore[arg-type]
        task,
        context=context,
        timeout_seconds=timeout,
        route_id=route_id,
        deadline_epoch=deadline_epoch,
        role=role,
        caller_model=caller_model,
    )


@dataclass
class SubagentRequest:
    id: str
    type: Literal["explore", "general", "review", "coding"]
    task: str
    context: str = ""
    timeout_seconds: int | None = None
    route_id: str = ""
    deadline_epoch: float | None = None
    # Роль (тег) — опционально. Пусто = legacy-поведение (общая цепочка).
    role: str = ""
    # Модель текущего прогона: нужна, чтобы запретить self-call.
    caller_model: str = ""

    @staticmethod
    def create(
        type_: Literal["explore", "general", "review", "coding"],
        task: str,
        context: str = "",
        timeout_seconds: int | None = None,
        route_id: str = "",
        deadline_epoch: float | None = None,
        role: str = "",
        caller_model: str = "",
    ) -> "SubagentRequest":
        return SubagentRequest(
            id=f"req-{uuid.uuid4().hex[:12]}",
            type=type_,
            task=task,
            context=context,
            timeout_seconds=timeout_seconds,
            route_id=route_id,
            deadline_epoch=deadline_epoch,
            role=validate_role(role),
            caller_model=caller_model if isinstance(caller_model, str) else "",
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class SubagentResponse:
    id: str
    status: Literal["completed", "failed"]
    result: str = ""
    error: Optional[str] = None
    route_id: str = ""
    # Роль coding: путь к patch-артефакту и список изменённых файлов.
    # Для read-only ролей остаются пустыми.
    patch_path: str = ""
    files: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(data: str) -> "SubagentResponse":
        d = json.loads(data)
        files = d.get("files") or []
        return SubagentResponse(
            id=d["id"], status=d["status"], result=d.get("result", ""),
            error=d.get("error"), route_id=d.get("route_id", ""),
            patch_path=str(d.get("patch_path") or ""),
            files=[str(f) for f in files] if isinstance(files, list) else [],
        )


def _validate_id(value: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"invalid subagent request id: {value!r}")
    return value


def _validate_request(d: dict) -> SubagentRequest:
    if not isinstance(d, dict):
        raise ValueError("request must be object")
    for field in ("id", "type", "task"):
        if field not in d:
            raise ValueError(f"Missing required field: {field}")
    _validate_id(d["id"])
    if d["type"] not in ("explore", "general", "review", "coding"):
        raise ValueError("Invalid type: explore, general, review or coding required")
    if not isinstance(d["task"], str) or not d["task"].strip():
        raise ValueError("task must be non-empty string")
    context = d.get("context", "")
    if not isinstance(context, str):
        raise ValueError("context must be string")
    timeout = d.get("timeout_seconds")
    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ValueError("Field 'timeout_seconds' must be positive int or null")
        try:
            float(timeout)
        except OverflowError:
            raise ValueError("Field 'timeout_seconds' is too large") from None
    deadline = d.get("deadline_epoch")
    if deadline is not None:
        if isinstance(deadline, bool) or not isinstance(deadline, (int, float)):
            raise ValueError("deadline_epoch must be number or null")
        try:
            deadline_value = float(deadline)
        except OverflowError:
            raise ValueError("deadline_epoch is too large") from None
        if not math.isfinite(deadline_value):
            raise ValueError("deadline_epoch must be a finite number")
    role = d.get("role", "") or ""
    if not isinstance(role, str):
        raise ValueError("role must be string")
    # Неизвестный тег — fail-closed: запрос с ним невалиден и не уйдёт
    # провайдеру (никакой «первой доступной модели» вместо роли).
    validate_role(role)
    caller_model = d.get("caller_model", "") or ""
    if not isinstance(caller_model, str):
        raise ValueError("caller_model must be string")
    return SubagentRequest(
        id=d["id"], type=d["type"], task=d["task"], context=context,
        timeout_seconds=timeout, route_id=str(d.get("route_id") or ""),
        deadline_epoch=deadline, role=role, caller_model=caller_model,
    )


def _validate_response(d: dict) -> SubagentResponse:
    if not isinstance(d, dict):
        raise ValueError("response must be object")
    for field in ("id", "status"):
        if field not in d:
            raise ValueError(f"Missing required field: {field}")
    _validate_id(d["id"])
    if d["status"] not in ("completed", "failed"):
        raise ValueError("Invalid status: completed or failed required")
    result = d.get("result", "")
    error = d.get("error")
    if not isinstance(result, str) or (error is not None and not isinstance(error, str)):
        raise ValueError("invalid response result/error")
    patch_path = d.get("patch_path", "")
    if not isinstance(patch_path, str):
        raise ValueError("invalid response patch_path")
    files = d.get("files", [])
    if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
        raise ValueError("invalid response files")
    return SubagentResponse(
        id=d["id"], status=d["status"], result=result, error=error,
        route_id=str(d.get("route_id") or ""),
        patch_path=patch_path, files=list(files),
    )


def validate_request(d: dict) -> None:
    """Public compatibility wrapper used by tools/tests."""
    _validate_request(d)


def validate_response(d: dict) -> None:
    _validate_response(d)


def invalid_requests(workspace: Path) -> list[tuple[str, str, str]]:
    """Запросы, не прошедшие валидацию: (id, route_id, ошибка).

    Используется монитором, чтобы fail-closed запрос (например, с неизвестным
    тегом роли) не молчал, а получил явный failed-ответ.
    """
    root = _queue(workspace)
    if not root.exists():
        return []
    broken: list[tuple[str, str, str]] = []
    for path in sorted(root.glob("req-*/request.json")):
        request_id = path.parent.name
        route_id = ""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                route_id = str(raw.get("route_id") or "")
                if raw.get("id") != request_id:
                    # request.json должен лежать в каталоге своего id: иначе
                    # ответ уходит в чужой каталог, а исходный запрос вечно
                    # обрабатывается заново.
                    raise ValueError(
                        f"request id {raw.get('id')!r} does not match directory {request_id!r}"
                    )
            _validate_request(raw)
        except (OSError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            broken.append((request_id, route_id, str(exc)))
    return broken


def _queue(workspace: Path) -> Path:
    return workspace / QUEUE_DIR


def _atomic_json(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(payload + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_request(workspace: Path, request: SubagentRequest) -> None:
    _validate_id(request.id)
    _atomic_json(_queue(workspace) / request.id / "request.json", request.to_json())


def pending_requests(workspace: Path) -> list[SubagentRequest]:
    root = _queue(workspace)
    if not root.exists():
        return []
    requests = []
    for path in sorted(root.glob("req-*/request.json")):
        try:
            requests.append(_validate_request(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError, ValueError, RecursionError):
            continue
    return requests


def read_request(workspace: Path, request_id: str = "") -> Optional[SubagentRequest]:
    if request_id:
        path = _queue(workspace) / _validate_id(request_id) / "request.json"
        if not path.exists():
            return None
        try:
            return _validate_request(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValueError, RecursionError):
            return None
    pending = pending_requests(workspace)
    return pending[0] if pending else None


def write_response(workspace: Path, response: SubagentResponse) -> None:
    """Атомарно записать response.json.

    Единая точка redact-а: error может содержать секреты, поднятые по стеку
    (_call_nvidia → RuntimeError с телом ответа/traceback'ом, env-ключи
    маршрута). Маскируем перед записью в очередь, чтобы response.json
    никогда не содержал сырых значений секретов.
    """
    _validate_id(response.id)
    if response.error:
        response.error = redact(response.error)
    _atomic_json(_queue(workspace) / response.id / "response.json", response.to_json())


def read_response(workspace: Path, request_id: str = "") -> Optional[SubagentResponse]:
    paths = (
        [_queue(workspace) / _validate_id(request_id) / "response.json"]
        if request_id else sorted(_queue(workspace).glob("req-*/response.json"))
    )
    for path in reversed(paths):
        if not path.exists():
            continue
        try:
            return _validate_response(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValueError, RecursionError):
            continue
    return None


def clear_request(workspace: Path, request_id: str = "") -> None:
    if request_id:
        (_queue(workspace) / _validate_id(request_id) / "request.json").unlink(missing_ok=True)
        return
    request = read_request(workspace)
    if request:
        clear_request(workspace, request.id)


def clear_response(workspace: Path, request_id: str = "") -> None:
    if request_id:
        (_queue(workspace) / _validate_id(request_id) / "response.json").unlink(missing_ok=True)
        return
    response = read_response(workspace)
    if response:
        clear_response(workspace, response.id)


SUBAGENT_HELPER_PY = r'''
import json, os, time, uuid
from pathlib import Path
WS = Path(os.environ.get("HARNESS_WORKSPACE", "/workspace"))
QUEUE = WS / ".harness-subagents"
# Валидные теги ролей (P5.3). Неизвестный тег — fail-closed: запрос не
# создаётся, наружу уходит ошибка, а не «первая доступная модель».
ROLES = __ROLES__
VALID_ROLES = set(ROLES)

def call_subagent(role, task, context="", timeout=None):
    """Вызвать субагента по роли.

    role — тег роли ("coder"/"reader"/"reviewer") или "" (legacy: общая
    цепочка моделей). Модель выбирает харнес по тегу; сам текущий агент
    (caller_model) вызываться не может — это запрещено.
    """
    if role and role not in VALID_ROLES:
        return {"status": "failed", "id": "",
                "error": "unknown role tag: %s (allowed: %s)" % (role, sorted(VALID_ROLES))}
    req_id = f"req-{uuid.uuid4().hex[:12]}"
    route_id = os.environ.get("HARNESS_ROUTE_ID", "")
    caller_model = os.environ.get("HARNESS_ROUTE_MODEL", "")
    raw_deadline = os.environ.get("HARNESS_ROUTE_DEADLINE")
    deadline = float(raw_deadline) if raw_deadline else None
    if deadline and timeout is not None:
        deadline = min(deadline, time.time() + timeout)
    elif timeout is not None:
        deadline = time.time() + timeout
    folder = QUEUE / req_id
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"id": req_id, "type": "general", "task": task, "context": context,
               "timeout_seconds": timeout, "route_id": route_id,
               "deadline_epoch": deadline, "role": role,
               "caller_model": caller_model}
    tmp = folder / "request.tmp"
    tmp.write_text(json.dumps(payload) + "\n")
    os.replace(tmp, folder / "request.json")
    response_path = folder / "response.json"
    while deadline is None or time.time() < deadline:
        if response_path.exists():
            response = json.loads(response_path.read_text())
            if response.get("id") == req_id and response.get("route_id", "") == route_id:
                response_path.unlink(missing_ok=True)
                return response
        time.sleep(0.5)
    return {"id": req_id, "route_id": route_id, "status": "failed",
            "error": "deadline waiting for subagent response"}
'''.replace("__ROLES__", json.dumps(ROLE_MODELS, ensure_ascii=False))
