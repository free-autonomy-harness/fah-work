#!/usr/bin/env python3
"""Atomic Hermes↔Harness subagent queue with route/deadline isolation."""
from __future__ import annotations

import errno
import json
import math
import os
import re
import stat
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

try:  # imported as ``scripts.subagent_protocol`` from the repo root
    from scripts.redact import redact
except ImportError:  # pragma: no cover - direct script execution
    from redact import redact

QUEUE_DIR = ".harness-subagents"
ID_PATTERN = re.compile(r"req-[A-Za-z0-9-]{1,64}")
# request.json/response.json пишет недоверенная сторона (агент в контейнере
# или хост-монитор): без границы файл в сотни МБ читается целиком в память.
QUEUE_JSON_MAX_BYTES = 8 * 1024 * 1024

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
        if not isinstance(d, dict):
            raise ValueError("response must be object")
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


class QueuePathError(ValueError):
    """Очередь .harness-subagents содержит symlink/не-каталог: fail-closed."""


def _queue(workspace: Path) -> Path:
    return workspace / QUEUE_DIR


_QUEUE_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
_SYMLINK_ERRNOS = (errno.ELOOP, errno.ENOTDIR)


def _open_queue(workspace: Path, *, create: bool = False) -> Optional[int]:
    """Открыть каталог очереди O_NOFOLLOW|O_DIRECTORY относительно workspace.

    Symlink-корень .harness-subagents (или не-каталог) не разыменовывается:
    при чтении возвращается None (очередь пуста), при записи — QueuePathError.
    """
    try:
        ws_fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK)
    except FileNotFoundError:
        if not create:
            return None
        os.makedirs(workspace, exist_ok=True)
        ws_fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK)
    except OSError:
        if not create:
            return None
        raise
    try:
        try:
            return os.open(QUEUE_DIR, _QUEUE_OPEN_FLAGS, dir_fd=ws_fd)
        except FileNotFoundError:
            if not create:
                return None
        except OSError as exc:
            if create and exc.errno in _SYMLINK_ERRNOS:
                raise QueuePathError(
                    f"queue directory is a symlink or not a directory: {QUEUE_DIR!r}"
                ) from None
            if not create:
                return None
            raise
        try:
            os.mkdir(QUEUE_DIR, 0o755, dir_fd=ws_fd)
        except FileExistsError:
            pass
        try:
            return os.open(QUEUE_DIR, _QUEUE_OPEN_FLAGS, dir_fd=ws_fd)
        except OSError as exc:
            if exc.errno in _SYMLINK_ERRNOS:
                raise QueuePathError(
                    f"queue directory is a symlink or not a directory: {QUEUE_DIR!r}"
                ) from None
            raise
    finally:
        os.close(ws_fd)


def _open_request_dir(queue_fd: int, request_id: str, *, create: bool) -> Optional[int]:
    """Открыть req-каталог O_NOFOLLOW|O_DIRECTORY; symlink не разыменовывается."""
    try:
        return os.open(request_id, _QUEUE_OPEN_FLAGS, dir_fd=queue_fd)
    except FileNotFoundError:
        if not create:
            return None
        try:
            os.mkdir(request_id, 0o755, dir_fd=queue_fd)
        except FileExistsError:
            pass
        try:
            return os.open(request_id, _QUEUE_OPEN_FLAGS, dir_fd=queue_fd)
        except OSError as exc:
            if exc.errno in _SYMLINK_ERRNOS:
                raise QueuePathError(
                    f"queue entry is a symlink or not a directory: {request_id!r}"
                ) from None
            raise
    except OSError as exc:
        if exc.errno in _SYMLINK_ERRNOS:
            if create:
                raise QueuePathError(
                    f"queue entry is a symlink or not a directory: {request_id!r}"
                ) from None
            return None
        raise


def _read_json_at(dir_fd: int, name: str) -> Any:
    """Прочитать JSON из name относительно dir_fd без разыменования symlink."""
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {name}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > QUEUE_JSON_MAX_BYTES:
                raise OSError(
                    errno.EFBIG,
                    f"queue file exceeds {QUEUE_JSON_MAX_BYTES} bytes: {name}",
                )
            chunks.append(chunk)
        return json.loads(b"".join(chunks).decode("utf-8"))
    finally:
        os.close(fd)


def _atomic_json_at(dir_fd: int, name: str, payload: str) -> None:
    """tmp+replace через dir_fd: O_NOFOLLOW на tmp, replace не следует symlink."""
    stem, _ext = os.path.splitext(name)
    tmp = f"{stem}.tmp"
    data = (payload + "\n").encode("utf-8")
    fd = os.open(
        tmp,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_NONBLOCK,
        0o644,
        dir_fd=dir_fd,
    )
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError(errno.EIO, "short write")
            view = view[written:]
        os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(fd)


def _iter_request_ids(queue_fd: int) -> list[str]:
    try:
        names = sorted(os.listdir(queue_fd))
    except OSError:
        return []
    return [name for name in names if name.startswith("req-")]


def invalid_requests(workspace: Path) -> list[tuple[str, str, str]]:
    """Запросы, не прошедшие валидацию: (id, route_id, ошибка).

    Используется монитором, чтобы fail-closed запрос (например, с неизвестным
    тегом роли) не молчал, а получил явный failed-ответ.
    """
    try:
        queue_fd = _open_queue(workspace)
    except OSError:
        return []
    if queue_fd is None:
        return []
    broken: list[tuple[str, str, str]] = []
    try:
        for request_id in _iter_request_ids(queue_fd):
            try:
                dir_fd = _open_request_dir(queue_fd, request_id, create=False)
            except OSError:
                continue
            if dir_fd is None:
                continue
            route_id = ""
            try:
                try:
                    raw = _read_json_at(dir_fd, "request.json")
                except FileNotFoundError:
                    continue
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
            finally:
                os.close(dir_fd)
    finally:
        os.close(queue_fd)
    return broken


def quarantine_request(workspace: Path, request_id: str) -> bool:
    """Переименовать request.json -> request.json.invalid через dir_fd.

    Не следует symlink-компонентам: symlink-каталог/подменённый родитель
    дают False, цель ссылки не затрагивается.
    """
    try:
        queue_fd = _open_queue(workspace)
    except OSError:
        return False
    if queue_fd is None:
        return False
    try:
        dir_fd = _open_request_dir(queue_fd, request_id, create=False)
    except OSError:
        dir_fd = None
    finally:
        os.close(queue_fd)
    if dir_fd is None:
        return False
    try:
        os.replace(
            "request.json", "request.json.invalid",
            src_dir_fd=dir_fd, dst_dir_fd=dir_fd,
        )
    except OSError:
        return False
    finally:
        os.close(dir_fd)
    return True


def write_request(workspace: Path, request: SubagentRequest) -> None:
    _validate_id(request.id)
    queue_fd = _open_queue(workspace, create=True)
    if queue_fd is None:
        raise QueuePathError(f"cannot create queue directory: {QUEUE_DIR!r}")
    try:
        dir_fd = _open_request_dir(queue_fd, request.id, create=True)
        if dir_fd is None:
            raise QueuePathError(f"cannot create queue entry: {request.id!r}")
        try:
            _atomic_json_at(dir_fd, "request.json", request.to_json())
        finally:
            os.close(dir_fd)
    finally:
        os.close(queue_fd)


def pending_requests(workspace: Path) -> list[SubagentRequest]:
    try:
        queue_fd = _open_queue(workspace)
    except OSError:
        return []
    if queue_fd is None:
        return []
    requests = []
    try:
        for request_id in _iter_request_ids(queue_fd):
            try:
                dir_fd = _open_request_dir(queue_fd, request_id, create=False)
            except OSError:
                continue
            if dir_fd is None:
                continue
            try:
                requests.append(_validate_request(_read_json_at(dir_fd, "request.json")))
            except (OSError, json.JSONDecodeError, ValueError, RecursionError):
                continue
            finally:
                os.close(dir_fd)
    finally:
        os.close(queue_fd)
    return requests


def read_request(workspace: Path, request_id: str = "") -> Optional[SubagentRequest]:
    if request_id:
        _validate_id(request_id)
        try:
            queue_fd = _open_queue(workspace)
        except OSError:
            return None
        if queue_fd is None:
            return None
        try:
            dir_fd = _open_request_dir(queue_fd, request_id, create=False)
        except OSError:
            dir_fd = None
        finally:
            os.close(queue_fd)
        if dir_fd is None:
            return None
        try:
            return _validate_request(_read_json_at(dir_fd, "request.json"))
        except (OSError, json.JSONDecodeError, ValueError, RecursionError):
            return None
        finally:
            os.close(dir_fd)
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
    queue_fd = _open_queue(workspace, create=True)
    if queue_fd is None:
        raise QueuePathError(f"cannot create queue directory: {QUEUE_DIR!r}")
    try:
        dir_fd = _open_request_dir(queue_fd, response.id, create=True)
        if dir_fd is None:
            raise QueuePathError(f"cannot create queue entry: {response.id!r}")
        try:
            _atomic_json_at(dir_fd, "response.json", response.to_json())
        finally:
            os.close(dir_fd)
    finally:
        os.close(queue_fd)


def read_response(workspace: Path, request_id: str = "") -> Optional[SubagentResponse]:
    if request_id:
        _validate_id(request_id)
        try:
            queue_fd = _open_queue(workspace)
        except OSError:
            return None
        if queue_fd is None:
            return None
        try:
            dir_fd = _open_request_dir(queue_fd, request_id, create=False)
        except OSError:
            dir_fd = None
        finally:
            os.close(queue_fd)
        if dir_fd is None:
            return None
        try:
            return _validate_response(_read_json_at(dir_fd, "response.json"))
        except (OSError, json.JSONDecodeError, ValueError, RecursionError):
            return None
        finally:
            os.close(dir_fd)
    try:
        queue_fd = _open_queue(workspace)
    except OSError:
        return None
    if queue_fd is None:
        return None
    try:
        for request_id in reversed(_iter_request_ids(queue_fd)):
            try:
                dir_fd = _open_request_dir(queue_fd, request_id, create=False)
            except OSError:
                continue
            if dir_fd is None:
                continue
            try:
                return _validate_response(_read_json_at(dir_fd, "response.json"))
            except (OSError, json.JSONDecodeError, ValueError, RecursionError):
                continue
            finally:
                os.close(dir_fd)
    finally:
        os.close(queue_fd)
    return None


def _unlink_in_request(workspace: Path, request_id: str, name: str) -> None:
    try:
        queue_fd = _open_queue(workspace)
    except OSError:
        return
    if queue_fd is None:
        return
    try:
        dir_fd = _open_request_dir(queue_fd, request_id, create=False)
    except OSError:
        dir_fd = None
    finally:
        os.close(queue_fd)
    if dir_fd is None:
        return
    try:
        os.unlink(name, dir_fd=dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def clear_request(workspace: Path, request_id: str = "") -> None:
    if request_id:
        _validate_id(request_id)
        _unlink_in_request(workspace, request_id, "request.json")
        return
    request = read_request(workspace)
    if request:
        clear_request(workspace, request.id)


def clear_response(workspace: Path, request_id: str = "") -> None:
    if request_id:
        _validate_id(request_id)
        _unlink_in_request(workspace, request_id, "response.json")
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
