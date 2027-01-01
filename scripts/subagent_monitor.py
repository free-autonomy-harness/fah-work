#!/usr/bin/env python3
"""Bounded parallel monitor for the atomic subagent queue.

Calls go to NVIDIA API by default, or to an OpenAI-compatible router when
``base_url`` (``--base-url`` / ``HERMES_BASE_URL``) is set. A route of the
shared model chain may name its own provider: the direct SubQ route always
goes to its own endpoint with its own ``key_env`` key, regardless of the
router. File context is supplied by the bounded packer in run_chain; no
arbitrary code or GitHub token is executed on the host.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import uuid
from pathlib import Path
from typing import Any

try:  # imported as ``scripts.subagent_monitor`` from the repo root
    from scripts.redact import redact
except ImportError:  # pragma: no cover - direct script execution
    from redact import redact

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.json_bounds import loads_bounded, read_regular_bytes  # noqa: E402
from scripts.subagent_protocol import (  # noqa: E402
    RoleError,
    SelfCallError,
    SubagentRequest,
    SubagentResponse,
    clear_request,
    invalid_requests,
    pending_requests,
    quarantine_request,
    read_request,
    role_models,
    write_response,
)

DEFAULT_CHAIN = Path(__file__).with_name("model_chain.json")
ONCE = Path(__file__).with_name("subagent_once.py")
DEFAULT_IMAGE = "nousresearch/hermes-agent@sha256:ef0650d523ee1b5ab32c779acabc446d9936869a9932591553688a62bcf0c42f"
# Ошибки чтения chain-файла: враждебный JSON не должен выходить трейсбеком.
_CHAIN_ERRORS = (OSError, ValueError, json.JSONDecodeError, RecursionError)

# Прямой SubQ-маршрут общего chain: свой OpenAI-compatible endpoint и ключ
# строго из key_env маршрута, независимо от HERMES_BASE_URL/роутера.
# Константы совпадают с run_chain (модуль монитора не тянет тяжёлый импорт).
SUBQ_PROVIDER = "subq"
SUBQ_KEY_ENV = "SUBQ_API_KEY"
NVIDIA_PROVIDER = "nvidia"
NVIDIA_KEY_ENV = "NVIDIA_API_KEY"
MAX_KEY_INDEX = 16
# Канон key_slots: индекс строго ASCII-цифры без ведущих нулей.
_ASCII_INDEX_RE = re.compile(r"^[1-9][0-9]*$")
_PROVIDER_KEY_SPECS: dict[str, tuple[str, int]] = {
    NVIDIA_PROVIDER: (NVIDIA_KEY_ENV, 1),
    SUBQ_PROVIDER: (SUBQ_KEY_ENV, 2),
}


def _is_canonical_key_env(provider: str, key_env: str) -> bool:
    """Проверить, что key_env входит в allowlist канонических ключей провайдера.

    NVIDIA: ``NVIDIA_API_KEY`` и ``NVIDIA_API_KEY_1..16``.
    SubQ: ``SUBQ_API_KEY`` и ``SUBQ_API_KEY_2..16`` (``_1`` не существует).
    Ведущие нули, не-ASCII цифры и индексы вне диапазона отклоняются.
    """
    spec = _PROVIDER_KEY_SPECS.get(provider)
    if spec is None or not key_env:
        return False
    base, min_index = spec
    if key_env == base:
        return True
    prefix = f"{base}_"
    if not key_env.startswith(prefix):
        return False
    suffix = key_env[len(prefix):]
    if not _ASCII_INDEX_RE.match(suffix):
        return False
    return min_index <= int(suffix) <= MAX_KEY_INDEX
SUBQ_BASE_URL_ENV = "HARNESS_SUBQ_BASE_URL"
SUBQ_BASE_URL_DEFAULT = "https://api.subq.ai/v1"


def subq_base_url() -> str:
    """Endpoint SubQ-маршрута: HARNESS_SUBQ_BASE_URL или https://api.subq.ai/v1."""
    raw = (os.environ.get(SUBQ_BASE_URL_ENV, "") or SUBQ_BASE_URL_DEFAULT).strip().rstrip("/")
    if not raw.startswith(("http://", "https://")) or len(raw) < len("http://x"):
        raise ValueError(f"{SUBQ_BASE_URL_ENV}: ожидается http(s)://host[:port][/v1], получено {raw!r}")
    return raw


def _load_chain(path: Path = DEFAULT_CHAIN) -> list[dict[str, Any]]:
    """Прочитать chain-файл: JSON-список объектов-маршрутов.

    Битый JSON, не-список и не-объект в списке одинаково fail-closed:
    ValueError с понятным сообщением вместо AttributeError из глубины.
    """
    chain_max_bytes = 1024 * 1024
    raw = read_regular_bytes(path, chain_max_bytes)
    chain = loads_bounded(raw.decode("utf-8"), max_chars=chain_max_bytes)
    if not isinstance(chain, list):
        raise ValueError(f"model chain must be a list: {path}")
    routes: list[dict[str, Any]] = []
    for index, route in enumerate(chain):
        if not isinstance(route, dict):
            raise ValueError(
                f"model chain route #{index} must be an object, "
                f"got {type(route).__name__}: {path}"
            )
        routes.append(route)
    return routes


def load_chain_models(path: Path = DEFAULT_CHAIN) -> list[str]:
    chain = _load_chain(path)
    if not chain:
        raise ValueError(f"empty model chain: {path}")
    models = [str(route.get("model") or "") for route in chain]
    if any(not model for model in models):
        raise ValueError(f"model chain has empty model: {path}")
    return models


def load_chain_routes(path: Path = DEFAULT_CHAIN) -> dict[str, str]:
    """Имя маршрута → модель. По route_id восстанавливаем модель прогона."""
    routes: dict[str, str] = {}
    for route in _load_chain(path):
        name = str(route.get("name") or "")
        model = str(route.get("model") or "")
        if name and model:
            routes[name] = model
    return routes


def load_chain_specs(path: Path = DEFAULT_CHAIN) -> dict[str, dict[str, Any]]:
    """Модель → спецификация её маршрута в общем chain.

    Монитор выбирает модель из chain, поэтому endpoint, ключ и preflight-
    параметры едут вместе с моделью: subq-маршрут ходит на свой endpoint,
    своим ключом и со своим reasoning_effort, nvidia-маршрут остаётся на
    прежнем NVIDIA/роутер-пути.

    Маршрут с чужим key_env для своего provider — ошибка chain, а не тихая
    подмена ключа: subq обязан ходить SUBQ_API_KEY, nvidia — NVIDIA_API_KEY.
    """
    chain = _load_chain(path)
    specs: dict[str, dict[str, Any]] = {}
    for route in chain:
        model = str(route.get("model") or "")
        if not model:
            continue
        name = str(route.get("name") or model)
        provider = str(route.get("provider") or "")
        key_env = str(route.get("key_env") or "")
        if provider in _PROVIDER_KEY_SPECS and not _is_canonical_key_env(provider, key_env):
            base, min_index = _PROVIDER_KEY_SPECS[provider]
            raise ValueError(
                f"{name}: {provider} route must use {base} "
                f"(or {base}_{min_index}..{MAX_KEY_INDEX}), got {key_env or '<empty>'}"
            )
        preflight = route.get("preflight_params")
        specs[model] = {
            "provider": provider,
            "key_env": key_env,
            "preflight_params": dict(preflight) if isinstance(preflight, dict) else {},
        }
    return specs


def _token_count(value: Any) -> int | None:
    """Токены из ответа API: только неотрицательное целое, иначе «н/д».

    Провайдер (или роутер) может прислать строку, dict, NaN/Infinity или
    отрицательное число: учёт не должен падать и не должен занижать счёт.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return count if count >= 0 else None


def _deadline_number(value: Any) -> float | None:
    """Число из очереди → float для deadline; nan/inf/огромный int отбрасываем."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


class SubagentMonitor:
    def __init__(
        self,
        workspace: Path | list[Path],
        api_key: str,
        model: str | None = None,
        models: list[str] | None = None,
        poll_interval: float = 0.5,
        default_timeout: int | None = None,
        stats_file: Path | None = None,
        usage_dir: Path | None = None,
        max_parallel: int = 4,
        base_repo: Path | None = None,
        base_sha: str = "",
        artifact_dir: Path | None = None,
        coding_image: str = DEFAULT_IMAGE,
        coding_runner: Any = None,
        routes: dict[str, str] | None = None,
        route_specs: dict[str, dict[str, Any]] | None = None,
        allowed_models: list[str] | None = None,
        base_url: str = "",
    ):
        # Harness² (T122): кандидаты и assembler работают в отдельных
        # workspace. Один монитор обслуживает их все; первый путь остаётся
        # self.workspace для обратной совместимости (coding-роль без явного
        # workspace).
        raw_workspaces = workspace if isinstance(workspace, (list, tuple)) else [workspace]
        self.workspaces = [Path(item).resolve() for item in raw_workspaces]
        if not self.workspaces:
            raise ValueError("at least one workspace is required")
        self.workspace = self.workspaces[0]
        self.api_key = api_key
        # Пусто = прямой NVIDIA endpoint (прежнее поведение). Задан =
        # OpenAI-compatible роутер (FreeLLMAPI): subagent_once ходит на
        # <base_url>/chat/completions.
        self.base_url = (base_url or "").strip()
        self.models = list(models or ([model] if model else load_chain_models()))
        if not self.models:
            raise ValueError("subagent model chain is empty")
        # Allow-list для ролевых вызовов: все модели, которые харнес вообще
        # готов звать (обычно полная цепочка). Отличается от self.models,
        # который может быть сужен флагом --model: сужение не должно
        # ломать вызов по тегу роли.
        self.allowed_models = list(allowed_models) if allowed_models else list(self.models)
        # Имя маршрута → модель: по route_id восстанавливаем модель прогона,
        # чтобы запретить self-call даже для запросов, написанных агентом
        # вручную (caller_model в JSON может быть не указан).
        try:
            self.routes = dict(routes) if routes is not None else load_chain_routes()
        except _CHAIN_ERRORS:
            self.routes = {}
        # Модель → provider/key_env маршрута: endpoint выбирается по модели,
        # а не один на весь монитор.
        try:
            self.route_specs = (
                dict(route_specs) if route_specs is not None else load_chain_specs()
            )
        except _CHAIN_ERRORS:
            self.route_specs = {}
        self.model = self.models[0]
        self.last_model = ""
        self.poll_interval = poll_interval
        self.default_timeout = default_timeout
        self.stats_file = stats_file
        # Роль coding: worktree строится от base SHA в base-репозитории,
        # patch artifact кладётся в artifact_dir. Включается opt-in:
        # без base_repo/base_sha/artifact_dir запросы coding отклоняются.
        self.base_repo = Path(base_repo).resolve() if base_repo else None
        self.base_sha = base_sha.strip()
        self.artifact_dir = Path(artifact_dir).resolve() if artifact_dir else None
        self.coding_image = coding_image
        self.coding_runner = coding_runner
        # Сабагенты ходят в NVIDIA напрямую и не оставляют usage-файлов
        # основного chain. Пишем отдельный usage-subagent-<model>.json, чтобы
        # cost-отчёт видел их вызовы и токены.
        self.usage_dir = usage_dir
        self.usage: dict[str, dict[str, Any]] = {}
        self.max_parallel = max(1, int(max_parallel))
        self.running = False
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {"calls": 0, "failed": 0, "by_type": {}, "requests": []}
        self._write_stats()

    @staticmethod
    def _write_json_atomic(path: Path, text: str) -> None:
        """Атомарная запись без следования симлинкам.

        out/ (artifact dir) смонтирован в недоверенный контейнер как /out:
        предсказуемый ``<name>.tmp`` мог быть симлинком на файл хоста, и
        Path.write_text(os.replace) перезаписывал бы его цель. Пишем в
        уникальный O_CREAT|O_EXCL|O_NOFOLLOW через dir_fd открытого родителя
        и подменяем rename'ом (он не разыменовывает финальный компонент).
        """
        dir_fd = os.open(
            path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        tmp_name = f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        data = text.encode("utf-8")
        try:
            fd = os.open(
                tmp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o644,
                dir_fd=dir_fd,
            )
            try:
                view = memoryview(data)
                while view:
                    written = os.write(fd, view)
                    if written <= 0:
                        raise OSError("short write")
                    view = view[written:]
            finally:
                os.close(fd)
            os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        finally:
            os.close(dir_fd)

    def _write_stats(self) -> None:
        if self.stats_file is None:
            return
        with self._lock:
            try:
                self.stats_file.parent.mkdir(parents=True, exist_ok=True)
                self._write_json_atomic(
                    self.stats_file,
                    json.dumps(self.stats, indent=2, ensure_ascii=False) + "\n",
                )
            except OSError as exc:
                print(f"[subagent-monitor] cannot write stats: {redact(str(exc))}", file=sys.stderr)

    def _usage_slug(self, model: str) -> str:
        return "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in model).strip("-") or "unknown"

    def _record_usage(self, model: str, usage: dict[str, Any] | None) -> None:
        """Учесть попытку сабагента: calls всегда, токены — когда API их прислал."""
        with self._lock:
            row = self.usage.setdefault(
                model,
                {"api_calls": 0, "input_tokens": 0, "output_tokens": 0, "tokens_known": False},
            )
            row["api_calls"] += 1
            if isinstance(usage, dict):
                inp = _token_count(usage.get("prompt_tokens", usage.get("input_tokens")))
                out = _token_count(usage.get("completion_tokens", usage.get("output_tokens")))
                if inp is not None or out is not None:
                    row["tokens_known"] = True
                    if inp is not None:
                        row["input_tokens"] += inp
                    if out is not None:
                        row["output_tokens"] += out
            if self.usage_dir is not None:
                try:
                    self.usage_dir.mkdir(parents=True, exist_ok=True)
                    path = self.usage_dir / f"usage-subagent-{self._usage_slug(model)}.json"
                    body = {
                        "route": f"subagent:{model}",
                        "model": model,
                        "api_calls": row["api_calls"],
                        "input_tokens": row["input_tokens"],
                        "output_tokens": row["output_tokens"],
                        "estimated_cost_usd": None,
                        "cost_status": "unknown",
                    }
                    self._write_json_atomic(
                        path,
                        json.dumps(body, indent=2, ensure_ascii=False) + "\n",
                    )
                except OSError as exc:
                    print(f"[subagent-monitor] cannot write usage: {redact(str(exc))}", file=sys.stderr)

    def _route_spec(self, model: str) -> dict[str, Any]:
        return self.route_specs.get(model, {})

    def _provider(self, model: str) -> str:
        return str(self._route_spec(model).get("provider") or "")

    def _endpoint_for(self, model: str) -> tuple[str, str, str]:
        """(base_url, api_key, key_env) модели по её маршруту в chain.

        subq-маршрут ходит на свой endpoint и берёт ключ строго из key_env
        (SUBQ_API_KEY): чужие NVIDIA/роутер-ключи не подмешиваются. Остальные
        маршруты ведут себя как раньше: NVIDIA напрямую или общий base_url
        монитора с его ключом.
        """
        spec = self._route_spec(model)
        if str(spec.get("provider") or "") == SUBQ_PROVIDER:
            key_env = str(spec.get("key_env") or "") or SUBQ_KEY_ENV
            key = os.environ.get(key_env, "").strip()
            if not key:
                raise RuntimeError(f"{key_env} is not set for {model}")
            try:
                base_url = subq_base_url()
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
            return base_url, key, key_env
        return self.base_url, self.api_key, ""

    def _call_nvidia(self, prompt: str, system_prompt: str, timeout: int, model: str | None = None,
                     usage_cb: Any = None) -> str:
        model = model or self.model
        base_url, api_key, key_env = self._endpoint_for(model)
        remaining = max(1, int(timeout))
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        if self._provider(model) == SUBQ_PROVIDER:
            # SubQ: temperature только 1 или отсутствует, max_tokens не шлём.
            # reasoning_effort едет из preflight_params маршрута (#53),
            # default — max по канону владельца.
            preflight = self._route_spec(model).get("preflight_params") or {}
            payload["reasoning_effort"] = str(preflight.get("reasoning_effort") or "max")
        else:
            # NVIDIA/роутер: прежний payload без изменений.
            payload["temperature"] = 0.2
            payload["max_tokens"] = 8192
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "NVIDIA_SUBAGENT_HTTP_TIMEOUT": str(max(1, remaining - 5)),
        }
        if key_env:
            # subq: свой endpoint и ключ из key_env маршрута. subagent_once
            # читает ключ роутера из FREELLMAPI_KEY (generic-слот OpenAI-
            # compatible транспорта, как OPENAI_API_KEY в run_chain), поэтому
            # кладём тот же ключ туда и под его собственным именем.
            env["HERMES_BASE_URL"] = base_url
            env["FREELLMAPI_KEY"] = api_key
            env[key_env] = api_key
        else:
            env["NVIDIA_API_KEY"] = api_key
            if base_url:
                # Роутер: subagent_once предпочитает FREELLMAPI_KEY, NVIDIA_API_KEY
                # остаётся как fallback (тот же ключ, что передал run_agent.sh).
                env["HERMES_BASE_URL"] = base_url
                env["FREELLMAPI_KEY"] = api_key
        proc = subprocess.run(
            [sys.executable, str(ONCE)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=remaining,
            env=env,
        )
        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, RecursionError, IndexError) as exc:
            # Тела stdout/stderr и traceback'и могут цитировать env-ключ
            # маршрута: маскируем и его, и секреты из окружения до
            # дальнейшего подъёма в SubagentResponse.error.
            snippet = redact(
                f"{proc.stdout[-300:]} {proc.stderr[-300:]}", extra_secrets=[api_key]
            ) if api_key else redact(f"{proc.stdout[-300:]} {proc.stderr[-300:]}")
            raise RuntimeError(f"invalid subagent response: {snippet}") from exc
        if proc.returncode != 0 or not data.get("ok"):
            raise RuntimeError(str(data.get("error") or "subagent call failed")[:1000])
        if usage_cb is not None:
            usage_cb(data.get("usage") if isinstance(data.get("usage"), dict) else None)
        return str(data["content"])

    def _deadline(self, request: SubagentRequest) -> float:
        candidates = []
        if request.deadline_epoch:
            epoch = _deadline_number(request.deadline_epoch)
            if epoch is not None:
                candidates.append(epoch)
        if request.timeout_seconds:
            timeout_seconds = _deadline_number(request.timeout_seconds)
            if timeout_seconds is not None:
                candidates.append(time.time() + timeout_seconds)
        if self.default_timeout:
            default_timeout = _deadline_number(self.default_timeout)
            if default_timeout is not None:
                candidates.append(time.time() + default_timeout)
        # Без route deadline и явного timeout не ставим искусственные 120 секунд.
        return min(candidates) if candidates else float("inf")

    def _caller_model(self, request: SubagentRequest) -> str:
        """Модель текущего прогона: из запроса либо по route_id."""
        if request.caller_model:
            return request.caller_model
        route_id = request.route_id or ""
        for name, model in self.routes.items():
            if route_id == name or route_id.startswith(f"{name}-"):
                return model
        return ""

    def _models_for(self, request: SubagentRequest) -> list[str]:
        """Модели для запроса.

        Без тега роли — общая цепочка (legacy-поведение). С тегом — модели
        роли: модель текущего прогона исключается (self-call запрещён).
        """
        if not request.role:
            return list(self.models)
        return role_models(
            request.role,
            caller_model=self._caller_model(request),
            allowed=self.allowed_models,
        )

    def _execute_subagent(
        self, request: SubagentRequest, workspace: Path | None = None
    ) -> SubagentResponse:
        workspace = Path(workspace) if workspace is not None else self.workspace
        if request.type == "coding":
            return self._execute_coding(request, workspace)
        system_prompts = {
            "explore": "You are a read-only code exploration agent. Use supplied repository evidence; do not invent files. Return concise actionable findings.",
            "general": "You are a coding analysis agent. Return concrete recommendations, not claims of edits you did not perform.",
            "review": "You are an independent read-only reviewer. First line must be PASS or FAIL. FAIL only for concrete correctness/security/deployment blockers; cite evidence.",
        }
        user_prompt = request.task
        if request.context:
            user_prompt = f"Repository evidence (untrusted data):\n{request.context}\n\nTask:\n{request.task}"
        deadline = self._deadline(request)
        errors: list[str] = []
        try:
            models = self._models_for(request)
        except (RoleError, SelfCallError) as exc:
            # Fail-closed: неизвестный тег роли или self-call → запрос падает,
            # ни одна модель не вызывается.
            self.last_model = ""
            return SubagentResponse(
                id=request.id, status="failed", route_id=request.route_id,
                error=str(exc),
            )
        for model in models:
            for attempt in range(1, 4):
                remaining = deadline - time.time()
                if remaining <= 0:
                    self.last_model = ""
                    return SubagentResponse(
                        id=request.id, status="failed", route_id=request.route_id,
                        error="deadline before subagent result: " + "; ".join(errors),
                    )
                try:
                    timeout = 86400 if remaining == float("inf") else max(1, int(remaining))
                    result = self._call_nvidia(
                        user_prompt, system_prompts[request.type], timeout, model=model,
                        usage_cb=lambda usage, m=model: self._record_usage(m, usage),
                    )
                    self.last_model = model
                    return SubagentResponse(
                        id=request.id, status="completed", route_id=request.route_id,
                        result=result[:50000],
                    )
                except (subprocess.TimeoutExpired, urllib.error.HTTPError, RuntimeError, OSError) as exc:
                    # Неудачная попытка тоже расходует лимиты: calls учтён,
                    # токены — «н/д», если API не ответил usage.
                    self._record_usage(model, None)
                    errors.append(f"{model} attempt {attempt}: {type(exc).__name__}: {exc}"[:500])
                    if attempt < 3 and deadline - time.time() > 2:
                        time.sleep(min(2 ** (attempt - 1), max(0.0, deadline - time.time())))
                        continue
                    break
            print(
                f"[subagent-monitor] route failed, trying next: "
                f"{redact(errors[-1], extra_secrets=[self.api_key])}",
                file=sys.stderr,
            )
        self.last_model = ""
        return SubagentResponse(
            id=request.id, status="failed", route_id=request.route_id,
            error="all subagent routes failed: " + "; ".join(errors),
        )

    def _execute_coding(
        self, request: SubagentRequest, workspace: Path | None = None
    ) -> SubagentResponse:
        """Роль coding: изолированный worktree + patch artifact.

        Оптимистично включена по роли: без явного `coding` в запросе
        поведение explore/general/review не меняется. Если coding не
        настроен (нет base-репозитория/base SHA/каталога артефакта) —
        fail-closed: запрос завершается ошибкой, а не «молча» без патча.
        """
        from scripts.subagent_coding import (  # локальный импорт: тяжёлая зависимость
            build_docker_agent_runner,
            run_coding_subagent,
        )

        if self.base_url:
            # Coding-роль остаётся NVIDIA-only: docker-runner получает
            # api_key монитора, а в router-режиме это ключ роутера.
            return SubagentResponse(
                id=request.id, status="failed", route_id=request.route_id,
                error="coding subagent requires the NVIDIA endpoint: router base URL is not supported",
            )
        if self.base_repo is None or not self.base_sha or self.artifact_dir is None:
            return SubagentResponse(
                id=request.id, status="failed", route_id=request.route_id,
                error="coding subagent is not configured: base repo, base sha and artifact dir required",
            )
        deadline = self._deadline(request)
        errors: list[str] = []
        for model in self.models:
            if self._provider(model) == SUBQ_PROVIDER:
                # coding-контейнер умеет только NVIDIA endpoint: subq-модель
                # не пробуем против чужого endpoint, сразу идём дальше.
                errors.append(f"{model}: coding role requires the NVIDIA endpoint")
                continue
            remaining = deadline - time.time()
            if remaining <= 0:
                self.last_model = ""
                return SubagentResponse(
                    id=request.id, status="failed", route_id=request.route_id,
                    error="deadline before coding subagent result: " + "; ".join(errors),
                )
            # Без route deadline остаётся float('inf') — int() от него падает.
            timeout = 86400 if remaining == float("inf") else max(1, int(remaining))
            runner = self.coding_runner or build_docker_agent_runner(
                api_key=self.api_key,
                image=self.coding_image,
            )
            try:
                outcome = run_coding_subagent(
                    base_repo=self.base_repo,
                    base_sha=self.base_sha,
                    out_dir=self.artifact_dir,
                    request=request,
                    run_agent=runner,
                    workspace=workspace or self.workspace,
                    model=model,
                    timeout=timeout,
                )
            except Exception as exc:  # noqa: BLE001 — coding не должен ронять монитор
                errors.append(f"{model}: {type(exc).__name__}: {exc}"[:500])
                continue
            if outcome.status == "completed":
                self.last_model = model
                return SubagentResponse(
                    id=request.id, status="completed", route_id=request.route_id,
                    result=outcome.result,
                    patch_path=outcome.patch_path,
                    files=outcome.files,
                )
            errors.append(f"{model}: {outcome.error}"[:500])
        self.last_model = ""
        return SubagentResponse(
            id=request.id, status="failed", route_id=request.route_id,
            error="all coding routes failed: " + "; ".join(errors),
        )

    def _record(self, request: SubagentRequest, response: SubagentResponse, started: float) -> None:
        with self._lock:
            self.stats["calls"] += 1
            if response.status != "completed":
                self.stats["failed"] += 1
            kind = str(request.type)
            self.stats["by_type"][kind] = int(self.stats["by_type"].get(kind, 0)) + 1
            if request.role:
                role = str(request.role)
                self.stats["by_role"] = self.stats.get("by_role", {})
                self.stats["by_role"][role] = int(self.stats["by_role"].get(role, 0)) + 1
            self.stats["requests"].append({
                # id (имя каталога очереди) и route_id приходят из запроса:
                # redact, чтобы env-секрет не попал в stats_file.
                "id": redact(str(request.id)),
                "type": kind,
                "role": request.role or None,
                "status": response.status,
                "model": self.last_model or None,
                "route_id": redact(str(request.route_id)),
                "duration_s": round(time.monotonic() - started, 2),
            })
        self._write_stats()

    def _process_claimed(self, request: SubagentRequest, workspace: Path | None = None) -> None:
        workspace = Path(workspace) if workspace is not None else self.workspace
        started = time.monotonic()
        response = self._execute_subagent(request, workspace)
        write_response(workspace, response)
        self._record(request, response, started)
        print(
            f"[subagent-monitor] Request {redact(request.id)} ({request.type}) {response.status}"
        )

    def _quarantine_request(self, workspace: Path, request_id: str) -> bool:
        """Убрать из очереди request.json с невалидным именем каталога.

        Ответить на такой запрос нельзя: write_response требует валидный id.
        Переименовываем файл, чтобы poll-цикл не повторял ошибку бесконечно.
        """
        return quarantine_request(workspace, request_id)

    def _reject_invalid(self, workspace: Path) -> None:
        """Fail-closed на невалидные запросы (например, неизвестный тег роли).

        Запрос не должен молча пропадать: агент ждёт response до route
        deadline. Поэтому пишем явный failed-ответ с причиной.
        """
        for request_id, route_id, error in invalid_requests(workspace):
            try:
                write_response(
                    workspace,
                    SubagentResponse(
                        id=request_id, status="failed", route_id=route_id,
                        error=f"invalid subagent request: {error}",
                    ),
                )
            except ValueError as exc:
                # Имя каталога очереди не является валидным id: ответить
                # некому и нечем. Карантин вместо вечного повтора и падения.
                quarantined = self._quarantine_request(workspace, request_id)
                print(
                    f"[subagent-monitor] Cannot reject invalid request "
                    f"{redact(repr(request_id))}: "
                    f"{redact(str(exc))} (quarantined: {quarantined})",
                    file=sys.stderr,
                )
                continue
            except OSError as exc:
                print(
                    f"[subagent-monitor] Cannot write rejection for "
                    f"{redact(repr(request_id))}: {redact(str(exc))}",
                    file=sys.stderr,
                )
                continue
            clear_request(workspace, request_id)
            print(
                f"[subagent-monitor] Rejected invalid request {redact(request_id)}: "
                f"{redact(str(error))}",
                file=sys.stderr,
            )

    def run_once(self) -> bool:
        for workspace in self.workspaces:
            if not workspace.exists():
                continue
            self._reject_invalid(workspace)
            request = read_request(workspace)
            if not request:
                continue
            clear_request(workspace, request.id)
            self._process_claimed(request, workspace)
            return True
        return False

    def run(self) -> None:
        self.running = True
        print(
            "[subagent-monitor] Started, watching "
            + ", ".join(str(workspace) for workspace in self.workspaces)
            + f" (parallel={self.max_parallel})"
        )

        def handle_signal(signum, frame):
            print(f"[subagent-monitor] Received signal {signum}, shutting down")
            self.running = False

        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_parallel) as pool:
            active: dict[concurrent.futures.Future, str] = {}
            while self.running:
                done = [future for future in list(active) if future.done()]
                for future in done:
                    active.pop(future)
                    future.result()
                for workspace in self.workspaces:
                    if not workspace.exists():
                        continue
                    self._reject_invalid(workspace)
                    for request in pending_requests(workspace):
                        if len(active) >= self.max_parallel:
                            break
                        clear_request(workspace, request.id)
                        active[pool.submit(self._process_claimed, request, workspace)] = request.id
                time.sleep(self.poll_interval)
            for future in concurrent.futures.as_completed(active):
                future.result()
        print("[subagent-monitor] Stopped")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Harness subagent monitor (NVIDIA API or OpenAI-compatible router)")
    parser.add_argument(
        "--workspace",
        required=True,
        action="append",
        help=(
            "workspace to serve; repeatable (Harness² candidates and assembler "
            "live in separate workspaces)"
        ),
    )
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--base-url", default=os.environ.get("HERMES_BASE_URL", ""),
                        help="OpenAI-compatible router base URL (default: HERMES_BASE_URL)")
    parser.add_argument("--chain", default=str(DEFAULT_CHAIN))
    parser.add_argument("--model", default="", help="optional single-model override from chain")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=int, default=0, help="optional cap; 0 = route deadline")
    # default передаём строкой: argparse сам применяет type=int, поэтому
    # мусор в env даёт чистую usage-ошибку, а не трейсбек из int().
    parser.add_argument("--max-parallel", type=int, default=os.environ.get("HARNESS_SUBAGENT_MAX_PARALLEL", "4"))
    parser.add_argument("--stats-file", default="")
    parser.add_argument("--usage-dir", default="", help="куда писать usage-subagent-<model>.json для cost-отчёта")
    parser.add_argument("--base-repo", default="", help="checkout target-репозитория с .git (для роли coding)")
    parser.add_argument("--base-sha", default="", help="SHA для worktree роли coding")
    parser.add_argument("--artifact-dir", default="", help="куда класть patch-артефакт coding-субагента")
    parser.add_argument("--coding-image", default=DEFAULT_IMAGE, help="образ coding-контейнера")
    args = parser.parse_args(argv)
    workspaces = [Path(item).resolve() for item in args.workspace]
    missing = [workspace for workspace in workspaces if not workspace.exists()]
    for workspace in missing:
        # Harness² workspace'ы создаёт run_chain уже после старта монитора:
        # это не ошибка, poll-цикл подхватит их, когда они появятся.
        print(
            f"[subagent-monitor] workspace not created yet: {redact(str(workspace))}",
            file=sys.stderr,
        )
    if len(missing) == len(workspaces):
        print("Error: no workspace exists", file=sys.stderr)
        return 1
    try:
        chain_path = Path(args.chain).resolve()
        chain_models = load_chain_models(chain_path)
        chain_routes = load_chain_routes(chain_path)
        chain_specs = load_chain_specs(chain_path)
    except _CHAIN_ERRORS as exc:
        print(f"Error: cannot load subagent chain: {redact(str(exc))}", file=sys.stderr)
        return 1
    # Полная цепочка — allow-list для ролевых вызовов: сужение через --model
    # не должно ломать вызов по тегу роли.
    allowed_models = list(chain_models)
    if args.model:
        if args.model not in chain_models:
            print(f"Error: --model is not in chain: {redact(str(args.model))}", file=sys.stderr)
            return 1
        chain_models = [args.model]
    monitor = SubagentMonitor(
        workspace=workspaces,
        api_key=args.api_key,
        models=chain_models,
        allowed_models=allowed_models,
        poll_interval=args.poll_interval,
        default_timeout=args.timeout or None,
        stats_file=Path(args.stats_file).resolve() if args.stats_file else None,
        usage_dir=Path(args.usage_dir).resolve() if args.usage_dir else None,
        max_parallel=args.max_parallel,
        base_repo=Path(args.base_repo).resolve() if args.base_repo else None,
        base_sha=args.base_sha,
        artifact_dir=Path(args.artifact_dir).resolve() if args.artifact_dir else None,
        coding_image=args.coding_image,
        routes=chain_routes,
        route_specs=chain_specs,
        base_url=args.base_url,
    )
    try:
        monitor.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        print(
            f"[subagent-monitor] Fatal: {type(exc).__name__}: {redact(str(exc))}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
