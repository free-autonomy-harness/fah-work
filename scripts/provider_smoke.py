#!/usr/bin/env python3
"""Auth-only smoke внешних freellmapi-провайдеров (issue #232).

Проверяет ТОЛЬКО что ключ принимается провайдером. Никакого chat/generation
и платных операций: для большинства провайдеров это GET /v1/models (или
/usage), для Kiwi и Exa — POST с ПУСТЫМ телом {}, на который валидный ключ
отвечает 400 (плохой запрос без запуска модели/поиска), а невалидный —
401/403. Для большинства провайдеров — ровно ОДИН вызов, без retry. Исключение —
z.ai (zhipu): domestic-эндпоинт open.bigmodel.cn сначала; ТОЛЬКО если он
отвечает 401/403, один дополнительный GET на global-эндпоинт api.z.ai
(другой console namespace). Максимум два вызова, оба GET /models.

Allowlist — единственный источник правды: URL, метод и способ авторизации
зашиты в таблицу PROVIDERS, из input выбирается только имя. Неизвестное
имя или отсутствующий секрет — fail-closed (exit != 0).

Санитизация результата:
- raw body НИГДЕ не сохраняется и не печатается (ни успех, ни ошибка);
- model ids выводятся только для безопасных GET models-проб;
- строки ошибок прогоняются через scripts.redact (значение ключа не утечёт).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.json_bounds import loads_bounded  # noqa: E402
from scripts.redact import redact  # noqa: E402

DEFAULT_TIMEOUT_SECONDS = 30
# 256 КБ хватает для списка моделей самого большого каталога (ElectronHub 93).
RESPONSE_READ_LIMIT = 262_144
MAX_MODEL_IDS = 100
MAX_ID_LEN = 200

# Виды проб (все — auth-only):
#   models     — GET, ожидаем 200; ответ парсим ТОЛЬКО ради model ids;
#   usage      — GET, ожидаем 200; тело не читаем вовсе;
#   empty_body — POST с телом "{}", ожидаем 400; 401/403 = невалидный ключ;
#                200 означал бы реальный запуск модели/поиска — это провал.
PROBE_MODELS = "models"
PROBE_USAGE = "usage"
PROBE_EMPTY_BODY = "empty_body"
# z.ai (zhipu): domestic first; global (api.z.ai) — только при domestic
# 401/403. Это один логический провайдер с двумя консолями и разными ключами.
PROBE_ZAI = "zai_dual_models"
ZAI_DOMESTIC_URL = "https://open.bigmodel.cn/api/paas/v4/models"
ZAI_GLOBAL_URL = "https://api.z.ai/api/paas/v4/models"

OK_STATUSES: dict[str, frozenset[int]] = {
    PROBE_MODELS: frozenset({200}),
    PROBE_USAGE: frozenset({200}),
    PROBE_EMPTY_BODY: frozenset({400}),
    PROBE_ZAI: frozenset({200}),
}
# 401/403 при любой пробе означают, что ключ не принят.
AUTH_FAILED_STATUSES = frozenset({401, 403})


@dataclass(frozen=True)
class ProviderProbe:
    """Одна auth-only проба: URL/метод/авторизация зашиты, не приходят из input."""

    name: str
    secret_env: str
    method: str
    url: str
    auth: str  # "bearer" | "x-api-key"
    probe: str  # PROBE_MODELS | PROBE_USAGE | PROBE_EMPTY_BODY | PROBE_ZAI
    body: str | None = None
    # Доп. заголовки провайдера (например, browser-like User-Agent против
    # bot-фильтров). Переопределяют дефолтные, но не Authorization.
    extra_headers: tuple[tuple[str, str], ...] = ()
    # Свободная заметка для оператора — копируется в result JSON (без секретов!).
    note: str | None = None


# Официальные эндпоинты провайдеров freellmapi (issue #232).
PROVIDERS: dict[str, ProviderProbe] = {
    p.name: p
    for p in (
        ProviderProbe("anyapi", "ANYAPI_API_KEY_1", "GET", "https://api.anyapi.ai/v1/models", "bearer", PROBE_MODELS),
        ProviderProbe(
            "kiwi", "KIWI_API_KEY_1", "POST", "https://api.llm.kiwi/v1/chat/completions", "bearer", PROBE_EMPTY_BODY, "{}"
        ),
        ProviderProbe("tokenreply", "TOKENREPLY_API_KEY_1", "GET", "https://api.tokenreply.com/v1/models", "bearer", PROBE_MODELS),
        ProviderProbe("tavily", "TAVILY_API_KEY_1", "GET", "https://api.tavily.com/usage", "bearer", PROBE_USAGE),
        ProviderProbe("exa", "EXA_API_KEY_1", "POST", "https://api.exa.ai/search", "x-api-key", PROBE_EMPTY_BODY, "{}"),
        ProviderProbe(
            "cohere", "COHERE_API_KEY_1", "GET", "https://api.cohere.ai/compatibility/v1/models", "bearer", PROBE_MODELS
        ),
        ProviderProbe("groq", "GROQ_API_KEY_1", "GET", "https://api.groq.com/openai/v1/models", "bearer", PROBE_MODELS),
        ProviderProbe("mistral", "MISTRAL_API_KEY_1", "GET", "https://api.mistral.ai/v1/models", "bearer", PROBE_MODELS),
        # z.ai: domestic open.bigmodel.cn; global api.z.ai — отдельный console
        # namespace, пробуется вторым и только при domestic 401/403.
        ProviderProbe("zai", "ZAI_API_KEY_1", "GET", ZAI_DOMESTIC_URL, "bearer", PROBE_ZAI),
        # firecrawl: GET team/credit-usage — только проверка ключа, тело не
        # читаем и кредиты не тратятся.
        ProviderProbe("firecrawl", "FIRECRAWL_API_KEY_1", "GET", "https://api.firecrawl.dev/v2/team/credit-usage", "bearer", PROBE_USAGE),
        # opencode (zen): free-маршруты могут требовать official OpenCode
        # client; auth/list НЕ доказывает chat через FreeLLMAPI.
        ProviderProbe(
            "opencode",
            "OPENCODE_API_KEY_1",
            "GET",
            "https://opencode.ai/zen/v1/models",
            "bearer",
            PROBE_MODELS,
            note="auth/list ok != chat via FreeLLMAPI: free routes могут требовать official OpenCode client",
        ),
        ProviderProbe("agnes", "AGNES_API_KEY_1", "GET", "https://apihub.agnes-ai.com/v1/models", "bearer", PROBE_MODELS),
        # routeway: за Cloudflare; без browser-like User-Agent отвечает 1010.
        ProviderProbe(
            "routeway",
            "ROUTEWAY_API_KEY_1",
            "GET",
            "https://api.routeway.ai/v1/models",
            "bearer",
            PROBE_MODELS,
            extra_headers=(("User-Agent", "Mozilla/5.0 FreeLLMAPI/1.0"),),
        ),
        ProviderProbe("bazaarlink", "BAZAARLINK_API_KEY_1", "GET", "https://bazaarlink.ai/api/v1/models", "bearer", PROBE_MODELS),
    )
}


def _effective_port(parts: urllib.parse.SplitResult) -> int | None:
    if parts.port is not None:
        return parts.port
    if parts.scheme == "https":
        return 443
    if parts.scheme == "http":
        return 80
    return None


def _same_origin(url_a: str, url_b: str) -> bool:
    a = urllib.parse.urlsplit(url_a)
    b = urllib.parse.urlsplit(url_b)
    return (a.scheme.lower(), (a.hostname or "").lower(), _effective_port(a)) == (
        b.scheme.lower(),
        (b.hostname or "").lower(),
        _effective_port(b),
    )


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Не следовать cross-origin редиректам: auth-заголовки не утекают.

    urllib по умолчанию переносит Authorization/x-api-key на новый URL при
    302, включая чужой хост. Возврат None превращает cross-origin редирект в
    HTTPError (fail-closed), same-origin редиректы работают как раньше.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAME_ORIGIN_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)


def http_open(request: urllib.request.Request, timeout: int) -> Any:
    """Точка подмены в тестах; сами запросы — один вызов, без retry."""
    return _SAME_ORIGIN_OPENER.open(request, timeout=timeout)


def build_request(probe: ProviderProbe, key: str) -> urllib.request.Request:
    headers = {
        "Accept": "application/json",
        "User-Agent": "free-autonomy-harness provider-smoke",
    }
    for name, value in probe.extra_headers:
        headers[name] = value
    if probe.auth == "bearer":
        headers["Authorization"] = f"Bearer {key}"
    elif probe.auth == "x-api-key":
        headers["x-api-key"] = key
    else:
        raise ValueError(f"unsupported auth kind: {probe.auth}")
    data = None
    if probe.body is not None:
        data = probe.body.encode("utf-8")
        headers["Content-Type"] = "application/json"
    return urllib.request.Request(probe.url, data=data, headers=headers, method=probe.method)


def classify(probe: ProviderProbe, status: int | None) -> tuple[bool, str]:
    """(ok, category) по HTTP-статусу; только ожидаемые статусы — pass."""
    if status is None:
        return False, "network_error"
    if status in OK_STATUSES[probe.probe]:
        return True, "ok"
    if status in AUTH_FAILED_STATUSES:
        return False, "auth_failed"
    if status == 429:
        return False, "rate_limited"
    if status == 200:
        # Пустое тело обычно даёт 4xx; 200 на empty_body означал бы реальный
        # запуск модели/поиска — неожиданно и не считается успехом.
        return False, "unexpected_200"
    if 500 <= status <= 599:
        return False, "provider_error"
    return False, "http_error"


def extract_model_ids(raw: bytes) -> tuple[list[str], bool]:
    """Model ids из ответа OpenAI-совместимого GET models.

    Поддерживаются формы {"data":[{"id":...}]}, {"models":[...]} (строки или
    объекты с id/name) и одиночный объект с "id". Ошибка парсинга НЕ влияет
    на ok (200 уже доказал авторизацию) — только флаг model_parse_error.
    """
    if not raw:
        return [], True
    try:
        data = loads_bounded(
            raw.decode("utf-8", "replace"), max_chars=RESPONSE_READ_LIMIT
        )
    except (ValueError, UnicodeDecodeError, RecursionError):
        return [], True
    items: Any = None
    if isinstance(data, dict):
        items = data.get("data") or data.get("models")
        if items is None and data.get("id"):
            items = [data]
    if not isinstance(items, list):
        return [], True
    ids: list[str] = []
    for item in items:
        value = None
        if isinstance(item, str):
            value = item
        elif isinstance(item, dict):
            value = item.get("id") or item.get("name")
        if isinstance(value, str):
            value = value.strip()
            if value:
                ids.append(value[:MAX_ID_LEN])
        if len(ids) >= MAX_MODEL_IDS:
            break
    return ids, False


def _result_base(probe: ProviderProbe, endpoint: str | None = None) -> dict[str, Any]:
    base = {
        "provider": probe.name,
        "secret_env": probe.secret_env,
        "method": probe.method,
        "url": probe.url,
    }
    if endpoint is not None:
        # Какой консоль-эндпоинт подтвердил ключ (только для zai): domestic|global.
        base["endpoint"] = endpoint
    if probe.note:
        # Заметка оператору (например opencode free routes) — без секретов.
        base["note"] = probe.note
    return base


def _redact_model_ids(model_ids: list[str] | None, key: str) -> list[str] | None:
    """Провайдерский ответ внешний: id моделей тоже прогоняются через redact."""
    if model_ids is None:
        return None
    return [redact(str(model_id), extra_secrets=[key]) for model_id in model_ids]


def _result_shell(
    probe: ProviderProbe,
    *,
    endpoint: str | None,
    status: int | None,
    category: str,
    ok: bool,
    error: str | None,
    key: str,
    started: float,
    raw: bytes = b"",
    parse_models: bool = False,
) -> dict[str, Any]:
    if parse_models and status == 200:
        model_ids, parse_error = extract_model_ids(raw)
    else:
        model_ids, parse_error = None, False
    model_ids = _redact_model_ids(model_ids, key)
    return {
        **_result_base(probe, endpoint=endpoint),
        "status": status,
        "category": category,
        "ok": ok,
        "model_ids": model_ids,
        "model_count": (len(model_ids) if model_ids is not None else None),
        "model_parse_error": parse_error,
        "duration_ms": int(round((time.monotonic() - started) * 1000)),
        "error": redact(error, extra_secrets=[key]) if error else None,
    }


def _zai_attempt(url: str, probe: ProviderProbe, key: str, timeout: int):
    """Один GET /models против указанного консоль-эндпоинта; без retry."""
    attempt = replace(probe, url=url)
    request = build_request(attempt, key)
    try:
        with http_open(request, timeout=timeout) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            return status, resp.read(RESPONSE_READ_LIMIT), None
    except urllib.error.HTTPError as exc:
        # Тело ошибки не читаем принципиально.
        return exc.code, b"", None
    except urllib.error.URLError as exc:
        return None, b"", f"network: {getattr(exc, 'reason', exc)}"
    except OSError as exc:
        return None, b"", f"network: {exc}"


def _check_zai(
    probe: ProviderProbe,
    *,
    key: str,
    started: float,
    timeout: int,
) -> dict[str, Any]:
    """z.ai: domestic open.bigmodel.cn сначала; global api.z.ai — только при
    domestic 401/403. Максимум два GET, оба auth-only."""
    d_status, d_raw, d_err = _zai_attempt(ZAI_DOMESTIC_URL, probe, key, timeout)
    if d_err is not None:
        return _result_shell(
            probe, endpoint="domestic", status=None, category="network_error",
            ok=False, error=d_err, key=key, started=started,
        )
    if d_status == 200:
        return _result_shell(
            probe, endpoint="domestic", status=200, category="ok",
            ok=True, error=None, key=key, started=started, raw=d_raw,
            parse_models=True,
        )
    if d_status not in AUTH_FAILED_STATUSES:
        # domestic ответил не 401/403 — второй вызов не делаем.
        if d_status == 429:
            category = "rate_limited"
        elif d_status is not None and 500 <= d_status <= 599:
            category = "provider_error"
        else:
            category = "http_error"
        return _result_shell(
            probe, endpoint="domestic", status=d_status, category=category,
            ok=False, error=f"domestic HTTP {d_status}", key=key, started=started,
        )
    # domestic 401/403 — единственный случай для global-пробы.
    g_status, g_raw, g_err = _zai_attempt(ZAI_GLOBAL_URL, probe, key, timeout)
    if g_err is not None:
        # Глобальный эндпоинт недостижим — верим domestic: ключ отвергнут там.
        return _result_shell(
            probe, endpoint="global", status=None, category="auth_failed",
            ok=False, error=f"domestic {d_status}; global: {g_err}",
            key=key, started=started,
        )
    if g_status in AUTH_FAILED_STATUSES:
        return _result_shell(
            probe, endpoint="global", status=g_status, category="auth_failed",
            ok=False, error=f"auth rejected by both endpoints (domestic {d_status}, global {g_status})",
            key=key, started=started,
        )
    if g_status == 200:
        return _result_shell(
            probe, endpoint="global", status=200, category="ok",
            ok=True, error=None, key=key, started=started, raw=g_raw,
            parse_models=True,
        )
    # Любой другой global-статус — неопределенность, не успех и не auth_failed.
    return _result_shell(
        probe, endpoint="global", status=g_status, category="http_error",
        ok=False, error=f"inconclusive: domestic {d_status}, global HTTP {g_status}",
        key=key, started=started,
    )


def check_provider(
    probe: ProviderProbe,
    *,
    env: Mapping[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Одна проба. Отсутствующий секрет — fail-closed без сетевого вызова."""
    env = os.environ if env is None else env
    started = time.monotonic()
    key = (env.get(probe.secret_env) or "").strip()
    if not key:
        return {
            **_result_base(probe),
            "status": None,
            "category": "missing_secret",
            "ok": False,
            "model_ids": None,
            "model_count": None,
            "model_parse_error": False,
            "duration_ms": 0,
            "error": f"{probe.secret_env} is not set",
        }
    if probe.probe == PROBE_ZAI:
        return _check_zai(probe, key=key, started=started, timeout=timeout)
    request = build_request(probe, key)

    def result(status: int | None, category: str, ok: bool, error: str | None, raw: bytes = b"") -> dict[str, Any]:
        model_ids, parse_error = (extract_model_ids(raw) if probe.probe == PROBE_MODELS else (None, False))
        model_ids = _redact_model_ids(model_ids, key)
        return {
            **_result_base(probe),
            "status": status,
            "category": category,
            "ok": ok,
            "model_ids": model_ids,
            "model_count": (len(model_ids) if model_ids is not None else None),
            "model_parse_error": parse_error,
            "duration_ms": int(round((time.monotonic() - started) * 1000)),
            "error": redact(error, extra_secrets=[key]) if error else None,
        }

    try:
        with http_open(request, timeout=timeout) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            # Тело читаем только у models-проб; usage/empty_body — вовсе.
            raw = resp.read(RESPONSE_READ_LIMIT) if probe.probe == PROBE_MODELS else b""
    except urllib.error.HTTPError as exc:
        # Тело ошибки не читаем принципиально: статус достаточен для категории.
        ok, category = classify(probe, exc.code)
        return result(exc.code, category, ok, None if ok else f"HTTP {exc.code}")
    except urllib.error.URLError as exc:
        reason = str(getattr(exc, "reason", exc))
        return result(None, "network_error", False, f"network: {reason}")
    except OSError as exc:
        return result(None, "network_error", False, f"network: {exc}")

    ok, category = classify(probe, status)
    return result(status, category, ok, None if ok else f"HTTP {status}", raw=raw)


def parse_provider_args(chunks: list[str]) -> list[str]:
    """CSV/повторяемый --provider → упорядоченный список имён из allowlist."""
    names: list[str] = []
    for chunk in chunks:
        names.extend(part.strip() for part in chunk.split(","))
    names = [name for name in names if name]
    if not names:
        names = list(PROVIDERS)
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        action="append",
        default=[],
        help="имя из allowlist (можно CSV, опция повторяемая); пусто = все провайдеры allowlist",
    )
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS, help="HTTP-таймаут одной пробы, сек")
    parser.add_argument("--json-out", default=None, help="путь для machine-readable результата")
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    names = parse_provider_args(args.provider)
    unknown = [name for name in names if name not in PROVIDERS]
    if unknown:
        parser.error(
            f"unknown provider(s): {', '.join(unknown)}; allowed: {', '.join(PROVIDERS)}"
        )

    results = [check_provider(PROVIDERS[name], timeout=args.timeout) for name in names]
    failed = [r["provider"] for r in results if not r["ok"]]
    report = {
        "ok": not failed,
        "providers": names,
        "failed": failed,
        "results": results,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    for r in results:
        detail = f"HTTP {r['status']}" if r["status"] is not None else r["category"]
        count = f", {r['model_count']} models" if r.get("model_count") is not None else ""
        endpoint = f", endpoint={r['endpoint']}" if r.get("endpoint") else ""
        print(f"[provider-smoke] {r['provider']}: {'ok' if r['ok'] else r['category']} ({detail}{count}{endpoint})")
    if not args.json_out:
        print(text)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
