#!/usr/bin/env python3
"""Browser-driven multi-step test-user (T39).

Автономный браузерный цикл «глазами тестового пользователя»: наблюдение
(screenshot + state) -> модель выбирает следующий allowed action -> исполнитель
делает действие -> новая observation. Каждый шаг даёт артефакт: screenshot,
машинно-читаемая строка JSONL-трассы, result/error class.

Границы безопасности:
- allowlist действий: click/scroll/back/stop (+ безопасный goto/read);
- target allowlist: только URL-префиксы fain Pages (default), переопределяется
  ``--allow-prefix``; URL вне списка не открывается, fail-closed;
- неизвестное/secret/destructive действие не исполняется никогда: явная ошибка
  класса ``action`` (policy), без попытки выполнить;
- cookies/localStorage/заголовки/токены не читаются и не пишутся: API драйвера
  их не отдаёт; URL в артефактах записываются без query/fragment;
- весь текст артефактов прогоняется через ``redact()`` как в остальном
  test-user;
- GitHub не трогается вообще: никаких issue/PR/dispatch. Этот модуль только
  browser evidence; recreate/dedup остаются задачам T38/T40.

Машинная таксономия ошибок (``error.class``), не превращается в тихий skip:
- ``transport``  — сеть/HTTP-статус/таймаут провайдера (включая отсутствие
  NVIDIA_API_KEY: провайдер недостижим);
- ``model``      — ответ получен, но решение не извлекается (пусто/не JSON/
  нарушена схема решения);
- ``non_stream`` — нарушение целостности ответа: стрим закончился без
  finish_reason, битый chunk, тело не JSON;
- ``action``     — политика allowlist (fail-closed), ошибки исполнителя
  (элемент не найден, навигация, screenshot), HTTP-ошибка страницы
  (``source="page"``: статус >= 400, uncaught page error) и отсутствие
  browser runtime (``source="runtime"``).

Отсутствие browser runtime (playwright/chromium не установлены) — не ошибка
страницы: CLI пишет manifest со ``stopped_reason="skipped"``, ``skipped=true``
и причиной ``skip_reason``, печатает причину и выходит с кодом 0. Реальные
ошибки страницы (HTTP >= 400, uncaught JS error) наоборот fail-closed: шаг
``error``, сессия останавливается.

Артефакты (в ``--out-dir``, рядом с ledger/dedup/findings):
- ``test-user-browser-trace.jsonl`` — по строке на шаг;
- ``test-user-browser-manifest.json`` — итог сессии, включая ``evidence[]``
  (T40-c): по записи на реальный шаг click/scroll/back/stop со ссылками на
  строку трассы и скриншот, в форме ``dict[str, str]`` для дедупа test-user;
- ``browser-steps/step-NNN.png`` — скриншот каждого шага; в trace/manifest
  только относительный путь и размер, без URL/query и base64-данных.

Exit code: 0 — чистый stop/max_steps или явный skip без browser runtime;
2 — любая ошибка (класс в артефактах).
"""
from __future__ import annotations

import argparse
import base64
import errno
import http.client
import json
import os
import re
import stat
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from redact import redact

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def _effective_port(parts: Any) -> int | None:
    try:
        port = parts.port
    except ValueError:
        return None
    if port is not None:
        return port
    if parts.scheme == "https":
        return 443
    if parts.scheme == "http":
        return 80
    return None


def _same_origin(url_a: str, url_b: str) -> bool:
    try:
        a = urllib.parse.urlsplit(url_a)
        b = urllib.parse.urlsplit(url_b)
    except ValueError:
        return False
    return (a.scheme.lower(), (a.hostname or "").lower(), _effective_port(a)) == (
        b.scheme.lower(),
        (b.hostname or "").lower(),
        _effective_port(b),
    )


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Не следовать cross-origin редиректам: Bearer не уходит на чужой хост."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)
_STDLIB_URLOPEN = urllib.request.urlopen


def _open(request: urllib.request.Request, timeout: int):
    """HTTP-вызов провайдера: реальный путь — через same-origin opener.

    Тесты подменяют ``urllib.request.urlopen`` (мок/фейк) — уважаем подмену,
    чтобы существующие моки продолжали перехватывать вызов.
    """
    urlopen = urllib.request.urlopen
    if urlopen is not _STDLIB_URLOPEN:
        return urlopen(request, timeout=timeout)
    return _OPENER.open(request, timeout=timeout)
DEFAULT_MODEL = os.environ.get(
    "HARNESS_BROWSER_MODEL",
    os.environ.get("HARNESS_TEST_USER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
)
# Текущий живой URL проекта fain (core/targets/fain.yml). Исторические/renamed
# URL в allowlist не попадают: расхождение по ссылке допустимо только для
# текущего URL.
DEFAULT_ALLOWED_PREFIXES = ("https://free-autonomy-harness.github.io/fain/",)

ALLOWED_ACTIONS = ("click", "scroll", "back", "stop", "goto")
ERROR_CLASSES = ("transport", "model", "non_stream", "action")
DEFAULT_MAX_STEPS = 8
DEFAULT_STEP_SCROLL = 600
MAX_DECISION_TOKENS = 1024
MAX_RESPONSE_BYTES = 1_000_000
MAX_STREAM_LINE_BYTES = 64_000  # одна SSE-строка: решение модели много меньше
# Задание схемы и кандидаты out_dir (task.txt/issue.json) пишет недоверенный
# контейнер/issue: чтение с лимитом и без разыменования симлинков.
# MAX_TASK_BYTES = 65536 — как review_fix_run.MAX_TASK_BYTES/task_spec.MAX_SPEC_BYTES;
# MAX_OUT_TASK_BYTES = 1 MiB — как MAX_JSON_BYTES/MAX_META_BYTES (gitleaks_scan).
MAX_TASK_BYTES = 65536
MAX_OUT_TASK_BYTES = 1024 * 1024


def _env_number(names: tuple[str, ...], default: float, *, low: float, high: float) -> float:
    """Первое валидное env-значение из names, с clamp в [low, high].

    Канон scripts/test_user.py (_env_number): пустое/мусорное значение
    игнорируется, диапазон ограничен именованными границами.
    """
    for name in names:
        raw = (os.environ.get(name) or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        return max(low, min(high, value))
    return default


# Transient-ответы провайдера (канон scripts/test_user.py RETRYABLE_HTTP_STATUS
# + status >= 500): 429 rate limit/free-limit и 5xx. Владелец: «429/free-limit
# → одна явная замена/повтор, без плотного retry-loop» — по умолчанию 2
# попытки (первичный вызов + один явный повтор), не больше 5 даже через env.
RETRYABLE_HTTP_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
BROWSER_RETRY_ATTEMPTS = int(_env_number(
    ("HARNESS_TEST_USER_BROWSER_RETRY_ATTEMPTS", "HARNESS_TEST_USER_RETRY_ATTEMPTS"),
    2, low=1, high=5,
))
# Пауза перед повтором: экспонента от базы (2s, 4s, ...) с потолком 10s и
# учётом Retry-After (секунды, ограничен сверху тем же потолком) — канон
# BACKOFF_BASE_SECONDS/BACKOFF_CAP_SECONDS в scripts/test_user.py.
BROWSER_RETRY_BACKOFF_SECONDS = _env_number(
    ("HARNESS_TEST_USER_BROWSER_RETRY_BACKOFF_SECONDS",
     "HARNESS_TEST_USER_RETRY_BACKOFF_SECONDS"),
    2.0, low=0.0, high=60.0,
)
BROWSER_RETRY_BACKOFF_CAP_SECONDS = _env_number(
    ("HARNESS_TEST_USER_BROWSER_RETRY_BACKOFF_CAP_SECONDS",
     "HARNESS_TEST_USER_RETRY_BACKOFF_CAP_SECONDS"),
    10.0, low=0.0, high=120.0,
)
# Предел подряд идущих policy-отказов модели (goto вне allowlist, запрещённое
# действие/селектор): шаг фиксируется в трассе как result=error, сессия идёт
# дальше с отказом в observation; после стольких подряд — мягкая остановка
# (stopped_reason="policy_stop", ok=True, findings/evidence сохранены).
# Env-override — паттерн BROWSER_RETRY_ATTEMPTS (HARNESS_TEST_USER_BROWSER_*).
MAX_CONSECUTIVE_POLICY_ERRORS = int(_env_number(
    ("HARNESS_TEST_USER_BROWSER_MAX_CONSECUTIVE_POLICY_ERRORS",
     "HARNESS_TEST_USER_MAX_CONSECUTIVE_POLICY_ERRORS"),
    3, low=1, high=8,
))


def _read_bounded_bytes(path: Path, limit: int, *, what: str) -> bytes:
    """Прочитать обычный файл без симлинка и не больше ``limit`` байт.

    Эталон — gitleaks_scan._read_regular_bytes: O_NOFOLLOW на открытии +
    S_ISREG по fstat (симлинк/каталог/FIFO → OSError), st_size > limit или
    рост после fstat → OSError(errno.EFBIG). Вызывающий ловит OSError своим
    прежним путём.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {what}")
        if st.st_size > limit:
            raise OSError(errno.EFBIG, f"file is {st.st_size} bytes; limit is {limit}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, limit + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise OSError(errno.EFBIG, f"file exceeds {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)
MAX_SCREENSHOT_DATA_URL = 3_500_000  # как в test_user: тяжёлое не прикрепляем
MAX_TEXT_CAPTURE = 1500
MAX_ELEMENTS = 30
MAX_PAGE_EVENTS = 5  # uncaught page errors / dialogs на шаг: обрезаем, не копим
NAV_SETTLE_TIMEOUT_MS = 2000  # best-effort networkidle после навигации
SELECTOR_MAX_LEN = 300
# Маркеры «браузера нет» в тексте launch-ошибки Playwright: это skip-причина,
# а не сбой страницы. Остальные launch-ошибки остаются action/fail-closed.
MISSING_BROWSER_MARKERS = (
    "executable doesn't exist",
    "playwright install",
    "browser is not installed",
)
TRACE_NAME = "test-user-browser-trace.jsonl"
MANIFEST_NAME = "test-user-browser-manifest.json"
STEPS_DIR = "browser-steps"
ISSUE_CREATION_NOTE = "none (browser evidence only; recreate/dedup owned by T38/T40)"
# T40-c: evidence[] is filled only by real user-facing steps. The start goto is
# session bootstrap, not a witness of what the user saw.
EVIDENCE_CHECKED_VIA = "browser"
EVIDENCE_ACTIONS = ("click", "scroll", "back", "stop")

# Подсказки credential/destructive в селекторах/целях: даже поверх закрытого
# allowlist действий (нет type/submit/fill) блокируем явные намёки.
BLOCKED_TARGET_RE = re.compile(
    r"password|passwd|пароль|логин|login|sign[- ]?in|sign[- ]?up|регистрац"
    r"|card|cvv|payment|checkout|оплат|token|secret|api[-_ ]?key|credential"
    r"|delete|удалить|logout|выйти",
    re.I,
)


class BrowserUserError(Exception):
    """Машинно-классифицированная ошибка шага/сессии test-user-browser."""

    def __init__(
        self,
        error_class: str,
        message: str,
        *,
        source: str = "executor",
        terminal: bool = False,
    ) -> None:
        if error_class not in ERROR_CLASSES:
            raise ValueError(f"unknown error class: {error_class!r}")
        super().__init__(message)
        self.error_class = error_class
        self.source = source
        self.message = message
        # terminal=True — ошибку нельзя продолжать мягко (например, браузер
        # уже оказался вне allowlist после навигации/редиректа): сессия
        # останавливается как раньше.
        self.terminal = terminal

    def to_dict(self) -> dict[str, str]:
        return {
            "class": self.error_class,
            "source": self.source,
            "message": scrub(str(self.message))[:400],
        }


class BrowserUnavailable(BrowserUserError):
    """Browser runtime отсутствует (playwright/chromium не установлены).

    Не ошибка страницы и не повод красить прогон: CLI превращает это в явный
    skip с причиной. Остаётся BrowserUserError (класс ``action``), чтобы
    артефакт ошибки был машинно-читаемым там, где skip не поддерживается.
    """

    def __init__(self, message: str) -> None:
        super().__init__("action", message, source="runtime")


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# Значения секретов в тексте артефактов: env-redact() дополняется паттернами на
# типовые носители (API-ключи, Authorization, token=/secret=…). Ложные
# срабатывания на странице-свидетельстве допустимы: пере-краска безопаснее утечки.
SECRET_LIKE_RE = re.compile(
    r"(?:nvapi-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{8,}"
    r"|gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{8,}"
    r"|[Aa]uthorization\s*[:=]?\s*[A-Za-z0-9._-]{8,}"
    r"|[Bb]earer\s+[A-Za-z0-9._-]{8,}"
    r"|(?i:api[-_]?key|token|secret|password|passwd|пароль)\s*[:=]"
    r"\s*[\"']?[A-Za-z0-9._-]{8,})"
)


# Userinfo маскируется для ЛЮБОЙ схемы (https, ftp, ws, custom+v1, …) и для
# scheme-relative authority (//user:pass@host): пароль в тексте артефакта не
# должен зависеть от того, распознан ли URL как http(s) и есть ли у него схема.
URL_USERINFO_RE = re.compile(r"((?:[a-z][a-z0-9+.-]*:)?//)([^/\s@]+)@", re.I)


def scrub(text: str) -> str:
    """redact() по env-значениям + паттерны токенов и URL userinfo в тексте."""
    cleaned = URL_USERINFO_RE.sub(r"\1***@", redact(text))
    return SECRET_LIKE_RE.sub("***", cleaned)


def _remove_dot_segments(path: str) -> str:
    """RFC 3986 §5.2.4 remove_dot_segments для нормализации URL-пути."""
    buf = path
    out: list[str] = []
    while buf:
        if buf.startswith("../"):
            buf = buf[3:]
        elif buf.startswith("./"):
            buf = buf[2:]
        elif buf.startswith("/./"):
            buf = "/" + buf[3:]
        elif buf == "/.":
            buf = "/"
        elif buf.startswith("/../"):
            buf = "/" + buf[4:]
            if out:
                out.pop()
        elif buf == "/..":
            buf = "/"
            if out:
                out.pop()
        elif buf in (".", ".."):
            buf = ""
        else:
            if buf.startswith("/"):
                next_slash = buf.find("/", 1)
            else:
                next_slash = buf.find("/")
            if next_slash == -1:
                out.append(buf)
                buf = ""
            else:
                out.append(buf[:next_slash])
                buf = buf[next_slash:]
    return "".join(out)


def _strip_userinfo(netloc: str) -> str:
    return netloc.rsplit("@", 1)[-1] if "@" in netloc else netloc


def _normalize_path(path: str) -> str:
    """Путь перед remove_dot_segments: backslash и %2e/%5c как разделители/dot.

    Браузер резолвит ``/fain/%2e%2e/admin`` и ``/fain/..\\admin`` в ``/admin``;
    без этой нормализации allowlist видел бы их как путь под ``/fain/``.
    """
    decoded = path.replace("\\", "/")
    decoded = re.sub(r"%2e", ".", decoded, flags=re.I)
    decoded = re.sub(r"%5c", "/", decoded, flags=re.I)
    return _remove_dot_segments(decoded)


def canonicalize_url(url: str) -> str:
    """Канонизировать http(s)-URL: убрать userinfo и dot-segments (`.`/`..`)."""
    raw = str(url or "")
    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        raise BrowserUserError(
            "action",
            f"invalid URL ({exc}): {_safe_url_head(raw)}",
            source="page",
        ) from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return raw
    netloc = _strip_userinfo(parts.netloc)
    norm_path = _normalize_path(parts.path)
    return urlunsplit((scheme, netloc, norm_path, parts.query, parts.fragment))


def normalize_prefix(prefix: str) -> str:
    """Префикс allowlist: https-URL с завершающим «/» (иначе /fainX совпадёт)."""
    prefix = prefix.strip()
    if not prefix.startswith("https://"):
        raise BrowserUserError(
            "action", f"allowlist prefix must be an https URL: {prefix!r}", source="policy"
        )
    canon = record_url(prefix)
    return canon if canon.endswith("/") else canon + "/"


_AUTHORITY_HEAD_RE = re.compile(r"^([a-z][a-z0-9+.-]*:)?//([^/?#\s]*)", re.I)


def _safe_url_head(raw: str) -> str:
    """Безопасный остаток URL, когда urlsplit отверг authority (битый IPv6).

    Возвращает только схему и host (userinfo/порт/битые скобки отброшены),
    иначе ``<redacted-url>``: сырой ввод с креденчелами в артефакты не попадает.
    """
    match = _AUTHORITY_HEAD_RE.match(raw)
    if not match:
        return "<redacted-url>"
    scheme = (match.group(1) or "").lower()
    authority = _strip_userinfo(match.group(2))
    if authority.startswith("["):
        host = authority.split("]", 1)[0] + "]"
    else:
        host = authority.split(":", 1)[0]
    host = re.sub(r"[^A-Za-z0-9._:\[\]-]", "", host)
    if not host.strip("[]:"):
        return "<redacted-url>"
    return f"{scheme}//{host}"


def record_url(url: str) -> str:
    """URL для артефактов: scheme://host/path без userinfo, dot-segments и query/fragment.

    Query (…?token=…) и userinfo (user:pass@) в артефакты не попадают никогда;
    scheme-relative authority (``//user:pass@host/path``) обрабатывается так же.
    Битая authority (например незакрытая IPv6-скобка) не роняет запись артефакта:
    возвращается только схема+host best effort или ``<redacted-url>``.
    """
    raw = str(url or "")
    try:
        parts = urlsplit(raw)
    except ValueError:
        return _safe_url_head(raw)
    scheme = parts.scheme.lower()
    if scheme in ("http", "https") or (scheme and parts.netloc):
        netloc = _strip_userinfo(parts.netloc)
        norm_path = _normalize_path(parts.path)
        return f"{scheme}://{netloc}{norm_path}"
    if not scheme and parts.netloc:
        # scheme-relative: //user:pass@host/path?query -> //host/path
        netloc = _strip_userinfo(parts.netloc)
        norm_path = _normalize_path(parts.path)
        return f"//{netloc}{norm_path}"
    return raw


def url_allowed(url: str, prefixes: Sequence[str]) -> bool:
    low = record_url(url).lower()
    return bool(low) and any(low.startswith(p.lower()) for p in prefixes)


def redact_obj(obj: Any) -> Any:
    """Рекурсивный scrub строк в структуре артефакта."""
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, dict):
        return {str(k): redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Browser abstraction: тестируется без реального Chrome (моки в тестах),
# production-адаптер — Playwright, fail-closed без runtime.
# ---------------------------------------------------------------------------


class BrowserDriver:
    """Минимальная абстракция браузера.

    Реализации возвращают state-наблюдение (url/title/scroll/elements/digest)
    и НЕ дают доступа к cookies/localStorage/заголовкам: секреты не читаются
    в принципе. Все методы могут бросить только BrowserUserError.
    """

    def goto(self, url: str) -> dict[str, Any]:  # pragma: no cover - интерфейс
        raise NotImplementedError

    def click(self, selector: str) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def scroll(self, amount: int) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def back(self) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def pending_events(self) -> tuple[list[str], list[str]]:
        """Незаписанные page errors/dialogs; проверяются перед stop.

        Дефолт пустой: драйвер без событийной модели ничего не теряет.
        """
        return [], []

    def screenshot_png(self) -> bytes:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover
        raise NotImplementedError


class PlaywrightDriver(BrowserDriver):
    """Production-адаптер: headless Chromium через playwright (sync API).

    Playwright уже ставится в workflow test-user; отдельных зависимостей модуль
    не добавляет. Нет runtime (playwright/chromium не установлены) —
    ``BrowserUnavailable``: CLI превращает это в явный skip с причиной. Прочие
    launch-сбои и ошибки шага остаются fail-closed ``BrowserUserError`` класса
    action, без частичных действий.
    """

    def __init__(self, *, headless: bool = True, timeout_s: float = 30.0) -> None:
        self._timeout_s = timeout_s
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._nav_responses: list[dict[str, Any]] = []
        self._page_errors: list[str] = []
        self._dialogs: list[str] = []
        self._start(headless)

    @staticmethod
    def _import_sync_api() -> Any:
        from playwright.sync_api import sync_playwright  # тяжёлое — только здесь

        return sync_playwright

    def _start(self, headless: bool) -> None:
        try:
            sync_playwright = self._import_sync_api()
        except ImportError as exc:
            raise BrowserUnavailable(
                f"browser runtime unavailable: playwright is not installed ({exc})"
            ) from exc
        try:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(headless=headless)
            self._page = self._browser.new_page()
            self._page.set_default_timeout(int(self._timeout_s * 1000))
            self._install_observers()
        except Exception as exc:  # noqa: BLE001 — любой launch-сбой = fail-closed
            self.close()
            message = str(exc)
            if any(marker in message.lower() for marker in MISSING_BROWSER_MARKERS):
                raise BrowserUnavailable(
                    "browser runtime unavailable: chromium is not installed "
                    f"({message[:300]})"
                ) from exc
            raise BrowserUserError("action", f"browser launch failed: {message}") from exc

    def _state(self) -> dict[str, Any]:
        page = self._page
        try:
            page_url = record_url(page.url)
            title = str(page.title() or "")[:200]
            scroll_y = int(page.evaluate("window.scrollY || 0"))
            scroll_max = int(
                page.evaluate(
                    "Math.max(0, document.documentElement.scrollHeight - window.innerHeight)"
                )
            )
            elements = page.eval_on_selector_all(
                "a[href], button",
                "els => els.slice(0, %d).map(el => ({"
                " tag: el.tagName.toLowerCase(),"
                " text: (el.innerText || el.value || '').trim().slice(0, 80),"
                " href: el.getAttribute('href') || ''"
                "}))" % MAX_ELEMENTS,
            )
            digest = str(
                page.evaluate(
                    "(document.body ? document.body.innerText : '').slice(0, %d)"
                    % MAX_TEXT_CAPTURE
                )
            )
        except Exception as exc:  # noqa: BLE001
            raise BrowserUserError("action", f"state read failed: {exc}") from exc
        page_errors, dialogs = self._take_page_events()
        if page_errors:
            # Реальная ошибка страницы (uncaught JS) — fail-closed, не тихий ok.
            raise BrowserUserError(
                "action", f"page error: {'; '.join(page_errors)}", source="page"
            )
        nav_error = self._take_nav_error()
        if nav_error is not None:
            # document-ответ (JS/meta redirect) мог прийти во время settle:
            # проверяем ПОСЛЕ ожидания, иначе шаг вернёт «успешную» observation.
            raise nav_error
        return {
            "url": page_url,
            "title": title,
            "scroll_y": scroll_y,
            "scroll_max_y": scroll_max,
            "elements": [
                {
                    "tag": str(e.get("tag") or "")[:10],
                    "text": str(e.get("text") or "")[:80],
                    "href": str(e.get("href") or "")[:200],
                }
                for e in (elements or [])
            ],
            "digest": digest[:MAX_TEXT_CAPTURE],
            "dialogs": dialogs,
        }

    def goto(self, url: str) -> dict[str, Any]:
        self._nav_responses = []
        try:
            response = self._page.goto(
                url, timeout=int(self._timeout_s * 1000), wait_until="domcontentloaded"
            )
        except Exception as exc:  # noqa: BLE001
            raise BrowserUserError("action", f"goto failed: {exc}") from exc
        self._nav_responses = []  # статус навигации уже известен из response
        status = getattr(response, "status", None) if response is not None else None
        if isinstance(status, int) and status >= 400:
            # Playwright не бросает на HTTP-ошибке: 404/500 — реальная ошибка
            # страницы, а не успешная observation.
            raise BrowserUserError(
                "action", f"goto HTTP {status}: {record_url(url)}", source="page"
            )
        self._settle()
        return self._state()

    def click(self, selector: str) -> dict[str, Any]:
        self._nav_responses = []
        try:
            self._page.locator(selector).click(timeout=int(self._timeout_s * 1000))
            try:
                self._page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:  # noqa: BLE001 — клик состоялся, загрузка может длиться
                pass
        except Exception as exc:  # noqa: BLE001
            raise BrowserUserError("action", f"click failed: {exc}") from exc
        self._settle()
        return self._state()

    def scroll(self, amount: int) -> dict[str, Any]:
        try:
            self._page.evaluate(f"window.scrollBy(0, {int(amount)})")
            self._page.wait_for_timeout(300)
        except Exception as exc:  # noqa: BLE001
            raise BrowserUserError("action", f"scroll failed: {exc}") from exc
        return self._state()

    def back(self) -> dict[str, Any]:
        self._nav_responses = []
        try:
            response = self._page.go_back(timeout=int(self._timeout_s * 1000))
            try:
                self._page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            raise BrowserUserError("action", f"back failed: {exc}") from exc
        self._nav_responses = []
        status = getattr(response, "status", None) if response is not None else None
        if isinstance(status, int) and status >= 400:
            raise BrowserUserError("action", f"back HTTP {status}", source="page")
        self._settle()
        return self._state()

    def _install_observers(self) -> None:
        """Слушатели страницы: навигационные статусы, page errors, dialogs.

        Наблюдатели не должны ломать запуск: любая их ошибка гасится, шаг
        остаётся рабочим (fail-closed на сами действия, не на телеметрию).
        """
        page = self._page
        try:
            page.on("response", self._on_response)
            page.on("pageerror", self._on_page_error)
            page.on("dialog", self._on_dialog)
        except Exception:  # noqa: BLE001
            pass

    def _on_response(self, response: Any) -> None:
        try:
            request = getattr(response, "request", None)
            if getattr(request, "resource_type", "") != "document":
                return
            frame = getattr(response, "frame", None)
            main_frame = getattr(self._page, "main_frame", None)
            if frame is not None and main_frame is not None and frame != main_frame:
                return
            self._nav_responses.append(
                {
                    "url": record_url(str(getattr(response, "url", "") or "")),
                    "status": int(getattr(response, "status", 0) or 0),
                }
            )
        except Exception:  # noqa: BLE001
            return

    def _on_page_error(self, exc: Any) -> None:
        self._page_errors.append(str(exc)[:300])

    def _on_dialog(self, dialog: Any) -> None:
        # alert/confirm блокирует страницу до ответа: всегда закрываем, иначе
        # следующий шаг повиснет на таймауте.
        try:
            self._dialogs.append(str(getattr(dialog, "message", "") or "")[:200])
            dialog.dismiss()
        except Exception:  # noqa: BLE001
            pass

    def _take_page_events(self) -> tuple[list[str], list[str]]:
        errors, self._page_errors = self._page_errors[:MAX_PAGE_EVENTS], []
        dialogs, self._dialogs = self._dialogs[:MAX_PAGE_EVENTS], []
        return errors, dialogs

    def pending_events(self) -> tuple[list[str], list[str]]:
        return self._take_page_events()

    def _take_nav_error(self) -> BrowserUserError | None:
        responses, self._nav_responses = self._nav_responses, []
        for item in responses:
            if item["status"] >= 400:
                return BrowserUserError(
                    "action",
                    f"page HTTP {item['status']}: {item['url']}",
                    source="page",
                )
        return None

    def _settle(self) -> None:
        """Best-effort дождаться сети после навигации; таймаут — не ошибка шага."""
        try:
            self._page.wait_for_load_state("networkidle", timeout=NAV_SETTLE_TIMEOUT_MS)
        except Exception:  # noqa: BLE001
            pass

    def screenshot_png(self) -> bytes:
        try:
            return self._page.screenshot()
        except Exception as exc:  # noqa: BLE001
            raise BrowserUserError("action", f"screenshot failed: {exc}") from exc

    def close(self) -> None:
        try:
            if self._browser is not None:
                self._browser.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception:  # noqa: BLE001
            pass
        self._page = None


# ---------------------------------------------------------------------------
# Модель-мозг: observation -> решение (allowed action).
# ---------------------------------------------------------------------------


def _public_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """Наблюдение для артефактов: без digest-простыни, URL без query."""
    elements = []
    for e in (obs.get("elements") or [])[:MAX_ELEMENTS]:
        href = str(e.get("href") or "")
        elements.append(
            {
                "tag": str(e.get("tag") or "")[:10],
                "text": str(e.get("text") or "")[:80],
                "href": record_url(href) if href.startswith("http") else "",
            }
        )
    return {
        "url": record_url(str(obs.get("url") or "")),
        "title": str(obs.get("title") or "")[:200],
        "scroll_y": obs.get("scroll_y"),
        "scroll_max_y": obs.get("scroll_max_y"),
        "elements": elements,
        "digest_head": str(obs.get("digest") or "")[:400],
        "page_errors": [
            str(e)[:300] for e in (obs.get("page_errors") or [])
        ][:MAX_PAGE_EVENTS],
        "dialogs": [str(d)[:200] for d in (obs.get("dialogs") or [])][
            :MAX_PAGE_EVENTS
        ],
    }


# Варианты промпта сеанса: default — прежний одиночный сеанс (байт-в-байт);
# explore/goal/verify — роли схемы A/B/C (Harness², test_user_scheme.py).
PROMPT_STRATEGIES = ("default", "explore", "goal", "verify")


def decision_prompt(
    obs: dict[str, Any],
    prefixes: Sequence[str],
    *,
    strategy: str = "default",
    task_text: str | None = None,
    context: str = "",
) -> str:
    if strategy not in PROMPT_STRATEGIES:
        raise BrowserUserError("action", f"unknown prompt strategy {strategy!r}", source="policy")
    pub = _public_obs(obs)
    element_lines = "\n".join(
        f"- {e['tag']}: {e['text']!r}" + (f" -> {e['href']}" if e["href"] else "")
        for e in pub["elements"]
    ) or "(интерактивных элементов не видно)"
    base = (
        "Ты — тестовый пользователь статического сайта (только чтение, "
        "инспекция качества глазами пользователя).\n"
        "Ты видишь текущее состояние страницы (state) и скриншот.\n\n"
        f"URL: {pub['url']}\n"
        f"Title: {pub['title']}\n"
        f"Scroll: {pub['scroll_y']}/{pub['scroll_max_y']}\n"
        f"Элементы:\n{element_lines}\n\n"
        f"Видимый текст (фрагмент):\n{str(obs.get('digest') or '')[:1200]}\n\n"
    )
    variant = ""
    if strategy == "explore":
        # A («голый»): задание НЕ даётся — свободное осмысленное исследование.
        variant = (
            "Режим: свободное исследование без знания задания. "
            "Осмысленно тыкай, листай, переходи по ссылкам, чтобы понять, "
            "что это за сайт, что работает, что сломано или непонятно. "
            "В reason кратко отмечай, что понятно/сломано/неудобно.\n\n"
        )
    elif strategy == "goal":
        # B («знает задание»): целенаправленные действия к цели из задания.
        variant = (
            "Начальное задание пользователя (цель):\n"
            f"{str(task_text or '').strip()}\n\n"
            "Режим: иди к цели задания осмысленными действиями; в reason "
            "отмечай, что получается/сломано/непонятно.\n\n"
        )
    elif strategy == "verify":
        # C (ассемблер): проверяет спорные места A и B собственными действиями.
        variant = (
            "Начальное задание пользователя (цель):\n"
            f"{str(task_text or '').strip()}\n\n"
            "Режим: проверка спорных мест кандидатов A и B. Кликни/пролистай "
            "сами спорные места, подтверди или опровергни наблюдения; "
            "в reason фиксируй, что подтверждено, а что нет.\n\n"
            "Наблюдения кандидатов (для проверки, не принимай на веру):\n"
            f"{str(context or '').strip()}\n\n"
        )
    rejection = str(obs.get("policy_rejection") or "").strip()
    rejection_block = ""
    if rejection:
        rejection_block = (
            "Предыдущее действие ОТКЛОНЕНО политикой безопасности: "
            f"{rejection[:300]}\n"
            "Оно не выполнено. Выбери другое безопасное действие строго из "
            "разрешённого списка; не повторяй запрещённую цель.\n\n"
        )
    return (
        base
        + variant
        + rejection_block
        + "Выбери ОДНО следующее действие и верни ТОЛЬКО JSON-объект без markdown:\n"
        '{"action": "click|scroll|back|stop|goto", '
        '"target": "...", "reason": "краткое обоснование без секретов"}\n'
        "- click: target = селектор элемента из списка выше (CSS или text=...);\n"
        "- scroll: target = число пикселей (например 600) или пусто;\n"
        "- back: назад по истории браузера;\n"
        "- stop: завершить осмотр (цель достигнута или безопасных действий нет);\n"
        "- goto: target = URL, начинающийся строго с одного из разрешённых "
        f"префиксов: {', '.join(prefixes)}.\n"
        "Запрещено: логины, пароли, платёжные формы, любые секреты, действия "
        "вне списка. Если безопасных действий нет — верни stop."
    )


def extract_decision_json(text: str) -> dict[str, Any]:
    """Первый JSON-объект из ответа модели (терпит ```json-фенсы и прозу)."""
    if not text or not text.strip():
        raise BrowserUserError("model", "empty decision content", source="provider")
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise BrowserUserError(
        "model", f"decision is not valid JSON: {text[:200]!r}", source="provider"
    )


def parse_decision(text: str) -> dict[str, str]:
    """Сырой ответ модели -> нормализованное решение; fail-closed на схеме."""
    obj = extract_decision_json(text)
    action = str(obj.get("action") or "").strip().lower()
    target = str(obj.get("target") or "").strip()
    reason = str(obj.get("reason") or "").strip()
    if not action:
        raise BrowserUserError("model", "decision missing 'action'", source="provider")
    if action not in ALLOWED_ACTIONS:
        # fail-closed: неизвестное/небезопасное действие не исполняется никогда
        raise BrowserUserError(
            "action",
            f"disallowed action {action!r} (allowed: {', '.join(ALLOWED_ACTIONS)})",
            source="policy",
        )
    if action in ("click", "goto") and not target:
        raise BrowserUserError(
            "model", f"action {action!r} requires a target", source="provider"
        )
    if action == "click" and len(target) > SELECTOR_MAX_LEN:
        raise BrowserUserError(
            "model", f"click target too long ({len(target)} chars)", source="provider"
        )
    if action == "scroll" and target:
        digits = target.lstrip("-")
        if not digits.isdigit() or abs(int(target)) > 20000:
            raise BrowserUserError(
                "model",
                f"scroll target must be integer pixels, got {target[:50]!r}",
                source="provider",
            )
    return {"action": action, "target": target, "reason": reason}


class DecisionModel:
    """Модель-мозг цикла: по observation возвращает сырой ответ с решением."""

    def __init__(
        self,
        *,
        prompt_strategy: str = "default",
        task_text: str | None = None,
        context: str = "",
    ) -> None:
        if prompt_strategy not in PROMPT_STRATEGIES:
            raise BrowserUserError(
                "action",
                f"unknown prompt strategy {prompt_strategy!r} (allowed: {', '.join(PROMPT_STRATEGIES)})",
                source="policy",
            )
        self.prompt_strategy = prompt_strategy
        self.task_text = task_text
        self.context = context

    def decide(self, observation: dict[str, Any], screenshot_png: bytes | None) -> str:
        raise NotImplementedError  # pragma: no cover - интерфейс

    def finalize(self, prompt: str) -> str:
        """Текстовый вызов модели (итог ассемблера C); только для схемы."""
        raise NotImplementedError  # pragma: no cover - интерфейс


def _sleep(seconds: float) -> None:
    """Пауза перед повтором; тесты патчат эту обёртку (реальных sleep нет)."""
    time.sleep(seconds)


def _close_http_error(exc: urllib.error.HTTPError) -> None:
    """Закрыть file-like HTTPError; guard для моков без close().

    Python 3.x HTTPError — file-like с close() (URLError→OSError→addinfourl);
    альтернативные/мокнутые HTTPError могут не иметь close() или бросать в
    нём — это не должно маскировать транспортную ошибку.
    """
    close = getattr(exc, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 — close() не должен маскировать ошибку
            pass


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Retry-After (секунды) из 429/503; HTTP-date не поддерживается.

    Канон scripts/test_user.py _retry_after_seconds: отрицательное → 0,
    нечисловое/отсутствующее → None (тогда работает только экспонента).
    """
    if not isinstance(exc, urllib.error.HTTPError) or exc.headers is None:
        return None
    try:
        raw = exc.headers.get("Retry-After")
    except AttributeError:
        return None
    if not raw:
        return None
    try:
        return max(0.0, float(str(raw).strip()))
    except ValueError:
        return None


def _retry_delay(
    attempt: int,
    retry_after: float | None,
    *,
    base: float | None = None,
    cap: float | None = None,
) -> float:
    """min(cap, max(экспонента, Retry-After)) — канон _backoff_delay test_user.py."""
    base_seconds = BROWSER_RETRY_BACKOFF_SECONDS if base is None else base
    cap_seconds = BROWSER_RETRY_BACKOFF_CAP_SECONDS if cap is None else cap
    exponential = base_seconds * (2 ** max(0, attempt - 1))
    wanted = exponential if retry_after is None else max(exponential, retry_after)
    return max(0.0, min(cap_seconds, wanted))


class NvidiaDecisionModel(DecisionModel):
    """Провайдер NVIDIA (тот же endpoint, что и ревью test-user).

    Ошибки машинно различаются: сеть/HTTP/таймаут -> transport; пустой/не-JSON
    ответ или нарушение схемы -> model; стрим без finish_reason/битый chunk ->
    non_stream.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        timeout: int = 120,
        stream: bool = True,
        allowed_prefixes: Sequence[str] = DEFAULT_ALLOWED_PREFIXES,
        prompt_strategy: str = "default",
        task_text: str | None = None,
        context: str = "",
        retry_attempts: int | None = None,
        retry_backoff_seconds: float | None = None,
        retry_backoff_cap_seconds: float | None = None,
    ) -> None:
        if not api_key:
            raise BrowserUserError(
                "transport", "provider unavailable: NVIDIA_API_KEY is not set",
                source="provider",
            )
        super().__init__(
            prompt_strategy=prompt_strategy, task_text=task_text, context=context
        )
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.stream = stream
        self.prefixes = [normalize_prefix(p) for p in allowed_prefixes]
        self._vision = ".vl" in model.lower() or "vl-" in model.lower()
        # Параметры retry можно переопределить в конструкторе (тесты/схема);
        # None → модульные константы/env-дефолты.
        self.retry_attempts = (
            int(retry_attempts) if retry_attempts is not None else None
        )
        self.retry_backoff_seconds = retry_backoff_seconds
        self.retry_backoff_cap_seconds = retry_backoff_cap_seconds

    def _payload(self, content: Any, *, max_tokens: int) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "stream": self.stream,
        }

    def _request_once(self, payload: dict[str, Any]) -> str:
        """Один HTTP-вызов провайдера с машинной классификацией ошибок.

        Транспортные исключения (HTTPError/URLError/TimeoutError/OSError)
        пробрасываются наверх в ``_request``: там ограниченный retry для
        transient-ошибок и fail-closed конвертация в BrowserUserError.
        """
        req = urllib.request.Request(
            NVIDIA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "harness-test-user-browser/1.0",
            },
            method="POST",
        )
        try:
            with _open(req, timeout=self.timeout) as resp:
                if self.stream:
                    return self._read_stream(resp)
                return self._read_full(resp)
        except BrowserUserError:
            raise
        except http.client.IncompleteRead as exc:
            raise BrowserUserError(
                "non_stream",
                f"incomplete provider response (IncompleteRead): {exc}",
                source="provider",
            ) from exc
        except (AttributeError, TypeError, KeyError, IndexError) as exc:
            raise BrowserUserError(
                "model",
                f"malformed provider payload ({type(exc).__name__}): {exc}",
                source="provider",
            ) from exc
        # Транспортные исключения (HTTPError/URLError/TimeoutError/OSError)
        # не перехватываем здесь: их классифицирует и ретраит _request.
        except json.JSONDecodeError as exc:
            raise BrowserUserError(
                "non_stream", f"provider response is not JSON: {exc}", source="provider"
            ) from exc
        except (ValueError, RecursionError) as exc:
            # Огромный int (>4300 цифр) или глубокая вложенность из json.loads:
            # сырой ValueError/RecursionError не должен выходить наружу.
            raise BrowserUserError(
                "non_stream",
                f"provider response is not bounded JSON ({type(exc).__name__})",
                source="provider",
            ) from exc

    def _wait_before_retry(
        self, attempt: int, attempts: int, retry_after: float | None, label: str
    ) -> None:
        """Пауза перед повтором; в лог — только статус/класс, без reason/ключа."""
        delay = _retry_delay(
            attempt,
            retry_after,
            base=self.retry_backoff_seconds,
            cap=self.retry_backoff_cap_seconds,
        )
        print(
            f"[test-user-browser] provider retry {attempt}/{attempts} "
            f"in {delay:.1f}s ({label})",
            file=sys.stderr,
        )
        if delay > 0:
            _sleep(delay)

    def _request(self, payload: dict[str, Any]) -> str:
        """HTTP-вызов провайдера: ограниченный retry + классификация ошибок.

        Канон scripts/test_user.py (RETRYABLE_HTTP_STATUS / Retry-After /
        _backoff_delay): transient HTTP 429/5xx и таймаут/сетевые сбои
        повторяем не больше BROWSER_RETRY_ATTEMPTS раз с паузой (Retry-After
        уважаем, но режем потолком). После исчерпания попыток — та же
        BrowserUserError("transport", ...), машинный класс сохраняется
        (fail-closed). Не-transient ошибки (4xx кроме retryable, non_stream,
        model) не повторяются.
        """
        attempts = max(
            1, int(
                BROWSER_RETRY_ATTEMPTS
                if self.retry_attempts is None
                else self.retry_attempts
            )
        )
        for attempt in range(1, attempts + 1):
            try:
                return self._request_once(payload)
            except BrowserUserError:
                raise
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                reason = str(exc.reason)[:200]
                retry_after = _retry_after_seconds(exc)
                _close_http_error(exc)
                retryable = status in RETRYABLE_HTTP_STATUS or status >= 500
                if not retryable or attempt >= attempts:
                    raise BrowserUserError(
                        "transport",
                        f"provider HTTP {exc.code}: {reason}",
                        source="provider",
                    ) from exc
                self._wait_before_retry(
                    attempt, attempts, retry_after, f"HTTP {status}"
                )
            except (TimeoutError, urllib.error.URLError, ConnectionError) as exc:
                if attempt >= attempts:
                    raise BrowserUserError(
                        "transport",
                        f"provider connection failed: {exc}",
                        source="provider",
                    ) from exc
                label = "timeout" if isinstance(exc, TimeoutError) else "network error"
                self._wait_before_retry(attempt, attempts, None, label)
            except OSError as exc:
                # Прочие OSError (не timeout/сеть) — как раньше: transport без retry.
                raise BrowserUserError(
                    "transport", f"provider connection failed: {exc}", source="provider"
                ) from exc
        raise AssertionError("unreachable")  # pragma: no cover

    def finalize(self, prompt: str) -> str:
        """Текстовый (без скриншота) вызов модели для итога ассемблера C."""
        payload = self._payload(
            [{"type": "text", "text": prompt}], max_tokens=max(MAX_DECISION_TOKENS, 2048)
        )
        return self._request(payload)

    def decide(self, observation: dict[str, Any], screenshot_png: bytes | None) -> str:
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": decision_prompt(
                    observation,
                    self.prefixes,
                    strategy=self.prompt_strategy,
                    task_text=self.task_text,
                    context=self.context,
                ),
            }
        ]
        if screenshot_png and self._vision:
            data_url = "data:image/png;base64," + base64.b64encode(screenshot_png).decode(
                "ascii"
            )
            if len(data_url) <= MAX_SCREENSHOT_DATA_URL:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
            else:
                content[0]["text"] += "\n\n(скриншот слишком тяжёлый — оценивай по state)"
        payload = self._payload(content, max_tokens=MAX_DECISION_TOKENS)
        return self._request(payload)

    def _read_stream(self, resp: Any) -> str:
        finish: str | None = None
        parts: list[str] = []
        total_bytes = 0
        for raw in resp:
            if len(raw) > MAX_STREAM_LINE_BYTES:
                raise BrowserUserError(
                    "non_stream",
                    f"provider stream line exceeded {MAX_STREAM_LINE_BYTES} bytes cap",
                    source="provider",
                )
            total_bytes += len(raw)
            if total_bytes > MAX_RESPONSE_BYTES:
                raise BrowserUserError(
                    "non_stream",
                    f"provider stream exceeded {MAX_RESPONSE_BYTES} bytes cap",
                    source="provider",
                )
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[len("data:") :].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except (ValueError, RecursionError) as exc:
                raise BrowserUserError(
                    "non_stream",
                    f"malformed stream chunk: {type(exc).__name__}",
                    source="provider",
                ) from exc
            if not isinstance(obj, dict):
                continue
            choices = obj.get("choices") or []
            choice = choices[0] if choices else {}
            delta = choice.get("delta") or {}
            parts.append(str(delta.get("content") or ""))
            if choice.get("finish_reason"):
                finish = str(choice["finish_reason"])
        if finish is None:
            # Класс Inkling-сбоя 2026-12-17: «stream ended without finish_reason».
            raise BrowserUserError(
                "non_stream", "stream ended without finish_reason", source="provider"
            )
        return "".join(parts)

    @staticmethod
    def _read_noarg_capped(resp: Any) -> bytes:
        """Fallback для read() без аргумента: тот же общий cap, без безлимита."""
        chunks: list[bytes] = []
        total = 0
        while total <= MAX_RESPONSE_BYTES:
            chunk = resp.read()
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_RESPONSE_BYTES:
                break
        return b"".join(chunks)

    def _read_full(self, resp: Any) -> str:
        try:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
        except TypeError:
            raw = self._read_noarg_capped(resp)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise BrowserUserError(
                "non_stream",
                f"provider response exceeded {MAX_RESPONSE_BYTES} bytes cap",
                source="provider",
            )
        data = json.loads(raw.decode("utf-8", "replace"))
        choices = data.get("choices") or [{}]
        if not choices[0].get("finish_reason"):
            raise BrowserUserError(
                "non_stream", "response ended without finish_reason", source="provider"
            )
        return str((choices[0].get("message") or {}).get("content") or "")


# ---------------------------------------------------------------------------
# Сессия: bounded decision loop с артефактами на каждый шаг.
# ---------------------------------------------------------------------------


def step_evidence(
    record: dict[str, Any], *, trace_name: str = TRACE_NAME
) -> dict[str, str] | None:
    """Одна запись ``evidence[]`` для реального browser-шага (T40-c) или None.

    Evidence — свидетельство, а не догадка: запись даёт только шаг, который
    действительно исполнился (успешный click/scroll/back/stop). Стартовый
    ``goto`` — бутстрап сессии, а шаг с ошибкой ничего не доказывает о том,
    что увидел пользователь; оба исключены. Значения — только строки
    (контракт ``Disposition.evidence`` = ``tuple[dict[str, str], ...]``),
    свободный текст проходит через :func:`scrub`.
    """
    if not isinstance(record, dict):
        return None
    action = str(record.get("action") or "")
    if action not in EVIDENCE_ACTIONS or record.get("result") != "ok":
        return None
    try:
        step_no = int(record.get("step"))
    except (TypeError, ValueError):
        return None
    observation = record.get("observation")
    url = ""
    if isinstance(observation, dict):
        url = record_url(str(observation.get("url") or ""))
    return {
        "checked_via": EVIDENCE_CHECKED_VIA,
        "step": str(step_no),
        "action": action,
        "target": scrub(str(record.get("target") or "")),
        "url": url,
        "screenshot": str(record.get("screenshot") or ""),
        "trace": f"{trace_name}:{step_no}",
    }


def collect_evidence(
    steps: Sequence[dict[str, Any]], *, trace_name: str = TRACE_NAME
) -> list[dict[str, str]]:
    """``evidence[]`` всей сессии: записи реальных шагов в порядке трассы."""
    evidence: list[dict[str, str]] = []
    for record in steps or ():
        item = step_evidence(record, trace_name=trace_name)
        if item is not None:
            evidence.append(item)
    return evidence


def new_manifest(
    *,
    live_url: str,
    allowed_prefixes: Sequence[str],
    max_steps: int,
    model_name: str = "",
) -> dict[str, Any]:
    return {
        "version": 1,
        "module": "test_user_browser",
        "live_url": record_url(live_url),
        "allowed_actions": list(ALLOWED_ACTIONS),
        "allowed_url_prefixes": list(allowed_prefixes),
        "max_steps": max_steps,
        "model": model_name,
        "steps": 0,
        "evidence": [],
        "steps_dir": STEPS_DIR,
        "trace_path": TRACE_NAME,
        "actions_seen": {},
        "stopped_reason": "unknown",
        "skipped": False,
        "skip_reason": None,
        "ok": False,
        "error": None,
        "started_at": _utc_now(),
        "finished_at": None,
        "issue_creation": ISSUE_CREATION_NOTE,
    }


def clear_stale_artifacts(out_dir: Path) -> None:
    """Убрать артефакты прошлого прогона модуля из общего out-dir.

    При skip trace/steps не пишутся: stale-файлы прошлого прогона нельзя
    оставлять, иначе их примут за результат текущего. Удаляются только
    собственные артефакты модуля (trace и каталог скриншотов).
    """
    out_dir = Path(out_dir)
    try:
        (out_dir / TRACE_NAME).unlink(missing_ok=True)
    except OSError:
        pass
    steps_dir = out_dir / STEPS_DIR
    try:
        if steps_dir.is_dir():
            shutil.rmtree(steps_dir)
    except OSError:
        pass


def is_generic_selector(selector: str) -> bool:
    """True для слишком общих селекторов (bare tag/wildcard/role без name)."""
    sel = selector.strip()
    if not sel:
        return True
    if sel.startswith("text="):
        return not sel[len("text=") :].strip(" \"'")
    if sel.startswith("role="):
        return "[name=" not in sel
    if re.search(r"#[\w-]+", sel) or re.search(r"\.[\w-]+", sel):
        return False
    if re.search(r"\[[^\]=]+=.+?\]", sel):
        return False
    if re.search(r":(?:has-text|text|text-is)\(", sel):
        return False
    return True


def _classify_unexpected(exc: Exception) -> BrowserUserError:
    """Явная классификация неожиданных исключений шага (без тихого пропуска)."""
    if isinstance(exc, http.client.IncompleteRead):
        return BrowserUserError(
            "non_stream", f"incomplete read (IncompleteRead): {exc}", source="provider"
        )
    if isinstance(exc, AttributeError):
        return BrowserUserError(
            "action", f"executor attribute error (AttributeError): {exc}", source="executor"
        )
    return BrowserUserError(
        "action", f"unexpected executor error: {type(exc).__name__}: {exc}"
    )


def _apply_decision(
    driver: BrowserDriver, decision: dict[str, str], prefixes: Sequence[str]
) -> tuple[dict[str, Any], bytes]:
    """Исполнить решение с политикой allowlist; вернуть (obs, screenshot)."""
    action = decision["action"]
    target = decision["target"]
    if action == "click":
        if BLOCKED_TARGET_RE.search(target):
            raise BrowserUserError(
                "action",
                f"selector blocked (credential/destructive hint): {target[:120]!r}",
                source="policy",
            )
        if is_generic_selector(target):
            raise BrowserUserError(
                "action",
                f"selector too generic (require role+name, text=, id/class, or scoped attribute): {target[:120]!r}",
                source="policy",
            )
        obs = driver.click(target)
    elif action == "goto":
        target_url = canonicalize_url(target)
        if not url_allowed(target_url, prefixes):
            raise BrowserUserError(
                "action",
                f"target URL outside allowlist: {record_url(target_url)}",
                source="policy",
            )
        obs = driver.goto(target_url)
    elif action == "scroll":
        obs = driver.scroll(int(target) if target else DEFAULT_STEP_SCROLL)
    elif action == "back":
        obs = driver.back()
    else:  # недостижимо: parse_decision уже отфильтровал
        raise BrowserUserError(
            "action", f"unknown action {action!r}", source="policy"
        )
    final_url = str(obs.get("url") or "")
    if not url_allowed(final_url, prefixes):
        # Браузер уже вне allowlist — продолжать мягко нельзя (terminal).
        raise BrowserUserError(
            "action",
            f"resulting URL outside allowlist: {record_url(final_url)}",
            source="policy",
            terminal=True,
        )
    return obs, driver.screenshot_png()


def run_browser_session(
    driver: BrowserDriver,
    model: DecisionModel,
    out_dir: Path,
    *,
    live_url: str,
    allowed_prefixes: Sequence[str],
    max_steps: int = DEFAULT_MAX_STEPS,
    model_name: str = "",
) -> dict[str, Any]:
    """Один browser-driven прогон: goto -> (decide -> execute)* -> stop.

    Артефакты пишутся инкрементально: строка трассы — сразу после шага, manifest
    — в конце (в том числе при ошибке). Policy-отказ модели (goto вне
    allowlist, запрещённое действие/селектор) — записанный шаг result=error,
    сессия продолжается с отказом в observation (policy_rejection); после
    MAX_CONSECUTIVE_POLICY_ERRORS подряд — мягкая остановка policy_stop с
    сохранением findings/evidence. Прочие ошибки шага/модели/провайдера,
    ошибки инициализации (шаг 0) и terminal-policy (браузер уже вне
    allowlist) останавливают сессию с machine-readable классом как прежде.
    """
    out_dir = Path(out_dir)
    steps_dir = out_dir / STEPS_DIR
    steps_dir.mkdir(parents=True, exist_ok=True)
    prefixes = [normalize_prefix(p) for p in allowed_prefixes]
    manifest = new_manifest(
        live_url=live_url, allowed_prefixes=prefixes, max_steps=max_steps,
        model_name=model_name,
    )
    trace_path = out_dir / TRACE_NAME
    error: dict[str, str] | None = None
    stopped = "unknown"
    step_no = 0

    def save_screenshot(n: int, shot: bytes | None) -> dict[str, Any]:
        if shot is None:
            return {"screenshot": None, "screenshot_bytes": 0}
        path = steps_dir / f"step-{n:03d}.png"
        path.write_bytes(shot)
        return {"screenshot": f"{STEPS_DIR}/{path.name}", "screenshot_bytes": len(shot)}

    def try_screenshot(n: int) -> dict[str, Any]:
        try:
            return save_screenshot(n, driver.screenshot_png())
        except Exception:  # noqa: BLE001 — скриншот уже не получить, шаг и так с ошибкой
            return {"screenshot": None, "screenshot_bytes": 0}

    def bump(action: str) -> None:
        seen: dict[str, int] = manifest["actions_seen"]
        seen[action] = seen.get(action, 0) + 1

    with trace_path.open("w", encoding="utf-8") as trace_f:

        trace_records: list[dict[str, Any]] = []

        def write_step(record: dict[str, Any]) -> None:
            safe = redact_obj(record)
            trace_f.write(json.dumps(safe, ensure_ascii=False) + "\n")
            trace_f.flush()
            trace_records.append(safe)

        obs: dict[str, Any] | None = None
        shot: bytes | None = None

        # Шаг 0: стартовая навигация (безопасное read/goto на allowlist-URL).
        step_no = 0
        start_url = canonicalize_url(live_url)
        record: dict[str, Any] = {
            "step": 0,
            "ts": _utc_now(),
            "action": "goto",
            "target": record_url(start_url),
            "reason": "session start",
            "result": "ok",
            "error": None,
            "observation": None,
            "screenshot": None,
            "screenshot_bytes": 0,
        }
        try:
            if not url_allowed(start_url, prefixes):
                raise BrowserUserError(
                    "action",
                    f"live URL outside allowlist: {record_url(start_url)}",
                    source="policy",
                )
            obs = driver.goto(start_url)
            final_url = str(obs.get("url") or "")
            if not url_allowed(final_url, prefixes):
                raise BrowserUserError(
                    "action",
                    f"resulting URL outside allowlist: {record_url(final_url)}",
                    source="policy",
                )
            shot = driver.screenshot_png()
            record.update(save_screenshot(0, shot))
            record["observation"] = _public_obs(obs)
            bump("goto")
        except BrowserUserError as exc:
            record["result"] = "error"
            record["error"] = exc.to_dict()
            record.update(try_screenshot(0))
            error = exc.to_dict()
            stopped = "error"
            obs = None
        except Exception as exc:  # noqa: BLE001 — явная классификация сбоя шага 0
            wrapped = _classify_unexpected(exc)
            record["result"] = "error"
            record["error"] = wrapped.to_dict()
            record.update(try_screenshot(0))
            error = wrapped.to_dict()
            stopped = "error"
            obs = None
        write_step(record)
        manifest["steps"] = 1

        # Decision loop: наблюдение -> решение модели -> исполнение -> артефакт.
        # Policy-отказ (goto вне allowlist, запрещённое действие/селектор)
        # НЕ убивает сессию: шаг фиксируется в трассе result=error, отказ
        # возвращается модели в observation (policy_rejection), текущая
        # страница/скриншот сохраняются. Подряд идущие отказы ограничены
        # MAX_CONSECUTIVE_POLICY_ERRORS -> мягкая остановка policy_stop.
        consecutive_policy_errors = 0
        last_policy_error: dict[str, str] | None = None
        while error is None and obs is not None:
            if step_no + 1 >= max_steps:
                stopped = "max_steps_reached"
                break
            step_no += 1
            manifest["steps"] = step_no + 1
            record = {
                "step": step_no,
                "ts": _utc_now(),
                "action": None,
                "target": None,
                "reason": None,
                "result": "ok",
                "error": None,
                "observation": None,
                "screenshot": None,
                "screenshot_bytes": 0,
            }
            try:
                raw = model.decide(obs, shot)
                decision = parse_decision(raw)
                record["action"] = decision["action"]
                if decision["action"] == "goto":
                    record["target"] = record_url(decision["target"]) or None
                else:
                    record["target"] = decision["target"] or None
                record["reason"] = decision["reason"][:300] or None
                if decision["action"] == "stop":
                    # Скриншот — последний Playwright-вызов: он прокачивает
                    # очередь событий, поэтому pending_events читаем ПОСЛЕ него,
                    # иначе pageerror/диалог перед stop потеряется.
                    stop_shot = driver.screenshot_png()
                    page_errors, dialogs = driver.pending_events()
                    stop_obs = dict(obs or {})
                    if dialogs:
                        stop_obs["dialogs"] = (
                            list(stop_obs.get("dialogs") or []) + dialogs
                        )[:MAX_PAGE_EVENTS]
                    record["observation"] = _public_obs(stop_obs)
                    if page_errors:
                        # Событие страницы во время финального решения: не
                        # тихий ok, а явная ошибка шага.
                        raise BrowserUserError(
                            "action",
                            f"page error: {'; '.join(page_errors)}",
                            source="page",
                        )
                    record.update(save_screenshot(step_no, stop_shot))
                    bump("stop")
                    stopped = "model_stop"
                    write_step(record)
                    break
                obs, shot = _apply_decision(driver, decision, prefixes)
                record.update(save_screenshot(step_no, shot))
                record["observation"] = _public_obs(obs)
                bump(decision["action"])
                consecutive_policy_errors = 0
            except BrowserUserError as exc:
                record["result"] = "error"
                record["error"] = exc.to_dict()
                record.update(try_screenshot(step_no))
                if exc.source == "policy" and not exc.terminal:
                    # Graceful policy-stop: отказ записан в трассу, но сессия
                    # жива; наблюдение — прежняя страница + причина отказа.
                    consecutive_policy_errors += 1
                    last_policy_error = exc.to_dict()
                    record["observation"] = _public_obs(obs) if obs else None
                    obs = dict(obs or {})
                    obs["policy_rejection"] = exc.message
                    if consecutive_policy_errors >= MAX_CONSECUTIVE_POLICY_ERRORS:
                        stopped = "policy_stop"
                        write_step(record)
                        break
                else:
                    error = exc.to_dict()
                    stopped = "error"
            except Exception as exc:  # noqa: BLE001 — незнакомое не маскируем
                wrapped = _classify_unexpected(exc)
                record["result"] = "error"
                record["error"] = wrapped.to_dict()
                record.update(try_screenshot(step_no))
                error = wrapped.to_dict()
                stopped = "error"
            write_step(record)

    manifest["stopped_reason"] = stopped
    manifest["error"] = error
    # T40-c: evidence из тех же записей, что легли в трассу (никаких шагов
    # «по догадке»); поле есть всегда, пустой список при отсутствии шагов.
    manifest["evidence"] = collect_evidence(trace_records)
    manifest["finished_at"] = _utc_now()
    manifest["ok"] = error is None and stopped in (
        "model_stop", "max_steps_reached", "policy_stop"
    )
    # Мягкий policy_stop без единого evidence-шага — не успех: модель так и
    # не сделала ничего полезного, фиксируем ошибку последнего отказа.
    if manifest["ok"] and stopped == "policy_stop" and not manifest["evidence"]:
        manifest["ok"] = False
        manifest["error"] = error or last_policy_error or {
            "class": "action",
            "source": "policy",
            "message": (
                f"policy_stop without evidence after {MAX_CONSECUTIVE_POLICY_ERRORS} "
                "consecutive policy rejections"
            ),
        }
    manifest_path = out_dir / MANIFEST_NAME
    try:
        manifest_path.write_text(
            json.dumps(redact_obj(manifest), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"[test-user-browser] cannot write {manifest_path}: {exc}", file=sys.stderr)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--live-url", required=True, help="Живой URL проекта (Pages)")
    parser.add_argument("--out-dir", default="out")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Верхняя граница шагов сессии (>= 2: goto + решения модели)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--allow-prefix",
        action="append",
        default=None,
        help="Разрешённый URL-префикс (повторяемо; default: fain Pages)",
    )
    parser.add_argument("--timeout", type=int, default=120, help="Таймаут вызова модели, с")
    parser.add_argument("--no-stream", action="store_true", help="Не использовать streaming")
    parser.add_argument(
        "--task-text",
        default=None,
        help="Начальное задание для схемы Harness² (иначе env TEST_USER_TASK / файл)",
    )
    parser.add_argument(
        "--task-file",
        default=None,
        help="Файл с начальным заданием для схемы Harness² (иначе env/out-dir)",
    )
    parser.add_argument(
        "--scheme-config",
        default=None,
        help="Путь к fah.config.yml для test_user.harness2 (иначе env / репо)",
    )
    args = parser.parse_args(argv)

    try:
        prefixes = [normalize_prefix(p) for p in (args.allow_prefix or DEFAULT_ALLOWED_PREFIXES)]
    except BrowserUserError as exc:
        # Сообщение содержит исходный префикс: scrub обязателен, как и в артефактах.
        print(f"[test-user-browser] {scrub(str(exc))}", file=sys.stderr)
        return 2
    if args.max_steps < 2:
        print("[test-user-browser] --max-steps must be >= 2", file=sys.stderr)
        return 2
    if not url_allowed(args.live_url, prefixes):
        # record_url снимает userinfo/query, scrub — вторая линия на случай
        # креденчелов внутри пути/нестандартного ввода.
        print(
            f"[test-user-browser] live URL outside allowlist: {scrub(record_url(args.live_url))}",
            file=sys.stderr,
        )
        return 2

    out_dir = Path(args.out_dir)

    def fail_manifest(err: dict[str, str]) -> int:
        # Артефакт обязан существовать даже при полной неудаче (fail-closed,
        # machine-readable), как finally-артефакты в test_user.
        manifest = new_manifest(
            live_url=args.live_url,
            allowed_prefixes=prefixes,
            max_steps=args.max_steps,
            model_name=args.model,
        )
        manifest["stopped_reason"] = "error"
        manifest["error"] = err
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / MANIFEST_NAME).write_text(
                json.dumps(redact_obj(manifest), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            print(f"[test-user-browser] cannot write manifest: {exc}", file=sys.stderr)
        print(f"[test-user-browser] failed: {err}", file=sys.stderr)
        return 2

    # Harness²-схема A/B/C: выбирается конфигом test_user.harness2 (или env
    # TEST_USER_SCHEME). Выключенная/отсутствующая секция = прежний одиночный
    # сеанс байт-в-байт. Мусор конфига — fail-closed, не тихий дефолт.
    scheme_config = None
    try:
        import test_user_scheme as tus

        scheme_config = tus.load_config(args.scheme_config)
    except Exception as exc:  # noqa: BLE001 — включая SchemeError и ImportError
        err = (
            exc.to_dict()
            if hasattr(exc, "to_dict")
            else {"class": "action", "source": "config", "message": scrub(str(exc))[:400]}
        )
        return fail_manifest(err)

    if scheme_config is not None and scheme_config.enabled:

        def _read_task() -> str:
            if args.task_text is not None:
                return str(args.task_text)
            if args.task_file:
                try:
                    return _read_bounded_bytes(
                        Path(args.task_file), MAX_TASK_BYTES, what="task file"
                    ).decode("utf-8")
                except OSError as exc:
                    raise tus.SchemeError(
                        "action", f"cannot read task file: {exc}", source="config"
                    ) from exc
            env_task = os.environ.get("TEST_USER_TASK", "")
            if env_task.strip():
                return env_task
            for candidate in (out_dir / "task.txt", out_dir / "issue.json"):
                if not candidate.is_file():
                    continue
                if candidate.name == "issue.json":
                    try:
                        data = json.loads(
                            _read_bounded_bytes(
                                candidate, MAX_OUT_TASK_BYTES, what=candidate.name
                            ).decode("utf-8")
                        )
                    except (OSError, ValueError):
                        continue
                    if isinstance(data, dict):
                        title = str(data.get("title") or "").strip()
                        body = str(data.get("body") or "").strip()
                        if title or body:
                            return (f"# {title}\n\n{body}" if title else body).strip()
                else:
                    try:
                        return _read_bounded_bytes(
                            candidate, MAX_OUT_TASK_BYTES, what=candidate.name
                        ).decode("utf-8")
                    except OSError:
                        continue
            return ""

        api_key = os.environ.get("NVIDIA_API_KEY", "")

        def _model_factory(spec: Any) -> DecisionModel:
            return NvidiaDecisionModel(
                api_key,
                model=spec.model,
                timeout=args.timeout,
                stream=not args.no_stream,
                allowed_prefixes=prefixes,
                prompt_strategy=spec.strategy,
                task_text=spec.task_text,
                context=spec.context,
            )

        try:
            task_text = _read_task()
            # Fail-soft деградация из workflow: issue не прочитан → task пуст
            # → goal-кандидат B пропускается, A explore + C verify без цели.
            task_optional = os.environ.get(
                tus.ENV_TASK_OPTIONAL, ""
            ).strip().lower() in ("1", "true", "yes", "on")
            report = tus.run_scheme(
                live_url=args.live_url,
                allowed_prefixes=prefixes,
                task_text=task_text,
                config=scheme_config,
                out_dir=out_dir,
                driver_factory=PlaywrightDriver,
                model_factory=_model_factory,
                task_optional=task_optional,
            )
        except tus.SchemeError as exc:
            return fail_manifest(exc.to_dict())
        print(
            json.dumps(
                {
                    "ok": report["ok"],
                    "skipped": report.get("skipped", False),
                    "stopped_reason": report["stopped_reason"],
                    "steps": report["total_steps"],
                    "error": report["error"],
                    "scheme": "harness2",
                    "confirmed": len(report.get("confirmed") or []),
                    "unconfirmed": len(report.get("unconfirmed") or []),
                    "skipped_candidates": report.get("skipped_candidates") or [],
                },
                ensure_ascii=False,
            )
        )
        return 0 if report["ok"] else 2

    try:
        model = NvidiaDecisionModel(
            os.environ.get("NVIDIA_API_KEY", ""),
            model=args.model,
            timeout=args.timeout,
            stream=not args.no_stream,
            allowed_prefixes=prefixes,
        )
    except BrowserUserError as exc:
        return fail_manifest(exc.to_dict())

    try:
        driver = PlaywrightDriver()
    except BrowserUnavailable as exc:
        # Браузера нет (playwright/chromium не установлены): это не ошибка
        # страницы и не повод красить прогон. Явный skip с причиной в manifest.
        manifest = new_manifest(
            live_url=args.live_url,
            allowed_prefixes=prefixes,
            max_steps=args.max_steps,
            model_name=args.model,
        )
        manifest["stopped_reason"] = "skipped"
        manifest["skipped"] = True
        manifest["skip_reason"] = scrub(str(exc.message))[:400]
        manifest["ok"] = True
        manifest["finished_at"] = _utc_now()
        # Trace/steps при skip не пишутся: не объявляем их и чистим stale
        # артефакты прошлого прогона в том же out-dir.
        manifest["trace_path"] = None
        manifest["steps_dir"] = None
        clear_stale_artifacts(out_dir)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / MANIFEST_NAME).write_text(
                json.dumps(redact_obj(manifest), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as write_exc:
            print(
                f"[test-user-browser] cannot write manifest: {write_exc}",
                file=sys.stderr,
            )
        print(f"[test-user-browser] skipped: {manifest['skip_reason']}", file=sys.stderr)
        print(
            json.dumps(
                {
                    "ok": True,
                    "skipped": True,
                    "skip_reason": manifest["skip_reason"],
                    "steps": 0,
                },
                ensure_ascii=False,
            )
        )
        return 0
    except BrowserUserError as exc:
        return fail_manifest(exc.to_dict())

    try:
        manifest = run_browser_session(
            driver,
            model,
            out_dir,
            live_url=args.live_url,
            allowed_prefixes=prefixes,
            max_steps=args.max_steps,
            model_name=args.model,
        )
    finally:
        driver.close()

    print(
        json.dumps(
            {
                "ok": manifest["ok"],
                "skipped": manifest.get("skipped", False),
                "stopped_reason": manifest["stopped_reason"],
                "steps": manifest["steps"],
                "error": manifest["error"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if manifest["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
