#!/usr/bin/env python3
"""Fetch issue из core и собрать prompt для Hermes (только title + body)."""
from __future__ import annotations

import argparse
import errno
import hashlib
import http.client
import json
import os
import stat
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import structured_memory
from complexity import resolve_complexity
from issue_summary import strip_run_summary
from redact import redact
from repo_scope import is_valid_repo_slug
from subagent_protocol import roles_prompt


TRUE_VALUES = {"1", "true", "yes", "on"}
PLAYBOOK_PATH = Path(__file__).resolve().parents[1] / "memory" / "playbook.md"

# Капы HTTP-ответов GitHub API (P4 аудит): тело не читается в память без
# лимита; тело ошибки читается ограниченно и идёт в сообщение только через
# redact() (и до среза).
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
MAX_HTTP_ERROR_BYTES = 64 * 1024
# Локальные файлы, которые читает fetch_issue: playbook/шаблон/model_chain.json
# лежат в репозитории, но путь шаблона задаёт вызывающий, а файлы читаются в
# память целиком. Лимит с запасом (playbook ~3 KiB, prompt ~12 KiB,
# model_chain.json ~0.3 KiB); значения — как MAX_JSON_BYTES в cost_report.py.
MAX_PLAYBOOK_BYTES = 1024 * 1024
MAX_TEMPLATE_BYTES = 1024 * 1024
MAX_MODEL_CHAIN_BYTES = 1024 * 1024


def _read_bounded_bytes(path: Path, limit: int, *, what: str) -> bytes:
    """Прочитать обычный файл без симлинка и не больше ``limit`` байт.

    Эталон — gitleaks_scan._read_regular_bytes: O_NOFOLLOW на открытии +
    S_ISREG по fstat (симлинк/каталог/FIFO → OSError), st_size > limit или
    рост после fstat → OSError(errno.EFBIG). Текст ошибки не раскрывает
    содержимое файла (только имя и размер).
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {what}")
        if st.st_size > limit:
            raise OSError(
                errno.EFBIG, f"file is {st.st_size} bytes; limit is {limit}"
            )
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
    """Не следовать cross-origin редиректам: Bearer не уходит на чужой хост."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)


def _open(request: urllib.request.Request, timeout: int):
    return _OPENER.open(request, timeout=timeout)


# P5.5: задача и инструкции — на английском, ответ агента — на русском.
# Флаг по умолчанию выключен: baseline-промпт остаётся байт-в-байт прежним.
EN_PROMPT_RU_RESPONSE_ENV = "EN_PROMPT_RU_RESPONSE"
LANG_RU = "ru"
LANG_EN = "en"


def env_flag(name: str) -> bool:
    """Прочитать булев флаг окружения в едином для memory-режимов формате."""
    return os.environ.get(name, "").lower() in TRUE_VALUES


def prompt_language() -> str:
    """Язык инструкций промпта: 'en' (EN_PROMPT_RU_RESPONSE) или 'ru'."""
    return LANG_EN if env_flag(EN_PROMPT_RU_RESPONSE_ENV) else LANG_RU


def features_report() -> dict[str, object]:
    """Фактические arm-фичи прогона для A/B-отчёта.

    Пишутся значения, которые реально увидели prompt и memory-контекст, а не
    подписи inputs dispatch: core сверяет пары по артефакту и должен видеть,
    что arm действительно включён. complexity_grading сравнивается с "1"
    ровно так же, как гейт в run_agent.sh, иначе features.json обещал бы
    градацию, которую цепочка не применит.
    """
    return {
        "memory_mode": os.environ.get("HARNESS_MEMORY_MODE", ""),
        "memory": {
            "enabled": env_flag("HARNESS_MEMORY_ENABLED"),
            "shadow": env_flag("HARNESS_MEMORY_SHADOW"),
            "playbook": env_flag("HARNESS_MEMORY_PLAYBOOK"),
            "strict": env_flag("HARNESS_MEMORY_STRICT"),
        },
        "en_prompt_ru_response": env_flag(EN_PROMPT_RU_RESPONSE_ENV),
        "complexity_grading": os.environ.get(
            "HARNESS_COMPLEXITY_GRADING", ""
        ).strip() == "1",
    }


def resolve_template(template_arg: str) -> tuple[Path, str]:
    """Выбрать шаблон промпта под текущий режим языка.

    Выключенный `EN_PROMPT_RU_RESPONSE` → прежний `prompt.md` (baseline,
    байт-в-байт как раньше). Включённый → соседний `prompt.en.md`
    (инструкции по-английски, ответ — по-русски). Отсутствие EN-шаблона —
    ошибка, а не тихий откат на RU: иначе A/B измерял бы не то.
    """
    path = Path(template_arg)
    if prompt_language() != LANG_EN:
        return path, LANG_RU
    if path.suffix == ".md":
        en_path = path.with_name(f"{path.stem}.en.md")
    else:
        en_path = path.with_name(f"{path.name}.en.md")
    if not en_path.is_file():
        raise FileNotFoundError(
            f"EN_PROMPT_RU_RESPONSE включён, но EN-шаблон не найден: {en_path} "
            "(ожидается файл с тем же именем и суффиксом .en.md)"
        )
    return en_path, LANG_EN


def load_playbook(path: Path) -> tuple[str, str]:
    """Вернуть SHA-256 исходного файла и его непустой UTF-8 текст."""
    raw = _read_bounded_bytes(
        Path(path), MAX_PLAYBOOK_BYTES, what="playbook"
    )
    text = raw.decode("utf-8").strip()
    if not text:
        raise ValueError("playbook must be non-empty UTF-8 text")
    return hashlib.sha256(raw).hexdigest(), text


class FetchIssueError(RuntimeError):
    """Ошибка GitHub API: fail-closed, тело ответа уже прошло redact."""


def _read_limited(resp, limit: int, *, what: str = "GitHub API response") -> bytes:
    """Прочитать ответ потоком не больше ``limit`` байт (fail-closed).

    Content-Length проверяется до чтения (если заголовок есть), затем тело
    читается чанками: гигантский ответ не материализуется в памяти целиком.
    """
    headers = getattr(resp, "headers", None)
    declared = headers.get("Content-Length") if headers is not None else None
    if declared is not None:
        try:
            declared_int = int(declared)
        except (TypeError, ValueError):
            declared_int = None
        if declared_int is not None and declared_int > limit:
            raise FetchIssueError(f"{what} declares {declared_int} bytes (limit {limit})")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(min(1 << 20, limit + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise FetchIssueError(f"{what} exceeds {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_error_detail(exc: urllib.error.HTTPError) -> str:
    """Тело HTTP-ошибки: не больше ``MAX_HTTP_ERROR_BYTES`` байт.

    Ошибка чтения/кап не должны прятать сам HTTP-статус (fail-closed detail).
    """
    chunks: list[bytes] = []
    total = 0
    try:
        while total < MAX_HTTP_ERROR_BYTES:
            chunk = exc.read(min(1 << 15, MAX_HTTP_ERROR_BYTES - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except (OSError, http.client.HTTPException):
        pass
    return b"".join(chunks).decode("utf-8", "replace")


def api_get(path: str, token: str) -> dict:
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "free-autonomy-harness",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with _open(req, timeout=30) as resp:
            raw = _read_limited(resp, MAX_HTTP_BODY_BYTES)
    except urllib.error.HTTPError as exc:
        # Тело ответа GitHub внешнее (может отражать untrusted-данные или
        # значение токена) — в сообщение только через redact() и ДО среза.
        detail = redact(_read_error_detail(exc))[:300]
        code = exc.code
        try:
            exc.close()
        except OSError:
            pass
        raise FetchIssueError(
            f"GitHub API GET {path} failed: HTTP {code}: {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise FetchIssueError(
            f"GitHub API GET {path} failed: {redact(str(exc.reason))[:200]}"
        ) from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FetchIssueError(
            f"GitHub API GET {path}: invalid JSON: {redact(str(exc))[:200]}"
        ) from exc


def render(template: str, values: dict[str, object]) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{{" + key + "}}", str(value))
    return out


STATE_MARKER = "<!-- harness-state v1 -->"


def load_state(token: str, repo: str, issue: int, bot_login: str = "") -> dict | None:
    """Последнее состояние многошаговой задачи из комментария бота."""
    comments: list[dict] = []
    for page in range(1, 11):
        batch = api_get(
            f"/repos/{repo}/issues/{issue}/comments?per_page=100&page={page}", token
        )
        comments.extend(batch)
        if len(batch) < 100:
            break
    for comment in reversed(comments):
        author = str((comment.get("user") or {}).get("login") or "")
        # Состояние может задавать только бот: чужой комментарий с маркером
        # не должен управлять планом и счётчиком итераций.
        if bot_login and author != bot_login:
            continue
        body = str(comment.get("body") or "")
        if STATE_MARKER not in body:
            continue
        payload = body.split(STATE_MARKER, 1)[1].strip()
        if payload.startswith("```"):
            parts = payload.split("```")
            if len(parts) >= 3:
                payload = parts[1].strip()
        start, end = payload.find("{"), payload.rfind("}")
        if start >= 0 and end > start:
            payload = payload[start : end + 1]
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def known_models(lang: str = LANG_RU) -> str:
    """Точные ID моделей, которые реально разрешены в model_chain.json."""
    path = Path(__file__).with_name("model_chain.json")
    data = json.loads(
        _read_bounded_bytes(
            path, MAX_MODEL_CHAIN_BYTES, what="model_chain.json"
        ).decode("utf-8")
    )
    lines = []
    for route in data:
        if lang == LANG_EN:
            lines.append(
                f"- `{route['model']}` (route `{route['name']}`, provider {route['provider']})"
            )
        else:
            lines.append(
                f"- `{route['model']}` (маршрут `{route['name']}`, провайдер {route['provider']})"
            )
    return "\n".join(lines)


# Подсказки по профилям verify: эти проверки генерируются в core по
# фактическому содержимому target, поэтому агент не увидит их в манифесте.
# Без подсказки агент сдаёт патч, который падает на publish (живой баг
# lab issue-16: vitest без coverage-провайдера).
PROFILE_HINTS: dict[str, list[str]] = {
    "node-app": [
        "Профиль `node-app` проверяется в core до PR и внешним verifier-ом,",
        "поэтому в коммите обязаны быть:",
        "- lockfile (`package-lock.json`) в корне — иначе `npm ci` невозможен;",
        "- scripts `typecheck`, `test` (или `test:coverage`) и `build`;",
        "- unit-coverage: core запускает `npm run test:coverage` ИЛИ "
        "`npm test -- --coverage` — для vitest добавь devDependency "
        "`@vitest/coverage-v8`, иначе проверка падает (MISSING DEPENDENCY);",
        "- внешний `external/verify`: devDependency `@playwright/test` и "
        "trusted browser smoke против `vite preview` под base path "
        "`/<repo>/` — production HTML без `/src/main.tsx`, корректные MIME, "
        "без console/page/network errors.",
    ],
    "static-site": [
        "Профиль `static-site` проверяется в core до PR и внешним verifier-ом:",
        "- `npm ci` НЕ требуется: node-зависимости сайту не нужны, добавление "
        "deps проблему не решает;",
        "- нужна входная HTML-страница в корне (например `index.html`) и "
        "непустые локальные ссылки/ассеты — битая ссылка валит проверку;",
        "- внешний `external/verify` проверяет структуру и ссылки, а после "
        "деплоя — HTTP-ответ опубликованной страницы (браузерный smoke не "
        "требуется).",
    ],
}
# Историческое имя профиля (`node-vite`) — тот же node-app.
PROFILE_HINTS["node-vite"] = PROFILE_HINTS["node-app"]

# P5.5: в EN-режиме подсказки профилей тоже на английском — промпт должен
# быть английским целиком, иначе модель получает смешанные инструкции.
PROFILE_HINTS_EN: dict[str, list[str]] = {
    "node-app": [
        "The `node-app` profile is verified in core before the PR and by the external verifier,",
        "so the commit must contain:",
        "- a lockfile (`package-lock.json`) in the root — otherwise `npm ci` is impossible;",
        "- scripts `typecheck`, `test` (or `test:coverage`) and `build`;",
        "- unit-coverage: core runs `npm run test:coverage` OR `npm test -- --coverage` — "
        "for vitest add devDependency `@vitest/coverage-v8`, otherwise the check fails "
        "(MISSING DEPENDENCY);",
        "- external `external/verify`: devDependency `@playwright/test` and a trusted browser "
        "smoke against `vite preview` under base path `/<repo>/` — production HTML without "
        "`/src/main.tsx`, correct MIME types, no console/page/network errors.",
    ],
    "static-site": [
        "The `static-site` profile is verified in core before the PR and by the external verifier:",
        "- `npm ci` is NOT required: a static site needs no node dependencies, adding deps "
        "does not solve the problem;",
        "- an entry HTML page in the root (for example `index.html`) and non-empty local "
        "links/assets — a broken link fails the check;",
        "- the external `external/verify` checks structure and links, and after deploy — the "
        "HTTP response of the published page (no browser smoke required).",
    ],
}
PROFILE_HINTS_EN["node-vite"] = PROFILE_HINTS_EN["node-app"]


def verify_checks(raw: str, lang: str = LANG_RU) -> str:
    """Команды, которые харнес реально выполнит до публикации патча.

    Формат входа: JSON-список проверок манифеста (старый формат) либо
    объект ``{"checks": [...], "profiles": [...]}`` от `core/dispatch` —
    тогда после списка добавляются подсказки профилей.
    """
    en = lang == LANG_EN
    hints = PROFILE_HINTS_EN if en else PROFILE_HINTS
    empty = (
        "(no checks for this target in the manifest)"
        if en
        else "(для этого target проверок в манифесте нет)"
    )
    unreadable = (
        "(could not parse the list of checks)"
        if en
        else "(не удалось прочитать список проверок)"
    )
    if not raw.strip():
        return empty
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return unreadable
    if isinstance(data, list):
        checks, profiles = data, []
    elif isinstance(data, dict):
        checks = data.get("checks")
        profiles = data.get("profiles") or []
    else:
        return unreadable
    lines: list[str] = []
    if isinstance(checks, list):
        lines = [
            f"- `{item.get('name', 'check')}`: `{item.get('run', '')}`"
            for item in checks
            if isinstance(item, dict)
        ]
    if isinstance(profiles, list):
        for profile in profiles:
            hint = hints.get(str(profile).strip())
            if hint:
                if lines:
                    lines.append("")
                lines.extend(hint)
    if not lines:
        return empty
    return "\n".join(lines)


def memory_context(
    *,
    target: str,
    issue: int,
    title: str,
    body: str,
    lang: str = LANG_RU,
) -> tuple[str, dict[str, object]]:
    """Собрать static playbook и retrieval без изменения baseline prompt.

    Playbook не зависит от snapshot. Shadow без ENABLED только наполняет отчёт;
    при явно включённом ENABLED секции в prompt разрешены, как и прежде.
    """
    enabled = env_flag("HARNESS_MEMORY_ENABLED")
    shadow = env_flag("HARNESS_MEMORY_SHADOW")
    playbook = env_flag("HARNESS_MEMORY_PLAYBOOK")
    strict = env_flag("HARNESS_MEMORY_STRICT")
    report: dict[str, object] = {
        "enabled": enabled,
        "shadow": shadow,
        "playbook": playbook,
        "playbook_sha256": "",
        "lesson_ids": [],
        "snapshot_sha256": "",
        "filtered": {},
        "error": None,
    }
    if not enabled and not shadow and not playbook:
        return "", report

    # P5.5: в EN-режиме заголовки секций — английские (тело playbook/уроков
    # остаётся как есть: это данные, а не инструкции).
    playbook_title = (
        "## Playbook (general working rules)"
        if lang == LANG_EN
        else "## Playbook (общие правила работы)"
    )
    sections: list[str] = []
    if playbook:
        path = Path(os.environ.get("HARNESS_MEMORY_PLAYBOOK_PATH") or PLAYBOOK_PATH)
        try:
            digest, text = load_playbook(path)
            report["playbook_sha256"] = digest
            if enabled or not shadow:
                sections.append("\n\n" + playbook_title + "\n\n" + text + "\n")
        except (OSError, ValueError) as exc:
            report["error"] = redact(f"{type(exc).__name__}: {exc}")
            if strict:
                raise

    if enabled or shadow:
        path = Path(
            os.environ.get("HARNESS_MEMORY_SNAPSHOT")
            or Path(__file__).resolve().parents[1] / "memory" / "published.json"
        )
        try:
            digest, lessons = structured_memory.load_snapshot(path)
            filtered: dict[str, object] = {}
            selected = structured_memory.retrieve(
                lessons,
                target=target,
                title=title,
                body=body,
                task_type=os.environ.get("HARNESS_MEMORY_TASK_TYPE", "general"),
                language=os.environ.get("HARNESS_MEMORY_LANGUAGE", ""),
                exclude_issue=issue,
                report=filtered,
            )
            report["filtered"] = filtered
            report["lesson_ids"] = [item["id"] for item in selected]
            report["snapshot_sha256"] = digest
            if enabled:
                sections.append(
                    "\n\n## Structured memory (reference only)\n\n"
                    + structured_memory.render(selected)
                    + "\n"
                )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            message = redact(f"{type(exc).__name__}: {exc}")
            previous = report["error"]
            report["error"] = f"{previous}; {message}" if previous else message
            if strict:
                raise
    return "".join(sections), report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/fah-core")
    parser.add_argument("--issue", required=True, type=int)
    parser.add_argument("--target", required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--verify-json", default="", help="JSON-список проверок target")
    args = parser.parse_args(argv)

    if not is_valid_repo_slug(args.repo):
        print(
            f"error: invalid --repo {redact(args.repo)!r}: expected 'owner/repo'",
            file=sys.stderr,
        )
        return 1

    token = os.environ.get("GH_TOKEN", "").strip()
    if not token:
        print("error: GH_TOKEN is not set", file=sys.stderr)
        return 1

    # P5.5: EN_PROMPT_RU_RESPONSE (default off) → инструкции на английском,
    # ответ на русском. Baseline-промпт при выключенном флаге не меняется.
    try:
        template_path, lang = resolve_template(args.template)
    except FileNotFoundError as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 1

    try:
        issue = api_get(f"/repos/{args.repo}/issues/{args.issue}", token)
    except FetchIssueError as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 1
    raw_body = str(issue.get("body") or "")
    # Сводка прошлого прогона (блок между harness-summary маркерами, который
    # core дописывает в тело issue) — это состояние прогона, а не постановка
    # задачи: в `## Task` prompt'а она попадать не должна (живой факт 2026-12:
    # issues 18-23 harness-core). Незакрытый блок (обрыв прогона) вырезаем
    # вместе с хвостом.
    task_body = strip_run_summary(raw_body)
    if not task_body.strip():
        print(
            f"error: issue {args.repo}#{args.issue}: тело пусто после вырезания "
            "run-сводки (harness-summary) — постановка задачи отсутствует; "
            "проверьте тело issue в GitHub",
            file=sys.stderr,
        )
        return 1
    # P5.2: уровень сложности — лейбл `complexity:N` переопределяет
    # детерминированную эвристику. Отчёт (с разбором эвристики) всегда
    # пишется в артефакт как shadow-данные для калибровки A/B, но к цепочке
    # применяется только при включённой градации (HARNESS_COMPLEXITY_GRADING
    # в run_agent.sh). Битый ручной оверрайд — громкая ошибка прогона.
    labels = [str(label.get("name") or "") for label in issue.get("labels", [])]
    try:
        complexity_report = resolve_complexity(
            str(issue.get("title") or ""), task_body, labels
        )
    except ValueError as exc:
        print(
            f"error: issue {args.repo}#{args.issue}: {redact(str(exc))}",
            file=sys.stderr,
        )
        return 1
    memory_section, memory_report = memory_context(
        target=args.target,
        issue=args.issue,
        title=str(issue.get("title") or ""),
        body=task_body,
        lang=lang,
    )
    # P5.5: язык инструкций — в отчёте, чтобы A/B (core/ab_report) мог отличить
    # EN-прогон от RU-baseline по артефакту, а не по догадкам.
    memory_report["prompt_language"] = lang
    memory_report["en_prompt_ru_response"] = lang == LANG_EN
    # GET /user недоступен installation token GitHub App (403).
    bot_login = os.environ.get("HARNESS_BOT_LOGIN", "").strip() or "free-autonomy-harness-bot[bot]"
    try:
        state = load_state(token, args.repo, args.issue, bot_login=bot_login)
    except FetchIssueError as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 1
    try:
        iteration = int(state.get("iteration", 0) or 1) + 1 if state else 1
    except (TypeError, ValueError):
        iteration = 1
    try:
        template = _read_bounded_bytes(
            template_path, MAX_TEMPLATE_BYTES, what="template"
        ).decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 1
    no_state = (
        "(no previous state — this is the first run)"
        if lang == LANG_EN
        else "(нет предыдущего состояния — это первый прогон)"
    )
    prompt = render(
        template,
        {
            "TARGET": args.target,
            "BASE_SHA": args.base_sha,
            "ISSUE": args.issue,
            "ITERATION": iteration,
            # Реальный лимит продолжений из того же env, что и в core
            # (MAX_ITERATIONS): хардкод "/ 7" в шаблоне вводил агента в заблуждение.
            "MAX_ITERATIONS": os.environ.get("HARNESS_MAX_CONTINUES_PER_ISSUE", "30"),
            "STATE": (
                json.dumps(state, indent=2, ensure_ascii=False)
                if state
                else no_state
            ),
            "TITLE": issue.get("title", ""),
            "BODY": task_body,
            "KNOWN_MODELS": known_models(lang),
            "VERIFY_CHECKS": verify_checks(args.verify_json, lang),
            "MEMORY_SECTION": memory_section,
            # P5.3: список тегов ролей субагентов — из единого источника
            # (subagent_protocol.ROLE_MODELS), чтобы prompt и код не расходились.
            "SUBAGENT_ROLES": roles_prompt(),
        },
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (out_dir / "memory.json").write_text(
        json.dumps(memory_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # P1.3 arm features: фактический набор флагов прогона (memory-режим,
    # язык промпта, градация сложности) для A/B-отчёта core.
    (out_dir / "features.json").write_text(
        json.dumps(features_report(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # В issue.json — сырое тело (снимок для meta.json:issue_body): core
    # (ab_report) при сверке пар вырезает run-сводку сам, поэтому отдавать
    # ему уже очищенное тело нельзя.
    (out_dir / "issue.json").write_text(
        json.dumps(
            {
                "number": issue.get("number"),
                "title": issue.get("title"),
                "body": raw_body,
                "labels": [x["name"] for x in issue.get("labels", [])],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # P5.2: уровень сложности и разбор эвристики — в артефакт (shadow-данные
    # для калибровки порогов по живым прогонам, см. complexity.py).
    (out_dir / "complexity.json").write_text(
        json.dumps(complexity_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"prompt written: {out_dir / 'prompt.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
