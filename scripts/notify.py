#!/usr/bin/env python3
"""work/notify: после work/agent dispatch core/publish.

Читает meta.json из artifact, иначе парсит run-name `agent <target> #<issue>`.
"""
from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# notify запускается как `python scripts/notify.py`: sys.path[0] — scripts/,
# а не корень репозитория. Без явного корня импорт progress падал ещё до
# main(), поэтому notify не успевал даже пометить агента failed.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.json_bounds import loads_bounded, read_regular_bytes  # noqa: E402
from scripts.progress import MARKER, render, redact  # noqa: E402

# cost_report лежит в одном каталоге с notify (P2.3): при запуске как
# `python scripts/notify.py` каталог scripts/ и так sys.path[0], но при
# импорте notify как модуля (python -m scripts.notify) его в sys.path нет.
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from repo_scope import canonical_repo  # noqa: E402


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


try:
    from cost_report import render_markdown, summarize  # noqa: E402
except Exception as exc:  # noqa: BLE001
    # Cost-отчёт — украшение уведомления: его отсутствие не должно ломать
    # ни путь успеха, ни путь провала.
    print(f"[notify] cost_report import failed: {redact(str(exc))}", file=sys.stderr)
    summarize = None
    render_markdown = None


def api(method: str, path: str, token: str, data: dict | None = None) -> dict | None:
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        data=body,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "free-autonomy-harness",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with _open(req, timeout=30) as resp:
            # Limit response size to 1MB to prevent memory issues
            payload = resp.read(1_000_000)
            return json.loads(payload) if payload else None
    except urllib.error.HTTPError as exc:
        # 404 on DELETE label is fine; other errors we log and swallow
        # so notify never crashes the failure path.
        if exc.code == 404 and method == "DELETE":
            return None
        # Тело ответа GitHub может отражать untrusted-данные (issue,
        # комментарии): печатаем только через redact, как detail.
        # redact ДО среза: иначе секрет на границе 500 остаётся частично.
        err_body = redact(
            exc.read().decode("utf-8", "replace"), extra_secrets=[token]
        )[:500]
        print(f"[notify] api {method} {path} failed: {exc.code} {err_body}", file=sys.stderr)
        return None
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] api {method} {path} error: {redact(str(exc))}", file=sys.stderr)
        return None


def parse_run_name(name: str) -> tuple[str | None, int | None]:
    match = re.search(
        r"agent\s+([a-z0-9_-]+)\s+(?:#|issue-)(\d+)", name or "", re.IGNORECASE
    )
    if not match:
        return None, None
    return match.group(1), int(match.group(2))


STATE_MARKER = "<!-- harness-state v1 -->"

# harness-state.json кладёт work/agent в корень артефакта (out/):
# download-artifact распаковывает его в artifact_dir, но старые/иные
# раскладки могут держать файл в artifact_dir/out/.
AGENT_STATE_NAME = "harness-state.json"
AGENT_STATE_MAX_BYTES = 65536
# Те же пределы, что в core normalize_state: state не раздувает комментарий.
AGENT_STATE_PLAN_MAX_STEPS = 12
AGENT_STATE_PLAN_STEP_CHARS = 500
AGENT_STATE_TEXT_CHARS = 2000
AGENT_STATE_FIELDS = ("iteration", "finished", "plan", "summary", "next")


def _agent_state_path(artifact_dir: Path) -> Path | None:
    for candidate in (
        Path(artifact_dir) / AGENT_STATE_NAME,
        Path(artifact_dir) / "out" / AGENT_STATE_NAME,
    ):
        try:
            if candidate.is_file() and not candidate.is_symlink():
                return candidate
        except OSError:
            continue
    return None


def load_agent_state(artifact_dir: Path) -> dict[str, Any]:
    """Поля harness-state.json агента из артефакта (finished/iteration/plan/summary/next).

    Файл — вывод недоверенного контейнера: читаем bounded, редактируем,
    битый/отсутствующий/симлинк/не-объект — {}. Никогда не роняем notify.
    """
    path = _agent_state_path(artifact_dir)
    if path is None:
        return {}
    try:
        raw = read_regular_bytes(path, AGENT_STATE_MAX_BYTES)
    except OSError:
        return {}
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    state: dict[str, Any] = {}
    iteration = data.get("iteration")
    if isinstance(iteration, bool):
        iteration = None
    if isinstance(iteration, int) and iteration >= 0:
        state["iteration"] = iteration
    elif (
        isinstance(iteration, float)
        and math.isfinite(iteration)
        and iteration >= 0
        and iteration.is_integer()
    ):
        # 1e999/Infinity — валидный JSON-литерал, но int(inf) роняет notify
        # OverflowError; non-finite iteration просто игнорируем.
        state["iteration"] = int(iteration)
    elif isinstance(iteration, str):
        try:
            state["iteration"] = int(float(iteration.strip()))
        except (ValueError, OverflowError):
            pass
    finished = data.get("finished")
    if isinstance(finished, bool):
        state["finished"] = finished
    elif isinstance(finished, str) and finished.strip():
        state["finished"] = redact(finished)[:32]
    plan = data.get("plan")
    steps: list[str] = []
    if isinstance(plan, str):
        steps = [line for line in plan.splitlines() if line.strip()]
    elif isinstance(plan, list):
        steps = [item for item in plan if isinstance(item, str) and item.strip()]
    if steps:
        state["plan"] = [
            redact(step)[:AGENT_STATE_PLAN_STEP_CHARS]
            for step in steps[:AGENT_STATE_PLAN_MAX_STEPS]
        ]
    for key in ("summary", "next"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            state[key] = redact(value)[:AGENT_STATE_TEXT_CHARS]
    return state


def merge_agent_state(updates: dict[str, Any], agent_state: dict[str, Any]) -> dict[str, Any]:
    """Наложить поля агента поверх дефолтов notify (finished агента не затираем)."""
    merged = dict(updates)
    for key in AGENT_STATE_FIELDS:
        if key in agent_state and agent_state[key] is not None:
            merged[key] = agent_state[key]
    return merged


def state_extra(body: str) -> str:
    """Текст ПОСЛЕ ```-блока state (например, cost-отчёт из load_usage).

    Состояние переписывается целиком (PATCH того же комментария): если просто
    перерендерить state, чужой хвост (cost-отчёт прошлого прогона, заметки)
    теряется. Возвращаем хвост, чтобы update_state мог его сохранить.
    """
    marker_at = body.find(STATE_MARKER)
    if marker_at < 0:
        return ""
    rest = body[marker_at + len(STATE_MARKER):]
    open_at = rest.find("```")
    if open_at < 0:
        return ""
    close_at = rest.find("```", open_at + 3)
    if close_at < 0:
        return ""
    return rest[close_at + 3:].strip()


def fetch_comments(token: str, repo: str, issue: int) -> list[dict[str, Any]]:
    comments: list[dict[str, Any]] = []
    page = 1
    max_pages = 10
    while page <= max_pages:
        batch = api(
            "GET",
            f"/repos/{repo}/issues/{issue}/comments?per_page=100&page={page}",
            token,
        ) or []
        comments.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    if page > max_pages:
        print("[progress] reached max pages, some comments may be missed", file=sys.stderr)
    return comments


def load_marked(
    comments: list[dict[str, Any]], marker: str
) -> tuple[dict[str, Any], int | None]:
    """Последний комментарий бота с маркером -> (JSON, id)."""
    bot = os.environ.get("HARNESS_BOT_LOGIN", "").strip() or "free-autonomy-harness-bot[bot]"
    for comment in reversed(comments):
        author = str((comment.get("user") or {}).get("login") or "")
        if bot and author != bot:
            continue
        body = str(comment.get("body") or "")
        if marker not in body:
            continue
        payload = body.split(marker, 1)[1].strip()
        match = re.search(r"```json\s*(.*?)\s*```", payload, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(1).strip())
                if isinstance(parsed, dict):
                    return parsed, int(comment["id"])
            except (ValueError, RecursionError):
                pass
        return {}, int(comment["id"])
    return {}, None


USAGE_FIELDS = ("failure", "api_calls", "completed", "failed", "partial", "turn_exit_reason")
DIAG_ERROR_CHARS = 160

# Gitleaks-отчёт лежит в artifact рядом с meta.json (out/gitleaks.json
# уезжает артефактом harness-output). В state переносим только
# местоположение находки: Match/Secret не публикуем никогда.
GITLEAKS_REPORT = "gitleaks.json"
GITLEAKS_DETAIL_LIMIT = 5
# State живёт в том же комментарии issue, что и detail: без cap подделанный
# или огромный отчёт раздувает комментарий сверх лимита GitHub (65k).
GITLEAKS_STATE_LIMIT = 20
# rule/file приходят из отчёта, который мог быть подделан агентом.
GITLEAKS_FIELD_CHARS = 200
# StartLine оттуда же: огромный int (тысячи цифр) раздул бы state/detail
# выше лимита комментария GitHub 65k. Реальные номера строк на много
# порядков меньше.
GITLEAKS_LINE_MAX = 1_000_000_000
# JSON-файлы артефакта (gitleaks.json, usage-*.json) пишет недоверенный
# контейнер: bounded-чтение без symlink/FIFO и без материализации гиганта.
ARTIFACT_JSON_MAX_BYTES = 4 * 1024 * 1024


def _load_artifact_json(path: Path, *, limit: int = ARTIFACT_JSON_MAX_BYTES) -> Any:
    """Прочитать JSON-файл артефакта: только обычный файл <= limit, без symlink.

    lstat отсекает symlink/каталог/FIFO до open; O_NOFOLLOW|O_NONBLOCK
    закрывают гонку; fstat подтверждает обычный файл и размер. Ошибки
    (OSError/ValueError/UnicodeDecodeError/RecursionError) поднимаются
    вызывающему, который решает fail-soft.
    """
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"artifact file is not a regular file: {path.name}")
    if st.st_size > limit:
        raise ValueError(f"artifact file exceeds {limit} bytes: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"artifact file is not a regular file: {path.name}")
        if fst.st_size > limit:
            raise ValueError(f"artifact file exceeds {limit} bytes: {path.name}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw = handle.read(limit + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > limit:
        raise ValueError(f"artifact file exceeds {limit} bytes: {path.name}")
    return json.loads(raw.decode("utf-8"))


def _read_meta(artifact_dir: Path) -> dict[str, Any] | None:
    """meta.json агента из artifact: обычный файл <= 4MiB, иначе None.

    Артефакт пишет недоверенный контейнер: symlink/FIFO/огромный/битый/
    глубокий meta не должен читать файл хоста и ронять notify; при ошибке
    вызывающий падает обратно на разбор run-name.
    """
    path = Path(artifact_dir) / "meta.json"
    if not path.exists():
        return None
    try:
        data = _load_artifact_json(path)
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def gitleaks_field(value: Any) -> str:
    """Строка отчёта: без переводов строк, с redact и ограничением длины.

    File/RuleID тоже могут содержать секрет (env-значение в пути) — они
    редактируются так же, как detail, а не только Match/Secret.
    """
    text = str(value or "").replace("\n", " ").replace("\r", " ").strip()
    return redact(text)[:GITLEAKS_FIELD_CHARS]


def gitleaks_line(value: Any) -> int | None:
    """StartLine: только не-bool int в разумных границах.

    Огромный int из подделанного отчёта раздувает state/detail выше лимита
    комментария GitHub (65k), поэтому значение ограничено GITLEAKS_LINE_MAX;
    отрицательные и выходящие за границы номера строк бессмысленны.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    if not 0 <= value <= GITLEAKS_LINE_MAX:
        return None
    return value


def gitleaks_findings(artifact_dir: Path) -> list[dict[str, Any]]:
    """Находки gitleaks как [{rule,file,line}] или [] без падения.

    Отчёт пишет scripts/gitleaks_scan.py: JSON-список находок (--redact) или
    объект {"error": ...} при сбое сканера. Берём только RuleID/File/
    StartLine: поля Match/Secret (даже редактированные) в state не попадают.
    Отсутствующий/пустой/битый файл (в т.ч. не-UTF8) — просто []: notify не
    должен падать.
    """
    path = Path(artifact_dir) / GITLEAKS_REPORT
    try:
        data = _load_artifact_json(path)
    except (OSError, ValueError, RecursionError):
        # ValueError покрывает JSONDecodeError/UnicodeDecodeError и лимит
        # длины int; RecursionError — глубокую вложенность; symlink/огромный
        # файл отклоняются до чтения.
        return []
    if not isinstance(data, list):
        return []
    findings: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        rule = gitleaks_field(item.get("RuleID"))
        file = gitleaks_field(item.get("File"))
        line = gitleaks_line(item.get("StartLine"))
        if not rule and not file:
            continue
        findings.append(
            {
                "rule": rule,
                "file": file,
                "line": line,
            }
        )
    return findings


def gitleaks_detail(findings: list[dict[str, Any]]) -> str:
    """Короткая строка для detail: `gitleaks: rule path:line` (без секретов)."""
    parts: list[str] = []
    for item in findings[:GITLEAKS_DETAIL_LIMIT]:
        location = str(item.get("file") or "?")
        if item.get("line") is not None:
            location += f":{item['line']}"
        parts.append(f"{item.get('rule') or 'unknown'} {location}")
    text = "gitleaks: " + "; ".join(parts)
    if len(findings) > GITLEAKS_DETAIL_LIMIT:
        text += f"; +{len(findings) - GITLEAKS_DETAIL_LIMIT} more"
    return text


def load_usage(artifact_dir: Path) -> dict[str, dict[str, Any]]:
    """Прочитать structured Hermes usage-<route>.json, если они есть в artifact."""
    usage: dict[str, dict[str, Any]] = {}
    if not artifact_dir.is_dir():
        return usage
    for path in sorted(artifact_dir.glob("usage-*.json")):
        route = path.name[len("usage-") : -len(".json")]
        try:
            data = _load_artifact_json(path)
        except (OSError, ValueError, RecursionError):
            # Битый/не-UTF8/глубокий/огромный/symlink usage-файл не должен
            # ронять notify (иначе успешный прогон уходит в fatal без publish).
            continue
        if not isinstance(data, dict):
            continue
        picked = {
            key: redact(str(value))[:DIAG_ERROR_CHARS] if key == "failure" else value
            for key in USAGE_FIELDS
            if (value := data.get(key)) is not None
        }
        if picked:
            usage[route] = picked
    return usage


def diagnostic_error(attempt: dict[str, Any], usage: dict[str, Any]) -> str | None:
    """Короткая полезная ошибка без случайного хвоста prompt из stderr.

    Основной источник — structured usage.failure. Старые meta без usage
    поддерживаются, но их сырые multiline/длинные ошибки не публикуются:
    именно там Hermes возвращал фрагменты исходного prompt.
    """
    failure = usage.get("failure")
    if failure:
        return redact(str(failure))[:DIAG_ERROR_CHARS]
    error = str(attempt.get("error") or "").strip()
    if not error or len(error) > DIAG_ERROR_CHARS or "\n" in error or "\r" in error:
        return None
    return redact(error)[:DIAG_ERROR_CHARS]


def route_diagnostics(meta: dict | None, artifact_dir: Path) -> list[dict[str, Any]]:
    """Structured диагностика attempts с compat для старого/отсутствующего meta."""
    attempts = (meta or {}).get("attempts")
    if not isinstance(attempts, list):
        attempts = []
    usage_by_route = load_usage(artifact_dir)
    items: list[dict[str, Any]] = []
    for attempt in attempts:
        if not isinstance(attempt, dict):
            continue
        route = str(attempt.get("route") or "")
        kind = str(attempt.get("kind") or "route")
        usage = usage_by_route.get(route, {}) if kind != "preflight" else {}
        item: dict[str, Any] = {
            "kind": kind,
            "route": route,
            "model": str(attempt.get("model") or ""),
            "exit": attempt.get("exit"),
            "duration_s": attempt.get("duration_s"),
            "last_activity": attempt.get("last_activity"),
            "last_activity_age_s": attempt.get("last_activity_age_s"),
            "error": diagnostic_error(attempt, usage),
        }
        if usage:
            item["usage"] = usage
        items.append(item)
    return items


def summarize_routes(items: list[dict[str, Any]]) -> str:
    """Например: «kimi: HTTP 429 после 52 calls / 4223 s → mistral: success / 840 s»."""
    parts: list[str] = []
    for item in items:
        if item.get("kind") == "preflight":
            continue
        route = str(item.get("route") or "?")
        duration = item.get("duration_s")
        duration_text = ""
        if isinstance(duration, (int, float)) and not isinstance(duration, bool):
            try:
                seconds = float(duration)
            except (OverflowError, ValueError):
                seconds = float("nan")
            if math.isfinite(seconds):
                duration_text = f" / {round(seconds)} s"
        usage = item.get("usage") or {}
        failure = usage.get("failure")
        if failure:
            calls = usage.get("api_calls")
            calls_text = f" после {calls} calls" if isinstance(calls, (int, float)) else ""
            parts.append(f"{route}: {failure}{calls_text}{duration_text}")
        elif item.get("exit") == 0:
            parts.append(f"{route}: success{duration_text}")
        elif item.get("error"):
            parts.append(f"{route}: {item['error']}{duration_text}")
        else:
            parts.append(f"{route}: exit={item.get('exit')}{duration_text}")
    return " → ".join(parts)


def attach_cost_report(notify_body: str, artifact_dir: Path, work_run_url: str = "") -> str:
    """Добавить к тексту уведомления cost-отчёт по usage*.json (P2.3).

    Markdown строит scripts/cost_report.py: только агрегаты calls/tokens/cost,
    без секретов и текста failure. Нет usage-файлов или любая ошибка
    суммирования → исходный текст без изменений: отчёт не должен ронять notify.
    """
    try:
        if summarize is None or render_markdown is None:
            return notify_body
        directory = Path(artifact_dir)
        if not directory.is_dir() or not any(directory.glob("usage*.json")):
            return notify_body
        markdown = render_markdown(summarize(directory), work_run_url=work_run_url).strip()
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] cost report skipped: {redact(f'{type(exc).__name__}: {exc}')}", file=sys.stderr)
        return notify_body
    if not markdown:
        return notify_body
    body = notify_body.rstrip()
    return f"{body}\n\n{markdown}" if body else markdown


def render_state(state: dict[str, Any]) -> str:
    lines = ["## Harness: состояние итерации", ""]
    try:
        max_iterations = int(os.environ.get("HARNESS_MAX_CONTINUES_PER_ISSUE", "30") or "30")
    except ValueError:
        max_iterations = 30
    if state.get("iteration") is not None:
        lines.append(f"- Итерация: **{state['iteration']}** / {max_iterations}")
    if state.get("finished") is not None:
        done = "да ✅" if str(state.get("finished")).lower() in {"1", "true", "yes"} else "нет — работа продолжается"
        lines.append(f"- Завершено: **{done}**")
    sub = state.get("subagents")
    if isinstance(sub, dict):
        calls = sub.get("calls", 0)
        failed = sub.get("failed", 0)
        by_type = sub.get("by_type") or {}
        detail = ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())) if isinstance(by_type, dict) else ""
        lines.append(
            f"- Сабагентов за итерацию: **{calls}**"
            + (f" (неудачных: {failed})" if failed else "")
            + (f" — {detail}" if detail else "")
        )
    plan = state.get("plan")
    if isinstance(plan, list) and plan:
        lines += ["", "План:"] + [f"{i}. {step}" for i, step in enumerate(plan, 1)]
    for key, label in (("summary", "Сделано"), ("next", "Следующий шаг")):
        value = str(state.get(key) or "").strip()
        if value:
            lines.append(f"\n{label}: {value}")
    return (
        "\n".join(lines)
        + "\n\n"
        + STATE_MARKER
        + "\n```json\n"
        + json.dumps(state, indent=2, ensure_ascii=False)
        + "\n```\n"
    )


def update_state(
    token: str, repo: str, issue: int, updates: dict[str, Any], extra_body: str = ""
) -> None:
    """Обновить состояние/план в том же комментарии (PATCH), не создавая новый.

    extra_body — дополнительный markdown в конец комментария (cost-отчёт);
    он не попадает в state JSON, а парсинг маркера не ломает (load_marked
    берёт первый ```json-блок после маркера).
    """
    try:
        comments = fetch_comments(token, repo, issue)
        state, comment_id = load_marked(comments, STATE_MARKER)
        state.update(updates)
        state.setdefault("iteration", 1)
        state.setdefault("finished", False)
        state.setdefault("plan", [])
        body = render_state(state)
        tail = extra_body.strip()
        if not tail and comment_id is not None:
            # Хвост (cost-отчёт прошлого прогона, заметки) не должен затираться,
            # если новое дополнение не передано (например, путь провала).
            for comment in comments:
                if int(comment.get("id", 0)) == comment_id:
                    tail = state_extra(str(comment.get("body") or ""))
                    break
        if tail:
            body = body.rstrip() + "\n\n" + tail
        if comment_id is not None:
            api("PATCH", f"/repos/{repo}/issues/comments/{comment_id}", token, {"body": body})
        else:
            api("POST", f"/repos/{repo}/issues/{issue}/comments", token, {"body": body})
    except Exception as exc:  # noqa: BLE001
        print(f"[state] cannot update issue: {redact(str(exc))}", file=sys.stderr)


def update_progress(
    token: str, repo: str, issue: int, stage: str, state: str, detail: str, url: str = ""
) -> None:
    try:
        comments = fetch_comments(token, repo, issue)
        progress, comment_id = load_marked(comments, MARKER)
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
        run_url = (
            f"{server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
            if os.environ.get("GITHUB_REPOSITORY")
            else ""
        )
        progress[stage] = {
            "state": state,
            "detail": redact(detail)[:300],
            "url": url or run_url,
        }
        rendered = render(progress)
        if comment_id is not None:
            api("PATCH", f"/repos/{repo}/issues/comments/{comment_id}", token, {"body": rendered})
        else:
            api("POST", f"/repos/{repo}/issues/{issue}/comments", token, {"body": rendered})
    except Exception as exc:  # noqa: BLE001
        print(f"[progress] cannot update issue: {redact(str(exc))}", file=sys.stderr)


def kick_core_dispatch() -> None:
    """Пнуть `core / dispatch`: очередь самоподдерживающаяся, без ожидания cron.

    Вызывается после обработки agent-run (и успеха, и fatal): publish уже
    dispatched (или publish невозможен) — следующую задачу надо взять
    немедленно. Живой факт 2026-12-07: schedule у GitHub откладывается на
    часы, и fain#25 ждал очередь >1 часа. Fail-soft: ошибка dispatch не
    меняет результат notify (очередь подхватят cron/events).
    """
    token = os.environ.get("GH_TOKEN", "").strip()
    core_repo = os.environ.get("CORE_REPO", "").strip()
    if not token or not core_repo:
        return
    try:
        ref = (api("GET", f"/repos/{core_repo}", token) or {}).get("default_branch", "main")
        api("POST", f"/repos/{core_repo}/actions/workflows/dispatch.yml/dispatches", token, {"ref": ref})
        print("[notify] core / dispatch kicked (next queue task)")
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] cannot kick dispatch (очередь подхватит cron/events): {redact(str(exc))}", file=sys.stderr)


INTEGRATIONS_DEFAULT_REPO = canonical_repo("connection")
# Мarker события в fah-connection (P4.2): коннектор слушает только его.
INTEGRATIONS_EVENT_TYPE = "harness-event"


def integrations_credentials() -> tuple[str, str]:
    """(token, repo) для repository_dispatch в fah-connection (P4.2).

    Токен обязан быть ОТДЕЛЬНЫМ (INTEGRATIONS_GH_TOKEN c actions:write на
    fah-connection): GH_TOKEN в notify выдаётся App-токеном со scope
    только на core-репозиторий, и dispatch во внешний репо отвечал бы 403.
    Правила:
    - INTEGRATIONS_GH_TOKEN задан (даже пустой) — используется как есть;
      workflow всегда передаёт его явно, поэтому пустое значение = осознанный
      «коннектор отключён» (fail-soft skip, БЕЗ fallback на core-токен);
    - INTEGRATIONS_GH_TOKEN не задан (ручные прогоны вне workflow) — fallback
      на GH_TOKEN только при явном INTEGRATIONS_ALLOW_CORE_TOKEN=1: core-scoped
      токен даёт гарантированный 403 на внешнем репо, поэтому молчаливый
      fallback превратил бы каждый прогон в шум.
    INTEGRATIONS_REPO: не задана -> дефолт, пустая (осознанное отключение)
    -> пустая строка (kick_integrations молча пропустит dispatch).
    """
    dedicated = os.environ.get("INTEGRATIONS_GH_TOKEN")
    if dedicated is not None:
        token = dedicated.strip()
    elif os.environ.get("INTEGRATIONS_ALLOW_CORE_TOKEN", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        token = os.environ.get("GH_TOKEN", "").strip()
    else:
        token = ""
    raw_repo = os.environ.get("INTEGRATIONS_REPO")
    repo = INTEGRATIONS_DEFAULT_REPO if raw_repo is None else raw_repo.strip()
    return token, repo


def integrations_dispatch(repo: str, token: str, payload: dict[str, Any]) -> bool:
    """POST /repos/{repo}/dispatches; True только при успехе (204 без тела).

    Отдельно от api(): api возвращает None и на успехе (пустое тело), и на
    HTTP-ошибке, а для integrations нужен явный статус в логе. Fail-soft:
    403/404 (токен без scope, репо нет) и любая сеть — только строка в
    stderr, исключение наружу не поднимается и notify не ломает.
    """
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/dispatches",
        data=json.dumps(payload).encode(),
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "free-autonomy-harness",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with _open(req, timeout=30) as resp:
            resp.read(1_000_000)
            return True
    except urllib.error.HTTPError as exc:
        # Тело ответа GitHub может отражать untrusted-данные и токен:
        # redact до среза, чтобы секрет на границе не утёк префиксом.
        body = redact(
            exc.read().decode("utf-8", "replace"), extra_secrets=[token]
        )[:300]
        print(
            f"[notify] integrations dispatch failed: {exc.code} {body} (не влияет на цикл)",
            file=sys.stderr,
        )
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] integrations dispatch error: {redact(str(exc))} (не влияет на цикл)", file=sys.stderr)
        return False


def kick_integrations(event_type: str, title: str, detail: str = "", url: str = "") -> None:
    """P4.2: событие в fah-connection (Telegram и др.), fail-soft.

    repository_dispatch типа `harness-event` с payload {type,title,detail,url}.
    Токен — отдельный INTEGRATIONS_GH_TOKEN (см. integrations_credentials):
    основной GH_TOKEN имеет scope только на core. Недоступность коннектора
    (403/404/сеть) и пустой INTEGRATIONS_REPO не влияют на цикл.
    """
    token, repo = integrations_credentials()
    if not token or not repo:
        print("[notify] integrations skipped: нет токена или репо (fail-soft)", file=sys.stderr)
        return
    payload = {
        "event_type": INTEGRATIONS_EVENT_TYPE,
        "client_payload": {
            "type": event_type,
            "title": title,
            "detail": detail,
            "url": url,
        },
    }
    if integrations_dispatch(repo, token, payload):
        print(f"[notify] integrations kicked: {event_type}")


def main() -> int:
    try:
        result = _main()
    except Exception as exc:  # noqa: BLE001
        # Never crash notify: update progress to failed and return 0 so
        # the workflow shows green and core/publish can still be triggered manually.
        print(f"[notify] fatal: {type(exc).__name__}: {redact(str(exc))}", file=sys.stderr)
        # Best effort to mark agent as failed in issue.
        try:
            event_path = os.environ.get("GITHUB_EVENT_PATH")
            if event_path and Path(event_path).exists():
                event_max_bytes = 4 * 1024 * 1024
                event = loads_bounded(
                    read_regular_bytes(event_path, event_max_bytes).decode("utf-8"),
                    max_chars=event_max_bytes,
                )
                run = event.get("workflow_run") or {}
                run_id = run.get("id")
                token = os.environ.get("GH_TOKEN", "").strip()
                core_repo = os.environ.get("CORE_REPO", "").strip()
                work_repo = os.environ.get("WORK_REPO", "").strip() or run.get("repository", {}).get("full_name", "")
                artifact_dir = Path(os.environ.get("ARTIFACT_DIR", "artifact"))
                target, issue = None, None
                meta = _read_meta(artifact_dir)
                if meta is not None:
                    target = str(meta.get("target") or "") or None
                    try:
                        issue = int(meta["issue"]) if meta.get("issue") is not None else None
                    except (TypeError, ValueError, OverflowError):
                        issue = None
                if not target or not issue:
                    target, issue = parse_run_name(str(run.get("name") or ""))
                if target and issue and token and core_repo:
                    agent_url = str(run.get("html_url") or "")
                    detail = redact(f"{type(exc).__name__}: {exc}")[:300]
                    update_progress(token, core_repo, issue, "agent", "failed", detail, url=agent_url)
                    update_state(
                        token,
                        core_repo,
                        issue,
                        {
                            "finished": False,
                            "summary": detail,
                            "next": "Исправить ошибку notify и повторить прогон.",
                        },
                    )
        except Exception:
            pass
        result = 0
    # Самоподдерживающаяся очередь: следующий агент стартует сразу после
    # notify, а не по ненадёжному cron (см. kick_core_dispatch).
    kick_core_dispatch()
    return result


def _main() -> int:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path or not Path(event_path).exists():
        print("error: GITHUB_EVENT_PATH is missing", file=sys.stderr)
        return 1
    event_max_bytes = 4 * 1024 * 1024
    try:
        event = loads_bounded(
            read_regular_bytes(event_path, event_max_bytes).decode("utf-8"),
            max_chars=event_max_bytes,
        )
    except (OSError, ValueError, RecursionError) as exc:
        print(f"error: cannot read GITHUB_EVENT_PATH: {type(exc).__name__}", file=sys.stderr)
        return 1
    run = event.get("workflow_run") or {}
    run_id = run.get("id")
    if not run_id:
        print("error: workflow_run.id is missing", file=sys.stderr)
        return 1

    token = os.environ.get("GH_TOKEN", "").strip()
    core_repo = os.environ.get("CORE_REPO", "").strip()
    work_repo = os.environ.get("WORK_REPO", "").strip() or run.get("repository", {}).get("full_name", "")
    if not token or not core_repo:
        print("error: GH_TOKEN and CORE_REPO are required", file=sys.stderr)
        return 1

    artifact_dir = Path(os.environ.get("ARTIFACT_DIR", "artifact"))
    target: str | None = None
    issue: int | None = None
    meta: dict | None = _read_meta(artifact_dir)
    if meta is not None:
        target = str(meta.get("target") or "") or None
        try:
            issue = int(meta["issue"]) if meta.get("issue") is not None else None
        except (TypeError, ValueError, OverflowError):
            issue = None
    if not target or not issue:
        target, issue = parse_run_name(str(run.get("name") or ""))

    if not issue and meta is not None and meta.get("task_kind"):
        # Issue-less прогон (task_spec/ветка PR): issue-ветки и publish-контура
        # здесь нет, а выдумывать issue нельзя. Артефакт остаётся для
        # review-fix/task-runner wiring, который пушит head сам.
        print(
            f"issue-less agent run {run_id} "
            f"({meta.get('task_kind')}): publish skipped"
        )
        return 0

    if not target or not issue:
        print(f"error: cannot determine target/issue from run {run_id}", file=sys.stderr)
        return 1

    # Ссылка именно на агента, а не на сам workflow_run notify.
    agent_url = str(run.get("html_url") or "")
    conclusion = str(run.get("conclusion") or "")
    meta_status = str((meta or {}).get("status") or "")
    # partial — маршруты не завершились, но правки сохранены и патч отдан:
    # это не «успех», но и не пустота, публикацию запускать надо.
    failed = conclusion != "success" or (
        meta is not None and meta_status not in ("success", "partial")
    )
    subagents = (meta or {}).get("subagents") or {}
    if not isinstance(subagents, dict):
        subagents = {}
    sub_calls = subagents.get("calls")
    try:
        sub_calls = int(sub_calls or 0)
    except (TypeError, ValueError):
        sub_calls = 0
    diagnostics = route_diagnostics(meta, artifact_dir)
    chain_summary = summarize_routes(diagnostics)
    # Авторитетный state агента из артефакта (export_harness_state в
    # run_chain): finished/iteration/plan/summary/next не затираем дефолтами.
    agent_state = load_agent_state(artifact_dir)
    if failed:
        # Не публикуем сырые attempt.error: в старых meta это хвост stderr,
        # который мог содержать значительную часть prompt. Вместо него —
        # structured route/exit/duration/usage diagnostics.
        meta_error = diagnostic_error(meta or {}, {})
        gitleaks = gitleaks_findings(artifact_dir)
        detail = (
            f"work/agent завершился с `{conclusion or 'unknown'}`"
            + (f": {meta_error}" if meta_error else "")
            + (f". Маршруты: {chain_summary}" if chain_summary else "")
        )
        if gitleaks:
            # Следующий прогон иначе не видит, что именно заблокировал гейт:
            # gitleaks-лог остаётся только в артефакте.
            detail += f". {gitleaks_detail(gitleaks)}"
        # Один redact на финальный detail: rule/file уже отредактированы при
        # извлечении, но склейка не должна пронести секрет из отчёта.
        detail = redact(detail)
        # Действие — изменение комментария: один живой progress-комментарий
        # обновляется на месте. Отдельный failure-комментарий каждый раз
        # создавал дубли и оставлял issue без внятного диагноза.
        api("DELETE", f"/repos/{core_repo}/issues/{issue}/labels/harness%3Aactive", token)
        api(
            "POST",
            f"/repos/{core_repo}/issues/{issue}/labels",
            token,
            {"labels": ["harness:failed"]},
        )
        update_progress(token, core_repo, issue, "agent", "failed", detail[:300], url=agent_url)
        # Состояние обязано остаться в issue и при провале: иначе задача
        # «пустая», план не виден, а восстановление требует ручного действия.
        # Важно не оставить ledger от прошлого успешного прогона: это и было
        # источником «state говорит об одном run, ошибка о другом».
        update_state(
            token,
            core_repo,
            issue,
            merge_agent_state(
                {
                    "run_id": str(run_id),
                    "work_run_url": agent_url,
                    "publish_run_url": "",
                    "finished": False,
                    "summary": detail[:600],
                    "route_diagnostics": diagnostics,
                    # Ключ пишем ВСЕГДА: update_state делает update поверх
                    # прошлого состояния, и без пустого списка находки прошлого
                    # прогона висели бы вечно («стейл»).
                    "gitleaks": gitleaks[:GITLEAKS_STATE_LIMIT],
                    "subagents": {**subagents, "calls": sub_calls},
                    "next": "Устранить причину падения и вернуть задачу в очередь (`harness:task`).",
                },
                agent_state,
            ),
        )
        print(f"agent failed, publish skipped: {detail}")
        kick_integrations("agent_failed", f"[{target}] #{issue}", detail=detail, url=agent_url)
        return 0

    route = str((meta or {}).get("route") or "unknown")
    model = str((meta or {}).get("model") or "unknown")
    attempt_items = (meta or {}).get("attempts") or []
    if not isinstance(attempt_items, list):
        attempt_items = []
    main_attempts = sum(
        1
        for item in attempt_items
        if isinstance(item, dict) and item.get("kind") != "preflight"
    )
    partial = meta_status == "partial"
    partial_files = (meta or {}).get("files") or []
    if not isinstance(partial_files, list):
        partial_files = []
    update_progress(
        token,
        core_repo,
        issue,
        "agent",
        "done",
        f"route={route}, model={model}, "
        f"attempts={main_attempts}, subagents={sub_calls}"
        + (f", маршруты: {chain_summary}" if chain_summary else "")
        + (f", частичный результат: {len(partial_files)} file(s)" if partial else ""),
        url=agent_url,
    )
    update_state(
        token,
        core_repo,
        issue,
        merge_agent_state(
            {
                "run_id": str(run_id),
                "work_run_url": agent_url,
                "publish_run_url": "",
                "summary": (
                    (chain_summary + " (частичный результат)")
                    if partial and chain_summary
                    else (chain_summary or f"success via {route}")
                ),
                "route_diagnostics": diagnostics,
                # Успех тоже чистит находки прошлого провала: state описывает
                # текущий прогон, а не историю.
                "gitleaks": [],
                "subagents": {**subagents, "calls": sub_calls},
            },
            agent_state,
        ),
        # P2.3: cost-отчёт по usage*.json — в тот же state-комментарий issue,
        # чтобы стоимость прогона была видна без скачивания артефакта.
        extra_body=attach_cost_report("", artifact_dir, work_run_url=agent_url),
    )
    update_progress(
        token,
        core_repo,
        issue,
        "patch",
        "done",
        "патч собран" if not partial else "патч собран (частичный результат)",
        url=agent_url,
    )
    update_progress(
        token, core_repo, issue, "verify", "running", "guard и verify target", url=agent_url
    )

    ref = (api("GET", f"/repos/{core_repo}", token) or {}).get("default_branch", "main")
    api(
        "POST",
        f"/repos/{core_repo}/actions/workflows/publish.yml/dispatches",
        token,
        {
            "ref": ref,
            "inputs": {
                "target": target,
                "issue": str(issue),
                "run_id": str(run_id),
                "work_repo": work_repo,
            },
        },
    )
    print(f"dispatched publish: {target} #{issue} run={run_id}")
    kick_integrations(
        "publish_dispatched",
        f"[{target}] #{issue}",
        detail=chain_summary or f"success via {route}",
        url=agent_url,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
