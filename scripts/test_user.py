#!/usr/bin/env python3
"""A2: тестирующий юзер — LLM-ревьюер проекта с точки зрения пользователя.

Это НЕ детерминированный сканер: отдельный vision-вызов оценивает живой
проект «глазами пользователя» (скриншоты страниц + поведение) и предлагает
доработки строго в соответствие с изначальным ишью проекта.

Вход: live URL, ишью проекта (requirements), опционально paths для скриншотов.
Выход: структурированный вердикт (done | continue | new_tasks) + действия:
комментарий в ишью и (в рамках дневного капа) задачи с лейблом harness:backlog.

Доверенные границы: скрипт только читает live-страницы/ишью и пишет
комментарии/ишью. Код он не пишет и в прогоны агента не вмешивается.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from issue_summary import strip_run_summary
from test_user_requests import (
    DuplicateResult,
    LedgerView,
    RequestIdentity,
    append_created_request,
    queued_duplicate_reason,
    reconcile_request_ledger,
    request_identity,
    render_request_marker,
    retry_entry,
    select_witness,
    write_duplicate_results,
    write_request_ledger,
)

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = os.environ.get(
    "HARNESS_TEST_USER_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
# Кап автономии: сколько новых задач за один прогон уходит в очередь.
MAX_TASKS_PER_RUN = int(os.environ.get("HARNESS_TEST_USER_MAX_TASKS", "1"))
MAX_PAGE_BYTES = 2_000_000
MAX_IMAGE_BYTES = 3_500_000  # data URL скриншота в запросе: тяжёлое не прикрепляем
VERDICTS = ("done", "continue", "new_tasks")
# Доказательства из пайплайна: маркеры комментариев бота и кап на блок.
PROGRESS_MARKER = "<!-- harness-progress v1 -->"
HARNESS_DONE_MARKER = "## Harness: готово"
EVIDENCE_HEADER = "## Доказательства из пайплайна"
EVIDENCE_MAX_CHARS = 6000
DEFAULT_BOT_LOGIN = "free-autonomy-harness-bot[bot]"

RUBRIC = """Ты — придирчивый тестовый пользователь проекта. Оцени результат
строго как пользователь: что работает, что сломано, чего не хватает.
Оценивай ТОЛЬКО в рамках изначального требования (issue) — не выдумывай
новый продукт. Скриншоты страниц прилагаются (могут быть обрезаны по весу).
Ответ — ТОЛЬКО JSON без markdown-обёрток:
{
  "verdict": "done" | "continue" | "new_tasks",
  "aligned_with_issue": true|false,
  "good": ["что работает хорошо"],
  "broken": ["что сломано или раздражает, с шагом воспроизведения"],
  "missing": ["чего не хватает относительно изначального ишью"],
  "tasks": [
    {"key": "project.action", "title": "коротко", "details": "что сделать и как проверить",
     "priority": "high|medium|low", "from_issue": true}
  ]
}
verdict: done = ишью полностью закрыто результатом; continue = у текущего
ишью остались пробелы; new_tasks = основное сделано, но найдены доработки.
key — короткий канонический идентификатор intent в scope проекта, например
console.create_repository. Для того же действия key должен совпадать; разные
действия (создание репозитория и управление ключами) получают разные key.
"""


FACTS_MAX_CHARS = 4000
FACTS_MAX_ITEMS = 10
RENAME_PAIRS_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "test-user-rename-pairs.yml"
)
_URL_RE = re.compile(r"https?://[^\s\"'<>\)\]]+")
_URL_RULE_TEMPLATE = (
    "Правило URL: Текущий живой URL проекта: {live_url}. "
    "Все остальные URL в ишью, SPEC.md, исторических комментариях и старых "
    "вердиктах помечены как historical/renamed. Не сообщай о них как о поломке "
    "текущего продукта и не требуй их починки; расхождение по ссылке допустимо "
    "только для текущего URL. Если текущий URL недоступен (unreachable) — это "
    "«не проверено», а не «сломано»."
)
_REPO_RULE = (
    "Правило репозитория: Не утверждай, что репозиторий не существует, на "
    "основании 403/404 или сетевой ошибки. Наличие target-репозитория проверяет "
    "харнесс target-scoped `TARGET_TOKEN` (не issue-токеном). Запрос «создать "
    "репозиторий» при уже существующем репозитории противоречив, только если в "
    "нём нет UI/кнопки/формы; если просят интерфейс, наличие репозитория не "
    "отменяет находку."
)


def normalize_url(url: str) -> str:
    """Канонический вид URL для сравнения: https, lowercase host, без
    default-порта/fragment/завершающего «/», query отсортирован, пустой
    path = «/».
    """
    raw = str(url or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlparse(raw)
    if not parsed.netloc:
        first = raw.split("/", 1)[0].split("?", 1)[0]
        if raw.startswith("//"):
            parsed = urllib.parse.urlparse(f"https:{raw}")
        elif "." in first:
            parsed = urllib.parse.urlparse(f"https://{raw}")
    if not parsed.netloc or not parsed.hostname:
        return raw.split("#", 1)[0]
    host = parsed.hostname.lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = f"[{host}]" if ":" in host else host
    if port and port not in (80, 443):
        netloc = f"{netloc}:{port}"
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/") or "/"
    query = urllib.parse.urlencode(
        sorted(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)),
        doseq=True,
    )
    return f"https://{netloc}{path}" + (f"?{query}" if query else "")


def _pair_values(pair: Any) -> tuple[str, str]:
    if isinstance(pair, Mapping):
        return str(pair.get("old") or ""), str(pair.get("new") or "")
    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
        return str(pair[0] or ""), str(pair[1] or "")
    return "", ""


def classify_url(
    url: str,
    *,
    live_url: str,
    rename_pairs: Iterable[Any] = (),
) -> str:
    """current | renamed | historical (см. TESTUSER_ACCURACY §2.2)."""
    target = normalize_url(url)
    live = normalize_url(live_url)
    if target and live and target == live:
        return "current"
    for pair in rename_pairs or ():
        old, new = _pair_values(pair)
        if old and new and target == normalize_url(old) and live == normalize_url(new):
            return "renamed"
    return "historical"


def _parse_rename_pairs_text(text: str) -> list[dict[str, str]]:
    """Минимальный stdlib-парсер конфига пар (runtime без PyYAML).

    Формат строго наш: ``version: 1``, ``pairs:``, записи ``- old:``/``new:``.
    Любой битый/неполный вход -> [] (fail-soft: rename не подтверждён).
    """
    pairs: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    in_pairs = False
    seen_pairs_key = False

    def clean(value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'":
            cleaned = cleaned[1:-1]
        return cleaned.strip()

    def flush() -> bool:
        nonlocal current
        if current is None:
            return True
        if not current.get("old") or not current.get("new"):
            return False
        pairs.append({"old": current["old"], "new": current["new"]})
        current = None
        return True

    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("version:"):
            if clean(line.split(":", 1)[1]) != "1":
                return []
            continue
        if line.startswith("pairs:"):
            in_pairs = True
            seen_pairs_key = True
            continue
        if not in_pairs:
            continue
        if line == "-" or line.startswith("- "):
            if not flush():
                return []
            current = {}
            line = line[1:].strip()
            if not line:
                continue
        if ":" not in line:
            return []
        key, _, value = line.partition(":")
        key = key.strip()
        if key not in ("old", "new"):
            return []
        if current is None:
            current = {}
        current[key] = clean(value)
    if not flush() or not seen_pairs_key:
        return []
    return pairs


def load_rename_pairs(path: Path | str | None = None) -> list[dict[str, str]]:
    """Пары old->new из config/test-user-rename-pairs.yml; fail-soft -> []."""
    try:
        text = (
            Path(path) if path is not None else RENAME_PAIRS_PATH
        ).read_text(encoding="utf-8")
    except OSError:
        return []
    try:
        import yaml  # type: ignore[import-not-found]  # optional in runtime
    except Exception:  # noqa: BLE001 — в workflow yaml нет, есть stdlib-парсер
        return _parse_rename_pairs_text(text)
    try:
        data = yaml.safe_load(text)
    except Exception:  # noqa: BLE001 — битый файл = пустые пары, не crash
        return []
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(data.get("pairs"), list)
    ):
        return []
    pairs: list[dict[str, str]] = []
    for item in data["pairs"]:
        if not isinstance(item, Mapping):
            return []
        old = str(item.get("old") or "").strip()
        new = str(item.get("new") or "").strip()
        if not old or not new:
            return []
        pairs.append({"old": old, "new": new})
    return pairs


def _finding_texts(findings: Any) -> list[str]:
    if findings is None:
        return []
    if isinstance(findings, str):
        return [findings]
    if isinstance(findings, Mapping):
        texts = [str(findings.get("text") or "")] if findings.get("text") else []
        for key in ("good", "broken", "missing"):
            texts.extend(str(item) for item in (findings.get(key) or []))
        for task in findings.get("tasks") or []:
            if isinstance(task, Mapping):
                texts.extend(
                    str(task.get(key) or "") for key in ("title", "details")
                )
            else:
                texts.append(str(task))
        return [text for text in texts if text]
    texts = []
    for item in findings:
        if isinstance(item, Mapping):
            for key in ("text", "title", "details", "body"):
                if item.get(key):
                    texts.append(str(item[key]))
        else:
            texts.append(str(item))
    return texts


def extract_urls(findings: Any) -> list[str]:
    """URL из текстов находок (regex), без дублей, в порядке первого входа."""
    seen: dict[str, None] = {}
    for text in _finding_texts(findings):
        for match in _URL_RE.finditer(text):
            url = match.group(0).rstrip(".,;:!?")
            if url:
                seen.setdefault(url, None)
    return list(seen)


def build_run_facts(
    *,
    live_url: str,
    live_url_status: int,
    target_repo: str,
    repo_exists: bool | None,
    findings: Any = (),
    rename_pairs: Iterable[Any] = (),
    ledger: Mapping[str, Any] | None = None,
    witnesses: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Компактные факты прогона (§1.3): поля есть всегда, лимиты соблюдены.

    URL из ``findings`` только классифицируются — здесь никто ничего не
    фетчит; фетчится только ``args.live_url`` в main.
    """
    live = str(live_url or "")
    repo = str(target_repo or "").strip()
    try:
        status = int(live_url_status)
    except (TypeError, ValueError):
        status = 0
    # False допустим только при явно не объявленном target repo (§1.3/§2.4).
    exists: bool | None = False if not repo else repo_exists
    urls: list[dict[str, Any]] = []
    for url in extract_urls(findings)[:FACTS_MAX_ITEMS]:
        role = classify_url(url, live_url=live, rename_pairs=rename_pairs)
        entry: dict[str, Any] = {"url": url, "role": role}
        if role == "renamed":
            entry["current"] = live
        urls.append(entry)
    ledger_facts: dict[str, int] = {}
    if isinstance(ledger, Mapping):
        for key in ("unresolved", "witnesses", "canonical"):
            if key in ledger:
                try:
                    ledger_facts[key] = int(ledger[key])  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    pass
    witness_facts: list[dict[str, Any]] = []
    for witness in witnesses or ():
        if len(witness_facts) >= FACTS_MAX_ITEMS:
            break
        if isinstance(witness, Mapping):
            item: dict[str, Any] = {}
            ref = witness.get("ref") or witness.get("duplicate_of")
            if ref:
                item["ref"] = str(ref)
            witness_class = witness.get("class") or witness.get("witness_class")
            if witness_class:
                item["class"] = str(witness_class)
            if witness.get("state_reason") is not None:
                item["state_reason"] = str(witness["state_reason"])
            if "retry" in witness:
                item["retry"] = bool(witness["retry"])
            witness_facts.append(item)
        else:
            witness_facts.append({"ref": str(witness)})
    facts: dict[str, Any] = {
        "live_url": live,
        "live_url_status": status,
        "target_repo": repo,
        "repo_exists": exists,
        "urls": urls,
        "ledger": ledger_facts,
        "witnesses": witness_facts,
    }
    while len(json.dumps(facts, ensure_ascii=False)) > FACTS_MAX_CHARS:
        if facts["witnesses"]:
            facts["witnesses"].pop()
        elif facts["urls"]:
            facts["urls"].pop()
        else:
            break
    return facts


def rubric_with_facts(facts: Mapping[str, Any] | str | None) -> str:
    """RUBRIC + два правила §3 дословно + блок фактов. Константу не трогаем."""
    if isinstance(facts, str):
        facts_dict: Mapping[str, Any] = {"live_url": facts}
    else:
        facts_dict = facts or {}
    live_url = str(facts_dict.get("live_url") or "")
    rules = _URL_RULE_TEMPLATE.replace("{live_url}", live_url) + "\n\n" + _REPO_RULE
    facts_block = json.dumps(facts_dict, ensure_ascii=False, indent=2)
    return f"{RUBRIC.rstrip()}\n\n{rules}\n\n## Факты прогона\n{facts_block}\n"


_URL_DOWN_RE = re.compile(
    r"недоступ|не открывается|не работает|не грузится|лежит|упал|сломан|"
    r"404|500|unreachable|broken|down\b|not working|does not load",
    re.I,
)
_REPO_TERM_RE = re.compile(r"репозитор|repository|\brepo\b", re.I)
_REPO_CREATE_RE = re.compile(r"созд|добав|нуж|треб|create|add|\bnew\b", re.I)
_REPO_ABSENT_RE = re.compile(
    r"репозитор\w*\s+(нет|отсутств|не существует)|(?:нет|не существует)\s+"
    r"репозитор|no such repo|does not exist|doesn't exist|missing repo|"
    r"repository does not exist",
    re.I,
)
_UI_TERM_RE = re.compile(
    r"кнопк|форм|интерфейс|страниц|экран|dashboard|\bui\b|\binterface\b|"
    r"\bbutton\b|\bform\b|\bpage\b|\bscreen\b",
    re.I,
)


def live_url_finding_disposition(
    text: str,
    facts: Mapping[str, Any] | None,
    *,
    rename_pairs: Iterable[Any] = (),
) -> str:
    """contradicted | unverified | historical_url | "" для URL-находки (§2.2).

    contradicted — только текущий URL, ответ 2xx и претензия «недоступен»;
    содержательные претензии (missing feature) 2xx не опровергает.
    """
    urls = extract_urls([str(text or "")])
    if not urls:
        return ""
    live_url = str((facts or {}).get("live_url") or "")
    roles = [
        classify_url(url, live_url=live_url, rename_pairs=rename_pairs)
        for url in urls
    ]
    if "current" not in roles:
        return "historical_url"
    if not _URL_DOWN_RE.search(str(text or "")):
        return ""
    try:
        status = int((facts or {}).get("live_url_status") or 0)
    except (TypeError, ValueError):
        status = 0
    if status == 0:
        return "unverified"
    if 200 <= status < 300:
        return "contradicted"
    return ""


def _is_repo_creation_claim(text: str) -> bool:
    for match in _REPO_TERM_RE.finditer(text):
        window = text[max(0, match.start() - 48) : match.end() + 48]
        if _REPO_CREATE_RE.search(window) or _REPO_ABSENT_RE.search(window):
            return True
    return False


def repo_finding_disposition(text: str, exists: bool | None) -> str:
    """contradicted | related_to_existing_repo | unverified | "" (§2.4, T13)."""
    value = str(text or "")
    if not _is_repo_creation_claim(value):
        return ""
    if exists is None:
        return "unverified"
    if exists is True:
        return (
            "related_to_existing_repo" if _UI_TERM_RE.search(value) else "contradicted"
        )
    return ""


def finding_dispositions(
    verdict: Mapping[str, Any],
    facts: Mapping[str, Any] | None,
    *,
    rename_pairs: Iterable[Any] = (),
) -> list[dict[str, Any]]:
    """Дисклеймеры фактов по broken/missing: только непустые, ничего не удаляя."""
    out: list[dict[str, Any]] = []
    for kind in ("broken", "missing"):
        for text in verdict.get(kind) or []:
            value = str(text)
            disposition = live_url_finding_disposition(
                value, facts, rename_pairs=rename_pairs
            ) or repo_finding_disposition(
                value, (facts or {}).get("repo_exists")  # type: ignore[arg-type]
            )
            if disposition:
                out.append(
                    {"kind": kind, "text": value, "disposition": disposition}
                )
    return out


def fetch_url(url: str, timeout: int = 45) -> tuple[int, bytes]:
    """Живая страница; сетевой сбой не роняет прогон: (0, b"") + лог."""
    req = urllib.request.Request(url, headers={"User-Agent": "harness-test-user/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(MAX_PAGE_BYTES)
    except urllib.error.HTTPError as exc:  # подкласс URLError — первым
        return exc.code, exc.read(MAX_PAGE_BYTES)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # Live-страница — обогащение ревью, а не условие: DNS/timeout/TLS
        # не должны отменять вердикт по ишью.
        print(f"[test-user] live URL unreachable: {url}: {exc}", file=sys.stderr)
        return 0, b""


def collect_screenshots(out_dir: Path, live_url: str) -> list[Path]:
    """Скриншоты живых страниц: desktop + mobile (Playwright, если доступен)."""
    script = out_dir / "_shoot.py"
    script.write_text(
        f"""
import sys
from playwright.sync_api import sync_playwright
url = {live_url!r}
out = {str(out_dir)!r}
with sync_playwright() as p:
    browser = p.chromium.launch()
    for name, viewport in (("desktop", {{"width": 1440, "height": 900}}),
                           ("mobile", {{"width": 390, "height": 844}})):
        page = browser.new_page(viewport=viewport)
        try:
            page.goto(url, timeout=30000, wait_until="networkidle")
        except Exception as exc:
            print(f"goto warning: {{exc}}", file=sys.stderr)
        page.wait_for_timeout(1200)
        page.screenshot(path=f"{{out}}/shot-{{name}}.png", full_page=True)
        page.close()
    browser.close()
""",
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [sys.executable, str(script)], text=True, capture_output=True, timeout=240
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        # Скриншоты опциональны: таймаут/сбой playwright-процесса не должен
        # отменять ревью. Частично снятые кадры всё равно забираем.
        print(
            f"[test-user] screenshots unavailable: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return sorted(out_dir.glob("shot-*.png"))
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
    return sorted(out_dir.glob("shot-*.png"))


def image_data_url(path: Path) -> str | None:
    """Скриншот → data URL; тяжёлые не убивают запрос (лимит на размер)."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data or len(data) > MAX_IMAGE_BYTES:
        return None
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def html_digest(html: bytes, limit: int = 4000) -> str:
    """Компактная выжимка страницы для текстовых моделей (без картинок)."""
    text = html.decode("utf-8", "replace")
    title = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
    parts = [f"page title: {title.group(1).strip()[:200]}" if title else "page title: —"]
    for tag in ("h1", "h2", "h3", "button", "a", "label"):
        found = re.findall(rf"<{tag}[^>]*>(.*?)</{tag}>", text, re.S | re.I)
        items = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", f)).strip() for f in found]
        items = [i for i in items if i][:15]
        if items:
            parts.append(f"{tag}: " + "; ".join(items))
    body = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
    body = re.sub(r"<style.*?</style>", " ", body, flags=re.S | re.I)
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"\s+", " ", body).strip()
    parts.append("visible text: " + body[:limit])
    return "\n".join(parts)[: limit + 500]


def collect_evidence(
    gh: GitHub,
    issue_repo: str,
    issue: int,
    bot_login: str = DEFAULT_BOT_LOGIN,
) -> str:
    """Доказательства из пайплайна: что уже проверено/смержено, по комментариям бота.

    Тестирующий юзер видит только issue body и просит «показать typecheck/build/
    verify-live», хотя пайплайн уже отчитался в комментариях ишью. Достаём тела
    комментариев бота: маркер harness-progress (стадии verify/external/merge/
    deploy) и финальное «Harness: готово» (маршрут, файлы, verify). Свежие
    первыми, машинные маркеры в блок не выносятся — секция их заменяет.
    Пустая строка = доказательств нет, секцию добавлять нечего.
    """
    try:
        comments = gh.get_comments(issue_repo, issue)
    except Exception as exc:  # noqa: BLE001 — доказательства опциональны для ревью
        print(f"[test-user] evidence: get_comments failed: {exc}", file=sys.stderr)
        return ""
    chunks: list[str] = []
    for comment in sorted(
        comments or [],
        key=lambda c: (str(c.get("created_at") or ""), int(c.get("id") or 0)),
        reverse=True,
    ):
        login = str((comment.get("user") or {}).get("login") or "")
        if login != bot_login:
            continue
        body = str(comment.get("body") or "").strip()
        if not body:
            continue
        if PROGRESS_MARKER in body:
            body = body.replace(PROGRESS_MARKER, "").strip()
            label = "Прогресс пайплайна (verify/external/merge/deploy)"
        elif HARNESS_DONE_MARKER in body:
            label = "Итог прогона (маршрут, файлы, verify)"
        else:
            continue
        chunks.append(f"### {label}\n{body}")
    if not chunks:
        return ""
    lines = [EVIDENCE_HEADER]
    used = len(EVIDENCE_HEADER)
    for chunk in chunks:
        room = EVIDENCE_MAX_CHARS - used - 2  # 2 символа — разделитель "\n\n"
        if room < 80:
            break
        piece = chunk if len(chunk) <= room else chunk[: room - 1].rstrip() + "…"
        lines.append(piece)
        used += 2 + len(piece)
    return "\n\n".join(lines)


def nvidia_vision_call(
    api_key: str,
    *,
    prompt: str,
    issue_text: str,
    screenshots: list[Path],
    evidence: str = "",
    model: str = DEFAULT_MODEL,
    timeout: int = 180,
) -> str:
    """Один вызов: рубрика + ишью + доказательства пайплайна + скриншоты/дайджест."""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"{prompt}\n\n## Изначальное ишью (requirements)\n{issue_text[:12000]}"}
    ]
    if evidence.strip():
        content[0]["text"] += f"\n\n{evidence.strip()}"
    attached = 0
    if ".vl" in model.lower() or "vl-" in model.lower():
        for shot in screenshots:
            data_url = image_data_url(shot)
            if data_url:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
                attached += 1
        if not attached:
            content[0]["text"] += "\n\n(скриншоты не приложены: слишком тяжёлые)"
    else:
        content[0]["text"] += (
            "\n\n## Скриншоты недоступны для этой текстовой модели\n"
            "Оценивай по выжимке HTML живой страницы ниже (title/заголовки/"
            "кнопки/ссылки/видимый текст):\n"
        )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.2,
        "max_tokens": REVIEW_MAX_TOKENS,
    }
    req = urllib.request.Request(
        NVIDIA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "harness-test-user/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    choices = data.get("choices") or [{}]
    message = choices[0].get("message") or {}
    finish = str((choices[0].get("finish_reason") or "")).strip()
    if finish == "length" and not str(message.get("content") or "").strip():
        # reasoning-модель сожрала весь бюджет на мышление: это видно в логах.
        print(
            "[test-user] warning: finish_reason=length, content empty "
            "(reasoning ate the budget)",
            file=sys.stderr,
        )
    print(
        f"[test-user] model={model} screenshots_attached={attached} "
        f"finish_reason={finish!r} content_len={len(str(message.get('content') or ''))}",
        file=sys.stderr,
    )
    return str(message.get("content") or "")


DEFAULT_MODEL_CHAIN = (
    "nvidia/nemotron-3.5-super-vl-120b-a12b,"  # vision: скриншоты
    "moonshotai/kimi-k3.1-pro,"                # текст: дайджест HTML
    "minimaxai/minimax-m3.1-flash,"
    "mistralai/mistral-large-4-1t-a52b,"
)
# Nemotron VL — reasoning-модель: при max_tokens=2048 всё съедало мышление
# (finish_reason=length, content пустой). Даём запас.
REVIEW_MAX_TOKENS = 6144


def review_with_fallback(
    api_key: str,
    *,
    prompt: str,
    issue_text: str,
    screenshots: list[Path],
    html: bytes,
    models: list[str],
    evidence: str = "",
    is_valid: Any = None,
) -> tuple[str, str, list[str]]:
    """Цепочка моделей: VL с картинками, текстовые с дайджестом HTML.

    Возвращает (content, model_used, errors). Пустой content, ошибка API или
    невалидный вердикт (is_valid) — переход к следующей модели; все попытки
    логируются.
    """
    digest = html_digest(html) if html else ""
    errors: list[str] = []
    for model in models:
        model = model.strip()
        if not model:
            continue
        try:
            content = nvidia_vision_call(
                api_key,
                prompt=prompt,
                issue_text=issue_text,
                screenshots=screenshots,
                evidence=evidence,
                model=model,
            )
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:200]}")
            print(f"[test-user] fallback: {errors[-1]}", file=sys.stderr)
            continue
        if not content.strip():
            errors.append(f"{model}: empty content")
            print(f"[test-user] fallback: {errors[-1]}", file=sys.stderr)
            continue
        if is_valid is not None and not is_valid(content):
            errors.append(f"{model}: unparseable verdict: {content[:150]!r}")
            print(f"[test-user] fallback: {errors[-1]}", file=sys.stderr)
            continue
        return content, model, errors
    raise RuntimeError(
        "all review models failed: " + " | ".join(errors or ["no models configured"])
    )


def verdict_is_parseable(text: str) -> bool:
    try:
        parse_verdict(text)
        return True
    except (ValueError, json.JSONDecodeError):
        return False


def parse_verdict(raw: str) -> dict[str, Any]:
    """Достать JSON вердикта; мусорная обёртка не должна ронять разбор."""
    text = str(raw or "").strip()
    if text.startswith("```"):
        parts = text.split("```")
        for part in parts[1::2]:
            part = part.removeprefix("json").strip()
            if part.startswith("{"):
                text = part
                break
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"verdict has no JSON object: {raw[:200]}")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("verdict must be an object")
    verdict = str(data.get("verdict") or "").strip().lower()
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict: {verdict!r}")
    data["verdict"] = verdict
    data["tasks"] = [t for t in (data.get("tasks") or []) if isinstance(t, dict) and str(t.get("title") or "").strip()]
    for key in ("good", "broken", "missing"):
        data[key] = [str(x) for x in (data.get(key) or []) if str(x).strip()]
    return data


VERDICT_COMMENT_MARKER = "<!-- harness-test-user v1 -->"


def render_comment(verdict: dict[str, Any], *, live_url: str, shots: list[Path]) -> str:
    """Комментарий в ишью: вердикт глазами пользователя + находки."""
    head = {
        "done": "✅ Тестовый пользователь: результат соответствует изначальному ишью",
        "continue": "⚠️ Тестовый пользователь: у изначального ишью остались пробелы",
        "new_tasks": "🧪 Тестовый пользователь: основное сделано, найдены доработки",
    }[verdict["verdict"]]
    lines = [f"## {head}", ""]
    aligned = verdict.get("aligned_with_issue")
    if aligned is not None:
        lines.append(
            "- Соответствие изначальному ишью: **"
            + ("да" if aligned else "нет — есть расхождения")
            + "**"
        )
    lines.append(f"- Проверено на живом URL: {live_url}")
    lines.append(f"- Скриншотов проанализировано: {len(shots)}")
    for key, title in (("good", "Работает хорошо"), ("broken", "Сломано/раздражает"),
                       ("missing", "Не хватает относительно ишью")):
        items = verdict.get(key) or []
        if items:
            lines += [f"", f"### {title}"] + [f"- {item}" for item in items[:12]]
    tasks = verdict.get("tasks") or []
    if tasks:
        lines += ["", "### Предложения задач"]
        for task in tasks[:12]:
            priority = str(task.get("priority") or "medium")
            lines.append(
                f"- **{task['title']}** ({priority}): {str(task.get('details') or '').strip()[:400]}"
            )
    lines += [
        "",
        VERDICT_COMMENT_MARKER,
    ]
    return "\n".join(lines)


def _canonical_verdict_comment(body: str) -> str:
    """Текст полного вердикта без маркера и хвостовых пробелов — для дедупа."""
    return "\n".join(
        line.rstrip()
        for line in str(body or "").splitlines()
        if VERDICT_COMMENT_MARKER not in line
    ).strip()


def verdict_comment_exists(
    gh: GitHub,
    repo: str,
    issue: int,
    comment: str,
) -> bool:
    """Проверить, что этот же полный вердикт уже опубликован в issue.

    Живой баг 2026-12-04: ручной повтор test-user трижды добавил на #13 один
    и тот же отчёт. Дневник уже имел дедуп, а учредительное issue — нет.
    Сравнение по каноническому тексту работает и со старыми комментариями,
    где маркер был без дополнительного хэша. Ошибка API fail-open: лучше один
    повторный комментарий, чем потерянный новый вердикт.
    """
    try:
        comments = gh.get_comments(repo, issue)
    except Exception as exc:  # noqa: BLE001 — ревью не должно падать на дедупе
        print(
            f"[test-user] verdict dedup: cannot read {repo}#{issue}: {exc}",
            file=sys.stderr,
        )
        return False
    expected = _canonical_verdict_comment(comment)
    return any(
        VERDICT_COMMENT_MARKER in str(item.get("body") or "")
        and _canonical_verdict_comment(str(item.get("body") or "")) == expected
        for item in comments
    )


DIARY_MARKER = "<!-- test-user:verdict -->"

VERDICT_LABELS = {
    "done": "done ✅",
    "continue": "continue ⚠️",
    "new_tasks": "new_tasks 🧪",
}


def render_diary_note(
    verdict: dict[str, Any],
    *,
    live_url: str,
    alias: str,
    issue_repo: str,
    issue: int,
    queued_count: int,
    date_iso: str,
) -> str:
    """Короткая сводка вердикта для дневника (A3).

    Дневной дайджест (`core/scripts/daily.py`) читает такие комментарии по
    маркеру `<!-- test-user:verdict -->` — отсюда владелец видит, что
    произошло с живыми проектами, не открывая каждый ишью.

    Формат — список `- Ключ: значение`: ключи фиксированы, чтобы дайджест
    мог их разобрать (`parse_test_user_fields`).
    """
    token = str(verdict.get("verdict") or "")
    broken = len(verdict.get("broken") or []) + len(verdict.get("missing") or [])
    lines = [
        DIARY_MARKER,
        "",
        f"- Проект: {alias or '—'}",
        f"- Вердикт: {VERDICT_LABELS.get(token, token or '—')}",
        f"- Дата: {date_iso}",
        f"- Расхождений: {broken}",
        f"- Новых задач: {queued_count}",
        f"- Живой URL: {live_url}",
        f"- Ишью: https://github.com/{issue_repo}/issues/{issue}",
    ]
    return "\n".join(lines) + "\n"


def parse_diary_fields(body: str) -> dict[str, str]:
    """Поля дневниковой сводки `- Ключ: значение` (точный разбор, не substring).

    Дедуп по подстроке ошибался: alias `sand` совпадал с проектом `sandbox`,
    а `fain` — с `fain2`. Первое вхождение ключа выигрывает.
    """
    fields: dict[str, str] = {}
    for line in str(body or "").splitlines():
        match = re.match(r"^- ([^:]+):\s*(.*)$", line.strip())
        if match:
            fields.setdefault(match.group(1).strip(), match.group(2).strip())
    return fields


def diary_note_exists(
    gh: GitHub,
    repo: str,
    issue: int,
    *,
    alias: str,
    date_iso: str,
) -> bool:
    """Есть ли уже сводка по этому проекту за эту дату (дедуп).

    Дневной цикл запускает тест-юзера раз в сутки на проект, но ручные
    перезапуски не должны превращать дневник в спам.
    """
    try:
        comments = gh.get_comments(repo, issue)
    except Exception as exc:  # noqa: BLE001 — дневник не должен ронять ревью
        print(
            f"[test-user] diary dedup: cannot read {repo}#{issue}: {exc}",
            file=sys.stderr,
        )
        return False
    expected_alias = alias or "—"  # render_diary_note пишет «—» без проекта
    for comment in comments:
        body = str(comment.get("body") or "")
        if DIARY_MARKER not in body:
            continue
        fields = parse_diary_fields(body)
        if fields.get("Проект") == expected_alias and fields.get("Дата") == date_iso:
            return True
    return False


def task_body(
    task: dict[str, Any],
    *,
    parent_issue: int,
    parent_repo: str,
    identity: RequestIdentity | None = None,
) -> str:
    # Секция «Done when» — ровно один содержательный критерий: её пункты
    # сопоставляются с выполненными проверками (coverage-отчёт P2.5), поэтому
    # служебные строки («Приоритет», «Источник») живут в отдельной секции.
    details = str(task.get('details') or '').strip()
    marker = render_request_marker(identity) if identity is not None else ""
    marker_block = f"{marker}\n\n" if marker else ""
    return (
        f"{marker_block}"
        f"Задача от тестирующего юзера (автономное ревью проекта).\n\n"
        f"Родитель: {parent_repo}#{parent_issue}\n\n"
        f"## Что сделать\n\n{details[:2000]}\n\n"
        f"## Done when\n\n- [ ] {details[:400]}\n\n"
        f"## Мета\n\n"
        f"- Приоритет: {task.get('priority') or 'medium'}\n"
        f"- Источник: скриншот-ревью живого проекта\n"
    )


def render_spec(issue: dict[str, Any], *, verdict: dict[str, Any] | None = None) -> str:
    """Снимок требований изначального ишью → SPEC.md проекта.

    После вердикта `done` ишью закрывается, но требования не умирают: тестирующий
    юзер продолжает следить за живым проектом от этой спецификации.
    """
    good = "\n".join(f"- {x}" for x in (verdict or {}).get("good", []) if x)
    lines = [
        "# SPEC: требования проекта",
        "",
        "> Автоснимок изначального ишью на момент вердикта «done» тестирующего юзера.",
        "> Источник надзора: тестирующий юзер сверяет живой проект с этим файлом;",
        "> расхождение = новое ишью. Требования здесь не редактируются руками агента.",
        "",
        f"## Изначальное требование ({issue.get('title', '').strip()})",
        "",
        # Требования — это постановка задачи: run-сводка харнеса
        # (harness-summary в теле ишью) в SPEC не переносится.
        strip_run_summary(str(issue.get("body") or ""))[:20000],
    ]
    if good:
        lines += ["", "## Подтверждённо работает (на момент done)", "", good]
    return "\n".join(lines).rstrip() + "\n"


def create_spec_pr(
    gh: GitHub,
    *,
    target_repo: str,
    base_branch: str,
    spec_content: str,
    source_issue: int,
) -> dict[str, Any]:
    """SPEC.md → ветка + commit (contents API) + PR в target-репо.

    Доверенный шаг: спецификацию создаёт workflow тестирующего юзера, а не
    агент; PR оператор может посмотреть, но это data-файл, не код.

    Правила, которые дают живой прогон (были 422 и дубли PR):
    1) ветка стабильная — `harness/spec-<исходное ишью>`, а не с меткой времени:
       повторный вердикт обновляет ту же ветку, а не плодит новые;
    2) обновление файла требует `sha` текущего блоба — без него GitHub
       отвечает 422 «sha can't be empty» (файл уже есть на main);
    3) если SPEC.md уже совпадает с содержимым — PR не создаётся вовсе;
    4) существующая ветка пересобирается от актуального base (живой случай:
       harness-sandbox#15 — ветка осталась на старом base, PR конфликтовал с
       main и снимок терялся).
    """
    # Ветка стабильная: без метки времени (старый `stamp` не используется —
    # снимок обновляет одну и ту же ветку, иначе плодились дубли PR).
    branch = f"harness/spec-{source_issue}"

    # 1) SPEC.md уже совпадает -> делать нечего.
    current = gh.get_file(target_repo, "SPEC.md", ref=base_branch)
    if current is not None and current.strip() == spec_content.strip():
        return {
            "branch": None,
            "commit": None,
            "pr": None,
            "skipped": True,
            "reason": "SPEC.md уже совпадает с требуемым снимком",
        }

    # 2) ветка: создать от base или пересобрать от base.
    base = gh._request("GET", f"/repos/{target_repo}/git/ref/heads/{base_branch}")  # noqa: SLF001
    base_sha = str(base["object"]["sha"])
    try:
        gh._request(  # noqa: SLF001
            "POST",
            f"/repos/{target_repo}/git/refs",
            {"ref": f"refs/heads/{branch}", "sha": base_sha},
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 422:
            raise
        # Ветка уже есть. Раньше снимок дописывался поверх её прежнего
        # коммита — тогда PR упирался в конфликт с main (живой случай:
        # harness-sandbox#15, mergeable_state=dirty) и снимок терялся:
        # merge не проходил, PR закрывался как устаревший.
        # Пересобираем ветку от актуального base — PR снова одно-коммитный
        # и мержится без конфликта.
        ref = gh._request(  # noqa: SLF001
            "GET", f"/repos/{target_repo}/git/ref/heads/{branch}"
        )
        old_sha = str(ref["object"]["sha"])
        if old_sha != base_sha:
            try:
                gh._request(  # noqa: SLF001
                    "PATCH",
                    f"/repos/{target_repo}/git/refs/heads/{branch}",
                    {"sha": base_sha, "force": True},
                )
            except urllib.error.HTTPError as reset_exc:
                # Не смогли пересобрать ветку (нет прав на force-update) —
                # продолжаем со старой ветки, но предупреждаем: PR может
                # конфликтовать с main, merge доделает spec-merge.
                print(
                    f"[test-user] spec: не удалось пересобрать {branch} от base "
                    f"({reset_exc}); PR может конфликтовать с main",
                    file=sys.stderr,
                )

    # 3) запись файла: если он уже есть в ветке — нужен его blob sha.
    payload: dict[str, Any] = {
        "message": f"spec: snapshot requirements from issue #{source_issue}",
        "content": base64.b64encode(spec_content.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    existing: Any = None
    try:
        existing = gh._request(  # noqa: SLF001
            "GET", f"/repos/{target_repo}/contents/SPEC.md?ref={branch}"
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        # файла ещё нет в ветке -> создаём с нуля (без sha)
    if isinstance(existing, dict) and existing.get("sha"):
        payload["sha"] = str(existing["sha"])
    spec_sha = gh._request(  # noqa: SLF001
        "PUT",
        f"/repos/{target_repo}/contents/SPEC.md",
        payload,
    )["commit"]["sha"]

    # 4) PR: если для этой ветки уже есть открытый PR — второй не создаём.
    pulls = gh._request(  # noqa: SLF001
        "GET",
        f"/repos/{target_repo}/pulls?state=open&head={target_repo.split('/', 1)[0]}:{branch}",
    ) or []
    if pulls:
        return {
            "branch": branch,
            "commit": spec_sha,
            "pr": int(pulls[0].get("number") or 0),
            "updated": True,
            "skipped": False,
        }

    pr = gh._request(
        "POST",
        f"/repos/{target_repo}/pulls",
        {
            "title": f"spec: requirements snapshot (issue #{source_issue})",
            "head": branch,
            "base": base_branch,
            "body": (
                "Автоснимок требований проекта тестирующим юзером (этап A2).\n"
                f"Источник: изначальное ишью #{source_issue}, вердикт «done».\n"
                "Дальше надзор живого проекта идёт от этого SPEC.md."
            ),
        },
    )
    return {
        "branch": branch,
        "commit": spec_sha,
        "pr": pr.get("number"),
        "updated": False,
        "skipped": False,
    }


def pick_queued_tasks(verdict: dict[str, Any]) -> list[dict[str, Any]]:
    """Кап автономии: за прогон в очередь уходит максимум MAX_TASKS_PER_RUN."""
    priority_order = {"high": 0, "medium": 1, "low": 2}
    tasks = sorted(
        verdict.get("tasks") or [],
        key=lambda t: priority_order.get(str(t.get("priority") or "medium"), 1),
    )
    return tasks[: max(0, min(MAX_TASKS_PER_RUN, len(tasks)))]


class GitHub:
    """Минимальный клиент для записи вердикта в ишью (stdlib)."""

    def __init__(self, token: str) -> None:
        if not token:
            raise ValueError("GitHub token required for issue writes")
        self.token = token

    def _request(self, method: str, path: str, data: dict[str, Any] | None = None) -> Any:
        req = urllib.request.Request(
            f"https://api.github.com{path}",
            data=json.dumps(data).encode("utf-8") if data is not None else None,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "User-Agent": "harness-test-user/1.0",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            method=method,
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read()
        return json.loads(payload) if payload else None

    def get_issue(self, repo: str, number: int) -> dict[str, Any]:
        return self._request("GET", f"/repos/{repo}/issues/{number}")

    def get_comments(self, repo: str, number: int) -> list[dict[str, Any]]:
        # Пагинация обязательна: иначе долгие issue с >30 комментариями
        # отдают только первую страницу, и свежие вердикты/evidence теряются.
        comments: list[dict[str, Any]] = []
        for page in range(1, 11):  # 1000 комментариев — потолок
            data = self._request(
                "GET", f"/repos/{repo}/issues/{number}/comments?per_page=100&page={page}"
            ) or []
            if not isinstance(data, list):
                break
            comments.extend(item for item in data if isinstance(item, dict))
            if len(data) < 100:
                break
        return comments

    def get_file(self, repo: str, path: str, ref: str = "main") -> str | None:
        """Файл из репозитория (contents API); нет файла → None."""
        try:
            data = self._request("GET", f"/repos/{repo}/contents/{path}?ref={ref}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        content = (data or {}).get("content") or ""
        return base64.b64decode(content).decode("utf-8", "replace") if content else None

    def comment(self, repo: str, number: int, body: str) -> dict[str, Any]:
        return self._request("POST", f"/repos/{repo}/issues/{number}/comments", {"body": body})

    def get_issues(self, repo: str, *, state: str = "all") -> list[dict[str, Any]]:
        """Issues репо с пагинацией; source of truth для request ledger.

        ``state=all`` нужен не только для unresolved, но и для поиска уже
        завершённого дубля. Неверный ответ API считается ошибкой: пустой
        список не должен выглядеть как успешная reconciliation.
        """
        issues: list[dict[str, Any]] = []
        for page in range(1, 101):  # 10 000 issues — защитный потолок
            data = self._request(
                "GET", f"/repos/{repo}/issues?state={state}&per_page=100&page={page}"
            )
            if not isinstance(data, list):
                raise RuntimeError(f"GitHub issues response is not a list: {type(data).__name__}")
            issues.extend(item for item in data if isinstance(item, dict))
            if len(data) < 100:
                return issues
        raise RuntimeError("GitHub issues pagination exceeded 100 pages")

    def get_open_issues(self, repo: str) -> list[dict[str, Any]]:
        """Совместимый helper: только открытые issues."""
        return self.get_issues(repo, state="open")

    def create_issue(
        self, repo: str, title: str, body: str, labels: list[str] | None = None
    ) -> dict[str, Any]:
        data: dict[str, Any] = {"title": title, "body": body}
        if labels:
            data["labels"] = labels
        return self._request("POST", f"/repos/{repo}/issues", data)

    def add_sub_issue(self, repo: str, parent_number: int, child_issue_id: int) -> Any:
        """Привязать созданную задачу к родителю как саб-ишью (A4).

        child_issue_id — внутренний числовой id issue (поле "id" из ответа
        API), а не его номер. Линковка — опциональное обогащение: любая
        ошибка (в т.ч. 404/403/422 от API) глотается с логом в stderr и
        возвращает None, чтобы не ронять ревью из-за декоративной связи.
        """
        try:
            return self._request(
                "POST",
                f"/repos/{repo}/issues/{parent_number}/sub_issues",
                {"sub_issue_id": child_issue_id},
            )
        except Exception as exc:  # noqa: BLE001 — линковка не должна ронять ревью
            print(
                f"[test-user] add_sub_issue: {repo}#{parent_number} <- "
                f"{child_issue_id}: {type(exc).__name__}: {str(exc)[:200]}",
                file=sys.stderr,
            )
            return None

    def reopen_issue(self, repo: str, number: int) -> Any:
        """Переоткрыть issue (A4: родитель живёт, пока есть открытые дети)."""
        return self._request("PATCH", f"/repos/{repo}/issues/{number}", {"state": "open"})

    def remove_label(self, repo: str, number: int, name: str) -> Any:
        """Снять лейбл с issue."""
        return self._request(
            "DELETE", f"/repos/{repo}/issues/{number}/labels/{name.replace(':', '%3A')}"
        )


def repo_exists(target_repo: str, target_token: str) -> bool | None:
    """True — repo есть (200); None — unknown; False — repo не объявлен (§2.4).

    Проверка — только target-scoped ``TARGET_TOKEN``: ``GH_TOKEN``/issue-токен
    сюда не передаётся и fallback на него запрещён. Сетевые 403/404/ошибки и
    отсутствие токена — ``None`` (unknown), никогда ``False``.
    """
    repo = str(target_repo or "").strip()
    if not repo:
        return False
    token = str(target_token or "").strip()
    if not token:
        return None
    try:
        GitHub(token)._request("GET", f"/repos/{repo}")  # noqa: SLF001
    except urllib.error.HTTPError:
        return None
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    return True


def dispatch_spec_merge(
    gh: GitHub,
    *,
    manage_repo: str,
    target_repo: str,
    pr_number: int,
) -> dict[str, Any]:
    """Доверенный merge SPEC PR через Admin App (`manage / spec-merge`).

    Admin App — единственный, у кого есть `Administration: write`; он может
    обойти branch protection. Guard на стороне fah-manage-settings: merge
    разрешён только если PR меняет ровно один data-файл (SPEC.md).

    Диспатч асинхронный: ответ говорит только «запрос принят», поэтому
    результат проверяется отдельным ожиданием (`wait_pr_merged`).
    """
    gh._request(  # noqa: SLF001
        "POST",
        f"/repos/{manage_repo}/actions/workflows/spec-merge.yml/dispatches",
        {
            "ref": "main",
            "inputs": {
                "repo": target_repo,
                "pr": str(pr_number),
            },
        },
    )
    return {"dispatched": True, "manage_repo": manage_repo, "pr": pr_number}


def wait_pr_merged(
    gh: GitHub,
    repo: str,
    pr_number: int,
    *,
    timeout_s: int = 240,
    interval_s: int = 10,
) -> dict[str, Any]:
    """Дождаться merge PR (или понять, что он не слился).

    Merge делает отдельный workflow (Admin App), поэтому результат виден
    только по состоянию самого PR. Не дожидаемся бесконечно: таймаут ->
    «merge не подтверждён», PR остаётся открытым (смёржит человек).
    """
    deadline = time.time() + max(0, timeout_s)
    last: dict[str, Any] = {}
    while True:
        pr = gh._request("GET", f"/repos/{repo}/pulls/{pr_number}")  # noqa: SLF001
        last = {
            "state": pr.get("state"),
            "merged": bool(pr.get("merged")),
            "mergeable": pr.get("mergeable"),
        }
        if last["merged"] or last["state"] == "closed":
            return last
        if time.time() >= deadline:
            return {**last, "timeout": True}
        time.sleep(interval_s)


def reopen_parent_for_child(gh: GitHub, repo: str, parent_number: int) -> bool:
    """Переоткрыть родителя, если он закрыт, а у него открыт ребёнок.

    A4 (FSM): «родитель живёт, пока есть открытые саб-ишью» (1 уровень).
    Раньше новая задача-саб-ишью появлялась под закрытым родителем с
    лейблом `harness:done` — дерево задач противоречило само себе.

    Возвращает True, если родитель был переоткрыт.
    """
    try:
        parent = gh.get_issue(repo, parent_number) or {}
    except Exception as exc:  # noqa: BLE001
        print(
            f"[test-user] reopen parent: cannot read {repo}#{parent_number}: {exc}",
            file=sys.stderr,
        )
        return False
    if str(parent.get("state") or "").lower() != "closed":
        return False
    try:
        gh.reopen_issue(repo, parent_number)
        gh.remove_label(repo, parent_number, "harness:done")
    except Exception as exc:  # noqa: BLE001
        print(
            f"[test-user] reopen parent: {repo}#{parent_number} failed: {exc}",
            file=sys.stderr,
        )
        return False
    try:
        gh.comment(
            repo,
            parent_number,
            "## Родитель переоткрыт\n\n"
            "Добавлена новая задача-саб-ишью: родитель снова открыт, "
            "пока у него есть открытые дети (жизненный цикл A4). "
            "Надзор требований — от SPEC.md проекта.",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[test-user] reopen parent: comment failed: {exc}", file=sys.stderr)
    return True


def render_spec_merge_note(spec: dict[str, Any]) -> str:
    """Комментарий в issue о судьбе SPEC PR.

    Комментарий обязан честно говорить, ЧТО произошло с SPEC.md в проекте:
    иначе надзор «идёт от этого SPEC.md», хотя снимок в проект не попал
    (живой случай: harness-sandbox#15 — PR закрыт без merge, а в issue было
    написано «надзор идёт от этого SPEC.md»).
    """
    pr = spec.get("pr")
    merged = bool(spec.get("merged"))
    skipped = bool(spec.get("skipped"))
    merge_error = spec.get("merge_error")
    closed_without_merge = str(spec.get("state") or "") == "closed" and not merged
    # Надзор идёт от SPEC.md только когда снимок реально в проекте:
    # либо PR слит, либо SPEC.md на base уже совпадает со снимком.
    spec_in_project = merged or skipped
    title = (
        "## SPEC: снимок требований передан в проект"
        if spec_in_project
        else "## SPEC: снимок требований в проект не попал"
    )
    lines = [title, ""]
    if pr:
        lines.append(f"- PR: #{pr}")
    if merged:
        lines.append("- Состояние: **слит автоматически** ✅")
    elif merge_error:
        lines.append(f"- Состояние: merge не выполнен — {merge_error}")
    elif closed_without_merge:
        lines.append("- Состояние: PR закрыт без merge ❌")
    elif spec.get("merge_dispatched"):
        lines.append(
            "- Состояние: запрос на merge отправлен (Admin App), результат не подтверждён"
        )
    else:
        lines.append("- Состояние: merge не запрашивался")
    if skipped:
        lines.append(f"- {spec.get('reason') or 'SPEC уже совпадает — PR не нужен'}")
    if spec.get("branch"):
        lines.append(f"- Ветка: `{spec['branch']}`")
    lines += [
        "",
        (
            "Дальше надзор живого проекта идёт от этого SPEC.md "
            "(расхождение с ним = новое ишью)."
            if spec_in_project
            else (
                "Новый снимок в проекте пока не появился: надзор продолжает идти "
                "от прежнего SPEC.md (или изначального ишью)."
            )
        ),
    ]
    return "\n".join(lines)


def requirements_source(
    gh: GitHub,
    *,
    issue_repo: str,
    issue: int,
    spec_repo: str = "",
    spec_ref: str = "main",
    spec_gh: GitHub | None = None,
) -> tuple[str, str]:
    """Источник требований: SPEC.md проекта, иначе изначальное ишью.

    Жизненный цикл (A2): пока ишью открыто — ревью от ишью; после вердикта done
    требования живут в SPEC.md target-репо, и надзор идёт от спецификации.
    SPEC.md читается target-клиентом (spec_gh), если он передан: issue-токен
    имеет доступ только к issue-репо и на target получает 403.
    Возвращает (текст требований, описание источника).
    """
    if spec_repo:
        spec_client = spec_gh or gh
        spec = spec_client.get_file(spec_repo, "SPEC.md", spec_ref)
        if spec:
            return spec, f"SPEC.md из {spec_repo}@{spec_ref} (надзор после done)"
    issue_data = gh.get_issue(issue_repo, issue)
    # Пока ишью открыто, харнес дописывает в тело run-сводку: ревьюеру она
    # нужна не больше, чем агенту, — ревьюим постановку задачи, а не состояние
    # прогона.
    text = f"# {issue_data.get('title')}\n\n{strip_run_summary(str(issue_data.get('body') or ''))}"
    return text, f"issue {issue_repo}#{issue}"


def _write_run_artifacts(
    out_dir: Path,
    *,
    parent_repo: str,
    ledger_view: LedgerView | None,
    ledger_error: str = "",
    duplicate_results: Iterable[DuplicateResult] = (),
    dry_run: bool = False,
    findings: Any = None,
) -> tuple[Path, Path]:
    """Ledger + dedup artifacts прогона; идемпотентная перезапись.

    Вызывается в ``finally`` вокруг LLM-вызова (reconcile уже прошёл, поэтому
    при падении LLM артефакты на месте) и штатно в конце main поверх
    предварительных. При ошибке reconcile ledger пишется в error-форме
    (``reconciled: false``, ``requests: []``) — та же форма, что раньше
    писалась только в конце. ``findings`` — заглушка S5: аннотированный
    findings-artifact появится в следующем срезе, сейчас файл не пишется.
    """
    _ = findings  # findings-заглушка среза C: отдельной записи пока нет
    ledger_path = out_dir / "test-user-ledger.json"
    dedup_path = out_dir / "test-user-dedup.json"
    # Ledger — rebuilt artifact, не committed state. При ошибке reconciliation
    # файл всё равно полезен: он явно показывает, что unresolved неизвестны.
    try:
        if ledger_view is not None:
            write_request_ledger(ledger_path, ledger_view)
        else:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "source": "github",
                        "repo": parent_repo,
                        "reconciled": False,
                        "error": ledger_error,
                        "requests": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
    except OSError as exc:
        print(
            f"[test-user] request ledger: cannot write {ledger_path}: {exc}",
            file=sys.stderr,
        )

    # Компактное объяснение suppressed duplicate — отдельный run-level
    # artifact. Сам ledger остаётся чистым materialized view: в нём только
    # unresolved requests, без body/transcript.
    try:
        write_duplicate_results(
            dedup_path,
            duplicate_results,
            repo=parent_repo,
            dry_run=dry_run,
            reconciled=ledger_view is not None,
            error=ledger_error,
            retries=ledger_view.retries if ledger_view is not None else (),
        )
    except OSError as exc:
        print(
            f"[test-user] request dedup: cannot write {dedup_path}: {exc}",
            file=sys.stderr,
        )
    return ledger_path, dedup_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-url", required=True)
    parser.add_argument("--issue-repo", required=True, help="owner/fah-core")
    parser.add_argument("--issue", required=True, type=int)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="не писать в GitHub: вердикт в файл и stdout")
    parser.add_argument("--spec-repo", default="",
                        help="target-репо: при вердикте done — SPEC.md PR туда")
    parser.add_argument("--spec-branch", default="main",
                        help="base-ветка target-репо: оттуда читается SPEC.md "
                             "(надзор после done) и в неё открывается SPEC PR")
    parser.add_argument("--target-alias", default="",
                        help="alias проекта из core/targets (например fain): задачи "
                             "получают его в заголовке и лейбле target:<alias>, "
                             "иначе dispatch не понимает, в каком репо работать")
    parser.add_argument("--merge-spec", action="store_true",
                        help="автоматически слить SPEC PR через доверенный "
                             "workflow manage / spec-merge (Admin App)")
    parser.add_argument("--manage-repo", default="free-autonomy-harness/fah-manage-settings",
                        help="репо с доверенными workflow'ами (merge SPEC PR)")
    parser.add_argument("--diary-repo", default="",
                        help="репо-дневник (по умолчанию --issue-repo)")
    parser.add_argument("--diary-issue", type=int, default=0,
                        help="issue-дневник: туда пишем сводку вердикта (A3)")
    args = parser.parse_args(argv)
    # parent_repo нужен reconcile-блоку и записи артефактов (§2.7): объявляем
    # сразу после парсинга, а не после LLM-вызова.
    parent_repo = args.issue_repo

    # TARGET_TOKEN читается один раз вверху main и переиспользуется ниже
    # (repo_exists + SPEC PR): target-scoped токен, не issue-GH_TOKEN (§2.4).
    target_token = os.environ.get("TARGET_TOKEN", "").strip()
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key:
        print("error: NVIDIA_API_KEY is required", file=sys.stderr)
        return 1

    core = GitHub(os.environ.get("GH_TOKEN", "").strip())
    # SPEC.md живёт в target-репо, куда issue-токену доступа нет (403):
    # для чтения спецификации нужен отдельный target-клиент. Он же позже
    # используется для SPEC PR при вердикте done.
    target_gh = GitHub(target_token) if target_token else None
    # Жизненный цикл: SPEC.md (если уже есть) → надзор от спецификации;
    # иначе — от изначального ишью.
    issue_text, requirements_from = requirements_source(
        core, issue_repo=args.issue_repo, issue=args.issue, spec_repo=args.spec_repo,
        spec_ref=args.spec_branch, spec_gh=target_gh,
    )
    print(f"[test-user] requirements source: {requirements_from}", file=sys.stderr)
    # Что пайплайн уже подтвердил (verify/verify-live, merge): без этого вердикт
    # требует показать то, что уже сделано и отчитано в комментариях бота.
    # Логин бота настраивается: не в каждой инсталляции он наш default.
    bot_login = os.environ.get("HARNESS_BOT_LOGIN", "").strip() or DEFAULT_BOT_LOGIN
    evidence = collect_evidence(core, args.issue_repo, args.issue, bot_login=bot_login)
    print(f"[test-user] evidence: {len(evidence)} chars", file=sys.stderr)

    rename_pairs = load_rename_pairs()
    target_repo = (args.spec_repo or "").strip()
    target_repo_exists = repo_exists(target_repo, target_token)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Фетчится только текущий live_url; historical/renamed не фетчатся (§2.2).
    try:
        status, page = fetch_url(args.live_url)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[test-user] live page failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        status, page = 0, b""
    run_facts = build_run_facts(
        live_url=args.live_url,
        live_url_status=status,
        target_repo=target_repo,
        repo_exists=target_repo_exists,
        findings=[issue_text, evidence],
        rename_pairs=rename_pairs,
    )
    prompt = rubric_with_facts(run_facts)

    # Reconcile ДО screenshots/LLM (§2.7): ledger — rebuilt materialized view
    # из GitHub (source of truth). Ошибка list/reconcile запрещает create, но
    # не роняет review; ledger_error переиспользуется в _write_run_artifacts.
    ledger_view = None
    ledger_error = ""
    duplicate_results: list[DuplicateResult] = []
    try:
        all_issues = core.get_issues(parent_repo, state="all")
        ledger_view = reconcile_request_ledger(
            all_issues,
            repo=parent_repo,
            alias=args.target_alias,
            parent_issue=args.issue,
            parent_repo=parent_repo,
        )
    except Exception as exc:  # noqa: BLE001 — fail-closed только для create
        ledger_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        print(
            f"[test-user] request ledger: reconciliation failed for {parent_repo}: "
            f"{ledger_error}; new task creation is disabled",
            file=sys.stderr,
        )
    if ledger_view is not None:
        # Открытые дубли с одинаковым key схлопнуты в canonical issue:
        # объясняем это в run-level dedup artifact, ничего не закрывая.
        for record in ledger_view.duplicates:
            duplicate_results.append(DuplicateResult.from_open_duplicate(record))

    try:
        shots = collect_screenshots(args.out_dir, args.live_url)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[test-user] screenshots failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        shots = []
    print(
        f"[test-user] live {args.live_url} -> HTTP {status}, {len(page)} bytes, "
        f"screenshots={len(shots)}",
        file=sys.stderr,
    )

    models_env = os.environ.get("HARNESS_TEST_USER_MODELS") or DEFAULT_MODEL_CHAIN
    models = models_env.split(",")
    attempt_errors: list[str] = []
    try:
        raw, model_used, attempt_errors = review_with_fallback(
            api_key,
            prompt=prompt,
            issue_text=issue_text,
            screenshots=shots,
            html=page,
            models=models,
            evidence=evidence,
            is_valid=verdict_is_parseable,
        )
    except RuntimeError as exc:
        (args.out_dir / "review-errors.txt").write_text(
            "\n".join(attempt_errors) or str(exc), encoding="utf-8"
        )
        raise
    finally:
        # Артефакты пишутся всегда (даже при исключении LLM): reconcile
        # уже прошёл выше, в finally — предварительная запись, штатная
        # перезапись в конце main идемпотентна.
        _write_run_artifacts(
            args.out_dir,
            parent_repo=parent_repo,
            ledger_view=ledger_view,
            ledger_error=ledger_error,
            duplicate_results=duplicate_results,
            dry_run=args.dry_run,
        )
    print(f"[test-user] review model used: {model_used}", file=sys.stderr)
    (args.out_dir / "verdict-raw.txt").write_text(raw, encoding="utf-8")
    verdict = parse_verdict(raw)
    (args.out_dir / "verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    comment = render_comment(verdict, live_url=args.live_url, shots=shots)
    queued: list[dict[str, Any]] = []
    spec_result: dict[str, Any] | None = None
    # Reconcile, ledger_view/ledger_error и open-duplicate результаты уже
    # готовы выше (до LLM, §2.7); duplicate_results здесь только пополняется.

    if not args.dry_run:
        # Полный вердикт в учредительное issue: по нему core-карточка
        # (`project_report --card`) показывает последний вердикт тест-юзера.
        # Дедуп по каноническому тексту: повторный прогон без изменений
        # вердикта не плодит комментарии.
        if not verdict_comment_exists(core, args.issue_repo, args.issue, comment):
            core.comment(args.issue_repo, args.issue, comment)
        else:
            print(
                f"[test-user] полный вердикт на #{args.issue} уже опубликован — пропуск",
                file=sys.stderr,
            )

    for task in pick_queued_tasks(verdict):
        # Заголовок и лейбл должны называть ПРОЕКТ, а не «test-user»:
        # dispatch берёт target из лейбла target:<alias> (иначе из
        # заголовка), и «test-user» не разрешается в манифест проекта —
        # задача падала с «Неизвестный target».
        prefix = f"[{args.target_alias}]" if args.target_alias else "[test-user]"
        task_labels = ["harness:backlog"]
        if args.target_alias:
            task_labels.append(f"target:{args.target_alias}")
        title = f"{prefix} {task['title'][:120]}"
        identity = request_identity(
            task,
            alias=args.target_alias,
            title=title,
        )
        if ledger_view is None:
            queued.append({
                "number": None,
                "title": task["title"],
                "key": identity.key,
                "sub_issue_linked": False,
                "parent_reopened": False,
                "duplicate": False,
                "duplicate_reason": "",
                "duplicate_of": "",
                "completed": False,
                "resolved": False,
                "state": "",
                "state_reason": "",
                "witness_url": "",
                "retry": False,
                "create_blocked": True,
                "would_create": False,
                "dry_run": args.dry_run,
            })
            continue

        witness = select_witness(identity, ledger_view.comparable)
        completed = False
        resolved = False
        witness_state = ""
        witness_state_reason = ""
        witness_url = ""
        witness_retry = False
        duplicate_reason = ""
        duplicate_of = ""
        created: dict[str, Any] = {}
        if witness is not None:
            record = witness.primary
            created = record.source
            completed = record.completed
            resolved = record.resolved
            witness_state = record.state
            witness_state_reason = record.state_reason
            witness_url = record.url
            witness_retry = record.retry
            duplicate_reason = queued_duplicate_reason(witness)
            duplicate_of = record.ref
            duplicate_results.append(DuplicateResult.from_witness(
                witness, key=identity.key,
            ))
            print(
                f"[test-user] task already exists: {parent_repo}#{record.issue} "
                f"(duplicate by {witness.reason}: {title!r} — not creating)",
                file=sys.stderr,
            )
        elif not args.dry_run:
            # Сначала GitHub, только потом локальный ledger: POST не должен
            # опережать durable source of truth.
            created = core.create_issue(
                parent_repo,
                title,
                body=task_body(
                    task,
                    parent_issue=args.issue,
                    parent_repo=parent_repo,
                    identity=identity,
                ),
                labels=task_labels,
            )
            append_created_request(
                ledger_view,
                created,
                identity,
                parent_issue=args.issue,
            )
        # A4: открытая задача становится саб-ишью родителя. Любой resolved
        # (closed — done или rejected) duplicate остаётся immutable witness
        # и не перелинковывается: гвард только на resolved, не на completed
        # (иначе закрытый not_planned был бы перелинкован). В dry-run этот
        # контур полностью выключен: GitHub только читается.
        child_id = created.get("id")
        linked = False
        if not args.dry_run and child_id and not resolved:
            linked = core.add_sub_issue(
                parent_repo, args.issue, child_id
            ) is not None
        reopened = False
        if linked:
            # A4 (FSM): родитель живёт, пока есть открытые саб-ишью.
            # Если родитель был закрыт (harness:done), переоткрываем его
            # и снимаем лейбл done — иначе дерево задач противоречиво:
            # открытый ребёнок под закрытым родителем.
            reopened = reopen_parent_for_child(core, parent_repo, args.issue)
        queued.append({
            "number": created.get("number"),
            "title": task["title"],
            "key": identity.key,
            "sub_issue_linked": linked,
            "parent_reopened": reopened,
            "duplicate": witness is not None,
            "duplicate_reason": duplicate_reason,
            "duplicate_of": duplicate_of,
            "completed": completed,
            "resolved": resolved,
            "state": witness_state or ("open" if created and witness is None and not args.dry_run else ""),
            "state_reason": witness_state_reason,
            "witness_url": witness_url,
            "retry": witness_retry,
            "create_blocked": False,
            # L8: в dry-run это «было бы создано», в живом прогоне — создано:
            # в обоих случаях ровно когда дубля нет.
            "would_create": witness is None,
            "dry_run": args.dry_run,
        })

    if not args.dry_run:
        # Вердикт done: ишью закрывается оператором/пайплайном, а требования
        # переносятся в SPEC.md target-репо — дальше надзор от спецификации.
        if verdict["verdict"] == "done" and args.spec_repo:
            if target_gh is not None:
                issue_full = core.get_issue(args.issue_repo, args.issue)
                spec_result = create_spec_pr(
                    target_gh,
                    target_repo=args.spec_repo,
                    base_branch=args.spec_branch,
                    spec_content=render_spec(issue_full, verdict=verdict),
                    source_issue=args.issue,
                )
                # Авто-merge SPEC PR: снимок требований — data-файл, ждать
                # человека нельзя (жизненный цикл «done» должен идти дальше).
                if args.merge_spec and spec_result.get("pr"):
                    manage_token = os.environ.get("MANAGE_TOKEN", "").strip()
                    if not manage_token:
                        spec_result["merge_error"] = "нет MANAGE_TOKEN (actions:write на fah-manage-settings)"
                    else:
                        manage_gh = GitHub(manage_token)
                        try:
                            dispatch_spec_merge(
                                manage_gh,
                                manage_repo=args.manage_repo,
                                target_repo=args.spec_repo,
                                pr_number=int(spec_result["pr"]),
                            )
                            spec_result["merge_dispatched"] = True
                            spec_result.update(
                                wait_pr_merged(
                                    target_gh,
                                    args.spec_repo,
                                    int(spec_result["pr"]),
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            spec_result["merge_error"] = (
                                f"{type(exc).__name__}: {str(exc)[:200]}"
                            )
                if spec_result:
                    core.comment(
                        args.issue_repo,
                        args.issue,
                        render_spec_merge_note(spec_result),
                    )
            else:
                print("warning: done verdict but TARGET_TOKEN missing, spec skipped",
                      file=sys.stderr)
        # A3: сводка вердикта — в дневник. Дневной дайджест читает её по
        # маркеру и показывает владельцу, что произошло с живыми проектами.
        if args.diary_issue:
            diary_repo = args.diary_repo or args.issue_repo
            date_iso = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
            alias = args.target_alias or ""
            if not diary_note_exists(
                core, diary_repo, args.diary_issue,
                alias=alias, date_iso=date_iso,
            ):
                core.comment(
                    diary_repo,
                    args.diary_issue,
                    render_diary_note(
                        verdict,
                        live_url=args.live_url,
                        alias=alias,
                        issue_repo=args.issue_repo,
                        issue=args.issue,
                        # M12: только реально созданные задачи; duplicate/
                        # completed/create_blocked в счётчик не идут.
                        queued_count=sum(
                            1 for item in queued if item.get("would_create")
                        ),
                        date_iso=date_iso,
                    ),
                )
            else:
                print(
                    f"[test-user] diary: сводка за {date_iso} уже есть — пропуск",
                    file=sys.stderr,
                )

    # Штатная запись артефактов в конце: идемпотентная перезапись
    # предварительной записи из finally вокруг LLM-вызова (теперь с полными
    # duplicate_results после task-цикла).
    ledger_path, dedup_path = _write_run_artifacts(
        args.out_dir,
        parent_repo=parent_repo,
        ledger_view=ledger_view,
        ledger_error=ledger_error,
        duplicate_results=duplicate_results,
        dry_run=args.dry_run,
    )

    # Финальные факты: URL уже из находок вердикта, классификация без фетча;
    # dispositions только объясняют находки, сам вердикт/комментарий не режут.
    final_facts = build_run_facts(
        live_url=args.live_url,
        live_url_status=status,
        target_repo=target_repo,
        repo_exists=target_repo_exists,
        findings=verdict,
        rename_pairs=rename_pairs,
        ledger=(
            {
                "unresolved": len(ledger_view.unresolved),
                "witnesses": len(ledger_view.comparable),
                "canonical": len(
                    {record.identity.key for record in ledger_view.unresolved}
                ),
            }
            if ledger_view is not None
            else {}
        ),
        witnesses=[
            {
                "ref": result.duplicate_of,
                "class": result.witness_class,
                "state_reason": result.state_reason,
                "retry": result.retry,
            }
            for result in duplicate_results
            if result.reason != "open_duplicate"
        ],
    )

    print(json.dumps(
        {"verdict": verdict["verdict"], "queued": queued, "spec": spec_result,
         "facts": final_facts,
         "finding_dispositions": finding_dispositions(
             verdict, final_facts, rename_pairs=rename_pairs
         ),
         "comment_chars": len(comment), "screenshots": len(shots),
         "ledger": {
             "path": str(ledger_path),
             "reconciled": ledger_view is not None,
             "unresolved": len(ledger_view.unresolved) if ledger_view is not None else 0,
         },
         "dedup": {
             "path": str(dedup_path),
             "duplicates": [result.as_dict() for result in duplicate_results],
             "retries": [
                 retry_entry(record)
                 for record in (
                     sorted(ledger_view.retries, key=lambda item: item.issue)
                     if ledger_view is not None else []
                 )
             ],
         }},
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
