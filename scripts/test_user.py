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
import random
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from issue_summary import strip_run_summary
import test_user_memory as tum
from redact import redact
from repo_scope import canonical_repo
from test_user_requests import (
    UNRESOLVED_CLOSED_REASON,
    Disposition,
    DuplicateResult,
    LedgerView,
    RequestIdentity,
    RequestRecord,
    append_created_request,
    disposition_for,
    extract_verified_fix,
    normalize_text,
    queued_duplicate_reason,
    reconcile_request_ledger,
    request_identity,
    render_request_marker,
    retry_entry,
    select_witness,
    select_witness_with_disposition,
    write_duplicate_results,
    write_request_ledger,
)

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = os.environ.get(
    "HARNESS_TEST_USER_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
# Кап автономии: сколько новых задач за один прогон уходит в очередь.
MAX_TASKS_PER_RUN = int(os.environ.get("HARNESS_TEST_USER_MAX_TASKS", "1"))
# T40-b: bounded comment lookup for closed witnesses (one GET per record,
# at most this many GETs per run). Budget exhaustion fails closed (block).
MAX_WITNESS_COMMENT_FETCHES = 10
MAX_PAGE_BYTES = 2_000_000
MAX_ERROR_BYTES = 64 * 1024  # тело HTTP-ошибки: detail нужен только короткий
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


def task_repo_disposition(text: str, exists: bool | None) -> str:
    """block_existing | block_unknown | related | "" for a task text (§2.4/#288).

    Task-level counterpart of :func:`repo_finding_disposition`: a pure
    ``create_repository`` request must not be turned into a POST when the
    target repo exists (``block_existing``) or its existence is unknown
    (``block_unknown``, fail-closed on 403/404/error/no token).  A request
    for UI around repository creation is *related*, not contradictory, and
    is never blocked.  ``False`` means no target repo was declared, so the
    claim is not about an existing repo and stays allowed.
    """
    value = str(text or "")
    if not _is_repo_creation_claim(value):
        return ""
    if _UI_TERM_RE.search(value):
        return "related"
    if exists is True:
        return "block_existing"
    if exists is None:
        return "block_unknown"
    return ""


def finding_dispositions(
    verdict: Mapping[str, Any],
    facts: Mapping[str, Any] | None,
    *,
    rename_pairs: Iterable[Any] = (),
) -> list[dict[str, Any]]:
    """Дисклеймеры фактов по broken/missing: только непустые, ничего не удаляя.

    ``source`` — какой проверкой получен дисклеймер (``live_url`` — §2.2,
    ``repo`` — §2.4); он нужен аннотированию для точного бейджа/причины
    (``[unverified: URL unreachable]`` vs ``[unverified: repo …]``).
    """
    out: list[dict[str, Any]] = []
    for kind in ("broken", "missing"):
        for text in verdict.get(kind) or []:
            value = str(text)
            url_disposition = live_url_finding_disposition(
                value, facts, rename_pairs=rename_pairs
            )
            if url_disposition:
                out.append(
                    {
                        "kind": kind,
                        "text": value,
                        "disposition": url_disposition,
                        "source": "live_url",
                    }
                )
                continue
            repo_disposition = repo_finding_disposition(
                value, (facts or {}).get("repo_exists")  # type: ignore[arg-type]
            )
            if repo_disposition:
                out.append(
                    {
                        "kind": kind,
                        "text": value,
                        "disposition": repo_disposition,
                        "source": "repo",
                    }
                )
    return out


@dataclass(frozen=True)
class Finding:
    """Элемент аннотированного списка находок (TESTUSER_ACCURACY §1.2).

    Единственный источник счётчиков (§2.6): фильтр не удаляет элементы, он
    только проставляет ``status``/``reason``/``witness``/``badge``; человек
    видит каждую находку (§2.5).
    """

    id: str        # стабильный: "broken-1", "missing-2", "task-1" (порядок исходного списка)
    kind: str      # "broken" | "missing" | "task"
    text: str      # исходный текст находки (как в вердикте LLM)
    status: str    # см. TESTUSER_ACCURACY §1.2 / спека T37 §2.2
    reason: str = ""
    witness: str = ""   # "owner/repo#N" (только task)
    badge: str = ""     # что рисуется в комментарии

    def as_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "status": self.status,
            "reason": self.reason,
            "witness": self.witness,
            "badge": self.badge,
        }


def badge_for(status: str, reason: str = "", witness: str = "") -> str:
    """Бейдж находки для человеческого комментария (словарь §2.5 дословно).

    ``[would create]``/``[create blocked]`` — с пробелом, как в спеке (U2:
    расхождение рендера с артефактным ``status`` недопустимо).
    ``related_to_existing_repo`` — бейдж, а не статус (§2.4): статус остаётся
    ``confirmed``, причина различает их.
    """
    if status == "confirmed":
        if reason == "related_to_existing_repo":
            return "[related to existing repo]"
        return "[confirmed]"
    if status == "unverified":
        return f"[unverified: {reason}]" if reason else "[unverified]"
    if status == "contradicted":
        if reason == "existing repo":
            return "[contradicted: existing repo]"
        return "[contradicted by live 200]"
    if status == "historical_url":
        return "[historical URL]"
    if status == "dropped":
        return f"[dropped: {reason}]" if reason else "[dropped]"
    if status == "duplicate":
        number = witness.rsplit("#", 1)[-1] if "#" in witness else ""
        return f"[duplicate of #{number}]" if number else "[duplicate]"
    if status == "duplicate_repeat":
        # Точный повтор показанной находки (§2.5): остаётся в списке с бейджем,
        # ни в одном счётчике не считается.
        return "[duplicate repeat]"
    if status in ("created", "would_create"):
        if reason == "harness:retry":
            return "[retry]"
        return "[created]" if status == "created" else "[would create]"
    if status == "create_blocked":
        return "[create blocked]"
    return ""


def _coerce_finding(item: Finding | Mapping[str, Any]) -> Finding:
    """Finding как есть; mapping (артефактная форма) → Finding с бейджем."""
    if isinstance(item, Finding):
        return item
    status = str(item.get("status") or "")
    reason = str(item.get("reason") or "")
    witness = str(item.get("witness") or "")
    badge = str(item.get("badge") or "") or badge_for(status, reason, witness)
    return Finding(
        id=str(item.get("id") or ""),
        kind=str(item.get("kind") or ""),
        text=str(item.get("text") or ""),
        status=status,
        reason=reason,
        witness=witness,
        badge=badge,
    )


def finding_counts(
    findings: Iterable[Finding | Mapping[str, Any]],
) -> dict[str, int]:
    """Единственная функция счётчиков (§2.6): все числа выводятся из статусов.

    ``open_duplicate`` не является подавлением и сюда не попадает вообще:
    это не статус находки-кандидата (§2.3 правило 5).
    """
    items = [_coerce_finding(item) for item in findings]
    return {
        "mismatches": sum(
            1
            for item in items
            if item.status == "confirmed"
            and item.kind in ("broken", "missing", "browser")
        ),
        "tasks_created": sum(1 for item in items if item.status == "created"),
        "would_create": sum(1 for item in items if item.status == "would_create"),
        "duplicates_suppressed": sum(
            1 for item in items if item.status == "duplicate"
        ),
        "dropped": sum(
            1
            for item in items
            if item.status in ("contradicted", "historical_url", "dropped")
        ),
        "unverified": sum(1 for item in items if item.status == "unverified"),
    }


def _is_http_url(url: str) -> bool:
    """Только http(s) с хостом: file://, ftp://, data: и т.п. отвергаются."""
    try:
        parsed = urllib.parse.urlparse(str(url or "").strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.hostname)


def _read_http_body(resp: Any, limit: int, *, what: str = "HTTP response") -> bytes:
    """Прочитать тело ответа не больше ``limit`` байт (fail-closed).

    Читает порциями, но за весь вызов не больше ``limit + 1`` байта:
    гигантский ответ провайдера/GitHub не материализуется в памяти.
    Превышение лимита — RuntimeError. Поток с ``read()`` без аргумента
    (тест-фейки, legacy-обёртки) читается один раз и тоже проверяется капом.
    """
    chunks: list[bytes] = []
    total = 0
    while total <= limit:
        want = min(1 << 20, limit + 1 - total)
        noarg = False
        try:
            chunk = resp.read(want)
        except TypeError:
            chunk = resp.read()
            noarg = True
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if noarg:
            break
    data = b"".join(chunks)
    if len(data) > limit:
        raise RuntimeError(f"{what} exceeds {limit} bytes")
    return data


def _read_error_body(exc: urllib.error.HTTPError) -> bytes:
    """Тело HTTP-ошибки не больше ``MAX_ERROR_BYTES`` (обрезаем, не читаем всё)."""
    chunks: list[bytes] = []
    total = 0
    try:
        while total < MAX_ERROR_BYTES:
            want = min(1 << 15, MAX_ERROR_BYTES - total)
            noarg = False
            try:
                chunk = exc.read(want)
            except TypeError:
                chunk = exc.read()
                noarg = True
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", "replace")
            chunk = bytes(chunk)
            chunks.append(chunk)
            total += len(chunk)
            if noarg or total >= MAX_ERROR_BYTES:
                break
    except Exception:  # noqa: BLE001 — тело ошибки best-effort
        pass
    return b"".join(chunks)[:MAX_ERROR_BYTES]


def fetch_url(url: str, timeout: int = 45) -> tuple[int, bytes]:
    """Живая страница; сетевой сбой не роняет прогон: (0, b"") + лог."""
    if not _is_http_url(url):
        print(
            redact(f"[test-user] live URL rejected (http/https only): {url}"),
            file=sys.stderr,
        )
        return 0, b""
    req = urllib.request.Request(url, headers={"User-Agent": "harness-test-user/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = resp.geturl() if hasattr(resp, "geturl") else url
            if not _is_http_url(final_url):
                print(
                    redact(
                        "[test-user] live URL rejected after redirect "
                        f"(http/https only): {final_url}"
                    ),
                    file=sys.stderr,
                )
                return 0, b""
            return resp.status, resp.read(MAX_PAGE_BYTES)
    except urllib.error.HTTPError as exc:  # подкласс URLError — первым
        return exc.code, exc.read(MAX_PAGE_BYTES)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # Live-страница — обогащение ревью, а не условие: DNS/timeout/TLS
        # не должны отменять вердикт по ишью.
        print(
            redact(f"[test-user] live URL unreachable: {url}: {exc}"),
            file=sys.stderr,
        )
        return 0, b""


def collect_screenshots(out_dir: Path, live_url: str) -> list[Path]:
    """Скриншоты живых страниц: desktop + mobile (Playwright, если доступен)."""
    if not _is_http_url(live_url):
        print(
            redact(
                f"[test-user] screenshots skipped (http/https only): {live_url}"
            ),
            file=sys.stderr,
        )
        return []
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
            redact(
                f"[test-user] screenshots unavailable: {type(exc).__name__}: {exc}"
            ),
            file=sys.stderr,
        )
        return sorted(out_dir.glob("shot-*.png"))
    if proc.returncode != 0:
        print(redact((proc.stderr or "")[-2000:]), file=sys.stderr)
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
        print(
            redact(f"[test-user] evidence: get_comments failed: {exc}"),
            file=sys.stderr,
        )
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


def _is_vision_model(model: str) -> bool:
    """VL-модель (принимает image_url): единый предикат для вызова и fallback."""
    name = str(model or "").lower()
    return ".vl" in name or "vl-" in name


def nvidia_vision_call(
    api_key: str,
    *,
    prompt: str,
    issue_text: str,
    screenshots: list[Path],
    evidence: str = "",
    digest: str = "",
    model: str = DEFAULT_MODEL,
    timeout: int = 180,
    attach_images: bool = True,
) -> str:
    """Один вызов: рубрика + ишью + доказательства + скриншоты/дайджест.

    VL-модель получает image_url скриншотов (если ``attach_images=True``);
    когда изображений нет (нет скриншотов, они слишком тяжёлые или сняты
    text-only повтором после 503) — в текстовую часть добавляется выжимка
    HTML (``digest``). Текстовая модель всегда получает ``digest`` вместо
    скриншотов.
    """
    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"{prompt}\n\n## Изначальное ишью (requirements)\n{issue_text[:12000]}"}
    ]
    if evidence.strip():
        content[0]["text"] += f"\n\n{evidence.strip()}"
    is_vision = _is_vision_model(model)
    attached = 0
    if is_vision and attach_images:
        for shot in screenshots:
            data_url = image_data_url(shot)
            if data_url:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
                attached += 1
    digest_text = digest.strip()
    if not attached:
        # Единый блок «нет изображений -> оценивай по выжимке HTML»: раньше
        # для текстовой модели и VL без скриншотов заголовок обещал выжимку
        # ниже, но digest не передавался и не добавлялся (баг daily-ревью).
        if not is_vision:
            reason = "Скриншоты недоступны для этой текстовой модели"
        elif not attach_images:
            reason = "Скриншоты сняты: text-only повтор без изображений"
        elif screenshots:
            reason = "Скриншоты не приложены: слишком тяжёлые"
        else:
            reason = "Скриншоты не приложены: скриншотов нет"
        content[0]["text"] += (
            f"\n\n## {reason}\n"
            "Оценивай по выжимке HTML живой страницы ниже (title/заголовки/"
            "кнопки/ссылки/видимый текст):\n"
        )
        if digest_text:
            content[0]["text"] += digest_text
        else:
            content[0]["text"] += (
                "(выжимка HTML недоступна: страница пуста или не получена)"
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
        raw = _read_http_body(resp, MAX_PAGE_BYTES, what="NVIDIA response")
    data = json.loads(raw)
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
        f"text_only={int(not attached)} digest_chars={len(digest_text)} "
        f"finish_reason={finish!r} content_len={len(str(message.get('content') or ''))}",
        file=sys.stderr,
    )
    return str(message.get("content") or "")


# Решение владельца 2026-12-22/23: все NVIDIA-модели харнеса заменены одной
# Nemotron. Один id покрывает и vision (скриншоты), и текст (дайджест HTML).
# Fallback — не другая модель, а text-only повтор той же модели после 503
# на image_url (NVIDIA content safety screening, 2026-12-19).
DEFAULT_MODEL_CHAIN = "nvidia/nemotron-3.5-super-vl-120b-a12b"
# Nemotron VL — reasoning-модель: при max_tokens=2048 всё съедало мышление
# (finish_reason=length, content пустой). Даём запас.
REVIEW_MAX_TOKENS = 6144

# --- Resilience review-цепочки: per-attempt timeout, retry/backoff, бюджет ---
# Канонические env-имена — HARNESS_REVIEW_*; имена из дизайна
# (HARNESS_TEST_USER_*) принимаются как алиасы.
NVIDIA_MODELS_URL = NVIDIA_URL.removesuffix("/chat/completions") + "/models"
# Review-цепочка (порядок = приоритет попыток) живёт в fah.config.yml:
# test_user.review_models; env HARNESS_TEST_USER_MODELS перебивает список,
# HARNESS_TEST_USER_REVIEW_CONFIG — путь к конфигу. Нет списка/мусор в нём —
# fallback на DEFAULT_MODEL_CHAIN (единственный литерал модели в коде).
# Канон: в конфиге только Nemotron; чужие id — лишь явным env-override.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "fah.config.yml"
ENV_REVIEW_MODELS = "HARNESS_TEST_USER_MODELS"
ENV_REVIEW_CONFIG = "HARNESS_TEST_USER_REVIEW_CONFIG"
# Text-only повтор после 503 на запросе с картинками (NVIDIA content safety
# screening 503 для image_url с 2026-12-19): test_user.review.image_fallback
# в fah.config.yml (bool, default true) или env HARNESS_TEST_USER_IMAGE_FALLBACK;
# пустой/мусорный env или конфиг -> дефолт (true).
ENV_IMAGE_FALLBACK = "HARNESS_TEST_USER_IMAGE_FALLBACK"
DEFAULT_IMAGE_FALLBACK = True
_TRUE_VALUES = ("1", "true", "yes", "on")
_FALSE_VALUES = ("0", "false", "no", "off")


def _normalize_models(items: Iterable[str]) -> list[str]:
    """Список моделей: strip, без пустых и дублей; порядок сохраняется."""
    models: list[str] = []
    for item in items:
        model = str(item).strip()
        if model and model not in models:
            models.append(model)
    return models


def _split_models(raw: str) -> list[str]:
    """CSV-строка моделей -> нормализованный список (порядок сохранён)."""
    return _normalize_models(str(raw or "").split(","))


def _load_yaml_document(path: Path) -> Any:
    """fah.config.yml -> документ; битый/недоступный/без PyYAML -> None."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        import yaml  # type: ignore[import-not-found]  # optional in runtime
    except Exception:  # noqa: BLE001 — без PyYAML конфиг недоступен, fallback
        return None
    try:
        return yaml.safe_load(text)
    except Exception:  # noqa: BLE001 — битый YAML = fallback на дефолт
        return None


def _review_models_from_config(path: Path) -> list[str]:
    """test_user.review_models из fah.config.yml; пусто/мусор/битый YAML -> []."""
    document = _load_yaml_document(path)
    if not isinstance(document, Mapping):
        return []
    section = document.get("test_user")
    if not isinstance(section, Mapping):
        return []
    raw = section.get("review_models")
    if not isinstance(raw, list):
        return []
    if not all(isinstance(item, str) for item in raw):
        return []  # мусор в списке -> весь список невалиден, fallback
    return _normalize_models(raw)


def _parse_bool(raw: Any) -> bool | None:
    """bool/строка из конфига или env -> True/False; мусор -> None."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw) if raw in (0, 1) else None
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in _TRUE_VALUES:
            return True
        if value in _FALSE_VALUES:
            return False
    return None


def _image_fallback_from_config(path: Path) -> bool | None:
    """test_user.review.image_fallback из fah.config.yml; нет/мусор -> None.

    Поддерживается и краткая форма test_user.image_fallback (на случай
    будущей реструктуризации секции). Значение bool (или 0/1/строка
    true/false/yes/no/on/off); всё остальное — мусор -> None (дефолт).
    """
    document = _load_yaml_document(path)
    if not isinstance(document, Mapping):
        return None
    section = document.get("test_user")
    if not isinstance(section, Mapping):
        return None
    review = section.get("review")
    if isinstance(review, Mapping) and "image_fallback" in review:
        return _parse_bool(review.get("image_fallback"))
    if "image_fallback" in section:
        return _parse_bool(section.get("image_fallback"))
    return None


def load_image_fallback(
    *,
    environ: Mapping[str, str] | None = None,
    config_path: Path | str | None = None,
) -> bool:
    """Text-only повтор при 503 на запросе с картинками: env -> config -> default.

    Приоритет: ``HARNESS_TEST_USER_IMAGE_FALLBACK`` (bool-строка) перебивает
    всё; иначе ``test_user.review.image_fallback`` из fah.config.yml (путь
    ``HARNESS_TEST_USER_REVIEW_CONFIG``); иначе ``DEFAULT_IMAGE_FALLBACK``
    (true). Пустой env не перебивает конфиг; мусор в env/конфиге -> дефолт.
    """
    env = os.environ if environ is None else environ
    env_value = _parse_bool(str(env.get(ENV_IMAGE_FALLBACK) or ""))
    if env_value is not None:
        return env_value
    raw_path = (
        str(config_path).strip()
        if config_path is not None
        else str(env.get(ENV_REVIEW_CONFIG) or "").strip()
    )
    config_value = _image_fallback_from_config(Path(raw_path or DEFAULT_CONFIG_PATH))
    if config_value is not None:
        return config_value
    return DEFAULT_IMAGE_FALLBACK


def load_review_models(
    *,
    environ: Mapping[str, str] | None = None,
    config_path: Path | str | None = None,
) -> list[str]:
    """Review-цепочка test-user: env -> fah.config.yml -> DEFAULT_MODEL_CHAIN.

    Приоритет источников: ``HARNESS_TEST_USER_MODELS`` (CSV) перебивает всё;
    иначе ``test_user.review_models`` из fah.config.yml (путь можно задать
    ``HARNESS_TEST_USER_REVIEW_CONFIG``); иначе существующий
    ``DEFAULT_MODEL_CHAIN``. Пустой/недоступный/битый конфиг — не ошибка, а
    fallback на дефолт; порядок моделей = порядок попыток.
    """
    env = os.environ if environ is None else environ
    models = _split_models(str(env.get(ENV_REVIEW_MODELS) or ""))
    if models:
        return models
    raw_path = (
        str(config_path).strip()
        if config_path is not None
        else str(env.get(ENV_REVIEW_CONFIG) or "").strip()
    )
    models = _review_models_from_config(Path(raw_path or DEFAULT_CONFIG_PATH))
    if models:
        return models
    return _split_models(DEFAULT_MODEL_CHAIN)


def _env_number(names: tuple[str, ...], default: float, *, low: float, high: float) -> float:
    """Первое валидное env-значение из names, с clamp в [low, high]."""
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


ATTEMPT_TIMEOUT_SECONDS = int(_env_number(
    ("HARNESS_REVIEW_ATTEMPT_TIMEOUT_SECONDS", "HARNESS_TEST_USER_ATTEMPT_TIMEOUT"),
    90, low=10, high=600,
))
REVIEW_ATTEMPTS = int(_env_number(
    ("HARNESS_REVIEW_ATTEMPTS", "HARNESS_TEST_USER_ATTEMPTS"), 2, low=1, high=5,
))
BACKOFF_BASE_SECONDS = _env_number(
    ("HARNESS_REVIEW_BACKOFF_SECONDS", "HARNESS_TEST_USER_BACKOFF"),
    2.0, low=0.0, high=60.0,
)
BACKOFF_CAP_SECONDS = _env_number(
    ("HARNESS_REVIEW_BACKOFF_CAP_SECONDS", "HARNESS_TEST_USER_BACKOFF_CAP"),
    10.0, low=0.0, high=120.0,
)
# Жёсткий дедлайн всей review-цепочки: 720 s = прежний худший случай 4 × 180.
REVIEW_CHAIN_BUDGET_SECONDS = int(_env_number(
    ("HARNESS_REVIEW_CHAIN_BUDGET_SECONDS", "HARNESS_TEST_USER_REVIEW_BUDGET"),
    720, low=60, high=1800,
))
MIN_ATTEMPT_SECONDS = 5
PREFLIGHT_ENABLED = (
    os.environ.get("HARNESS_REVIEW_PREFLIGHT")
    or os.environ.get("HARNESS_TEST_USER_PREFLIGHT")
    or "1"
).strip().lower() not in ("0", "false", "no", "off")
RETRYABLE_HTTP_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
# Circuit breaker: сколько подряд идущих provider-сбоев (HTTP 5xx/timeout)
# терпим у ОДНОЙ модели, прежде чем открыть её breaker и перейти к следующей.
# Abort всей цепи — только когда открывать больше некого (список моделей
# исчерпан) или кончился бюджет. 0 отключает breaker.
# 429 (rate limit) и 410/404 (модель снята) breaker не считает: endpoint
# ответил, значит жив, и работает прежняя логика retry/skip.
REVIEW_BREAKER_THRESHOLD = int(_env_number(
    ("HARNESS_REVIEW_BREAKER_THRESHOLD", "HARNESS_TEST_USER_BREAKER_THRESHOLD"),
    2, low=0, high=10,
))
# Half-open: когда breaker открыт у ВСЕХ доступных моделей, цепь не обрывается
# сразу, а ждёт cooldown и пробует модель снова. Cooldown растёт экспоненциально
# от базы до потолка (+jitter), каждая попытка ограничена общим review-бюджетом.
BREAKER_COOLDOWN_SECONDS = _env_number(
    ("HARNESS_REVIEW_BREAKER_COOLDOWN_SECONDS", "HARNESS_TEST_USER_BREAKER_COOLDOWN"),
    30.0, low=1.0, high=600.0,
)
BREAKER_COOLDOWN_CAP_SECONDS = _env_number(
    ("HARNESS_REVIEW_BREAKER_COOLDOWN_CAP_SECONDS",
     "HARNESS_TEST_USER_BREAKER_COOLDOWN_CAP"),
    300.0, low=1.0, high=1200.0,
)
# Доля положительного jitter'а: 0..20% сверху, чтобы retry-раунды не совпадали.
BREAKER_COOLDOWN_JITTER = 0.2


def _breaker_cooldown(round_no: int) -> float:
    """Cooldown открытого breaker'а: exp от базы, потолок, положительный jitter.

    round_no — сколько раз breaker этой модели уже переоткрывался (>=1).
    Jitter только добавляет время, поэтому тесты с random()=0 детерминированы.
    """
    exponent = max(0, round_no - 1)
    capped = min(
        BREAKER_COOLDOWN_CAP_SECONDS, BREAKER_COOLDOWN_SECONDS * (2 ** exponent)
    )
    return capped + capped * BREAKER_COOLDOWN_JITTER * random.random()


def _now() -> float:
    """Монотонные часы; тесты патчат эту обёртку."""
    return time.monotonic()


def _sleep(seconds: float) -> None:
    """Пауза перед retry; тесты патчат эту обёртку (реальных sleep нет)."""
    time.sleep(seconds)


def _http_error_detail(
    exc: urllib.error.HTTPError,
    *,
    limit: int = 300,
    extra_secrets: Iterable[Any] = (),
) -> str:
    """detail/error.message из тела HTTP-ошибки, без ключей и полного тела."""
    body = ""
    try:
        raw = _read_error_body(exc)
        body = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    except Exception:  # noqa: BLE001 — тело ошибки best-effort
        body = ""
    detail = ""
    if body:
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or "")
            elif isinstance(err, str):
                detail = err
            detail = str(data.get("detail") or detail or "")
    if not detail:
        detail = f"{exc.code} {exc.reason or ''}".strip()
    detail = redact(detail, extra_secrets=extra_secrets or None)
    # NVIDIA-ключи в тексте ошибки маскируются даже если их нет в env.
    detail = re.sub(r"nvapi-[A-Za-z0-9._-]+", "nvapi-***", detail)
    return detail[:limit]


def _classify_review_error(
    exc: BaseException, *, extra_secrets: Iterable[Any] = ()
) -> tuple[str, int | None, str]:
    """(kind, status, detail): kind = retryable | permanent.

    Пустой content и непарсимый вердикт классифицируются отдельно в
    review_with_fallback (kind ``invalid``, без retry). detail всегда
    проходит redact(): текст исключения может содержать ключ (URL прокси,
    сообщение провайдера), а он не должен попасть ни в лог, ни в итоговую
    ошибку цепочки.
    """
    if isinstance(exc, urllib.error.HTTPError):
        status = int(exc.code)
        detail = _http_error_detail(exc, extra_secrets=extra_secrets)
        retryable = status in RETRYABLE_HTTP_STATUS or status >= 500
        return ("retryable" if retryable else "permanent"), status, detail
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "retryable", None, "timeout"
    if isinstance(exc, urllib.error.URLError):
        reason = redact(str(exc.reason), extra_secrets=extra_secrets or None)
        return "retryable", None, f"network: {reason}"
    if isinstance(exc, json.JSONDecodeError):
        return "retryable", None, "truncated JSON response"
    detail = redact(
        f"{type(exc).__name__}: {exc}", extra_secrets=extra_secrets or None
    )
    return "permanent", None, detail


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Retry-After (секунды) из 429/503; HTTP-date не поддерживается."""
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


def _backoff_delay(attempt: int, retry_after: float | None, remaining: float) -> float:
    """min(cap, max(exp, Retry-After), остаток бюджета минус MIN_ATTEMPT)."""
    exponential = BACKOFF_BASE_SECONDS * (2 ** max(0, attempt - 1))
    wanted = exponential if retry_after is None else max(exponential, retry_after)
    delay = min(BACKOFF_CAP_SECONDS, wanted)
    delay = min(delay, max(0.0, remaining - MIN_ATTEMPT_SECONDS))
    return max(0.0, delay)


def _attempt_note(kind: str, status: int | None, detail: str, timeout: int) -> str:
    if status is not None:
        return f"HTTP {status}: {detail}" if kind == "permanent" else f"HTTP {status}"
    if detail == "timeout":
        return f"timeout ({timeout}s)"
    return detail[:80]


def _summarize_attempts(notes: list[str]) -> str:
    """Схлопнуть подряд идущие одинаковые заметки: 'HTTP 503 ×2'."""
    collapsed: list[tuple[str, int]] = []
    for note in notes:
        if collapsed and collapsed[-1][0] == note:
            collapsed[-1] = (note, collapsed[-1][1] + 1)
        else:
            collapsed.append((note, 1))
    return "; ".join(f"{note} ×{count}" if count > 1 else note for note, count in collapsed)


def _is_timeout_reason(reason: object) -> bool:
    """reason у URLError про timeout: socket.timeout/TimeoutError или текст."""
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return True
    text = str(reason).lower()
    return "timeout" in text or "timed out" in text


def _is_provider_failure(
    kind: str,
    status: int | None,
    detail: str,
    exc: BaseException | None = None,
) -> bool:
    """Breaker считает только недоступность провайдера: HTTP 5xx и timeout.

    429/410/404/400/401 и пустой content сюда не входят: endpoint ответил,
    значит он жив, и остаётся прежняя логика retry/skip. Connect-timeout
    приходит как URLError(reason=timeout), а не TimeoutError, поэтому reason
    проверяется отдельно.
    """
    if status is not None:
        return status >= 500
    if kind != "retryable":
        return False
    if detail == "timeout":
        return True
    return isinstance(exc, urllib.error.URLError) and _is_timeout_reason(exc.reason)


def _render_breaker_error(
    errors: list[str],
    failures: list[str],
    *,
    elapsed: float,
    attempts: int,
    models: int,
    budget: float,
    threshold: int,
    half_open_attempts: int = 0,
    budget_exhausted: bool = False,
) -> str:
    lines = [
        f"review chain aborted: circuit breaker open after {threshold} consecutive "
        f"provider failures per model at {elapsed:.0f}s "
        f"(attempts={attempts}, models={models}, budget={budget:.0f}s):"
    ]
    lines.extend(f"  {error}" for error in errors)
    lines.append(f"  consecutive failures: {_summarize_attempts(failures)}")
    if half_open_attempts:
        lines.append(
            f"  half-open retries: {half_open_attempts} attempt(s) after cooldown"
        )
    hint = (
        "hint: provider NVIDIA is unavailable (repeated 5xx/timeouts) and every "
        "remaining model is open or exhausted"
    )
    if budget_exhausted:
        hint += (
            " — the review budget is exhausted; retry later or raise "
            "HARNESS_REVIEW_CHAIN_BUDGET_SECONDS / HARNESS_TEST_USER_REVIEW_BUDGET"
        )
    elif half_open_attempts:
        hint += " even after half-open retries"
    hint += "; check status and NVIDIA_API_KEY"
    lines.append(hint)
    return "\n".join(lines)


def _render_chain_error(
    errors: list[str],
    *,
    key_rejected: bool,
    saw_retryable: bool,
    elapsed: float,
    attempts: int,
    models: int,
    budget: float,
) -> str:
    lines = [
        f"all review models failed after {elapsed:.0f}s "
        f"({attempts} attempts, {models} models, budget={budget:.0f}s):"
    ]
    lines.extend(f"  {error}" for error in (errors or ["no models configured"]))
    if key_rejected:
        lines.append(
            "hint: NVIDIA API key rejected (HTTP 401/403) by the provider — "
            "check NVIDIA_API_KEY, the secret slot and quota"
        )
    elif saw_retryable:
        lines.append(
            "hint: provider NVIDIA is unavailable or the key/quota is exhausted — "
            "check status and NVIDIA_API_KEY"
        )
    return "\n".join(lines)


def preflight_models(api_key: str, *, timeout: int = 10) -> set[str] | None:
    """Дешёвый GET /v1/models: множество advertised id или None (fail-open).

    Best-effort: 401/403 — fail-closed RuntimeError (вердикт всё равно
    невозможен); любой другой сбой (сеть/429/5xx/timeout/битый, недокачанный
    или неожиданный по форме ответ, MemoryError/RecursionError, а также
    пустой список advertised) — одна строка в лог и идём в цепочку:
    preflight никогда не роняет review.
    """
    req = urllib.request.Request(
        NVIDIA_MODELS_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "harness-test-user/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = _read_http_body(resp, MAX_PAGE_BYTES, what="NVIDIA models response")
        data = json.loads(raw)
        items = data.get("data") if isinstance(data, dict) else None
        advertised = {
            str(item["id"]) for item in (items if isinstance(items, list) else [])
            if isinstance(item, dict) and item.get("id")
        }
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError(
                f"NVIDIA API key rejected (HTTP {exc.code}) by preflight; "
                "check NVIDIA_API_KEY / secret slot / quota"
            ) from exc
        print(
            f"[test-user] preflight: /v1/models -> HTTP {exc.code}; continuing (fail-open)",
            file=sys.stderr,
        )
        return None
    except Exception as exc:  # noqa: BLE001 — preflight best-effort: fail-open
        print(
            f"[test-user] preflight: /v1/models failed: {type(exc).__name__}; "
            "continuing (fail-open)",
            file=sys.stderr,
        )
        return None
    return advertised or None


def _has_attachable_images(screenshots: Iterable[Path]) -> bool:
    """Есть ли хоть один скриншот, который реально уйдёт в image_url.

    Та же граница, что у ``image_data_url``: файл читаем, непустой и не
    тяжелее MAX_IMAGE_BYTES. Несуществующие/битые пути не считаются.
    """
    for shot in screenshots:
        try:
            size = shot.stat().st_size
        except OSError:
            continue
        if 0 < size <= MAX_IMAGE_BYTES:
            return True
    return False


def _is_image_fallback_error(status: int | None, detail: str) -> bool:
    """Повод для text-only повтора: HTTP 503 с картинками или content safety screening."""
    if status == 503:
        return True
    return "content safety screening" in str(detail or "").lower()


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
    budget_seconds: float | None = None,
    preflight: bool = False,
    image_fallback: bool | None = None,
) -> tuple[str, str, list[str]]:
    """Цепочка моделей с retry/backoff и жёстким бюджетом времени.

    Возвращает (content, model_used, errors). Retryable-ошибки (5xx/429/
    timeout/сеть) повторяются до REVIEW_ATTEMPTS раз с паузой
    ``_backoff_delay``; permanent (410/404, 400/422, 401/403) сразу переходят
    к следующей модели; пустой content/невалидный вердикт (is_valid) — тоже.

    Digest HTML (``html_digest(html)``) передаётся в каждый вызов
    ``nvidia_vision_call`` и попадает в текстовую часть, когда картинки не
    приложены (текстовая модель, тяжёлые/отсутствующие скриншоты, text-only
    повтор).

    Image fallback (``image_fallback``; по умолчанию из
    ``load_image_fallback()`` = env ``HARNESS_TEST_USER_IMAGE_FALLBACK`` ->
    ``test_user.review.image_fallback`` -> true): если вызов С ПРИЛОЖЕННЫМИ
    картинками падает HTTP 503 (включая «content safety screening», который
    NVIDIA отдаёт на image_url с 2026-12-19) или ошибкой с этим текстом,
    та же модель ОДИН раз вызывается повторно text-only (без image_url,
    с HTML-дайджестом). Успешный text-only повтор возвращает вердикт и не
    считается provider-сбоем для breaker'а; если и text-only упал — это
    обычная ошибка (retry/backoff/breaker как раньше).

    Circuit breaker ведётся per model: provider-сбои (HTTP 5xx/timeout)
    считаются отдельно для каждой модели, и после ``REVIEW_BREAKER_THRESHOLD``
    подряд у одной модели открывается только её breaker — оставшиеся попытки
    этой модели пропускаются, цепь идёт к следующей. Когда все доступные
    модели открыты, цепь не обрывается сразу: после cooldown breaker
    полуоткрывается (half-open) и модель пробуется снова с экспоненциальным
    backoff (+jitter, потолок), пока не кончится общий review-бюджет. Тогда
    глобальный abort (RuntimeError) с накопленной статистикой. Non-provider
    исходы (429/410/401, сеть, пустой content, невалидный вердикт) сбрасывают
    streak только своей модели: endpoint ответил, значит провайдер жив.
    Проверки 401/403/4xx в half-open не ретраятся (ключ/запрос отвергнуты).
    Preflight (``preflight=True``): если /v1/models вернул непустое множество
    advertised, модели не из него вычёркиваются из цепи (порядок оставшихся
    сохраняется); пустая после фильтра цепь — fail fast RuntimeError с
    причиной (advertised/configured counts), без вызова провайдера. Если
    preflight вернул None (сеть/HTTP-сбой/пустой ответ) — цепь идёт целиком
    (fail-open). Каждая попытка логируется без ключей и тел ответов.
    """
    digest = html_digest(html) if html else ""
    image_fallback = (
        load_image_fallback() if image_fallback is None else bool(image_fallback)
    )
    budget = float(REVIEW_CHAIN_BUDGET_SECONDS if budget_seconds is None else budget_seconds)
    started = _now()
    deadline = started + max(0.0, budget)

    images_failed: set[str] = set()

    def _call_model(model: str, timeout: int):
        """Один логический вызов модели; text-only повтор после image-503.

        Возвращает (content, error_info, error_exc): успех — error_info и
        error_exc равны None; ошибка — error_info=(kind, status, detail) и
        исключение для retry/backoff/breaker-логики вызывающего цикла. Для
        упавшего text-only повтора возвращается именно его ошибка (обычный
        retry/backoff/breaker, как для любого одиночного сбоя), а модель
        запоминается в ``images_failed``: повторные попытки этой модели в
        этом же вызове review идут сразу text-only (без второго image-503).
        """
        nonlocal attempts_total
        call_kwargs = {
            "prompt": prompt,
            "issue_text": issue_text,
            "evidence": evidence,
            "digest": digest,
            "model": model,
        }
        vision = _is_vision_model(model)
        dropped = vision and model in images_failed
        # Текстовая модель скриншоты не прикладывает (решает nvidia_vision_call);
        # VL после снятия картинок получает пустой список и attach_images=False.
        has_images = (
            vision and not dropped and _has_attachable_images(screenshots)
        )
        try:
            content = nvidia_vision_call(
                api_key,
                screenshots=[] if dropped else screenshots,
                timeout=timeout,
                attach_images=vision and not dropped,
                **call_kwargs,
            )
            return content, None, None
        except Exception as exc:  # noqa: BLE001 — классифицируем ниже
            info = _classify_review_error(exc, extra_secrets=(api_key,))
            kind, status, detail = info
            if not (
                image_fallback
                and has_images
                and _is_image_fallback_error(status, detail)
            ):
                return "", info, exc
            status_label = f"HTTP {status}" if status is not None else "no HTTP status"
            print(
                redact(
                    f"[test-user] review attempt model={model}: image request "
                    f"failed ({kind}, {status_label}: {detail}); retrying same "
                    "model ONCE text-only without images (HTML digest)"
                ),
                file=sys.stderr,
            )
            remaining = deadline - _now()  # остаток бюджета на text-only повтор
            if remaining <= MIN_ATTEMPT_SECONDS:
                print(
                    f"[test-user] image fallback: no budget for text-only retry "
                    f"model={model}",
                    file=sys.stderr,
                )
                return "", info, exc
            text_timeout = max(1, min(ATTEMPT_TIMEOUT_SECONDS, int(remaining)))
            attempts_total += 1
            try:
                content = nvidia_vision_call(
                    api_key,
                    screenshots=[],
                    timeout=text_timeout,
                    attach_images=False,
                    **call_kwargs,
                )
            except Exception as text_exc:  # noqa: BLE001 — классифицируем ниже
                images_failed.add(model)
                text_info = _classify_review_error(
                    text_exc, extra_secrets=(api_key,)
                )
                text_kind, text_status, text_detail = text_info
                text_status_label = (
                    f"HTTP {text_status}" if text_status is not None else "no HTTP status"
                )
                print(
                    redact(
                        f"[test-user] review attempt model={model} text-only "
                        f"retry failed -> {text_detail} ({text_kind}, "
                        f"{text_status_label})"
                    ),
                    file=sys.stderr,
                )
                return "", text_info, text_exc
            print(
                redact(
                    f"[test-user] review attempt model={model} text-only retry "
                    "succeeded (images not used, HTML digest used)"
                ),
                file=sys.stderr,
            )
            return content, None, None
    if preflight:
        advertised = preflight_models(api_key)
        # preflight_models отдаёт None при сетевом сбое и на пустом/битом
        # ответе — тогда цепь идёт целиком (fail-open, как раньше). Непустое
        # множество advertised — источник истины: необъявленные модели
        # вычёркиваем, чтобы не жечь breaker детерминированными 503/404.
        configured = [m.strip() for m in models if m.strip()]
        if advertised and configured:
            kept = [m for m in configured if m in advertised]
            pruned: list[str] = []
            for model in configured:
                if model not in advertised and model not in pruned:
                    pruned.append(model)
            if pruned:
                print(
                    redact(
                        f"[test-user] preflight: pruned {len(pruned)} model(s) not "
                        f"advertised by /v1/models: {', '.join(pruned)}"
                    ),
                    file=sys.stderr,
                )
            if not kept:
                raise RuntimeError(
                    redact(
                        "preflight: no configured review model is advertised by "
                        f"/v1/models (advertised={len(advertised)}, "
                        f"configured={len(configured)}: "
                        f"{', '.join(configured) or 'none'}); update "
                        "test_user.review_models or HARNESS_TEST_USER_MODELS"
                    )
                )
            models = kept
    errors: list[str] = []
    retired: set[str] = set()
    key_rejected = False
    saw_retryable = False
    attempts_total = 0
    models_tried = 0
    tried: set[str] = set()
    # Per-model breaker: streak/failures хранятся по каждой модели отдельно.
    # open_failures копит заметки моделей, чей breaker уже открылся (для
    # итогового abort-сообщения, когда открывать больше некого).
    breaker_streak: dict[str, int] = {}
    breaker_failures: dict[str, list[str]] = {}
    open_failures: list[str] = []
    # Half-open: модель с открытым breaker'ом снова доступна после cooldown.
    # breaker_rounds растит cooldown при повторном открытии, given_up хранит
    # модели, чей half-open исход был не про доступность провайдера (их не
    # ретраим), exhausted_all включает режим half-open только когда ВСЕ
    # доступные модели реально исчерпаны (открыты/пробованы/retired).
    breaker_open_until: dict[str, float] = {}
    breaker_rounds: dict[str, int] = {}
    given_up: set[str] = set()
    exhausted_all = False
    half_open_attempts = 0

    def _breaker_abort(*, budget_exhausted: bool = False) -> RuntimeError:
        """Итоговый abort с накопленной статистикой (без секретов)."""
        return RuntimeError(
            _render_breaker_error(
                errors,
                open_failures,
                elapsed=_now() - started,
                attempts=attempts_total,
                models=models_tried,
                budget=budget,
                threshold=REVIEW_BREAKER_THRESHOLD,
                half_open_attempts=half_open_attempts,
                budget_exhausted=budget_exhausted,
            )
        )

    def _all_models_exhausted() -> bool:
        """Все доступные модели реально исчерпаны, а не только первая открытая.

        Модель исчерпана, если она retired, открыта breaker'ом или уже
        пробована в этом проходе. Пока есть непробованная модель, half-open
        не включается: цепь обязана сначала дойти до неё.
        """
        for raw in models:
            candidate = raw.strip()
            if not candidate or candidate in retired:
                continue
            if candidate in breaker_open_until or candidate in tried:
                continue
            return False
        return True

    for model_index, model in enumerate(models):
        model = model.strip()
        if not model or model in retired:
            continue
        if model in breaker_open_until:
            # Breaker открыт: повтор этой модели — только в half-open фазе,
            # после cooldown (не обходим breaker дублем в списке моделей).
            continue
        if _now() >= deadline:
            errors.append(f"{model}: not tried (budget exhausted)")
            continue
        models_tried += 1
        tried.add(model)
        notes: list[str] = []
        opened = False
        for attempt in range(1, REVIEW_ATTEMPTS + 1):
            remaining = deadline - _now()
            if remaining <= MIN_ATTEMPT_SECONDS:
                notes.append("budget exhausted")
                break
            timeout = max(1, min(ATTEMPT_TIMEOUT_SECONDS, int(remaining)))
            attempt_started = _now()
            attempts_total += 1
            content, error_info, exc = _call_model(model, timeout)
            if error_info is not None:
                assert exc is not None
                kind, status, detail = error_info
                elapsed = _now() - attempt_started
                print(
                    f"[test-user] review attempt model={model} "
                    f"attempt={attempt}/{REVIEW_ATTEMPTS} timeout={timeout}s "
                    f"-> {detail} ({kind}, {elapsed:.1f}s)",
                    file=sys.stderr,
                )
                key_rejected = key_rejected or status in (401, 403)
                saw_retryable = saw_retryable or kind == "retryable"
                if status in (404, 410):
                    retired.add(model)  # модель снята/не существует: больше не зовём
                note = _attempt_note(kind, status, detail, timeout)
                notes.append(note)
                if _is_provider_failure(kind, status, detail, exc):
                    breaker_streak[model] = breaker_streak.get(model, 0) + 1
                    breaker_failures.setdefault(model, []).append(f"{model}: {note}")
                else:
                    breaker_streak[model] = 0
                    breaker_failures.pop(model, None)
                if (
                    REVIEW_BREAKER_THRESHOLD
                    and breaker_streak.get(model, 0) >= REVIEW_BREAKER_THRESHOLD
                ):
                    # Открываем breaker ТОЛЬКО этой модели: не жжём её
                    # оставшиеся попытки, но и не обрываем цепь, пока есть
                    # кого пробовать дальше.
                    open_failures.extend(breaker_failures.pop(model, []))
                    breaker_streak[model] = 0
                    breaker_rounds[model] = breaker_rounds.get(model, 0) + 1
                    breaker_open_until[model] = _now() + _breaker_cooldown(
                        breaker_rounds[model]
                    )
                    errors.append(f"{model}: {_summarize_attempts(notes)}")
                    remaining_models: list[str] = []
                    for candidate in models[model_index + 1:]:
                        candidate = candidate.strip()
                        if (
                            candidate
                            and candidate not in retired
                            and candidate not in tried
                            and candidate not in remaining_models
                        ):
                            remaining_models.append(candidate)
                    if remaining_models:
                        print(
                            f"[test-user] breaker open for {model}: "
                            f"trying next model {remaining_models[0]}",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[test-user] breaker open for {model}: "
                            "no further untried models in this pass",
                            file=sys.stderr,
                        )
                    opened = True
                    break
                if kind != "retryable" or attempt == REVIEW_ATTEMPTS:
                    break
                delay = _backoff_delay(
                    attempt, _retry_after_seconds(exc), deadline - _now()
                )
                if delay <= 0:
                    notes.append("no budget for retry")
                    break
                print(
                    f"[test-user] retry model={model} in {delay:.1f}s ({detail[:80]})",
                    file=sys.stderr,
                )
                _sleep(delay)
                continue
            if not content.strip():
                notes.append("empty content")
                # endpoint ответил: это не недоступность провайдера
                breaker_streak[model] = 0
                breaker_failures.pop(model, None)
                break
            if is_valid is not None and not is_valid(content):
                notes.append(
                    f"unparseable verdict: {redact(content)[:150]!r}"
                )
                breaker_streak[model] = 0
                breaker_failures.pop(model, None)
                break
            return content, model, errors
        if opened:
            continue
        errors.append(f"{model}: {_summarize_attempts(notes) or 'failed'}")
        print(redact(f"[test-user] fallback: {errors[-1]}"), file=sys.stderr)
    # Half-open включается ТОЛЬКО когда все доступные модели реально
    # исчерпаны: каждая retired, открыта breaker'ом или уже пробована.
    # Открытие одной модели при непробованных соседях half-open не запускает.
    exhausted_all = bool(breaker_open_until) and _all_models_exhausted()
    if exhausted_all:
        print(
            "[test-user] all models exhausted or circuit-open: "
            f"starting half-open retries (budget left "
            f"{max(0.0, deadline - _now()):.0f}s)",
            file=sys.stderr,
        )
    # Half-open: ждём cooldown и пробуем снова (breaker полуоткрыт),
    # пока хватает общего review-бюджета. Каждая попытка логируется.
    while exhausted_all and breaker_open_until:
        candidates = [
            m for m in breaker_open_until
            if m not in retired and m not in given_up
        ]
        if not candidates:
            break
        remaining = deadline - _now()
        if remaining <= MIN_ATTEMPT_SECONDS:
            raise _breaker_abort(budget_exhausted=True)
        wait = max(
            0.0, min(breaker_open_until[m] for m in candidates) - _now()
        )
        if wait > remaining - MIN_ATTEMPT_SECONDS:
            raise _breaker_abort(budget_exhausted=True)
        if wait > 0:
            print(
                f"[test-user] all models circuit-open: half-open retry in "
                f"{wait:.1f}s (budget left {remaining:.0f}s)",
                file=sys.stderr,
            )
            _sleep(wait)
        ready = [m for m in candidates if breaker_open_until[m] <= _now()]
        for model in ready:
            remaining = deadline - _now()
            if remaining <= MIN_ATTEMPT_SECONDS:
                raise _breaker_abort(budget_exhausted=True)
            timeout = max(1, min(ATTEMPT_TIMEOUT_SECONDS, int(remaining)))
            attempt_started = _now()
            attempts_total += 1
            half_open_attempts += 1
            content, error_info, exc = _call_model(model, timeout)
            if error_info is not None:
                assert exc is not None
                kind, status, detail = error_info
                attempt_elapsed = _now() - attempt_started
                print(
                    f"[test-user] review attempt model={model} half-open "
                    f"timeout={timeout}s -> {detail} "
                    f"({kind}, {attempt_elapsed:.1f}s)",
                    file=sys.stderr,
                )
                key_rejected = key_rejected or status in (401, 403)
                saw_retryable = saw_retryable or kind == "retryable"
                note = _attempt_note(kind, status, detail, timeout)
                if status in (404, 410):
                    retired.add(model)
                    breaker_open_until.pop(model, None)
                    continue
                if _is_provider_failure(kind, status, detail, exc):
                    breaker_rounds[model] = breaker_rounds.get(model, 0) + 1
                    breaker_open_until[model] = _now() + _breaker_cooldown(
                        breaker_rounds[model]
                    )
                    open_failures.append(f"{model}: {note}")
                else:
                    # 401/403/4xx или иной ответ endpoint'а: breaker закрыт,
                    # повторных попыток этой модели не делаем (без retry).
                    breaker_open_until.pop(model, None)
                    given_up.add(model)
                continue
            if not content.strip():
                breaker_open_until.pop(model, None)
                given_up.add(model)
                continue
            if is_valid is not None and not is_valid(content):
                breaker_open_until.pop(model, None)
                given_up.add(model)
                continue
            return content, model, errors
    if exhausted_all:
        raise _breaker_abort()
    elapsed = _now() - started
    print(
        f"[test-user] review chain exhausted in {elapsed:.0f}s: "
        f"{models_tried} models, {attempts_total} attempts, budget={budget:.0f}s",
        file=sys.stderr,
    )
    raise RuntimeError(
        _render_chain_error(
            errors,
            key_rejected=key_rejected,
            saw_retryable=saw_retryable,
            elapsed=elapsed,
            attempts=attempts_total,
            models=models_tried,
            budget=budget,
        )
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
        # redact ДО среза: секрет на границе 200 не должен утечь половиной.
        raise ValueError(
            f"verdict has no JSON object: {redact(str(raw or ''))[:200]}"
        )
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"verdict JSON invalid: {redact(str(exc))}") from None
    if not isinstance(data, dict):
        raise ValueError("verdict must be an object")
    verdict = str(data.get("verdict") or "").strip().lower()
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict: {redact(repr(verdict))}")
    data["verdict"] = verdict
    data["tasks"] = [t for t in (data.get("tasks") or []) if isinstance(t, dict) and str(t.get("title") or "").strip()]
    for key in ("good", "broken", "missing"):
        data[key] = [str(x) for x in (data.get(key) or []) if str(x).strip()]
    return data


VERDICT_COMMENT_MARKER = "<!-- harness-test-user v1 -->"


def render_comment(
    verdict: dict[str, Any],
    *,
    live_url: str,
    shots: list[Path],
    findings: Iterable[Finding] | None = None,
    counts: Mapping[str, int] | None = None,
    retries: Iterable[str] = (),
    duplicates: Iterable[Mapping[str, Any]] = (),
) -> str:
    """Комментарий в ишью: вердикт глазами пользователя + находки.

    Аннотированный режим (``findings`` передан, даже пустым): печатаются
    ВСЕ находки — без обрезки ``[:12]`` (§2.5), каждая с бейджем; task-блоки
    с witness-ссылкой; подавление видно построчно (§2.3-visibility); блок
    ``### Сводка прогона`` со счётчиками (§4.5). Счётчики — из
    ``finding_counts`` (единственный источник, §2.6).

    Совместимый режим (``findings`` не передан) — прежние секции из
    вердикта, тоже без обрезки.
    """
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
    if findings is None:
        for key, title in (("good", "Работает хорошо"), ("broken", "Сломано/раздражает"),
                           ("missing", "Не хватает относительно ишью")):
            items = verdict.get(key) or []
            if items:
                lines += [f"", f"### {title}"] + [f"- {item}" for item in items]
        tasks = verdict.get("tasks") or []
        if tasks:
            lines += ["", "### Предложения задач"]
            for task in tasks:
                priority = str(task.get("priority") or "medium")
                lines.append(
                    f"- **{task['title']}** ({priority}): {str(task.get('details') or '').strip()[:400]}"
                )
    else:
        findings_list = [_coerce_finding(item) for item in findings]
        duplicates_list = list(duplicates)
        if counts is None:
            counts = finding_counts(findings_list)
        good = verdict.get("good") or []
        if good:
            lines += ["", "### Работает хорошо"] + [f"- {item}" for item in good]
        for kind, title in (("broken", "Сломано/раздражает"),
                            ("missing", "Не хватает относительно ишью"),
                            ("browser", "Подтверждено браузером")):
            items = [item for item in findings_list if item.kind == kind]
            if items:
                lines += ["", f"### {title}"]
                lines += [
                    f"- {item.text} {item.badge}".rstrip() for item in items
                ]
        task_findings = [item for item in findings_list if item.kind == "task"]
        raw_tasks = list(verdict.get("tasks") or [])
        if task_findings:
            lines += ["", "### Предложения задач"]
            duplicate_data = {
                str(item.get("duplicate_of") or ""): item for item in duplicates_list
            }
            for position, finding in enumerate(task_findings):
                task = raw_tasks[position] if position < len(raw_tasks) else {}
                priority = str(task.get("priority") or "medium")
                details = str(task.get("details") or "").strip()[:400]
                line = f"- **{finding.text}** ({priority}): {details}"
                if finding.badge:
                    line += f" {finding.badge}"
                if finding.status == "duplicate" and finding.witness:
                    line += f" → {finding.witness}"
                lines.append(line)
                if finding.status == "duplicate" and finding.witness:
                    data = duplicate_data.get(finding.witness)
                    if data:
                        lines.append(
                            f"- Подавлено как дубль: **{finding.text}** → "
                            f"{finding.witness} (state={data.get('state') or ''}, "
                            f"state_reason={data.get('state_reason') or ''}, "
                            f"completed={str(bool(data.get('completed'))).lower()}, "
                            f"retry={str(bool(data.get('retry'))).lower()}, "
                            f"{data.get('url') or ''})"
                        )
                    else:
                        lines.append(
                            f"- Подавлено как дубль: **{finding.text}** → "
                            f"{finding.witness}"
                        )
        lines += ["", "### Сводка прогона"]
        lines += [
            f"- Расхождений: {int(counts.get('mismatches', 0))}",  # type: ignore[union-attr]
            f"- Новых задач: {int(counts.get('tasks_created', 0))}",  # type: ignore[union-attr]
            f"- Подавлено дублей: {int(counts.get('duplicates_suppressed', 0))}",  # type: ignore[union-attr]
            f"- Отброшено: {int(counts.get('dropped', 0))}",  # type: ignore[union-attr]
            f"- Не проверено: {int(counts.get('unverified', 0))}",  # type: ignore[union-attr]
        ]
        suppressed_refs: list[str] = []
        for finding in task_findings:
            if (
                finding.status == "duplicate"
                and finding.witness
                and finding.witness not in suppressed_refs
            ):
                suppressed_refs.append(finding.witness)
        if suppressed_refs:
            lines.append(f"- Подавлено: {', '.join(suppressed_refs)}")
        # Retry — только closed+harness:retry (§2.3): open+label и reopened
        # отражаются как retry=true в witness-данных, но не как событие.
        for ref in retries:
            lines.append(f"- Retry: {ref} (harness:retry)")
        # T40-b: recreate-guard виден в сводке только когда был.
        guard_blocked = [
            item for item in duplicates_list if item.get("recreate_guard")
        ]
        guard_verified = [
            item
            for item in duplicates_list
            if item.get("verified_fix") and not item.get("recreate_guard")
        ]
        if guard_blocked or guard_verified:
            lines.append(
                f"- Recreate-guard: заблокировано {len(guard_blocked)}, "
                f"эскалировано "
                f"{sum(1 for item in guard_blocked if item.get('escalation'))}, "
                f"подтверждённых регрессий {len(guard_verified)}"
            )
        lines.append(f"- URL: {live_url}")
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
            redact(f"[test-user] verdict dedup: cannot read {repo}#{issue}: {exc}"),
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

RECREATE_GUARD_MARKER = "<!-- test-user:recreate-guard -->"


def _canonical_guard_comment(body: str) -> str:
    """Witness-текст без маркера и хвостовых пробелов — для дедупа."""
    return "\n".join(
        line.rstrip()
        for line in str(body or "").splitlines()
        if RECREATE_GUARD_MARKER not in line
    ).strip()


def render_recreate_guard_comment(result: DuplicateResult) -> str:
    """Witness-комментарий на родительском review-issue (T40-b §2.4).

    Только refs/состояния/итог проверки: без body, секретов и transcript'а.
    Текст канонический (не зависит от прогона), поэтому повторный прогон с
    тем же миром дедуплицируется.
    """
    details = f"state={result.state or 'unknown'}"
    if result.state_reason:
        details += f", state_reason={result.state_reason}"
    details += f", completed={str(bool(result.completed)).lower()}"
    checked = (
        result.verified_fix
        or "ничего не найдено (merge SHA / принятый SPEC отсутствуют)"
    )
    lines = [
        "## Тестовый пользователь: recreate-guard",
        "",
        f"- Повтор нерешённой находки: `{result.key or 'key неизвестен'}`",
        f"- Witness: {result.duplicate_of} ({details})",
        f"- Проверено: {checked}",
        "- Создание заблокировано: unresolved closed duplicate.",
        "- Эскалация: переоткрыть witness или пометить его `harness:retry`.",
        "",
        RECREATE_GUARD_MARKER,
    ]
    return "\n".join(lines)


def post_recreate_guard_comments(
    gh: GitHub,
    repo: str,
    issue: int,
    results: Iterable[DuplicateResult],
) -> int:
    """Один witness-комментарий на родителя для каждого guard-block (T40-b).

    Дедуп по каноническому тексту, как у ``verdict_comment_exists``:
    повторный прогон не плодит комментарии. Ошибка чтения комментариев
    fail-open (лучше один повтор, чем потерянная эскалация). Возвращает
    число реально отправленных комментариев.
    """
    escalations = [
        result
        for result in results
        if result.recreate_guard and result.escalation
    ]
    if not escalations:
        return 0
    try:
        comments = gh.get_comments(repo, issue)
    except Exception as exc:  # noqa: BLE001 — ревью не должно падать на дедупе
        print(
            redact(f"[test-user] recreate-guard dedup: cannot read {repo}#{issue}: {exc}"),
            file=sys.stderr,
        )
        comments = []
    existing = {
        _canonical_guard_comment(str(item.get("body") or ""))
        for item in comments
        if RECREATE_GUARD_MARKER in str(item.get("body") or "")
    }
    posted = 0
    for result in escalations:
        body = render_recreate_guard_comment(result)
        canonical = _canonical_guard_comment(body)
        if canonical in existing:
            continue
        gh.comment(repo, issue, body)
        existing.add(canonical)
        posted += 1
    return posted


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
    counts: Mapping[str, int] | None = None,
    retries: Iterable[str] = (),
) -> str:
    """Короткая сводка вердикта для дневника (A3).

    Дневной дайджест (`core/scripts/daily.py`) читает такие комментарии по
    маркеру `<!-- test-user:verdict -->` — отсюда владелец видит, что
    произошло с живыми проектами, не открывая каждый ишью.

    Формат — список `- Ключ: значение`: ключи фиксированы, чтобы дайджест
    мог их разобрать (`parse_test_user_fields`). Подписи «Расхождений» и
    «Новых задач» не переименовываются (§2.6); новые строки добавляются
    после «Новых задач» (§4.4): «Подавлено дублей / Отброшено / Не
    проверено». «Расхождений» = только confirmed-находки (§2.6), «Новых
    задач» = только успешные POST. Retry-строки — только для closed +
    ``harness:retry`` (§2.3); open+label и reopened в ``retries[]`` не
    попадают и здесь не печатаются.
    """
    token = str(verdict.get("verdict") or "")
    counters = counts or {}
    raw_mismatches = len(verdict.get("broken") or []) + len(verdict.get("missing") or [])
    lines = [
        DIARY_MARKER,
        "",
        f"- Проект: {alias or '—'}",
        f"- Вердикт: {VERDICT_LABELS.get(token, token or '—')}",
        f"- Дата: {date_iso}",
        f"- Расхождений: {int(counters.get('mismatches', raw_mismatches))}",
        f"- Новых задач: {int(counters.get('tasks_created', queued_count))}",
        f"- Подавлено дублей: {int(counters.get('duplicates_suppressed', 0))}",
        f"- Отброшено: {int(counters.get('dropped', 0))}",
        f"- Не проверено: {int(counters.get('unverified', 0))}",
    ]
    for ref in retries:
        lines.append(f"- Retry: {ref} (harness:retry)")
    lines += [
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
            redact(f"[test-user] diary dedup: cannot read {repo}#{issue}: {exc}"),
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


def queued_task_title(task: Mapping[str, Any], *, alias: str = "") -> str:
    """Заголовок задачи: проект в префиксе, иначе dispatch не знает target.

    Единая формула для annotate_findings и построения queued[] — identity
    кандидата вычисляется из того же (обрезанного) заголовка, что уходит
    в POST.
    """
    prefix = f"[{alias}]" if alias else "[test-user]"
    return f"{prefix} {str(task.get('title') or '')[:120]}"


def queued_task_labels(alias: str = "") -> list[str]:
    """Лейблы создаваемой задачи: очередь + target проекта."""
    labels = ["harness:backlog"]
    if alias:
        labels.append(f"target:{alias}")
    return labels


def pick_queued_tasks(verdict: dict[str, Any]) -> list[dict[str, Any]]:
    """Сырой список tasks по приоритету, БЕЗ обрезки (T37 §2.6).

    Кап автономии переехал в :func:`annotate_findings`: MAX_TASKS_PER_RUN
    применяется ТОЛЬКО после дедупа к кандидатам, реально претендующим
    на создание, иначе дубли съедают кап и следующая задача теряется.
    """
    priority_order = {"high": 0, "medium": 1, "low": 2}
    return sorted(
        verdict.get("tasks") or [],
        key=lambda t: priority_order.get(str(t.get("priority") or "medium"), 1),
    )


class WitnessCommentFetcher:
    """Bounded, cached comment lookup for closed witnesses (T40-b).

    One GET per witness record, at most ``limit`` GETs per run.  A failed
    fetch is cached as ``None``; the guard treats it as "not confirmed" and
    blocks the create (fail-closed), never as a silent recreate.  A record
    over the budget is not fetched at all (also fail-closed).
    """

    def __init__(self, gh: GitHub, *, limit: int = MAX_WITNESS_COMMENT_FETCHES) -> None:
        self._gh = gh
        self._limit = max(0, int(limit))
        self._cache: dict[str, list[dict[str, Any]] | None] = {}
        self.fetches = 0

    def comments_for(self, record: RequestRecord) -> list[dict[str, Any]] | None:
        ref = record.ref
        if ref in self._cache:
            return self._cache[ref]
        if self.fetches >= self._limit:
            print(
                f"[test-user] witness comments: budget exhausted, {ref} not checked",
                file=sys.stderr,
            )
            return None
        self.fetches += 1
        try:
            comments = self._gh.get_comments(record.repo, record.issue)
            self._cache[ref] = list(comments or ())
        except Exception as exc:  # noqa: BLE001 — guard обязан упасть в block
            print(
                redact(f"[test-user] witness comments: cannot read {ref}: {exc}"),
                file=sys.stderr,
            )
            self._cache[ref] = None
        return self._cache[ref]

    def map_for(
        self, records: Iterable[RequestRecord]
    ) -> dict[str, list[dict[str, Any]] | None]:
        """comments_by_ref for the closed records of one witness group."""
        return {
            record.ref: self.comments_for(record)
            for record in records
            if record.state == "closed"
        }


def annotate_findings(
    verdict: Mapping[str, Any],
    ledger_view: LedgerView | None,
    *,
    dry_run: bool,
    dispositions: Iterable[Mapping[str, Any]] = (),
    alias: str = "",
    create_issue_cb: Any = None,
    results_by_index: dict[int, DuplicateResult] | None = None,
    witness_comments: WitnessCommentFetcher | None = None,
    bot_login: str = DEFAULT_BOT_LOGIN,
    memory: tum.MemoryContext | None = None,
    repo_exists_value: bool | None = None,
    parent_issue: int = 0,
    memory_results: dict[int, tum.MemoryDecision] | None = None,
    memory_mode: str = "enforce",
    repo_related: set[int] | None = None,
) -> list[Finding]:
    """Аннотированный список всех находок вердикта (T37 §2.3, порядок фаз).

    1. broken/missing в исходном порядке: статус из ``finding_dispositions``
       (переиспользование, не дублирование) или ``confirmed``; точные повторы
       (нормализованный текст в пределах kind) — первый сохраняет статус,
       остальные ``duplicate_repeat``.
    2. tasks — ВСЕ сырые (обрезки cap здесь больше нет): точные повторы
       (та же подпись key/title/details) после первого — ``duplicate_repeat``;
       остальные ``select_witness`` → ``duplicate`` (witness из primary) /
       кандидат. При ``witness_comments`` (T40-b) вместо голого
       ``select_witness`` работает recreate-guard:
       ``select_witness_with_disposition`` + ``disposition_for`` на closed
       witness'ах (комментарии witness'а фетчатся bounded, по одному GET):
       open → ``duplicate`` (как раньше), closed без живого proof →
       ``create_blocked`` (``unresolved closed duplicate``), closed с proof
       (merge SHA / принятый SPEC) → кандидат-регрессия с ``verified_fix``.
       После exact-witness/T74 идут repo-existence gate (``repo_exists_value``:
       pure create_repository при существующем/неизвестном репо →
       ``create_blocked``, UI → related) и memory-gate (``memory``: парафраз
       уже сделанного/отклонённого, решение через ту же T74-матрицу;
       ``memory_mode`` off/shadow/enforce).
    3. Cap ПОСЛЕ дедупа к кандидатам: создание идёт по приоритету
       high→medium→low, затем стабильный исходный порядок; слот капа
       занимает только реально создаваемая задача; в пределах cap:
       POST → ``created`` | dry-run → ``would_create``; сверх cap —
       ``create_blocked`` (``task cap reached``); reconcile-ошибка
       (``ledger_view is None``) — ``create_blocked`` без POST для всех
       tasks; живой прогон без колбэка — ``create_blocked``
       (``create unavailable``). Точный повтор уже созданной в этом
       прогоне задачи вторым POST не уходит: живой колбэк ведёт
       comparable (→ ``duplicate``), иначе — ``duplicate_repeat``.

    ``create_issue_cb(index, task, identity, title, labels)`` вызывается
    только в живом прогоне для задач в пределах cap (POST + связка с
    родителем); в dry-run ни одна запись не выполняется и колбэк не
    вызывается. ``results_by_index`` — out-параметр: подавления кандидатов
    (``DuplicateResult``) по индексу сырой задачи, чтобы dedup-артефакт и
    queued[] строились из того же решения, что и статусы находок.

    Ни один элемент не удаляется; broken/missing никогда не получают
    статус ``duplicate`` (только ``duplicate_repeat`` для точных повторов).
    """
    findings: list[Finding] = []

    # --- Фаза 1: broken/missing в исходном порядке -------------------------
    disposition_queues: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for item in dispositions:
        key = (str(item.get("kind") or ""), str(item.get("text") or ""))
        disposition_queues.setdefault(key, []).append(item)

    seen_normalized: set[tuple[str, str]] = set()
    for kind in ("broken", "missing"):
        for position, text in enumerate(verdict.get(kind) or []):
            value = str(text)
            queue = disposition_queues.get((kind, value))
            matched = queue.pop(0) if queue else None
            source = str((matched or {}).get("source") or "")
            disposition = str((matched or {}).get("disposition") or "")
            status = "confirmed"
            reason = ""
            if disposition == "unverified":
                status = "unverified"
                reason = (
                    "URL unreachable" if source == "live_url"
                    else "repo existence unknown"
                )
            elif disposition == "contradicted":
                status = "contradicted"
                reason = "live 200" if source == "live_url" else "existing repo"
            elif disposition == "historical_url":
                status = "historical_url"
            elif disposition == "related_to_existing_repo":
                # Бейдж, а не статус (§2.4): находка остаётся видимой.
                reason = "related_to_existing_repo"
            normalized = (kind, normalize_text(value))
            if normalized in seen_normalized:
                # Точный повтор: первый сохраняет статус, остальные —
                # duplicate_repeat (§2.5); ни в одном счётчике не считается.
                status = "duplicate_repeat"
                reason = ""
            else:
                seen_normalized.add(normalized)
            findings.append(
                Finding(
                    id=f"{kind}-{position + 1}",
                    kind=kind,
                    text=value,
                    status=status,
                    reason=reason,
                    badge=badge_for(status, reason),
                )
            )

    # --- Фаза 2/3: tasks — повторы, дедуп, затем cap к кандидатам ---------
    raw_tasks = list(verdict.get("tasks") or [])
    task_findings: list[Finding | None] = [None] * len(raw_tasks)
    candidates: list[tuple[int, dict[str, Any], RequestIdentity, str, list[str]]] = []
    # Подписи задач в исходном порядке: точный повтор (§2.5) сохраняет первый
    # статус, а сам получает duplicate_repeat и не занимает слот капа.
    # Подпись — по СЫРЫМ полям задачи (явный key, нормализованные
    # title/details), не по RequestIdentity: у identity без details
    # details_sha256 = fingerprint("None"), и предикат _match_kind склеил бы
    # разные задачи без деталей.
    seen_task_signatures: list[tuple[str, str, str]] = []
    # Task indexes whose repo-creation claim is UI-related, not contradictory.
    related_repo_indexes: set[int] = set()

    def _signature(task: Mapping[str, Any]) -> tuple[str, str, str]:
        return (
            str(task.get("key") or ""),
            normalize_text(str(task.get("title") or "")),
            normalize_text(str(task.get("details") or "")),
        )

    def _same_signature(
        a: tuple[str, str, str], b: tuple[str, str, str]
    ) -> bool:
        return any(x and x == y for x, y in zip(a, b))

    def _classify(identity: RequestIdentity) -> tuple[Any, Disposition]:
        """Witness + T40-b disposition for one candidate.

        Comments are fetched only for closed witness groups (bounded by
        ``witness_comments``); without a fetcher the legacy v3 suppression
        is kept so direct unit callers stay compatible.  Open tiers never
        need comments: they stay a plain ``suppress``.
        """
        if ledger_view is None:
            return None, Disposition(action="allow")
        witness = select_witness(identity, ledger_view.comparable)
        if witness is None:
            return None, Disposition(action="allow")
        if witness_comments is None or witness.primary.state != "closed":
            return witness, Disposition(action="suppress", reason=witness.reason)
        comments_by_ref = witness_comments.map_for(
            (witness.primary, *witness.also)
        )
        return select_witness_with_disposition(
            identity,
            ledger_view.comparable,
            comments_by_ref=comments_by_ref,
            bot_login=bot_login,
        )

    for index, task in enumerate(raw_tasks):
        text = str(task.get("title") or "")
        finding_id = f"task-{index + 1}"
        signature = _signature(task)
        if any(_same_signature(signature, seen) for seen in seen_task_signatures):
            task_findings[index] = Finding(
                id=finding_id,
                kind="task",
                text=text,
                status="duplicate_repeat",
                badge=badge_for("duplicate_repeat"),
            )
            continue
        seen_task_signatures.append(signature)
        if ledger_view is None:
            # Reconcile-ошибка: create запрещён (fail-closed), без POST (§2.7).
            task_findings[index] = Finding(
                id=finding_id,
                kind="task",
                text=text,
                status="create_blocked",
                reason="reconcile failed",
                badge=badge_for("create_blocked"),
            )
            continue
        title = queued_task_title(task, alias=alias)
        labels = queued_task_labels(alias)
        identity = request_identity(task, alias=alias, title=title)
        witness, disposition = _classify(identity)
        regress_allowed = False
        if witness is not None:
            result = DuplicateResult.from_witness(
                witness, key=identity.key, disposition=disposition
            )
            if results_by_index is not None:
                results_by_index[index] = result
            if disposition.action != "allow_regress":
                # block: повтор нерешённой находки (witness-комментарий и
                # эскалация делает main); suppress: прежний dedup.
                if disposition.action == "block":
                    task_findings[index] = Finding(
                        id=finding_id,
                        kind="task",
                        text=text,
                        status="create_blocked",
                        reason=disposition.reason or UNRESOLVED_CLOSED_REASON,
                        witness=witness.primary.ref,
                        badge=badge_for("create_blocked"),
                    )
                else:
                    task_findings[index] = Finding(
                        id=finding_id,
                        kind="task",
                        text=text,
                        status="duplicate",
                        reason=witness.reason,
                        witness=witness.primary.ref,
                        badge=badge_for(
                            "duplicate", witness=witness.primary.ref
                        ),
                    )
                continue
            # allow_regress: T74 доказал решение closed-запроса; кандидат
            # может создаваться как регрессия, memory-gate это не переопределяет.
            regress_allowed = True

        # Repo-existence gate (#288): дешевле memory (без GET комментариев) и
        # идёт раньше неё. Pure create_repository при существующем/неизвестном
        # target-репо не должен превращаться в POST (fail-closed).
        repo_disposition = task_repo_disposition(text, repo_exists_value)
        if repo_disposition in ("block_existing", "block_unknown"):
            task_findings[index] = Finding(
                id=finding_id,
                kind="task",
                text=text,
                status="create_blocked",
                reason=(
                    "existing repo"
                    if repo_disposition == "block_existing"
                    else "repo existence unknown"
                ),
                badge=badge_for("create_blocked"),
            )
            continue
        if repo_disposition == "related":
            # UI вокруг создания репо не противоречит существующему репо:
            # не блокируем, но помечаем в queued[].
            related_repo_indexes.add(index)
            if repo_related is not None:
                repo_related.add(index)

        # Memory gate (#288): только когда exact ledger-dedup ничего не нашёл
        # (T74 уже не принял решение). Матчер детерминированный, порог по
        # closure и margin/veto берутся из test_user_requests; финальное
        # решение block/allow_regress — та же T74-матрица disposition_for.
        if not regress_allowed and memory is not None and memory_mode != "off":
            try:
                memory_match = tum.match_memory(
                    identity, memory, parent=parent_issue or None
                )
            except Exception as exc:  # noqa: BLE001 - memory не роняет review
                print(
                    redact(
                        f"[test-user] memory gate: cannot match "
                        f"{identity.key or title!r}: {type(exc).__name__}: {exc}"
                    ),
                    file=sys.stderr,
                )
                if memory_mode == "enforce":
                    task_findings[index] = Finding(
                        id=finding_id,
                        kind="task",
                        text=text,
                        status="create_blocked",
                        reason="memory_gate_blocked",
                        badge=badge_for("create_blocked"),
                    )
                    continue
                memory_match = None
            if memory_match is not None:
                memory_witness = tum.witness_for(memory_match)
                memory_record = memory_witness.primary
                memory_comments = (
                    witness_comments.comments_for(memory_record)
                    if witness_comments is not None
                    else None
                )
                memory_verified_fix, memory_verified_kind = extract_verified_fix(
                    memory_comments or (),
                    bot_login=bot_login,
                    repo=memory_record.repo,
                )
                memory_disposition = disposition_for(
                    identity,
                    memory_record,
                    verified_fix=memory_verified_fix,
                    verified_kind=memory_verified_kind,
                )
                decision = tum.MemoryDecision(
                    action=memory_disposition.action,
                    reason=memory_disposition.reason,
                    match=memory_match,
                    disposition=memory_disposition,
                    mode=memory_mode,
                    task_index=index,
                    key=identity.key,
                )
                if memory_results is not None:
                    memory_results[index] = decision
                if memory_mode == "enforce":
                    memory_result = DuplicateResult.from_witness(
                        memory_witness,
                        key=identity.key,
                        disposition=memory_disposition,
                    )
                    if memory_disposition.action == "block":
                        if results_by_index is not None:
                            results_by_index[index] = memory_result
                        task_findings[index] = Finding(
                            id=finding_id,
                            kind="task",
                            text=text,
                            status="create_blocked",
                            reason=(
                                memory_disposition.reason
                                or UNRESOLVED_CLOSED_REASON
                            ),
                            witness=memory_record.ref,
                            badge=badge_for("create_blocked"),
                        )
                        continue
                    if memory_disposition.action in (
                        "allow_regress",
                        "suppress",
                    ):
                        # allow_regress: witness/proof остаются в артефакте,
                        # создание разрешено (T74-решение не переопределяем);
                        # suppress для closed не возвращается, open не входит
                        # в hard-память.
                        if results_by_index is not None:
                            results_by_index[index] = memory_result
                        if memory_disposition.action == "suppress":
                            task_findings[index] = Finding(
                                id=finding_id,
                                kind="task",
                                text=text,
                                status="duplicate",
                                reason=memory_witness.reason,
                                witness=memory_record.ref,
                                badge=badge_for(
                                    "duplicate", witness=memory_record.ref
                                ),
                            )
                            continue
                # shadow: решение только записано, статус/создание как без gate.

        candidates.append((index, task, identity, title, labels))

    # Cap после дедупа (§2.6): кандидаты идут по приоритету (high→medium→low,
    # затем стабильный исходный порядок — как раньше сортировал
    # pick_queued_tasks), слоты капа занимают только реально создаваемые.
    # Точные повторы уже отсеяны выше (duplicate_repeat), поэтому второй POST
    # за один прогон не уходит даже там, где колбэк не ведёт comparable
    # (фейки/dry-run). Перед созданием кандидат перепроверяется живым
    # witness'ом: колбэк добавляет созданную задачу в ledger_view.comparable,
    # и совпадение по key/title/details не должно уйти вторым POST.
    priority_order = {"high": 0, "medium": 1, "low": 2}
    ranked = sorted(
        candidates,
        key=lambda item: (
            priority_order.get(str(item[1].get("priority") or "medium"), 1),
            item[0],
        ),
    )
    cap = max(0, int(MAX_TASKS_PER_RUN))
    slots_used = 0

    for index, task, identity, title, labels in ranked:
        text = str(task.get("title") or "")
        finding_id = f"task-{index + 1}"
        late_witness, late_disposition = _classify(identity)
        if late_witness is not None:
            result = DuplicateResult.from_witness(
                late_witness, key=identity.key, disposition=late_disposition
            )
            if results_by_index is not None:
                results_by_index[index] = result
            if late_disposition.action == "block":
                task_findings[index] = Finding(
                    id=finding_id,
                    kind="task",
                    text=text,
                    status="create_blocked",
                    reason=late_disposition.reason or UNRESOLVED_CLOSED_REASON,
                    witness=late_witness.primary.ref,
                    badge=badge_for("create_blocked"),
                )
                continue
            if late_disposition.action == "suppress":
                task_findings[index] = Finding(
                    id=finding_id,
                    kind="task",
                    text=text,
                    status="duplicate",
                    reason=late_witness.reason,
                    witness=late_witness.primary.ref,
                    badge=badge_for(
                        "duplicate", witness=late_witness.primary.ref
                    ),
                )
                continue
            # allow_regress: создание разрешено, witness/proof остаются
            # в dedup-артефакте (результат уже записан выше).
        if slots_used >= cap:
            # Overflow не теряется молча (§2.6): элемент остаётся в списке.
            task_findings[index] = Finding(
                id=finding_id,
                kind="task",
                text=text,
                status="create_blocked",
                reason="task cap reached",
                badge=badge_for("create_blocked"),
            )
            continue
        if dry_run:
            status = "would_create"
        elif create_issue_cb is None:
            # Fail-closed (§0 п.4): без колбэка POST не выполнялся —
            # «created» врать нельзя, прогон не падаем.
            task_findings[index] = Finding(
                id=finding_id,
                kind="task",
                text=text,
                status="create_blocked",
                reason="create unavailable",
                badge=badge_for("create_blocked"),
            )
            continue
        else:
            create_issue_cb(index, task, identity, title, labels)
            status = "created"
        slots_used += 1
        # Closed+harness:retry — не witness (запись создаётся заново), но
        # повтор помечается бейджем [retry] со ссылкой на retry-запись.
        reason = ""
        witness_ref = ""
        retry_match = next(
            (
                record
                for record in (ledger_view.retries if ledger_view is not None else [])
                if record.identity.key == identity.key
            ),
            None,
        )
        if retry_match is not None:
            reason = "harness:retry"
            witness_ref = retry_match.ref
        elif index in related_repo_indexes:
            # UI вокруг создания репо при существующем репо: не блокировать,
            # но queued[] должен показать, что это related, а не дубль.
            reason = "related_to_existing_repo"
        task_findings[index] = Finding(
            id=finding_id,
            kind="task",
            text=text,
            status=status,
            reason=reason,
            witness=witness_ref,
            badge=badge_for(status, reason, witness_ref),
        )

    findings.extend(item for item in task_findings if item is not None)
    return findings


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
            payload = _read_http_body(resp, MAX_PAGE_BYTES, what="GitHub response")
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
                f"{child_issue_id}: {type(exc).__name__}: {redact(str(exc))[:200]}",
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


def _memory_lessons(alias: str, issue_text: str) -> list[dict[str, Any]]:
    """Optional published lessons as soft memory (env opt-in, never blocking).

    Lessons are a different memory subsystem (snapshot published by a
    trusted process); they only enrich the prompt and are loaded read-only
    through ``structured_memory``.  Any error means "no lessons", not a
    failed run.
    """
    raw = os.environ.get(tum.MEMORY_LESSONS_ENV, "").strip().lower()
    if raw not in ("1", "true", "yes", "on"):
        return []
    try:
        import structured_memory

        snapshot = (
            Path(__file__).resolve().parent.parent / "memory" / "published.json"
        )
        _digest, lessons = structured_memory.load_snapshot(snapshot)
        return structured_memory.retrieve(
            lessons,
            target=alias,
            title="",
            body=str(issue_text or ""),
            task_type="test_user",
        )
    except Exception as exc:  # noqa: BLE001 - soft reference only
        print(
            redact(f"[test-user] memory lessons unavailable: {type(exc).__name__}: {exc}"),
            file=sys.stderr,
        )
        return []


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
            redact(f"[test-user] reopen parent: cannot read {repo}#{parent_number}: {exc}"),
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
            redact(f"[test-user] reopen parent: {repo}#{parent_number} failed: {exc}"),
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
        print(
            redact(f"[test-user] reopen parent: comment failed: {exc}"),
            file=sys.stderr,
        )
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
    """Источник требований: состояние учредительного issue решает SPEC.md vs issue.

    §2.8: учредительное issue читается issue-токеном (``gh``); ``SPEC.md``
    target-репо читается ТОЛЬКО target-scoped ``spec_gh`` (TARGET_TOKEN) —
    issue-токен имеет доступ только к issue-репо и на target получает 403.
    Нет токена или ошибка чтения → ``SPEC.md`` недоступен: fail-soft в
    issue-требования, прогон не падает.

    Жизненный цикл (A2): пока ишью открыто (родитель-umbrella с открытыми
    детьми) — ревью от живого ишью, SPEC.md лишь устаревший снимок и не
    читается. После вердикта done ишью закрыто → надзор от SPEC.md, если он
    доступен. Возвращает (текст требований, описание источника).
    """
    issue_data = gh.get_issue(issue_repo, issue)
    # Пока ишью открыто, харнес дописывает в тело run-сводку: ревьюеру она
    # нужна не больше, чем агенту, — ревьюим постановку задачи, а не состояние
    # прогона.
    text = f"# {issue_data.get('title')}\n\n{strip_run_summary(str(issue_data.get('body') or ''))}"
    issue_source = f"issue {issue_repo}#{issue}"
    if not spec_repo:
        return text, issue_source
    # Состояние из API читается как факт; без подтверждённого closed ишью
    # считается открытым (issue authoritative) — fail-safe, не наоборот.
    if str(issue_data.get("state") or "").lower() != "closed":
        return text, f"{issue_source} (open)"
    if spec_gh is None:
        return text, f"{issue_source} (SPEC.md unavailable: no TARGET_TOKEN)"
    try:
        spec = spec_gh.get_file(spec_repo, "SPEC.md", spec_ref)
    except Exception as exc:  # noqa: BLE001 - fail-soft: ревью идёт от issue
        print(
            redact(f"[test-user] SPEC.md unavailable: {type(exc).__name__}: {exc}"),
            file=sys.stderr,
        )
        return text, f"{issue_source} (SPEC.md unavailable: error)"
    if not spec:
        return text, f"{issue_source} (SPEC.md unavailable: error)"
    return spec, f"SPEC.md из {spec_repo}@{spec_ref} (founding issue closed)"


BROWSER_FINDINGS_NAME = "test-user-browser-findings.json"


def load_browser_findings(
    out_dir: Path,
) -> tuple[list[Finding], dict[str, Any]]:
    """Подтверждённые browser-findings Harness² для вердикта (fail-closed).

    Читает ``out/test-user-browser-findings.json`` (пишет ``test_user_scheme``):
    принимаются ТОЛЬКО элементы ``confirmed`` (и/или ``findings`` со
    ``status == "confirmed"``) — ``unconfirmed`` никогда не становится
    confirmed. Файла нет → ``([], {})``: прежний путь байт-в-байт. Битая
    форма/JSON/не-объекты → безопасный лог и пустой результат (review не
    падает). Дубли по нормализованному тексту в пределах вызова и против
    уже известных ``seen`` не добавляются.
    """
    path = Path(out_dir) / BROWSER_FINDINGS_NAME
    if not path.is_file():
        return [], {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(
            redact(f"[test-user] browser findings ignored ({path.name}): {type(exc).__name__}"),
            file=sys.stderr,
        )
        return [], {}
    if not isinstance(raw, dict):
        print(
            redact(f"[test-user] browser findings ignored ({path.name}): not a JSON object"),
            file=sys.stderr,
        )
        return [], {}
    confirmed_raw = raw.get("confirmed")
    findings_raw = raw.get("findings")
    texts: list[str] = []
    if isinstance(confirmed_raw, list):
        for item in confirmed_raw:
            if isinstance(item, str):
                value = item.strip()
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                value = item["text"].strip()
            else:
                value = ""
            if value:
                texts.append(value)
    if isinstance(findings_raw, list):
        for item in findings_raw:
            if (
                isinstance(item, dict)
                and str(item.get("status") or "") == "confirmed"
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            ):
                texts.append(item["text"].strip())
    unique: list[str] = []
    seen_texts: set[str] = set()
    for text in texts:
        key = normalize_text(text)
        if not key or key in seen_texts:
            continue
        seen_texts.add(key)
        unique.append(text)
    meta = {
        "path": BROWSER_FINDINGS_NAME,
        "confirmed": len(unique),
        "unconfirmed": (
            len(raw.get("unconfirmed") or [])
            if isinstance(raw.get("unconfirmed"), list)
            else 0
        ),
    }
    return [coerce_browser_finding(text) for text in unique], meta


def coerce_browser_finding(text: str) -> Finding:
    """Подтверждённая browser-находка в форме Finding (kind=browser)."""
    return Finding(
        id="",
        kind="browser",
        text=text,
        status="confirmed",
        reason="browser_verified",
        witness="",
        badge=badge_for("confirmed", "browser_verified"),
    )


def merge_browser_findings(
    findings: list[Finding],
    browser: Iterable[Finding | Mapping[str, Any]],
    *,
    seen: Iterable[str] = (),
) -> list[Finding]:
    """Добавить browser-findings без дублей по нормализованному тексту.

    Уже присутствующие в ``findings`` тексты (любой kind/status) и тексты из
    ``seen`` не дублируются; новые получают стабильный id ``browser-N``.
    """
    known = {normalize_text(item.text) for item in findings}
    known.update(text for text in seen if text)
    merged = list(findings)
    for item in browser:
        finding = _coerce_finding(item)
        key = normalize_text(finding.text)
        if not key or key in known:
            continue
        known.add(key)
        number = sum(1 for existing in merged if existing.kind == "browser") + 1
        merged.append(
            Finding(
                id=f"browser-{number}",
                kind="browser",
                text=finding.text,
                status="confirmed",
                reason=finding.reason or "browser_verified",
                witness="",
                badge=badge_for("confirmed", finding.reason or "browser_verified"),
            )
        )
    return merged


def ingest_browser_findings(
    out_dir: Path, findings: list[Finding]
) -> tuple[list[Finding], dict[str, Any]]:
    """Merge подтверждённых browser-findings в существующий список находок."""
    browser, meta = load_browser_findings(out_dir)
    if not browser:
        return findings, meta
    merged = merge_browser_findings(findings, browser)
    meta = {**meta, "ingested": sum(1 for item in merged if item.kind == "browser")}
    return merged, meta


def load_dedup_context(
    out_dir: Path, issue_repo: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """Контекст подавлений/retry из out/test-user-dedup.json для перерендера.

    ``render_comment`` печатает Retry-строки, witness-данные дублей задач и
    сводку recreate-guard. Шаг ingest запускается отдельным процессом после
    probe, ledger в памяти у него нет — берём уже записанный артефакт
    review-прогона. Файла нет/битый/не та форма → пустые списки (комментарий
    рендерится без этих строк, fail-safe).
    """
    path = Path(out_dir) / "test-user-dedup.json"
    if not path.is_file():
        return [], []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    if not isinstance(raw, dict):
        return [], []
    duplicates: list[dict[str, Any]] = []
    if isinstance(raw.get("duplicates"), list):
        duplicates = [
            item
            for item in raw["duplicates"]
            if isinstance(item, dict) and item.get("reason") != "open_duplicate"
        ]
    retries: list[str] = []
    if isinstance(raw.get("retries"), list):
        for item in raw["retries"]:
            if not isinstance(item, dict):
                continue
            issue = item.get("issue")
            if isinstance(issue, int) and not isinstance(issue, bool) and issue > 0:
                retries.append(f"{issue_repo}#{issue}")
    return duplicates, retries


def render_browser_verdict_comment(
    args: argparse.Namespace,
    verdict: Mapping[str, Any],
    findings: list[Finding],
    counts: Mapping[str, int],
    out_dir: Path,
) -> str:
    """Полный вердикт-комментарий с confirmed browser-findings (тот же рендер)."""
    duplicates, retries = load_dedup_context(out_dir, args.issue_repo)
    shots = sorted(Path(out_dir).glob("shot-*.png"))
    return render_comment(
        verdict,
        live_url=args.live_url,
        shots=shots,
        findings=findings,
        counts=counts,
        retries=retries,
        duplicates=duplicates,
    )


def publish_browser_verdict_comment(
    args: argparse.Namespace,
    verdict: Mapping[str, Any],
    findings: list[Finding],
    counts: Mapping[str, int],
    out_dir: Path,
) -> str:
    """Опубликовать полный вердикт с merged browser-findings в issue.

    Дедуп по каноническому тексту (``verdict_comment_exists``): повторный
    прогон с тем же результатом не плодит комментарии. Никакого LLM-вызова.
    Возвращает статус: ``published`` | ``duplicate`` | ``error``. Ошибки
    токена/API логируются через redact() и не роняют запись артефактов
    (она уже сделана до вызова); вызывающий код трактует ``error`` как
    fail-closed (ненулевой exit code).
    """
    token = os.environ.get("GH_TOKEN", "").strip()
    if not token:
        print(
            "[test-user] browser verdict publish failed: GH_TOKEN missing",
            file=sys.stderr,
        )
        return "error"
    try:
        comment = render_browser_verdict_comment(
            args, verdict, findings, counts, out_dir
        )
        core = GitHub(token)
        if verdict_comment_exists(core, args.issue_repo, args.issue, comment):
            print(
                f"[test-user] полный вердикт с browser-findings на #{args.issue} "
                "уже опубликован — пропуск",
                file=sys.stderr,
            )
            return "duplicate"
        core.comment(args.issue_repo, args.issue, comment)
    except Exception as exc:  # noqa: BLE001 — артефакты уже записаны, шаг падает явно
        print(
            redact(
                f"[test-user] browser verdict publish failed: "
                f"{type(exc).__name__}: {exc}"
            ),
            file=sys.stderr,
        )
        return "error"
    print(
        f"[test-user] полный вердикт с browser-findings опубликован: "
        f"{args.issue_repo}#{args.issue}",
        file=sys.stderr,
    )
    return "published"


def ingest_browser_only(args: argparse.Namespace) -> int:
    """Ingest confirmed browser-findings (шаг workflow после browser probe).

    Читает out/verdict.json, out/test-user-findings.json (если есть) и
    out/test-user-browser-findings.json; confirmed-browser находки
    добавляются в findings, счётчики пересчитываются из статусов, оба
    артефакта перезаписываются идемпотентно. Без ``--dry-run`` и при
    наличии confirmed browser-находок в текущем файле перерендеривает полный
    вердикт-комментарий (render_comment с merged findings/counts) и
    публикует его в issue, если такого канонического текста ещё нет
    (verdict_comment_exists). ``--dry-run`` — только артефакты, ноль
    GitHub-записей; битый/отсутствующий файл и unconfirmed — без изменений
    комментария. LLM не вызывается.
    """
    out_dir = Path(args.out_dir)
    verdict: dict[str, Any] = {"verdict": "", "aligned_with_issue": None}
    verdict_path = out_dir / "verdict.json"
    if verdict_path.is_file():
        try:
            loaded = json.loads(verdict_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                verdict = loaded
        except (OSError, ValueError) as exc:
            print(
                redact(f"[test-user] verdict.json unreadable: {type(exc).__name__}: {exc}"),
                file=sys.stderr,
            )
    findings: list[Finding] = []
    seen: list[str] = []
    existing_path = out_dir / "test-user-findings.json"
    if existing_path.is_file():
        try:
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("findings"), list):
                for item in existing["findings"]:
                    if isinstance(item, dict):
                        finding = _coerce_finding(item)
                        findings.append(finding)
                seen = [
                    normalize_text(item.text)
                    for item in findings
                    if item.kind == "browser"
                ]
        except (OSError, ValueError) as exc:
            print(
                redact(
                    f"[test-user] existing findings unreadable: {type(exc).__name__}: {exc}"
                ),
                file=sys.stderr,
            )
    browser, meta = load_browser_findings(out_dir)
    merged = merge_browser_findings(findings, browser, seen=seen)
    if browser:
        meta = {**meta, "ingested": sum(1 for item in merged if item.kind == "browser")}
    counts = finding_counts(merged)
    verdict["findings"] = [item.as_dict() for item in merged]
    verdict["counts"] = counts
    if meta:
        verdict["browser_findings"] = meta
    dry_run = bool(getattr(args, "dry_run", False))
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Контракт шага ingest: перезаписываем оба артефакта всегда (merged
        # confirmed findings + counts); отсутствие verdict.json до шага не
        # должно отменять запись — иначе confirmed-находки не попадут в
        # артефакт вердикта.
        verdict_path.write_text(
            json.dumps(verdict, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        findings_path = out_dir / "test-user-findings.json"
        payload = {
            "version": 1,
            "repo": args.issue_repo,
            "dry_run": dry_run,
            "reconciled": False,
            "error": "",
            "findings": [item.as_dict() for item in merged],
            "counts": counts,
        }
        if meta:
            payload["browser_findings"] = meta
        findings_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        print(
            redact(f"[test-user] browser ingest artifact write failed: {exc}"),
            file=sys.stderr,
        )
        return 1
    # Публикация полного вердикта с confirmed browser-findings: только
    # не-dry-run и только когда в текущем browser-файле есть confirmed
    # находки (битый/отсутствующий файл и unconfirmed — комментарий не
    # трогаем). Идемпотентно: тот же канонический текст → пропуск.
    publish_status = "skipped"
    if not dry_run and browser:
        publish_status = publish_browser_verdict_comment(
            args, verdict, merged, counts, out_dir
        )
    print(
        json.dumps(
            {
                "browser_findings": meta,
                "counts": counts,
                "findings": [item.as_dict() for item in merged],
                "ingested": meta.get("ingested", 0),
                "published": publish_status,
            },
            ensure_ascii=False,
        )
    )
    return 1 if publish_status == "error" else 0


def _write_run_artifacts(
    out_dir: Path,
    *,
    parent_repo: str,
    ledger_view: LedgerView | None,
    ledger_error: str = "",
    duplicate_results: Iterable[DuplicateResult] = (),
    dry_run: bool = False,
    findings: Iterable[Finding] = (),
    counts: Mapping[str, int] | None = None,
    run_error: str = "",
) -> tuple[Path, Path, Path]:
    """Ledger + dedup + findings artifacts прогона; идемпотентная перезапись.

    Вызывается в ``finally`` вокруг LLM-вызова (reconcile уже прошёл, поэтому
    при падении LLM артефакты на месте) и штатно в конце main поверх
    предварительных. При ошибке reconcile ledger пишется в error-форме
    (``reconciled: false``, ``requests: []``) — та же форма, что раньше
    писалась только в конце.

    Единственный writer всех трёх файлов: ``test-user-findings.json`` —
    аннотированный список находок (§4.3/§5) с ``counts`` из
    :func:`finding_counts`; при отсутствующем вердикте (падение LLM в
    ``finally``) — пустая форма с ``error`` (U3). Тексты находок — те же,
    что печатает публичный комментарий: новой экспозиции нет (§2.4).
    """
    findings_list = [_coerce_finding(item) for item in (findings or ())]
    error = ledger_error or run_error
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
            redact(f"[test-user] request ledger: cannot write {ledger_path}: {exc}"),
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
            redact(f"[test-user] request dedup: cannot write {dedup_path}: {exc}"),
            file=sys.stderr,
        )

    findings_path = out_dir / "test-user-findings.json"
    try:
        payload: dict[str, Any] = {
            "version": 1,
            "repo": parent_repo,
            "dry_run": bool(dry_run),
            "reconciled": ledger_view is not None,
            "error": error,
            "findings": [item.as_dict() for item in findings_list],
            "counts": (
                dict(counts)
                if counts is not None
                else finding_counts(findings_list)
            ),
        }
        browser = [item.text for item in findings_list if item.kind == "browser"]
        if browser:
            payload["browser_findings"] = {"confirmed": len(browser)}
        findings_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = findings_path.with_suffix(findings_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(findings_path)
    except OSError as exc:
        print(
            redact(f"[test-user] findings artifact: cannot write {findings_path}: {exc}"),
            file=sys.stderr,
        )
    return ledger_path, dedup_path, findings_path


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
    parser.add_argument("--manage-repo", default=canonical_repo("manage"),
                        help="репо с доверенными workflow'ами (merge SPEC PR)")
    parser.add_argument("--diary-repo", default="",
                        help="репо-дневник (по умолчанию --issue-repo)")
    parser.add_argument("--diary-issue", type=int, default=0,
                        help="issue-дневник: туда пишем сводку вердикта (A3)")
    parser.add_argument("--ingest-browser-only", action="store_true",
                        help="шаг workflow после browser probe: влить confirmed "
                             "browser-findings из out/test-user-browser-findings.json "
                             "в артефакты и (без --dry-run) опубликовать полный "
                             "вердикт-комментарий с ними; без LLM-вызова")
    args = parser.parse_args(argv)
    if args.ingest_browser_only:
        return ingest_browser_only(args)
    # parent_repo нужен reconcile-блоку и записи артефактов (§2.7): объявляем
    # сразу после парсинга, а не после LLM-вызова.
    parent_repo = args.issue_repo

    # TARGET_TOKEN читается один раз вверху main и переиспользуется ниже
    # (repo_exists + SPEC PR): target-scoped токен, не issue-GH_TOKEN (§2.4).
    target_token = os.environ.get("TARGET_TOKEN", "").strip()
    # #288: memory-gate режим читается один раз (off/shadow/enforce; invalid →
    # enforce + warning). Это обычный env, как HARNESS_TEST_USER_MAX_TASKS:
    # workflow inputs не добавляются.
    memory_mode = tum.gate_mode(os.environ)
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key:
        print("error: NVIDIA_API_KEY is required", file=sys.stderr)
        return 1

    core = GitHub(os.environ.get("GH_TOKEN", "").strip())
    # SPEC.md живёт в target-репо, куда issue-токену доступа нет (403):
    # для чтения спецификации нужен отдельный target-клиент. Он же позже
    # используется для SPEC PR при вердикте done.
    target_gh = GitHub(target_token) if target_token else None
    # Жизненный цикл: учредительное ишью открыто → ревью от ишью; закрыто
    # (done) и SPEC.md доступен target-токеном → надзор от спецификации (§2.8).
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
            redact(f"[test-user] live page failed: {type(exc).__name__}: {exc}"),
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
        ledger_error = f"{type(exc).__name__}: {redact(str(exc))[:200]}"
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

    # Memory-context (#288): bounded view прошлых test-user запросов из того же
    # ledger'а (GitHub — source of truth) плюс SPEC-подтверждения, только когда
    # требования реально пришли из SPEC.md. Любая ошибка = gate выключен на
    # прогон; review и ledger-путь продолжаются.
    memory: tum.MemoryContext | None = None
    if ledger_view is not None:
        try:
            memory = tum.build_memory_context(
                ledger_view,
                alias=args.target_alias,
                parent_issue=args.issue,
                parent_repo=parent_repo,
                spec_text=(
                    issue_text if requirements_from.startswith("SPEC.md") else ""
                ),
                lessons=_memory_lessons(args.target_alias, issue_text),
            )
        except Exception as exc:  # noqa: BLE001 - memory не роняет review
            print(
                redact(f"[test-user] memory context: {type(exc).__name__}: {exc}"),
                file=sys.stderr,
            )
            memory = None
    if memory is not None:
        memory_prompt = tum.prompt_block(memory)
        if memory_prompt:
            run_facts["memory"] = memory_prompt
    # Prompt строится после reconcile: memory-блок (если есть) уже в facts.
    prompt = rubric_with_facts(run_facts)

    try:
        shots = collect_screenshots(args.out_dir, args.live_url)
    except Exception as exc:  # noqa: BLE001
        print(
            redact(f"[test-user] screenshots failed: {type(exc).__name__}: {exc}"),
            file=sys.stderr,
        )
        shots = []
    print(
        f"[test-user] live {args.live_url} -> HTTP {status}, {len(page)} bytes, "
        f"screenshots={len(shots)}",
        file=sys.stderr,
    )

    models = load_review_models()
    image_fallback = load_image_fallback()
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
            preflight=PREFLIGHT_ENABLED,
            image_fallback=image_fallback,
        )
    except RuntimeError as exc:
        message = redact(str(exc))
        (args.out_dir / "review-errors.txt").write_text(
            redact("\n".join(attempt_errors) or message), encoding="utf-8"
        )
        # Сырой traceback исключения мог бы напечатать секрет из ответа
        # модели/провайдера: печатаем и пробрасываем только redacted-текст.
        print(redact(f"[test-user] review failed: {message}"), file=sys.stderr)
        raise RuntimeError(message) from None
    finally:
        # Артефакты пишутся всегда (даже при исключении LLM): reconcile
        # уже прошёл выше, в finally — предварительная запись, штатная
        # перезапись в конце main идемпотентна. При падении LLM
        # findings-артефакт остаётся в пустой форме с error (U3).
        in_flight = sys.exc_info()[1]
        _write_run_artifacts(
            args.out_dir,
            parent_repo=parent_repo,
            ledger_view=ledger_view,
            ledger_error=ledger_error,
            duplicate_results=duplicate_results,
            dry_run=args.dry_run,
            findings=(),
            run_error=(
                redact(f"{type(in_flight).__name__}: {in_flight}")
                if in_flight is not None
                else ""
            ),
        )
    print(f"[test-user] review model used: {model_used}", file=sys.stderr)
    (args.out_dir / "verdict-raw.txt").write_text(raw, encoding="utf-8")
    try:
        verdict = parse_verdict(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        print(redact(f"[test-user] verdict parse failed: {exc}"), file=sys.stderr)
        return 1
    (args.out_dir / "verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Дисклеймеры фактов (§2.2/§2.4) считаются один раз и переиспользуются
    # аннотированием; живой URL/repo_exists те же, что и до LLM.
    dispositions = finding_dispositions(verdict, run_facts, rename_pairs=rename_pairs)
    results_by_index: dict[int, DuplicateResult] = {}
    created_results: dict[int, dict[str, Any]] = {}
    spec_result: dict[str, Any] | None = None

    def create_task_issue(
        index: int,
        task: dict[str, Any],
        identity: RequestIdentity,
        title: str,
        labels: list[str],
    ) -> dict[str, Any]:
        """Доверенная запись задачи: POST → ledger → саб-ишью → родитель.

        Сначала GitHub, только потом локальный ledger: POST не должен
        опережать durable source of truth. A4: открытая задача становится
        саб-ишью родителя; родитель живёт, пока есть открытые дети.
        """
        created = core.create_issue(
            parent_repo,
            title,
            body=task_body(
                task,
                parent_issue=args.issue,
                parent_repo=parent_repo,
                identity=identity,
            ),
            labels=labels,
        )
        append_created_request(
            ledger_view,
            created,
            identity,
            parent_issue=args.issue,
        )
        # A4: линкуется внутренний числовой id issue (поле "id"), а не его
        # номер; любой resolved duplicate остаётся immutable witness — сюда
        # попадают только что созданные open-задачи.
        child_id = created.get("id")
        linked = False
        if child_id:
            linked = core.add_sub_issue(
                parent_repo, args.issue, child_id
            ) is not None
        reopened = False
        if linked:
            reopened = reopen_parent_for_child(core, parent_repo, args.issue)
        print(
            f"[test-user] task created: {parent_repo}#{created.get('number')} "
            f"({title!r})",
            file=sys.stderr,
        )
        created_results[index] = {
            "number": created.get("number"),
            "key": identity.key,
            "sub_issue_linked": linked,
            "parent_reopened": reopened,
        }
        return created_results[index]

    # Annotate/dedup ВСЕХ находок (§2.6): cap применяется внутри, ПОСЛЕ
    # дедупа; overflow получает create_blocked("task cap reached").
    # T40-b: closed witness'ы проверяются recreate-guard'ом с bounded-фетчем
    # комментариев (≤10 GET за прогон; бюджет исчерпан → fail-closed block).
    witness_comments = WitnessCommentFetcher(core)
    memory_by_index: dict[int, tum.MemoryDecision] = {}
    repo_related_indexes: set[int] = set()
    findings = annotate_findings(
        verdict,
        ledger_view,
        dry_run=args.dry_run,
        dispositions=dispositions,
        alias=args.target_alias,
        create_issue_cb=None if args.dry_run else create_task_issue,
        results_by_index=results_by_index,
        witness_comments=witness_comments,
        bot_login=bot_login,
        memory=memory,
        repo_exists_value=target_repo_exists,
        parent_issue=args.issue,
        memory_results=memory_by_index,
        memory_mode=memory_mode,
        repo_related=repo_related_indexes,
    )
    # Harness² browser-схема (шаг Browser-driven multi-step probe в workflow):
    # только confirmed-находки; файла нет/битый — пусто, прежний путь.
    findings, browser_meta = ingest_browser_findings(args.out_dir, findings)
    counts = finding_counts(findings)
    # Подавления кандидатов — в raw-порядке задач, поверх open-duplicate
    # результатов reconcile; тот же источник решений, что и статусы.
    duplicate_results.extend(
        results_by_index[index] for index in sorted(results_by_index)
    )
    retry_refs = [
        record.ref for record in ledger_view.retries
    ] if ledger_view is not None else []

    comment = render_comment(
        verdict,
        live_url=args.live_url,
        shots=shots,
        findings=findings,
        counts=counts,
        retries=retry_refs,
        duplicates=[
            result.as_dict()
            for result in duplicate_results
            if result.reason != "open_duplicate"
        ],
    )
    queued: list[dict[str, Any]] = []
    raw_tasks = list(verdict.get("tasks") or [])
    task_findings = [item for item in findings if item.kind == "task"]

    # queued[] строится из findings (T37 §3.1): compat-поля v3 сохраняются,
    # create_blocked_reason добавляется; счётчики считаются из статусов.
    for index, task in enumerate(raw_tasks):
        if index >= len(task_findings):
            break
        finding = task_findings[index]
        result = results_by_index.get(index)
        created_info = created_results.get(index) or {}
        entry: dict[str, Any] = {
            "number": None,
            "title": task["title"],
            "key": "",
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
            "create_blocked": False,
            "create_blocked_reason": "",
            # T40-b recreate-guard: поля заполняются из решения guard'а.
            "recreate_guard": False,
            "verified_fix": "",
            "verified_kind": "",
            # L8/T37: в живом прогоне поле истинно у созданных, в dry-run —
            # у would_create; у duplicate/create_blocked всегда ложно.
            "would_create": finding.status in ("created", "would_create"),
            "dry_run": args.dry_run,
        }
        if finding.status == "duplicate" and result is not None:
            entry.update(
                number=int(result.duplicate_of.rsplit("#", 1)[-1] or 0) or None,
                key=result.key,
                duplicate=True,
                # duplicate_reason остаётся match-kind (§1.4); v3-tier reason
                # живёт в finding.reason и dedup-артефакте.
                duplicate_reason=(
                    "legacy_key" if result.reason == "legacy_key" else result.match
                ),
                duplicate_of=result.duplicate_of,
                completed=result.completed,
                resolved=result.state == "closed",
                state=result.state,
                state_reason=result.state_reason,
                witness_url=result.url,
                retry=result.retry,
                recreate_guard=result.recreate_guard,
                verified_fix=result.verified_fix,
                verified_kind=result.verified_kind,
            )
            # Открытый witness линкуется как саб-ишью родителя; любой
            # resolved (closed — done или rejected) duplicate остаётся
            # immutable witness и не перелинковывается: гвард только на
            # resolved, не на completed (иначе закрытый not_planned был бы
            # перелинкован). В dry-run GitHub только читается.
            witness_record = next(
                (
                    record
                    for record in (
                        ledger_view.comparable if ledger_view is not None else []
                    )
                    if record.ref == result.duplicate_of
                ),
                None,
            )
            if (
                not args.dry_run
                and witness_record is not None
                and not witness_record.resolved
                and int(witness_record.source.get("id") or 0)
            ):
                entry["sub_issue_linked"] = core.add_sub_issue(
                    parent_repo,
                    args.issue,
                    int(witness_record.source.get("id") or 0),
                ) is not None
                if entry["sub_issue_linked"]:
                    entry["parent_reopened"] = reopen_parent_for_child(
                        core, parent_repo, args.issue
                    )
        elif finding.status == "created":
            entry.update(
                number=created_info.get("number"),
                key=str(created_info.get("key") or ""),
                sub_issue_linked=bool(created_info.get("sub_issue_linked")),
                parent_reopened=bool(created_info.get("parent_reopened")),
                state="open",
                # allow_regress: witness доказал решение, повтор создан как
                # регрессия; proof остаётся в записи.
                recreate_guard=bool(result.recreate_guard) if result else False,
                verified_fix=result.verified_fix if result else "",
                verified_kind=result.verified_kind if result else "",
            )
        elif finding.status == "would_create":
            # Dry-run-аналог "created": GitHub не пишется, но proof из
            # allow_regress-классификации не должен теряться в stdout.
            if result is not None:
                entry.update(
                    recreate_guard=bool(result.recreate_guard),
                    verified_fix=result.verified_fix,
                    verified_kind=result.verified_kind,
                )
        elif finding.status == "create_blocked":
            entry.update(
                create_blocked=True,
                create_blocked_reason=finding.reason,
            )
            if result is not None:
                entry.update(
                    key=result.key or entry["key"],
                    duplicate_of=result.duplicate_of,
                    completed=result.completed,
                    resolved=result.state == "closed",
                    state=result.state,
                    state_reason=result.state_reason,
                    witness_url=result.url,
                    retry=result.retry,
                    recreate_guard=result.recreate_guard,
                    verified_fix=result.verified_fix,
                    verified_kind=result.verified_kind,
                )
        memory_decision = memory_by_index.get(index)
        if memory_decision is not None:
            entry["memory_gate"] = memory_decision.gate_dict()
        if index in repo_related_indexes:
            entry["repo_related"] = True
        if not entry["key"]:
            entry["key"] = request_identity(
                task,
                alias=args.target_alias,
                title=queued_task_title(task, alias=args.target_alias),
            ).key
        queued.append(entry)

    guard_comments = 0
    if not args.dry_run:
        # T40-b: witness-комментарий на РОДИТЕЛЯ для каждого guard-block
        # (на closed duplicate писать нельзя). Дедуп по каноническому
        # тексту: повторный прогон не плодит комментарии. Dry-run: ноль
        # GitHub-записей, guard-данные остаются в артефактах.
        guard_comments = post_recreate_guard_comments(
            core, args.issue_repo, args.issue, duplicate_results
        )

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
                                f"{type(exc).__name__}: "
                                f"{redact(str(exc), extra_secrets=[manage_token])[:200]}"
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
                        # M12/T37: только реально созданные задачи (успешные
                        # POST); duplicate/completed/create_blocked в счётчик
                        # не идут; Retry — только closed+harness:retry.
                        queued_count=counts["tasks_created"],
                        date_iso=date_iso,
                        counts=counts,
                        retries=retry_refs,
                    ),
                )
            else:
                print(
                    f"[test-user] diary: сводка за {date_iso} уже есть — пропуск",
                    file=sys.stderr,
                )

    # Штатная запись артефактов в конце: идемпотентная перезапись
    # предварительной записи из finally вокруг LLM-вызова (теперь с полными
    # duplicate_results после annotate-флоу и с аннотированными находками).
    ledger_path, dedup_path, findings_path = _write_run_artifacts(
        args.out_dir,
        parent_repo=parent_repo,
        ledger_view=ledger_view,
        ledger_error=ledger_error,
        duplicate_results=duplicate_results,
        dry_run=args.dry_run,
        findings=findings,
        counts=counts,
    )

    # #288: отдельный memory-артефакт (witness-ссылки, решения gate'а и
    # счётчики). Пишется только когда память непуста или были решения.
    repo_blocked_count = sum(
        1
        for item in findings
        if item.kind == "task"
        and item.status == "create_blocked"
        and item.reason in ("existing repo", "repo existence unknown")
    )
    memory_artifact_path = ""
    if memory is not None and (
        memory.entries or memory_by_index or repo_blocked_count
    ):
        memory_path = args.out_dir / "test-user-memory.json"
        try:
            tum.write_memory_artifact(
                memory_path,
                repo=parent_repo,
                parent_issue=args.issue,
                alias=args.target_alias,
                repo_exists=target_repo_exists,
                context=memory,
                decisions=[
                    memory_by_index[index] for index in sorted(memory_by_index)
                ],
                mode=memory_mode,
                repo_blocked=repo_blocked_count,
            )
            memory_artifact_path = str(memory_path)
        except OSError as exc:
            print(
                redact(f"[test-user] memory artifact: cannot write {memory_path}: {exc}"),
                file=sys.stderr,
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

    browser_summary = (
        {"browser_findings": browser_meta} if browser_meta else {}
    )
    print(json.dumps(
        {"verdict": verdict["verdict"], "queued": queued, "spec": spec_result,
         "facts": final_facts,
         # T37: единый аннотированный список и его счётчики — в stdout
         # вместе с дисклеймерами (список мал и уже публичен в комментарии).
         "finding_dispositions": dispositions,
         "counts": counts,
         "findings": [item.as_dict() for item in findings],
         **browser_summary,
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
             # T40-b: те же счётчики, что write_duplicate_results кладёт в
             # test-user-dedup.json (единый источник — duplicate_results).
             "recreate_guard": {
                 "blocked": sum(
                     1 for result in duplicate_results if result.recreate_guard
                 ),
                 "escalated": sum(
                     1 for result in duplicate_results if result.escalation
                 ),
             },
             "verified_resolved": sum(
                 1
                 for result in duplicate_results
                 if result.verified_fix and not result.recreate_guard
             ),
             "guard_comments": guard_comments,
         },
         "findings_artifact": {"path": str(findings_path)},
         "memory_artifact": (
             {"path": memory_artifact_path, "mode": memory_mode}
             if memory_artifact_path
             else {}
         )},
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 — CLI: redacted fatal без traceback
        print(
            redact(f"[test-user] fatal: {type(exc).__name__}: {exc}"),
            file=sys.stderr,
        )
        raise SystemExit(1)
