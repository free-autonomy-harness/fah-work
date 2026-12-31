#!/usr/bin/env python3
"""Cost/usage отчёт для прогона harness: usage*.json + meta.json → markdown.

Читает структурированные usage-файлы (по одному на маршрут) из каталога
артефакта, суммирует calls/tokens/cost и рендерит компактную таблицу для
issue-комментария или step summary. В отчёт идут только агрегированные числа:
никаких секретов, значений токенов и содержимого логов — текст failure
вообще не публикуется.

CLI:
    python scripts/cost_report.py --artifact-dir DIR [--work-run-url URL] [--out file.md]
"""
from __future__ import annotations

import argparse
import errno
import json
import math
import os
import stat
import sys
from pathlib import Path
from typing import Any

# Скрипт запускается и как `python scripts/cost_report.py`, и как модуль
# `python -m scripts.cost_report`, и из unittest-запуска из корня репозитория.
# Гарантированно добавляем корень, иначе импорт scripts.redact падает,
# когда sys.path[0] — каталог scripts/.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.redact import redact  # noqa: E402

# run_chain пишет usage-<route>.json, а последний успешный копирует в
# usage.json; чтобы копия не удваивала суммы, она отбрасывается при
# совпадении содержимого (см. _drop_copy).
USAGE_GLOB = "usage*.json"
COPY_NAME = "usage.json"
# failure не публикуется в markdown; в данных держим короткий
# отредактированный хвост только для программной диагностики.
FAILURE_CHARS = 200
CELL_CHARS = 80
UNKNOWN_COST_STATUSES = frozenset({"unknown", "unavailable", "none"})
# usage*.json/meta.json пишет недоверенный контейнер в out_dir: файл не
# читаем в память без лимита. 1 MiB — как MAX_META_BYTES в gitleaks_scan.py.
MAX_JSON_BYTES = 1024 * 1024


def _read_bounded_bytes(path: Path, limit: int = MAX_JSON_BYTES) -> bytes:
    """Прочитать обычный файл без симлинка и не больше ``limit`` байт.

    Эталон — gitleaks_scan._read_regular_bytes / smoke_model._read_workspace_file:
    O_NOFOLLOW на открытии + S_ISREG по fstat (симлинк/каталог/FIFO → OSError),
    st_size > limit или рост после fstat → OSError(errno.EFBIG). Вызывающий
    ловит OSError своим прежним путём (мусор/нечитаемый файл → {}).
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {path.name}")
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


def _safe_int(value: Any) -> int:
    """int без исключений: число/строка → int, мусор/None/inf → 0."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: JSON-число 1e400 приходит как inf, int(inf) падает.
        return 0


def _safe_optional_float(value: Any) -> float | None:
    """Неотрицательный конечный float или None при отсутствии/мусоре/bool/NaN/inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: целое больше float-range (JSON-число из многих цифр).
        return None
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return parsed


def _pick(data: dict[str, Any], *keys: str) -> Any:
    """Первое не-None значение по списку ключей — алиасы полей (prompt_tokens и т.п.)."""
    for key in keys:
        value = data.get(key)
        if value is not None:
            return value
    return None


def _opt_int(data: dict[str, Any], *keys: str) -> int | None:
    """Число или None, если провайдер поле не прислал (важно не путать с 0)."""
    value = _pick(data, *keys)
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        # inf/NaN из JSON (1e400, литералы Infinity) — это «неизвестно»,
        # а не честный 0 токенов.
        return None
    parsed = _safe_int(value)
    # Отрицательные токены невозможны: это «неизвестно», а не минус в сумме.
    return parsed if parsed >= 0 else None


def _route_from_name(name: str) -> str:
    """Маршрут из имени файла: usage-<route>.json → <route>, usage.json → ''."""
    stem = name[: -len(".json")] if name.endswith(".json") else name
    for prefix in ("usage-", "usage"):
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def load_usage(path: Path) -> dict[str, Any]:
    """Прочитать один usage*.json в каноническую строку; мусор/битый файл → {}.

    Поддерживаются алиасы, как они встречаются в harness: prompt_tokens →
    input_tokens, completion_tokens → output_tokens, estimated_cost_usd →
    estimated_cost. Маршрут берётся из данных или из имени файла
    (usage-<route>.json). Числа приводятся к типу с дефолтом 0, failure
    редacted и обрезается (в markdown он всё равно не публикуется).
    """
    path = Path(path)
    try:
        data = json.loads(_read_bounded_bytes(path).decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        # RecursionError: патологически вложенный JSON не роняет отчёт.
        return {}
    if not isinstance(data, dict):
        return {}
    api_calls = max(_safe_int(_pick(data, "api_calls")), 0)
    input_tokens = _opt_int(data, "input_tokens", "prompt_tokens")
    output_tokens = _opt_int(data, "output_tokens", "completion_tokens")
    raw_cost = _pick(data, "estimated_cost", "estimated_cost_usd")
    cost_status = str(data.get("cost_status") or "").strip().lower()
    parsed_cost = _safe_optional_float(raw_cost)
    cost_known = parsed_cost is not None and cost_status not in UNKNOWN_COST_STATUSES
    raw_route = str(data.get("route") or "").strip() or _route_from_name(path.name)
    return {
        # route/model приходят из usage-*.json (недоверенный артефакт) и
        # попадают в markdown-таблицу issue-комментария: секрет-подобные
        # токены (ghp_/nvapi-/sk-...) маскируются, как и failure.
        "route": redact(raw_route),
        "model": redact(str(data.get("model") or "").strip()),
        "api_calls": api_calls,
        "input_tokens": input_tokens or 0,
        "output_tokens": output_tokens or 0,
        # Провайдер может не прислать usage (стриминг, обрыв, transcript
        # failed). Это не «0 токенов»: отчёт обязан показать «н/д», иначе
        # выглядит, будто маршрут ничего не потратил.
        "tokens_known": input_tokens is not None or output_tokens is not None,
        "tokens_missing": api_calls > 0 and input_tokens is None and output_tokens is None,
        "estimated_cost_usd": parsed_cost if cost_known else None,
        "cost_reported": cost_known,
        # Стоимость может быть неизвестна (нет прайса у провайдера): тогда
        # показываем «неизвестно», а не правдоподобный ноль.
        "cost_status": cost_status,
        "failure": redact(str(data.get("failure") or "")).strip()[:FAILURE_CHARS],
    }


def _drop_copy(paths: list[Path]) -> list[Path]:
    """Отбросить usage.json, если это байтовая копия одного из usage-*.json.

    run_chain копирует последний успешный usage-<route>.json в usage.json;
    уникальный usage.json (файл от старого harness) не теряется.
    """
    named = [path for path in paths if path.name != COPY_NAME]
    copies = [path for path in paths if path.name == COPY_NAME]
    if not copies:
        return named
    # Сравниваем bounded-чтения обеих сторон: слишком большой файл с любой
    # стороны даёт OSError(EFBIG) и идёт прежним OSError-путём (копия
    # нечитаема → copy отбрасывается; именованный файл нечитаем → не копия).
    try:
        copy_bytes = _read_bounded_bytes(copies[0])
    except OSError:
        return named
    for path in named:
        try:
            if _read_bounded_bytes(path) == copy_bytes:
                return named
        except OSError:
            continue
    return [*named, copies[0]]


def _empty_row(name: str) -> dict[str, Any]:
    """Строка с нулями для нечитаемого usage-файла: маршрут из имени, числа — 0, стоимость — None."""
    return {
        "route": redact(_route_from_name(name)),
        "model": "",
        "api_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "tokens_known": False,
        "tokens_missing": False,
        "estimated_cost_usd": None,
        "cost_reported": False,
        "cost_status": "unknown",
        "failure": "",
    }


def _load_meta(directory: Path) -> dict[str, Any]:
    """meta.json из каталога артефакта: status, route, model, число attempts."""
    try:
        data = json.loads(
            _read_bounded_bytes(directory / "meta.json").decode("utf-8")
        )
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    attempts = data.get("attempts")
    return {
        "status": str(data.get("status") or "").strip(),
        "route": redact(str(data.get("route") or "").strip()),
        "model": redact(str(data.get("model") or "").strip()),
        "attempts_count": len(attempts) if isinstance(attempts, list) else 0,
    }


def summarize(directory: Path) -> dict[str, Any]:
    """Сводка по каталогу артефакта: rows по usage-файлам, totals, meta.

    rows — по одной строке на usage*.json, отсортировано по имени (битый файл
    даёт строку с нулями, а не ошибку); usage.json — байтовая копия последнего
    usage-<route>.json и суммы не удваивает. totals — суммы для отчёта,
    meta — status/route/model/attempts_count из meta.json, если он есть.
    """
    directory = Path(directory)
    paths: list[Path] = list(directory.glob(USAGE_GLOB)) if directory.is_dir() else []
    paths = sorted(_drop_copy(paths), key=lambda path: path.name)
    totals: dict[str, Any] = {
        "api_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_cost_usd": 0.0,
        "tokens_missing": False,
        "cost_missing": False,
        "cost_unknown_count": 0,
    }
    rows: list[dict[str, Any]] = []
    known_cost_total = 0.0
    known_cost_count = 0
    for path in paths:
        row = load_usage(path) or _empty_row(path.name)
        row["file"] = path.name
        rows.append(row)
        totals["api_calls"] += row["api_calls"]
        totals["input_tokens"] += row["input_tokens"]
        totals["output_tokens"] += row["output_tokens"]
        row_cost = _safe_optional_float(row.get("estimated_cost_usd"))
        row_known_cost = (
            bool(row.get("cost_reported"))
            and row_cost is not None
            and str(row.get("cost_status") or "").strip().lower() not in UNKNOWN_COST_STATUSES
        )
        if row_known_cost and row_cost is not None:
            known_cost_total += row_cost
            known_cost_count += 1
        else:
            totals["cost_unknown_count"] += 1
        totals["tokens_missing"] = totals["tokens_missing"] or bool(row.get("tokens_missing"))
        totals["cost_missing"] = totals["cost_missing"] or not row_known_cost
    if rows:
        totals["estimated_cost_usd"] = known_cost_total if known_cost_count > 0 else None
    return {"rows": rows, "totals": totals, "meta": _load_meta(directory)}


def _cell(value: Any) -> str:
    """Ячейка таблицы без поломок markdown: без | и переводов строк, с лимитом длины."""
    text = _safe_text(str(value or "").strip() or "—")
    for ch in ("|", "\r", "\n"):
        text = text.replace(ch, " ")
    return text[:CELL_CHARS]


def _safe_text(text: str) -> str:
    """Текст, безопасный для печати/записи: lone surrogates → \\udXXX escape."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _fmt_cost(value: Any, status: str = "", *, reported: bool = True) -> str:
    """Стоимость без шума: 0 / 0.01 / 12.5 — до 4 знаков без хвостовых нулей.

    Если провайдер не дал прайс (`cost_status=unknown`), показываем
    «неизвестно»: правдоподобный ноль стоимости хуже честного неизвестного.
    Если провайдер не прислал само поле стоимости — «н/д» (не 0).
    """
    if str(status or "").strip().lower() in UNKNOWN_COST_STATUSES:
        return "неизвестно"
    if not reported or value is None:
        return "н/д"
    cost = _safe_optional_float(value)
    if cost is None:
        return "н/д"
    if cost == 0:
        return "0"
    return f"{cost:.4f}".rstrip("0").rstrip(".")


def render_markdown(summary: dict[str, Any], *, work_run_url: str = "") -> str:
    """Человекочитаемая таблица для issue-комментария / step summary.

    Публикуются только маршрут, число вызовов и счётчики токенов/стоимости;
    текст failure, содержимое логов и какие-либо секреты в markdown
    намеренно не попадают.
    """
    rows = summary.get("rows") or []
    totals = summary.get("totals") or {}
    lines = [
        "## Стоимость прогона",
        "",
        "| маршрут | calls | in tokens | out tokens | cost $ |",
        "|---|---:|---:|---:|---:|",
    ]
    def tokens_cell(row: dict[str, Any], key: str) -> str:
        if not row.get("tokens_known"):
            return "н/д"
        return str(_safe_int(row.get(key)))

    for row in rows:
        row_cost = row.get("estimated_cost_usd")
        row_reported = bool(row.get("cost_reported", row_cost is not None))
        lines.append(
            f"| {_cell(row.get('route'))} "
            f"| {_safe_int(row.get('api_calls'))} "
            f"| {tokens_cell(row, 'input_tokens')} "
            f"| {tokens_cell(row, 'output_tokens')} "
            f"| {_fmt_cost(row_cost, str(row.get('cost_status') or ''), reported=row_reported)} |"
        )
    # Итоговая стоимость: если хотя бы у одного маршрута цена неизвестна,
    # итог тоже неизвестен (частичная сумма вводит в заблуждение).
    unknown_total = (
        any(
            str(row.get("cost_status") or "").strip().lower() in UNKNOWN_COST_STATUSES
            or not bool(row.get("cost_reported", row.get("estimated_cost_usd") is not None))
            for row in rows
        )
        or bool(totals.get("cost_missing"))
        or _safe_int(totals.get("cost_unknown_count")) > 0
        or (bool(rows) and totals.get("estimated_cost_usd") is None)
    )
    tokens_missing = bool(totals.get("tokens_missing"))
    in_total = _safe_int(totals.get("input_tokens"))
    out_total = _safe_int(totals.get("output_tokens"))
    lines.append(
        f"| **Итого** "
        f"| **{_safe_int(totals.get('api_calls'))}** "
        f"| **{in_total}{'*' if tokens_missing else ''}** "
        f"| **{out_total}{'*' if tokens_missing else ''}** "
        f"| **{_fmt_cost(totals.get('estimated_cost_usd'), 'unknown' if unknown_total else '')}** |"
    )
    if tokens_missing:
        lines += [
            "",
            "\\* Часть маршрутов не вернула usage (обрыв/стриминг/transcript failed): "
            "токены по ним — «н/д», calls учтены. Сумма — только по известным данным.",
        ]
    if work_run_url:
        lines += ["", f"Прогон: {work_run_url}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI: печатает markdown в stdout и, если задан --out, пишет его в файл."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True, help="каталог артефакта (usage*.json, meta.json)")
    parser.add_argument("--work-run-url", default="", help="ссылка на work-прогон для отчёта")
    parser.add_argument("--out", default="", help="дополнительно записать markdown в файл")
    args = parser.parse_args(argv)

    markdown = render_markdown(summarize(Path(args.artifact_dir)), work_run_url=args.work_run_url)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8", errors="backslashreplace")
    print(_safe_text(markdown), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
