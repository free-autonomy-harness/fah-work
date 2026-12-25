#!/usr/bin/env python3
"""Gitleaks-гейт только по diff агента, а не по всему workspace.

Раньше шаг сканировал весь workspace (--no-git --source workspace) и падал
на предсуществующих тест-фикстурах (generic-api-key/curl-auth-header в
tests/), хотя агент ничего в этих файлах не менял. Теперь сканируется ровно
патч агента относительно base. Важно: `gitleaks stdin` проверяет сырой
входной текст целиком (context- и удалённые строки патча туда тоже попадают —
проверено на gitleaks 8.30.1), поэтому добавленные строки извлекает этот
скрипт (extract_added_lines), а stdin получает только их. Поиск секретов во
вновь добавленном содержимом не ослабляется, а чужие фикстуры больше не
блокируют успешную работу. Номера строк в отчёте — относительно потока
добавленных строк; поле File достраивается по диапазонам файлов.

Бинарные файлы патча stdin-режим не видит (в патче base85, не текст), поэтому
изменённые бинарные файлы дополнительно копируются из workspace во временный
каталог и сканируются `gitleaks dir` — иначе агент мог бы спрятать секрет в
бинарник.

JSON-отчёт всегда пишется в <out-dir>/gitleaks.json (даже если патча нет или
сканер сломан): шаг Upload harness output идёт с `if: always()` и увозит
out/ артефактом. Отчёт пишется с --redact, секретов в нём нет.

Скан идёт с явным `--config` (по умолчанию `.gitleaks.toml` в корне этого
репозитория): глобальный allowlist для GitHub expression'ов вида
`${{ secrets.NAME }}` — это ссылки, а не значения; правило generic-api-key
при этом не отключается и реальные ключи по-прежнему ловятся.

Exit codes: 0 — чисто (или патча нет: сканировать нечего), 1 — секреты
найдены в патче, 2 — ошибка сканера (бинарь не найден/битый отчёт).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EXIT_OK = 0
EXIT_LEAKS = 1
EXIT_ERROR = 2

REPORT_NAME = "gitleaks.json"

# Allowlist expression'ов ${{ secrets.* }} лежит в корне репозитория
# (рядом со scripts/), а не в workspace target'а: патч агента не должен
# уметь ослабить конфиг собственного скана.
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / ".gitleaks.toml"


def select_patches(out_dir: Path) -> list[Path]:
    """Патч агента: основной patch.diff, иначе все partial-патчи маршрутов."""
    main = out_dir / "patch.diff"
    if main.is_file() and main.stat().st_size > 0:
        return [main]
    return sorted(
        p for p in out_dir.glob("patch-partial-*.patch")
        if p.is_file() and p.stat().st_size > 0
    )


def _diff_b_path(line: str) -> str | None:
    """`diff --git a/<path> b/<path>` -> b-путь (сторона после патча)."""
    rest = line[len("diff --git "):].strip()
    if rest.startswith('"'):
        # git цитирует пути с спецсимволами в двойных кавычках.
        import shlex

        try:
            tokens = shlex.split(rest)
        except ValueError:
            return None
        if len(tokens) != 2:
            return None
        second = tokens[1]
        return second[2:] if second.startswith("b/") else second
    # Имена с пробелами/" b/" внутри неоднозначны — берём последнее вхождение.
    idx = rest.rfind(" b/")
    if idx < 0:
        # Возможно, это `a/<path> b/<path>` без префикса у первого пути.
        idx = rest.rfind(" /")
        return rest[idx + 2:] if idx >= 0 else None
    return rest[idx + 3:]


def binary_paths(patch_text: str) -> list[str]:
    """Пути файлов, представленных в патче как GIT binary patch/Binary differ."""
    paths: list[str] = []
    current: str | None = None
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            current = _diff_b_path(line)
        elif line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current = None
            elif target.startswith("b/"):
                current = target[2:]
        elif line.startswith("GIT binary patch"):
            if current and current not in paths:
                paths.append(current)
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            # Формат: Binary files a/<path> and b/<path> differ
            body = line[len("Binary files "):-len(" differ")]
            marker = " and b/"
            idx = body.rfind(marker)
            candidate = body[idx + len(marker):] if idx >= 0 else current
            if candidate and candidate not in paths:
                paths.append(candidate)
    return paths


def extract_added_lines(
    patch_text: str,
) -> tuple[str, list[tuple[str, int, int]]]:
    """Добавленные строки патча по файлам + диапазоны (path, start, end).

    Возвращает текст для `gitleaks stdin` и 1-based диапазоны строк каждого
    файла в нём (разделитель между файлами не даёт строкам разных файлов
    склеиться в одно «содержимое»). Строки вне hunks (заголовки, base85
    бинарных патчей) игнорируются; `+++`-заголовок распознаётся только по
    предшествующему `---`, поэтому добавленная строка вида `+++...` внутри
    hunka не путается с заголовком.
    """
    lines: list[str] = []
    ranges: list[tuple[str, int, int]] = []
    current_path: str | None = None
    group_start: int | None = None
    in_hunk = False
    after_minus_header = False

    def flush_group() -> None:
        nonlocal group_start
        if current_path is not None and group_start is not None:
            ranges.append((current_path, group_start, len(lines)))
        group_start = None

    for raw in patch_text.splitlines():
        if raw.startswith("diff --git "):
            flush_group()
            current_path = _diff_b_path(raw)
            in_hunk = False
            after_minus_header = False
            continue
        if raw.startswith("--- ") and not in_hunk:
            after_minus_header = True
            continue
        if after_minus_header and raw.startswith("+++ "):
            after_minus_header = False
            flush_group()
            target = raw[4:].strip()
            if target == "/dev/null":
                current_path = None
            elif target.startswith("b/"):
                current_path = target[2:]
            continue
        if raw.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if raw.startswith("+"):
            if current_path is None:
                continue
            if group_start is None:
                header = current_path.replace("\n", "?").replace("\r", "?")
                lines.append(f"# harness-gitleaks file: {header}")
                group_start = len(lines) + 1
            lines.append(raw[1:])
        # ' ', '-', '\\' и пустые строки hunka в поток не попадают.
    flush_group()
    text = "\n".join(lines) + ("\n" if lines else "")
    return text, ranges


def _file_for_line(
    ranges: list[tuple[str, int, int]], line_no: object
) -> str | None:
    if not isinstance(line_no, int):
        return None
    for path, start, end in ranges:
        if start <= line_no <= end:
            return path
    return None


def _is_safe_relpath(path: str) -> bool:
    """Патч генерирует агент: путь не должен выходить за пределы каталога."""
    if not path or path == ".":
        return False
    parsed = Path(path)
    return not parsed.is_absolute() and ".." not in parsed.parts


def _load_report(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"gitleaks report is not a JSON list: {path}")
    return [item for item in data if isinstance(item, dict)]


def _write_report(report_path: Path, findings: list[dict[str, object]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(findings, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_error_report(report_path: Path, message: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({"error": message}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_scan(
    out_dir: Path,
    workspace: Path | None,
    gitleaks_bin: str,
    gitleaks_config: Path | None = None,
) -> int:
    report_path = out_dir / REPORT_NAME
    patches = select_patches(out_dir)
    if not patches:
        # Агент ничего не изменил (или цепочка упала до патча): секретов
        # агента нет, но отчёт всё равно обязан лечь в артефакт.
        print("::warning::gitleaks: патч агента не найден — сканировать нечего, отчёт пуст")
        _write_report(report_path, [])
        return EXIT_OK

    patch_bytes = b"".join(p.read_bytes() for p in patches)
    findings: list[dict[str, object]] = []
    status = EXIT_OK
    error_message: str | None = None

    def note_error(message: str) -> None:
        nonlocal status, error_message
        status = EXIT_ERROR
        error_message = message
        print(f"::error::{message}")

    # Явный --config: allowlist expression'ов не зависит от cwd. Без файла
    # (старый checkout) поведение прежнее — default rules gitleaks.
    config_args = (
        ["--config", str(gitleaks_config)]
        if gitleaks_config is not None and Path(gitleaks_config).is_file()
        else []
    )

    tmpdir = Path(tempfile.mkdtemp(prefix="harness-gitleaks-"))
    try:
        # --- текстовый diff: в stdin идут только добавленные строки ---
        # (сам gitleaks stdin содержимое патча семантически не разбирает).
        patch_text = patch_bytes.decode("utf-8", errors="replace")
        added_text, ranges = extract_added_lines(patch_text)
        if added_text:
            stdin_report = tmpdir / "stdin.json"
            try:
                proc = subprocess.run(
                    [gitleaks_bin, "stdin", "--redact", *config_args,
                     "--report-format", "json", "--report-path", str(stdin_report)],
                    input=added_text.encode("utf-8"),
                )
            except OSError as exc:
                note_error(f"gitleaks binary not runnable: {gitleaks_bin} ({exc.strerror or exc})")
                proc = None
            if proc is not None:
                if proc.returncode == EXIT_LEAKS:
                    status = max(status, EXIT_LEAKS)
                elif proc.returncode != EXIT_OK:
                    note_error(f"gitleaks stdin failed with exit code {proc.returncode}")
                if stdin_report.is_file():
                    try:
                        stdin_findings = _load_report(stdin_report)
                    except (OSError, ValueError) as exc:
                        note_error(f"cannot read gitleaks report: {exc}")
                    else:
                        for finding in stdin_findings:
                            if not finding.get("File"):
                                owner = _file_for_line(ranges, finding.get("StartLine"))
                                if owner:
                                    finding["File"] = owner
                            findings.append(finding)
                elif status != EXIT_ERROR:
                    note_error("gitleaks stdin did not produce a report")
        else:
            # Патч без добавленных текстовых строк (удаления, mode-only,
            # чистый бинарник): сканировать в stdin нечего, решает dir ниже.
            print("::warning::gitleaks: в патче нет добавленных текстовых строк")

        # --- бинарные изменённые файлы: stdin их не видит, сканируем dir ---
        binaries = binary_paths(patch_text)
        stageable = [p for p in binaries if _is_safe_relpath(p)]
        if stageable:
            if workspace is None or not workspace.is_dir():
                note_error(
                    "gitleaks: workspace отсутствует — "
                    "невозможно просканировать бинарные файлы из патча"
                )
            else:
                stage = tmpdir / "binaries"
                staged_any = False
                workspace_root = workspace.resolve()
                for rel in stageable:
                    src = workspace / rel
                    # Симлинки не копируем: сканируем содержимое workspace,
                    # а не то, на что агент наставил ссылку наружу (включая
                    # symlink-директории по пути к файлу).
                    if src.is_symlink() or not src.is_file():
                        continue
                    if not src.resolve().is_relative_to(workspace_root):
                        print(f"::warning::gitleaks: пропускаю бинарный путь "
                              f"вне workspace: {rel}")
                        continue
                    dest = stage / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
                    staged_any = True
                if staged_any:
                    dir_report = tmpdir / "dir.json"
                    try:
                        proc = subprocess.run(
                            [gitleaks_bin, "dir", "--redact", *config_args,
                             "--report-format", "json",
                             "--report-path", str(dir_report), str(stage)],
                        )
                    except OSError as exc:
                        note_error(f"gitleaks binary not runnable: "
                                   f"{gitleaks_bin} ({exc.strerror or exc})")
                        proc = None
                    if proc is not None:
                        if proc.returncode == EXIT_LEAKS:
                            status = max(status, EXIT_LEAKS)
                        elif proc.returncode != EXIT_OK:
                            note_error(f"gitleaks dir failed with exit code {proc.returncode}")
                        if dir_report.is_file():
                            try:
                                findings.extend(_load_report(dir_report))
                            except (OSError, ValueError) as exc:
                                note_error(f"cannot read gitleaks report: {exc}")
                        elif status != EXIT_ERROR:
                            note_error("gitleaks dir did not produce a report")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if status == EXIT_ERROR and not findings and error_message:
        _write_error_report(report_path, error_message)
    else:
        _write_report(report_path, findings)

    if status == EXIT_LEAKS:
        print("::error::Gitleaks found secrets in agent patch")
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workspace", type=Path, default=None,
                        help="workspace агента (для бинарных файлов из патча)")
    parser.add_argument("--gitleaks-bin", default=os.environ.get("GITLEAKS_BIN", "gitleaks"))
    parser.add_argument("--gitleaks-config", type=Path, default=DEFAULT_CONFIG,
                        help="gitleaks config с allowlist expression'ов "
                             "(по умолчанию .gitleaks.toml в корне репо)")
    args = parser.parse_args(argv)
    return run_scan(args.out_dir, args.workspace, args.gitleaks_bin,
                    args.gitleaks_config)


if __name__ == "__main__":
    sys.exit(main())
