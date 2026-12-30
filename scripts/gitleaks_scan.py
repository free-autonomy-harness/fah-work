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

Exit codes: 0 — чисто (или подтверждённый no-op success: пустой патч при
meta.json/review-fix-result.json status=success), 1 — секреты найдены в
патче, 2 — ошибка сканера (бинарь не найден/битый отчёт) или патч
отсутствует/не создан без подтверждённого no-op success (fail-closed:
агент без patch.diff не проходит как clean).

out_dir смонтирован в недоверенный контейнер: отчёт пишется атомарно через
dir_fd/O_NOFOLLOW (симлинк out/gitleaks.json -> victim не перезаписывается),
а патч/meta читаются только как обычные файлы без разыменования симлинков.
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

EXIT_OK = 0
EXIT_LEAKS = 1
EXIT_ERROR = 2

REPORT_NAME = "gitleaks.json"
# Патч агента — diff (base85 бинарники); огромный файл не читаем в память.
MAX_PATCH_BYTES = 64 * 1024 * 1024
MAX_META_BYTES = 1024 * 1024
# JSON-отчёт gitleaks (stdin/dir) — тоже файл: 16 MiB как
# HERMES_LOG_MAX_BYTES в run_chain.py; отчёт больше лимита → OSError → прежний
# путь note_error("cannot read gitleaks report") → EXIT_ERROR.
MAX_REPORT_BYTES = 16 * 1024 * 1024

# Allowlist expression'ов ${{ secrets.* }} лежит в корне репозитория
# (рядом со scripts/), а не в workspace target'а: патч агента не должен
# уметь ослабить конфиг собственного скана.
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / ".gitleaks.toml"


def _regular_size(path: Path) -> int | None:
    """Размер только у обычного файла (симлинк/каталог/FIFO -> None)."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return st.st_size


def select_patches(out_dir: Path) -> list[Path]:
    """Патч агента: основной patch.diff, иначе все partial-патчи маршрутов."""
    main = out_dir / "patch.diff"
    size = _regular_size(main)
    if size is not None and size > 0:
        return [main]
    return sorted(
        p for p in out_dir.glob("patch-partial-*.patch")
        if (_regular_size(p) or 0) > 0
    )


def _git_quote_tokens(line: str) -> list[str] | None:
    """Разбить `diff --git ...` на два токена с git C-снятием кавычек.

    git цитирует пути с non-ASCII/спецсимволами: "a/\\320\\275.bin". shlex
    оставляет octal-escape сырым (\\321\\201...), поэтому binary_paths не
    находит файл в workspace и бинарный секрет проскакивает. Здесь
    разбираем C-строку: \\ooo (1-3 octal) -> байт, \\n \\t \\\\ \\" и т.п.;
    байты декодируются как utf-8 (git пишет UTF-8 в кавычках).
    """
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i] in " \t":
            i += 1
        if i >= n:
            break
        chunk = bytearray()
        if line[i] == '"':
            i += 1
            closed = False
            while i < n:
                ch = line[i]
                if ch == '"':
                    i += 1
                    closed = True
                    break
                if ch != "\\":
                    chunk.extend(ch.encode("utf-8", "surrogatepass"))
                    i += 1
                    continue
                i += 1
                if i >= n:
                    return None
                esc = line[i]
                if esc in "01234567":
                    digits = esc
                    j = i + 1
                    while j < n and len(digits) < 3 and line[j] in "01234567":
                        digits += line[j]
                        j += 1
                    chunk.append(int(digits, 8) & 0xFF)
                    i = j
                    continue
                mapping = {
                    "n": b"\n", "t": b"\t", "r": b"\r", "b": b"\b",
                    "f": b"\f", "v": b"\v", "a": b"\a", "\\": b"\\",
                    '"': b'"',
                }
                if esc in mapping:
                    chunk.extend(mapping[esc])
                else:
                    chunk.extend(esc.encode("utf-8", "surrogatepass"))
                i += 1
            if not closed:
                return None
        else:
            start = i
            while i < n and line[i] not in " \t":
                i += 1
            chunk.extend(line[start:i].encode("utf-8", "surrogatepass"))
        tokens.append(chunk.decode("utf-8", "replace"))
    return tokens


def _diff_b_path(line: str) -> str | None:
    """`diff --git a/<path> b/<path>` -> b-путь (сторона после патча)."""
    rest = line[len("diff --git "):].strip()
    if rest.startswith('"'):
        # git цитирует пути с спецсимволами в двойных кавычках. После
        # снятия кавычек это может быть один токен (a/... b/...) или два:
        # разбираем строку целиком и берём последний путь.
        tokens = _git_quote_tokens(rest)
        if not tokens:
            return None
        second = tokens[-1]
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
            # (пути могут быть в git C-кавычках: "b/\320\275...").
            body = line[len("Binary files "):-len(" differ")]
            tokens = _git_quote_tokens(body)
            if tokens:
                last = tokens[-1]
                candidate = last[2:] if last.startswith("b/") else last
            else:
                candidate = current or ""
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
            if target.startswith('"'):
                decoded = _git_quote_tokens(target)
                target = decoded[0] if decoded else target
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
    data = json.loads(_read_regular_bytes(path, MAX_REPORT_BYTES).decode("utf-8"))
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"gitleaks report is not a JSON list: {path}")
    return [item for item in data if isinstance(item, dict)]


def _read_regular_bytes(path: Path, max_bytes: int) -> bytes:
    """Прочитать обычный файл out_dir без разыменования симлинка.

    Патч/отчёт/метаданные лежат в out_dir недоверенного контейнера: симлинк
    patch.diff -> /host/file иначе прочитал бы файл хоста. O_NOFOLLOW на
    открытии + S_ISREG по fstat; O_NONBLOCK не даёт повиснуть на FIFO.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {path.name}")
        if st.st_size > max_bytes:
            raise OSError(errno.EFBIG, f"file too large: {path.name}")
        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_out_json(path: Path, max_bytes: int = 1024 * 1024) -> dict[str, object] | None:
    """meta.json из out_dir без симлинков; отсутствие/мусор -> None."""
    try:
        raw = _read_regular_bytes(path, max_bytes)
    except OSError:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _unlink_at(dir_fd: int, name: str) -> bool:
    """Удалить запись out_dir через dir_fd, не выходя за каталог."""
    try:
        os.unlink(name, dir_fd=dir_fd)
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _write_report_text(report_path: Path, text: str) -> None:
    """Атомарно записать отчёт в out_dir, не следуя симлинку на файл хоста.

    out_dir смонтирован в недоверенный контейнер: симлинк
    out/gitleaks.json -> victim иначе перезаписал бы жертву (repro: victim
    стал "[]"). Эталон — run_chain._write_out_bytes: родитель открывается
    O_DIRECTORY|O_NOFOLLOW, запись идёт в уникальный tmp
    (O_CREAT|O_EXCL|O_NOFOLLOW) и подменяется os.replace по dir_fd (rename
    не разыменовывает финальный компонент). Не-регулярная запись
    (симлинк/FIFO) убирается через dir_fd до записи; каталог — отказ.
    """
    report_path.parent.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(
        report_path.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
    )
    tmp_name = f".{report_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    data = text.encode("utf-8")
    try:
        try:
            st = os.stat(report_path.name, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            st = None
        if st is not None and not stat.S_ISREG(st.st_mode):
            if stat.S_ISDIR(st.st_mode):
                raise OSError(
                    errno.EISDIR,
                    f"out_dir entry is a directory: {report_path.name}",
                )
            if not _unlink_at(dir_fd, report_path.name):
                raise OSError(
                    errno.EPERM,
                    f"cannot remove non-regular out_dir entry: {report_path.name}",
                )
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
                    raise OSError(errno.EIO, "short write")
                view = view[written:]
        finally:
            os.close(fd)
        os.replace(tmp_name, report_path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def _write_report(report_path: Path, findings: list[dict[str, object]]) -> None:
    _write_report_text(
        report_path,
        json.dumps(findings, indent=1, ensure_ascii=False) + "\n",
    )


def _write_error_report(report_path: Path, message: str) -> None:
    _write_report_text(
        report_path,
        json.dumps({"error": message}, ensure_ascii=False) + "\n",
    )


def _no_patch_is_clean(out_dir: Path) -> bool:
    """Пустой патч — легитимный no-op только при явном статусе success.

    run_chain/harness2 пишет meta.json: status=success при no-op (пустой
    patch.diff), status=failed/aborted при падении до патча. review_fix_run
    пишет review-fix-result.json. Без такого подтверждения отсутствие
    patch.diff — «патч пропал/не создан» (fail-closed, EXIT_ERROR), а не
    «чисто»: иначе любой сбой сборки патча выглядел бы зелёным гейтом.
    """
    meta = _read_out_json(out_dir / "meta.json", MAX_META_BYTES)
    if meta is not None and str(meta.get("status") or "").strip() == "success":
        return True
    result = _read_out_json(out_dir / "review-fix-result.json", MAX_META_BYTES)
    if result is not None and str(result.get("status") or "").strip() == "success":
        return True
    return False


def run_scan(
    out_dir: Path,
    workspace: Path | None,
    gitleaks_bin: str,
    gitleaks_config: Path | None = None,
) -> int:
    report_path = out_dir / REPORT_NAME
    # Подмена patch.diff/partial симлинком/каталогом — это не «патча нет»,
    # а подделанный вход: fail-closed, даже при подтверждённом no-op success.
    candidates = [out_dir / "patch.diff", *sorted(out_dir.glob("patch-partial-*.patch"))]
    for candidate in candidates:
        try:
            st = os.lstat(candidate)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            message = (
                "gitleaks: agent patch is not a regular file "
                f"({candidate.name}): refusing to follow"
            )
            print(f"::error::{message}")
            _write_error_report(report_path, message)
            return EXIT_ERROR
    patches = select_patches(out_dir)
    if not patches:
        if not _no_patch_is_clean(out_dir):
            # Патч не найден/не создан и успех не подтверждён: это не «чисто»,
            # а пропущенный скан (агент без patch.diff не должен проходить
            # гейт). Отчёт с ошибкой, EXIT_ERROR.
            message = "gitleaks: patch.diff отсутствует или пуст без подтверждённого no-op success"
            print(f"::error::{message}")
            _write_error_report(report_path, message)
            return EXIT_ERROR
        # Явный no-op success: агенту нечего менять, секретов агента нет,
        # отчёт всё равно обязан лечь в артефакт.
        print("::warning::gitleaks: патч агента пуст (no-op success) — сканировать нечего, отчёт пуст")
        _write_report(report_path, [])
        return EXIT_OK

    try:
        patch_bytes = b"".join(
            _read_regular_bytes(p, MAX_PATCH_BYTES) for p in patches
        )
    except OSError as exc:
        message = f"gitleaks: cannot read agent patch: {exc}"
        print(f"::error::{message}")
        _write_error_report(report_path, message)
        return EXIT_ERROR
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
