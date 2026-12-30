"""Регрессия: gitleaks-гейт сканирует только патч агента, а не весь workspace.

Было: `gitleaks detect --source workspace --no-git` в agent.yml падал на
предсуществующих тест-фикстурах (generic-api-key/curl-auth-header), которые
агент не трогал, и не оставлял JSON-отчёта. Стало: scripts/gitleaks_scan.py
сканирует `gitleaks stdin` по out/patch.diff (только добавленные строки;
бинарные изменённые файлы — отдельно через `gitleaks dir`) и всегда пишет
out/gitleaks.json, который уезжает артефактом harness-output.

Поведенческие тесты используют fake-gitleaks, повторяющий stdin-семантику
настоящего бинаря (проверяется сырой входной текст целиком — именно поэтому
добавленные строки из патча извлекает helper); реальный бинарь, если он есть
в PATH, дополнительно проверяется отдельным тестом.
"""
from __future__ import annotations

import errno
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
WORKFLOW = ROOT / ".github" / "workflows" / "agent.yml"
HELPER = SCRIPTS / "gitleaks_scan.py"
sys.path.insert(0, str(SCRIPTS))

import gitleaks_scan  # noqa: E402

FAKE_GITLEAKS = r'''#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path


def report_path(args):
    for i, a in enumerate(args):
        if a == "--report-path":
            return args[i + 1]
    return None


def findings(text, fname=""):
    if "LEAKMARKER" in text:
        line_no = next(
            (i + 1 for i, line in enumerate(text.splitlines()) if "LEAKMARKER" in line),
            1,
        )
        return [{
            "RuleID": "generic-api-key",
            "Secret": "REDACTED",
            "File": fname,
            "StartLine": line_no,
            "EndLine": line_no,
            "Match": "REDACTED",
        }]
    return []


def record(mode, data=None):
    cap = os.environ.get("FAKE_GITLEAKS_CAPTURE")
    if not cap:
        return
    with open(cap + ".args", "a") as args_fh:
        args_fh.write(mode + " " + " ".join(sys.argv[1:]) + "\n")
    Path(cap + ".modes").write_text(
        Path(cap + ".modes").read_text() + mode + "\n"
        if Path(cap + ".modes").exists() else mode + "\n")
    if data is not None:
        Path(cap + ".stdin").write_bytes(data)


args = sys.argv[1:]
if "stdin" in args:
    data = sys.stdin.buffer.read()
    record("stdin", data)
    # Настоящий gitleaks stdin сканирует сырой текст как есть.
    found = findings(data.decode(errors="replace"))
    Path(report_path(args)).write_text(json.dumps(found))
    sys.exit(1 if found else 0)
if "dir" in args:
    target = Path(args[-1])
    record("dir")
    found = []
    for path in sorted(target.rglob("*")):
        if path.is_file():
            found += findings(
                path.read_bytes().decode(errors="replace"),
                str(path.relative_to(target)),
            )
    Path(report_path(args)).write_text(json.dumps(found))
    sys.exit(1 if found else 0)
sys.exit(2)
'''


def make_patch(added: str = "clean line", context: str = "unchanged", removed: str | None = None) -> str:
    lines = [
        "diff --git a/app.py b/app.py",
        "--- a/app.py",
        "+++ b/app.py",
        "@@ -1,3 +1,3 @@",
        f" {context}",
    ]
    if removed is not None:
        lines.append(f"-{removed}")
    lines.append(f"+{added}")
    return "\n".join(lines) + "\n"


CLEAN_PATCH = make_patch(context='api_key = "LEAKMARKER-in-context"')
ADDED_SECRET_PATCH = make_patch(added='token = "LEAKMARKER-in-added-line"')
REMOVED_SECRET_PATCH = make_patch(removed='api_key = "LEAKMARKER-in-removed-line"')

BINARY_PATCH = (
    "diff --git a/assets/blob.dat b/assets/blob.dat\n"
    "new file mode 100644\n"
    "index 0000000..1111111\n"
    "GIT binary patch\n"
    "literal 4\n"
    "KwcmYh\n"
    "\n"
)


class WorkflowWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.steps = cls.doc["jobs"]["agent"]["steps"]
        cls.names = [step.get("name") for step in cls.steps]

    def step(self, name: str) -> dict:
        return next(s for s in self.steps if s.get("name") == name)

    def test_scan_step_runs_helper_on_patch_not_workspace(self) -> None:
        scan = self.step("Gitleaks scan agent patch")
        run = scan["run"]
        # Точный путь: Checkout work кладёт репозиторий в work/, поэтому
        # в рантайме скрипт виден как work/scripts/gitleaks_scan.py
        # (в репозитории файл — scripts/gitleaks_scan.py, как у остальных
        # шагов: fetch_issue, run_agent и т.д.).
        self.assertEqual(self.step("Checkout work")["with"]["path"], "work")
        self.assertTrue(HELPER.is_file())
        self.assertEqual(
            HELPER.relative_to(ROOT), Path("scripts/gitleaks_scan.py"))
        self.assertIn("python3 work/scripts/gitleaks_scan.py", run)
        self.assertNotIn("python3 scripts/gitleaks_scan.py", run)
        self.assertIn("--out-dir out", run)
        self.assertIn("--workspace workspace", run)
        # Старого полного скана workspace быть не должно.
        self.assertNotIn("gitleaks detect", run)
        self.assertNotIn("--source", run)
        self.assertNotIn("$PWD/workspace", run)
        self.assertNotIn("${{", run, "без интерполяции inputs в run-блоке")

    def test_scan_between_agent_and_upload_and_always(self) -> None:
        agent_i = self.names.index("Run Hermes model chain")
        scan_i = self.names.index("Gitleaks scan agent patch")
        upload_i = self.names.index("Upload harness output")
        self.assertLess(agent_i, scan_i)
        self.assertLess(scan_i, upload_i)
        # и скан, и загрузка артефакта идут даже при падении сканера/агента
        self.assertEqual(str(self.step("Gitleaks scan agent patch").get("if")), "always()")
        upload = self.step("Upload harness output")
        self.assertEqual(str(upload.get("if")), "always()")
        # out/gitleaks.json попадает в артефакт через существующий out/
        self.assertIn("out/", str(upload["with"]["path"]))

    def test_gitleaks_binary_is_sha256_verified(self) -> None:
        install = next(s for s in self.steps if str(s.get("name", "")).startswith("Install gitleaks"))
        env = install["env"]
        self.assertRegex(env["GITLEAKS_SHA256"], r"^[0-9a-f]{64}$")
        self.assertIn("sha256sum --check", install["run"])
        self.assertIn("GITLEAKS_SHA256", install["run"])
        # Архив не распаковывается из curl-пайпа до проверки хеша.
        self.assertNotIn("| tar", install["run"])


class BinaryPathsUnitTest(unittest.TestCase):
    def test_git_binary_patch_header(self) -> None:
        self.assertEqual(gitleaks_scan.binary_paths(BINARY_PATCH), ["assets/blob.dat"])

    def test_binary_files_differ_form(self) -> None:
        text = (
            "diff --git a/x.bin b/x.bin\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/x.bin and b/x.bin differ\n"
        )
        self.assertEqual(gitleaks_scan.binary_paths(text), ["x.bin"])

    def test_text_patch_has_no_binaries(self) -> None:
        self.assertEqual(gitleaks_scan.binary_paths(CLEAN_PATCH), [])

    def test_extract_added_lines_only(self) -> None:
        patch = (
            "diff --git a/app.py b/app.py\n"
            "--- a/app.py\n"
            "+++ b/app.py\n"
            "@@ -1,2 +1,3 @@\n"
            " ctx\n"
            "-removed\n"
            "+++content-that-looks-like-a-header\n"
            "+added\n"
        )
        text, ranges = gitleaks_scan.extract_added_lines(patch)
        self.assertIn("++content-that-looks-like-a-header", text)
        self.assertTrue(text.rstrip("\n").endswith("added"))
        self.assertNotIn("ctx", text)
        self.assertNotIn("removed", text)
        self.assertEqual(ranges, [("app.py", 2, 3)])


class HelperBehaviorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gitleaks-gate-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.workspace = self.tmp / "workspace"
        self.workspace.mkdir()
        self.capture = self.tmp / "fake-capture"
        self.bin = self.tmp / "gitleaks"
        self.bin.write_text(FAKE_GITLEAKS, encoding="utf-8")
        self.bin.chmod(0o755)

    def run_helper(self, *, bin_path: str | None = None,
                   workspace: Path | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, FAKE_GITLEAKS_CAPTURE=str(self.capture))
        cmd = [
            sys.executable, str(HELPER),
            "--out-dir", str(self.out),
            "--workspace", str(workspace if workspace is not None else self.workspace),
            "--gitleaks-bin", bin_path or str(self.bin),
        ]
        return subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=60)

    def report(self):
        return json.loads((self.out / "gitleaks.json").read_text(encoding="utf-8"))

    def modes(self) -> str:
        path = Path(str(self.capture) + ".modes")
        return path.read_text() if path.exists() else ""

    def args_lines(self) -> list[str]:
        path = Path(str(self.capture) + ".args")
        return path.read_text().splitlines() if path.exists() else []

    def test_helper_passes_repo_config_to_stdin_scan(self) -> None:
        # Allowlist expression'ов живёт в .gitleaks.toml корня репо и
        # передаётся сканеру явно, без опоры на cwd пайплайна.
        config = ROOT / ".gitleaks.toml"
        self.assertTrue(config.is_file())
        (self.out / "patch.diff").write_text(CLEAN_PATCH, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = self.args_lines()
        self.assertEqual(len(lines), 1, lines)
        self.assertTrue(lines[0].startswith("stdin "), lines)
        self.assertIn(f"--config {config}", lines[0])

    def test_helper_passes_repo_config_to_dir_scan(self) -> None:
        (self.out / "patch.diff").write_text(BINARY_PATCH, encoding="utf-8")
        blob = self.workspace / "assets" / "blob.dat"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b"\x00\x01LEAKMARKER\x00")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stderr)
        dir_lines = [l for l in self.args_lines() if l.startswith("dir ")]
        self.assertEqual(len(dir_lines), 1, self.args_lines())
        self.assertIn(f"--config {ROOT / '.gitleaks.toml'}", dir_lines[0])

    def test_context_fixture_secret_is_not_flagged(self) -> None:
        # Предсуществующая фикстура в context-строке: агент её не добавлял.
        (self.out / "patch.diff").write_text(CLEAN_PATCH, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.report(), [])
        self.assertIn("stdin", self.modes())
        stdin_bytes = Path(str(self.capture) + ".stdin").read_bytes()
        # В stdin ушёл только извлечённый added-текст, без context-фикстуры.
        self.assertIn(b"clean line", stdin_bytes)
        self.assertNotIn(b"LEAKMARKER", stdin_bytes)

    def test_removed_secret_is_not_flagged(self) -> None:
        (self.out / "patch.diff").write_text(REMOVED_SECRET_PATCH, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.report(), [])

    def test_added_secret_fails_and_report_is_saved(self) -> None:
        (self.out / "patch.diff").write_text(ADDED_SECRET_PATCH, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = self.report()
        self.assertEqual(len(report), 1)
        self.assertEqual(report[0]["Secret"], "REDACTED")
        # File достроен helper по диапазону добавленных строк файла.
        self.assertEqual(report[0]["File"], "app.py")

    def test_no_patch_writes_empty_report_and_passes(self) -> None:
        # Явный no-op success (meta.json status=success, пустой patch.diff) —
        # законный «чисто, сканировать нечего».
        (self.out / "meta.json").write_text(
            json.dumps({"status": "success", "files": []}), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.report(), [])
        self.assertEqual(self.modes(), "")

    def test_missing_patch_without_success_confirmation_fails_closed(self) -> None:
        # Патч пропал/не создан и успех не подтверждён: не clean, а ошибка.
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 2, proc.stderr)
        report = self.report()
        self.assertIsInstance(report, dict)
        self.assertIn("error", report)
        self.assertEqual(self.modes(), "")

    def test_failed_meta_without_patch_fails_closed(self) -> None:
        (self.out / "meta.json").write_text(
            json.dumps({"status": "failed", "error": "x"}), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIsInstance(self.report(), dict)

    def test_review_fix_result_success_noop_is_clean(self) -> None:
        (self.out / "review-fix-result.json").write_text(
            json.dumps({"status": "success", "patch": None}), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.report(), [])

    def test_report_symlink_is_replaced_not_followed(self) -> None:
        victim = self.tmp / "victim.json"
        victim.write_text("ORIG\n", encoding="utf-8")
        (self.out / "gitleaks.json").symlink_to(victim)
        (self.out / "meta.json").write_text(
            json.dumps({"status": "success", "files": []}), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(victim.read_text(encoding="utf-8"), "ORIG\n")
        self.assertFalse((self.out / "gitleaks.json").is_symlink())
        self.assertEqual(self.report(), [])

    def test_patch_symlink_to_host_file_is_not_read(self) -> None:
        victim = self.tmp / "host-secret.patch"
        victim.write_text(
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1 +1 @@\n+LEAKMARKER-token\n",
            encoding="utf-8",
        )
        (self.out / "patch.diff").symlink_to(victim)
        (self.out / "meta.json").write_text(
            json.dumps({"status": "success", "files": []}), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 2, proc.stderr)
        report = self.report()
        self.assertIsInstance(report, dict)
        self.assertIn("error", report)
        self.assertNotIn("LEAKMARKER", proc.stdout + proc.stderr + json.dumps(report))

    def test_c_quoted_non_ascii_binary_path_is_staged(self) -> None:
        name = "секрет.bin"
        quoted = "".join(f"\\{b:03o}" for b in name.encode("utf-8"))
        patch = (
            f'diff --git "a/{quoted}" "b/{quoted}"\n'
            "new file mode 100644\n"
            "index 0000000..1111111\n"
            "GIT binary patch\n"
            "literal 4\n"
            "KwcmYh\n\n"
        )
        self.assertEqual(gitleaks_scan.binary_paths(patch), [name])
        (self.out / "patch.diff").write_text(patch, encoding="utf-8")
        blob = self.workspace / name
        blob.write_bytes(b"\x00\x01LEAKMARKER\x00")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("dir", self.modes())
        report = self.report()
        self.assertTrue(any(f["File"] == name for f in report), report)

    def test_c_quoted_binary_files_differ_form(self) -> None:
        name = "файл.bin"
        quoted = "".join(f"\\{b:03o}" for b in name.encode("utf-8"))
        patch = (
            f'diff --git "a/{quoted}" "b/{quoted}"\n'
            f'index 1111111..2222222 100644\n'
            f'Binary files "a/{quoted}" and "b/{quoted}" differ\n'
        )
        self.assertEqual(gitleaks_scan.binary_paths(patch), [name])

    def test_empty_patch_diff_falls_back_to_partial(self) -> None:
        (self.out / "patch.diff").write_text("", encoding="utf-8")
        (self.out / "patch-partial-route1.patch").write_text(
            ADDED_SECRET_PATCH, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(len(self.report()), 1)

    def test_main_patch_preferred_over_partial(self) -> None:
        (self.out / "patch.diff").write_text(CLEAN_PATCH, encoding="utf-8")
        (self.out / "patch-partial-route1.patch").write_text(
            ADDED_SECRET_PATCH, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        stdin_bytes = Path(str(self.capture) + ".stdin").read_bytes()
        self.assertIn(b"clean line", stdin_bytes)
        self.assertNotIn(b"LEAKMARKER", stdin_bytes)

    def test_binary_changed_file_is_scanned_from_workspace(self) -> None:
        (self.out / "patch.diff").write_text(BINARY_PATCH, encoding="utf-8")
        blob = self.workspace / "assets" / "blob.dat"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b"\x00\x01LEAKMARKER\x00")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("dir", self.modes())
        report = self.report()
        self.assertTrue(any(f["File"].endswith("blob.dat") for f in report), report)

    def test_binary_path_traversal_is_not_staged(self) -> None:
        evil = self.tmp / "evil.dat"
        evil.write_bytes(b"LEAKMARKER")
        patch = (
            "diff --git a/../evil.dat b/../evil.dat\n"
            "new file mode 100644\n"
            "GIT binary patch\n"
            "literal 4\nKwcmYh\n\n"
        )
        (self.out / "patch.diff").write_text(patch, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.report(), [])
        self.assertNotIn("dir", self.modes())

    def test_binary_behind_symlinked_dir_is_not_staged(self) -> None:
        outside = self.tmp / "outside"
        outside.mkdir()
        (outside / "blob.dat").write_bytes(b"LEAKMARKER")
        (self.workspace / "linkdir").symlink_to(outside, target_is_directory=True)
        patch = BINARY_PATCH.replace("assets/blob.dat", "linkdir/blob.dat")
        (self.out / "patch.diff").write_text(patch, encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.report(), [])
        self.assertNotIn("dir", self.modes())

    def test_missing_workspace_with_clean_patch_passes(self) -> None:
        (self.out / "patch.diff").write_text(CLEAN_PATCH, encoding="utf-8")
        proc = self.run_helper(workspace=self.tmp / "no-such-workspace")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.report(), [])

    def test_missing_workspace_with_binary_patch_fails_closed(self) -> None:
        (self.out / "patch.diff").write_text(BINARY_PATCH, encoding="utf-8")
        proc = self.run_helper(workspace=self.tmp / "no-such-workspace")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        report = self.report()
        self.assertIsInstance(report, dict)
        self.assertIn("error", report)

        # Опущенный --workspace (workspace=None) тоже обязан падать fail-closed.
        env = dict(os.environ, FAKE_GITLEAKS_CAPTURE=str(self.capture))
        proc_none = subprocess.run(
            [
                sys.executable, str(HELPER),
                "--out-dir", str(self.out),
                "--gitleaks-bin", str(self.bin),
            ],
            text=True, capture_output=True, env=env, timeout=60,
        )
        self.assertEqual(proc_none.returncode, 2, proc_none.stderr)
        report_none = self.report()
        self.assertIsInstance(report_none, dict)
        self.assertIn("error", report_none)

    def test_missing_binary_fails_closed_with_error_report(self) -> None:
        (self.out / "patch.diff").write_text(CLEAN_PATCH, encoding="utf-8")
        proc = self.run_helper(bin_path=str(self.tmp / "no-such-gitleaks"))
        self.assertEqual(proc.returncode, 2, proc.stderr)
        report = self.report()
        self.assertIsInstance(report, dict)
        self.assertIn("error", report)

    def test_oversized_report_fails_closed_via_existing_error_path(self) -> None:
        # Отчёт gitleaks больше MAX_REPORT_BYTES → OSError(EFBIG) →
        # note_error("cannot read gitleaks report") → EXIT_ERROR.
        report_json = json.dumps([{"RuleID": "r", "File": "a"}])
        at_limit = report_json + " " * (gitleaks_scan.MAX_REPORT_BYTES - len(report_json))
        self.assertEqual(len(at_limit.encode("utf-8")), gitleaks_scan.MAX_REPORT_BYTES)
        self.assertEqual(len(gitleaks_scan._load_report(self._write_report(at_limit))), 1)
        with self.assertRaises(OSError) as raised:
            gitleaks_scan._load_report(self._write_report(at_limit + " "))
        self.assertEqual(raised.exception.errno, errno.EFBIG)

        # И в самом run_scan: огромный отчёт сканера → EXIT_ERROR + error-report.
        (self.out / "patch.diff").write_text(CLEAN_PATCH, encoding="utf-8")
        big_bin = self.tmp / "big-gitleaks"
        big_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "from pathlib import Path\n"
            "idx = sys.argv.index('--report-path')\n"
            f"Path(sys.argv[idx + 1]).write_text('[' + ' ' * {gitleaks_scan.MAX_REPORT_BYTES} + ']')\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )
        big_bin.chmod(0o755)
        proc = self.run_helper(bin_path=str(big_bin))
        self.assertEqual(proc.returncode, 2, proc.stderr)
        report = self.report()
        self.assertIsInstance(report, dict)
        self.assertIn("cannot read gitleaks report", report.get("error", ""))

    def _write_report(self, text: str) -> Path:
        path = self.tmp / "report.json"
        path.write_text(text, encoding="utf-8")
        return path


class ConfigTest(unittest.TestCase):
    def test_config_extends_defaults_and_scopes_allowlist(self) -> None:
        # Конфиг не выключает правила: штатный набор расширяется, а
        # allowlist сужен до expression-токена secrets.<IDENT>.
        text = (ROOT / ".gitleaks.toml").read_text(encoding="utf-8")
        self.assertIn("useDefault = true", text)
        self.assertIn('regexTarget = "secret"', text)
        self.assertIn(r"^secrets\.", text)
        self.assertNotIn("[[rules]]", text)


class SecretExpressionAllowlistTest(unittest.TestCase):
    """Allowlist покрывает цепочки secrets.NAME || secrets.NAME и только их."""

    @classmethod
    def setUpClass(cls) -> None:
        import tomllib

        doc = tomllib.loads((ROOT / ".gitleaks.toml").read_text(encoding="utf-8"))
        cls.patterns = [
            re.compile(regex)
            for allowlist in doc.get("allowlists", [])
            for regex in allowlist.get("regexes", [])
        ]

    def allowed(self, secret: str) -> bool:
        # gitleaks (Go RE2) ищет совпадение в строке, но Python '$' допускает
        # trailing newline, поэтому сверяем всю строку целиком (fullmatch).
        return any(pattern.fullmatch(secret) for pattern in self.patterns)

    def test_single_secret_reference_allowed(self) -> None:
        self.assertTrue(self.allowed("secrets.NVIDIA_API_KEY"))
        self.assertTrue(self.allowed("secrets.A"))

    def test_two_term_chain_allowed(self) -> None:
        self.assertTrue(self.allowed(
            "secrets.FAIN_NVIDIA_API_KEY || secrets.NVIDIA_API_KEY_2"))
        # GitHub допускает и запись без пробелов вокруг ||.
        self.assertTrue(self.allowed(
            "secrets.FAIN_NVIDIA_API_KEY||secrets.NVIDIA_API_KEY_2"))

    def test_three_term_chain_allowed(self) -> None:
        self.assertTrue(self.allowed(
            "secrets.FAIN_NVIDIA_API_KEY || secrets.NVIDIA_API_KEY_2 "
            "|| secrets.NVIDIA_API_KEY_3"))

    def test_chain_length_is_bounded(self) -> None:
        # До 4 термов включительно; длиннее - fail-closed (не allowlist'им).
        self.assertTrue(self.allowed(" || ".join(f"secrets.K{i}" for i in range(4))))
        self.assertFalse(self.allowed(" || ".join(f"secrets.K{i}" for i in range(5))))

    def test_trailing_newline_is_not_allowed(self) -> None:
        # Go RE2 '$' не матчит перед финальным '\n', Python '$' - матчит;
        # fullmatch фиксирует поведение Go.
        self.assertFalse(self.allowed("secrets.NVIDIA_API_KEY\n"))

    def test_chain_with_literal_key_is_not_allowed(self) -> None:
        # Литерал в цепочке - это уже значение, а не ссылка: не allowlist'им.
        fake_key = "nvapi-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
        self.assertFalse(self.allowed("secrets.X || '" + fake_key + "'"))
        self.assertFalse(self.allowed(fake_key))

    def test_arbitrary_text_is_not_allowed(self) -> None:
        for secret in (
            "secrets.X || some-text",
            "secrets.X || 'secrets.Y'",
            "${{ secrets.X || secrets.Y }}",
            "prefix secrets.X",
            "secrets.X || ",
            "secrets.1BAD",
            "secrets.",
        ):
            self.assertFalse(self.allowed(secret), secret)


@unittest.skipUnless(shutil.which("gitleaks"), "real gitleaks binary not in PATH")
class RealGitleaksBinaryTest(unittest.TestCase):
    """Интеграция с настоящим gitleaks 8.30.x (в CI может отсутствовать)."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gitleaks-real-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.out = self.tmp / "out"
        self.out.mkdir()

    def run_helper(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(HELPER), "--out-dir", str(self.out),
             "--gitleaks-bin", shutil.which("gitleaks")],
            text=True, capture_output=True, timeout=60,
        )

    def test_real_binary_diff_only_semantics(self) -> None:
        secret = "ghp_1234567890abcdefghijklmnopqrstuvwx"
        (self.out / "patch.diff").write_text(
            make_patch(context=f'token = "{secret}"'), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(json.loads((self.out / "gitleaks.json").read_text()), [])

        (self.out / "patch.diff").write_text(
            make_patch(added=f'token = "{secret}"'), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        report = json.loads((self.out / "gitleaks.json").read_text())
        self.assertTrue(report)
        self.assertTrue(all(f["Secret"] == "REDACTED" for f in report))
        self.assertTrue(all(f["File"] == "app.py" for f in report))

    def test_real_binary_expression_is_not_flagged_but_key_is(self) -> None:
        # Регрессия #322 (fah-core): ${{ secrets.* }} в добавленной строке —
        # ссылка, а не секрет; настоящий по форме ключ по-прежнему ловится.
        expression = "${{ secrets.FAIN_NVIDIA_API_KEY || secrets.NVIDIA_API_KEY_2 }}"
        (self.out / "patch.diff").write_text(
            make_patch(added=f"NVIDIA_API_KEY: {expression}"), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(
            json.loads((self.out / "gitleaks.json").read_text()), [])

        fake_key = "nvapi-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
        (self.out / "patch.diff").write_text(
            make_patch(added=f"NVIDIA_API_KEY: {fake_key}"), encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertTrue(json.loads((self.out / "gitleaks.json").read_text()))

    def test_real_binary_secret_expressions_are_not_flagged(self) -> None:
        # Одиночная ссылка и цепочки ссылок (A||B, A||B||C) - не секреты для
        # гейта. Это регрессия поведения allowlist'а, а не проверка именно
        # цепочного regex'а: generic-api-key кладёт в Secret только последний
        # терм, поэтому тест проходит и с одиночным allowlist'ом #61 (см.
        # .gitleaks.toml: цепочная форма - defense-in-depth).
        for expression in (
            "${{ secrets.A }}",
            "${{ secrets.FAIN_NVIDIA_API_KEY || secrets.NVIDIA_API_KEY_2 }}",
            "${{ secrets.A || secrets.B || secrets.C }}",
        ):
            (self.out / "patch.diff").write_text(
                make_patch(added=f"NVIDIA_API_KEY: {expression}"),
                encoding="utf-8")
            proc = self.run_helper()
            self.assertEqual(
                proc.returncode, 0, expression + proc.stdout + proc.stderr)
            self.assertEqual(
                json.loads((self.out / "gitleaks.json").read_text()), [],
                expression)

    def test_real_binary_chain_with_literal_key_is_flagged(self) -> None:
        # secrets.X || 'nvapi-…': gitleaks отдаёт в Secret сам литерал,
        # поэтому он флагается и без цепочного allowlist'а.
        fake_key = "nvapi-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
        (self.out / "patch.diff").write_text(
            make_patch(added="NVIDIA_API_KEY: ${{ secrets.X || '"
                       + fake_key + "' }}"),
            encoding="utf-8")
        proc = self.run_helper()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertTrue(json.loads((self.out / "gitleaks.json").read_text()))


if __name__ == "__main__":
    unittest.main()
