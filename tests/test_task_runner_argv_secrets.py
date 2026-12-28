"""task-runner.yml: секреты не в argv + Harness² workspace'ы монитора.

P2 №12 аудита fah-work (post-merge main 82e2732): на issue-less пути
`--api-key "${NVIDIA_API_KEY}"` шёл в argv монитора и был виден любому
локальному процессу в /proc/<pid>/cmdline весь poll-цикл (в run_agent.sh это
закрыто #157). P3: `TASK_TOKEN` в argv `curl -H "Authorization: Bearer ..."`
в раннем и финальном verify push-ref. P3: монитор слушал только
`$PWD/workspace`, а при HARNESS2_ENABLED кандидаты и assembler работают в
`workspace-harness2-A/B/assembler` (как в run_agent.sh).

Тесты статические (текст run-блоков + strict YAML + bash -n) и один
функциональный: run-блок `Run agent chain (issue-less)` исполняется с
подставным python3, который логирует argv/env монитора.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "task-runner.yml"
KEY = "sentinel" + "-nvidia-key-value-123"

# Подставной python3: для `python3 -` (обёртка монитора) читает stdin и
# логирует argv + MONITOR_API_KEY; остальные вызовы (run_chain.py) — no-op.
FAKE_PYTHON = '''\
import json
import os
import sys
import time

if len(sys.argv) > 1 and sys.argv[1] == "-":
    program = sys.stdin.read()
    with open(os.environ["FAKE_PY_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "argv": sys.argv[1:],
            "monitor_api_key": os.environ.get("MONITOR_API_KEY"),
            "program_has_api_key_substitution": "--api-key" in program,
        }) + "\\n")
        handle.flush()
        os.fsync(handle.fileno())
    # Обёртка монитора реально живёт весь poll-цикл до SIGTERM от
    # cleanup_monitor EXIT. Ждём SIGTERM, как настоящий монитор: шаг не
    # может завершиться и убить обёртку раньше записи py.log (раньше здесь
    # была гонка с мгновенным выходом -> FileNotFoundError: py.log).
    import signal

    stop = {"flag": False}

    def _stop(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    while not stop["flag"]:
        time.sleep(0.02)
    sys.exit(0)
else:
    # run_chain.py (no-op заглушка): монитор стартует в фоне, поэтому ждём,
    # пока в py.log появится полная строка (flush/fsync в обёртке), с
    # ограниченным таймаутом — без фиксированной паузы-гонки.
    log_path = os.environ["FAKE_PY_LOG"]
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with open(log_path, "rb") as handle:
                if b"\\n" in handle.read():
                    break
        except FileNotFoundError:
            pass
        time.sleep(0.01)
sys.exit(0)
'''


class _StrictLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.Node, deep: bool = False):
    seen: set[str] = set()
    for key_node, _ in node.value:
        key = getattr(key_node, "value", key_node)
        if key in seen:
            raise yaml.YAMLError(f"duplicate mapping key {key!r}")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
)


def workflow_step(name: str) -> dict:
    doc = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=_StrictLoader) or {}
    for step in doc["jobs"]["task"]["steps"]:
        if step.get("name") == name:
            return step
    raise AssertionError(f"workflow step not found: {name}")


def run_blocks() -> list[tuple[str, str]]:
    doc = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=_StrictLoader) or {}
    blocks = []
    for step in doc["jobs"]["task"]["steps"]:
        if isinstance(step.get("run"), str):
            blocks.append((step.get("name", "?"), step["run"]))
    return blocks


class WorkflowShellSyntaxTest(unittest.TestCase):
    def test_strict_yaml_parses(self) -> None:
        doc = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=_StrictLoader)
        self.assertIn("jobs", doc)

    def test_bash_syntax_of_run_blocks(self) -> None:
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")
        for name, body in run_blocks():
            with self.subTest(step=name):
                result = subprocess.run(
                    [bash, "-n"], input=body, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 0, result.stderr)


class NoSecretInArgvStaticTest(unittest.TestCase):
    def test_no_api_key_in_monitor_argv(self) -> None:
        for name, body in run_blocks():
            with self.subTest(step=name):
                self.assertNotIn('--api-key "${', body)
                self.assertNotIn("--api-key ${", body)
                self.assertNotIn('--api-key "$', body)
                self.assertNotIn("--api-key $", body)

    def test_monitor_uses_python_stdin_wrapper(self) -> None:
        step = workflow_step("Run agent chain (issue-less)")
        body = step["run"]
        self.assertIn('MONITOR_API_KEY="${NVIDIA_API_KEY}"', body)
        self.assertIn("python3 -", body)
        self.assertIn("<<'PY' &", body)
        self.assertIn(
            'argv = ["--api-key", os.environ["MONITOR_API_KEY"]] + sys.argv[1:]',
            body,
        )
        self.assertIn("subagent_monitor.main(argv)", body)
        # Сам скрипт напрямую больше не запускается.
        self.assertNotIn("python3 work/scripts/subagent_monitor.py", body)

    def test_monitor_serves_harness2_workspaces(self) -> None:
        body = workflow_step("Run agent chain (issue-less)")["run"]
        for suffix in ("-harness2-A", "-harness2-B", "-harness2-assembler"):
            with self.subTest(workspace=suffix):
                self.assertIn(f'"$PWD/workspace{suffix}"', body)
        self.assertIn('if [ -n "${HARNESS2_ENABLED:-}" ] && [ "${HARNESS2_ENABLED}" != "0" ]; then', body)

    def test_task_token_not_in_curl_argv(self) -> None:
        for name in (
            "Verify push target ref (early)",
            "Verify push target ref",
        ):
            with self.subTest(step=name):
                body = workflow_step(name)["run"]
                self.assertNotIn("Authorization: Bearer ${TASK_TOKEN}", body)
                self.assertNotIn('curl -fsS -H "Authorization', body)
                self.assertEqual(body.count("curl -fsS -K -"), 2)
                self.assertEqual(
                    body.count(
                        "printf 'header = \"Authorization: Bearer %s\"\\n' \"${TASK_TOKEN}\""
                    ),
                    2,
                )

    def test_token_not_echoed_or_logged(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        for forbidden in ("printenv", "set -x", "toJSON(secrets)", "toJson(secrets)"):
            self.assertNotIn(forbidden, text)


class MonitorStepFunctionalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "work").symlink_to(ROOT, target_is_directory=True)
        (self.root / "out").mkdir()
        (self.root / "target").mkdir()
        self.log = self.root / "py.log"
        fakebin = self.root / "fakebin"
        fakebin.mkdir()
        py = fakebin / "python3"
        # Абсолютный shebang: иначе /usr/bin/env python3 находит сам себя
        # в fakebin/PATH и рекурсивно перезапускается.
        py.write_text(f"#!{sys.executable}\n" + FAKE_PYTHON, encoding="utf-8")
        py.chmod(0o755)
        self.env = {
            "PATH": f"{fakebin}:{os.environ['PATH']}",
            "FAKE_PY_LOG": str(self.log),
            "NVIDIA_API_KEY": KEY,
            "HARNESS2_ENABLED": "1",
            "HARNESS_SUBAGENT_MAX_PARALLEL": "4",
            "TARGET": "free-autonomy-harness/fah-work",
            "BASE_SHA": "a" * 40,
            "HEAD_SHA": "b" * 40,
            "KIND": "pr-fix",
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_step(self, env: dict | None = None) -> subprocess.CompletedProcess:
        merged = dict(os.environ)
        merged.pop("PYTHONPATH", None)
        merged.update(self.env)
        merged.update(env or {})
        return subprocess.run(
            ["bash", "-c", workflow_step("Run agent chain (issue-less)")["run"]],
            cwd=self.root,
            capture_output=True,
            text=True,
            env=merged,
            check=False,
            timeout=30,
        )

    def logged(self) -> list[dict]:
        return [
            json.loads(line)
            for line in self.log.read_text(encoding="utf-8").splitlines()
        ]

    def test_monitor_argv_has_no_key_and_serves_harness2(self) -> None:
        result = self.run_step()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(KEY, result.stdout)
        self.assertNotIn(KEY, result.stderr)
        entries = self.logged()
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["argv"][0], "-")
        self.assertNotIn(KEY, json.dumps(entry["argv"]))
        self.assertEqual(entry["monitor_api_key"], KEY)
        self.assertTrue(entry["program_has_api_key_substitution"])
        argv = entry["argv"]
        workspaces = [
            argv[i + 1] for i, item in enumerate(argv) if item == "--workspace"
        ]
        self.assertEqual(
            workspaces,
            [
                f"{self.root}/workspace",
                f"{self.root}/workspace-harness2-A",
                f"{self.root}/workspace-harness2-B",
                f"{self.root}/workspace-harness2-assembler",
            ],
        )

    def test_harness2_disabled_serves_only_main_workspace(self) -> None:
        result = self.run_step({"HARNESS2_ENABLED": "0"})
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = self.logged()[0]["argv"]
        workspaces = [
            argv[i + 1] for i, item in enumerate(argv) if item == "--workspace"
        ]
        self.assertEqual(workspaces, [f"{self.root}/workspace"])


if __name__ == "__main__":
    unittest.main()
