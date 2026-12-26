"""Аудит №1 P2: ключ монитора не должен попадать в argv run_agent.sh.

``scripts/run_agent.sh`` раньше стартовал subagent_monitor с
``--api-key "${MONITOR_API_KEY}"`` в argv: ключ NVIDIA/FREELLMAPI был виден
любому локальному процессу в /proc/<pid>/cmdline весь poll-цикл. Теперь ключ
уходит через environment процесса монитора (MONITOR_API_KEY), а в argv
попадает только внутри интерпретатора (python-обёртка на heredoc-stdin).

Аргумент --api-key остаётся required в argparse монитора: зона
scripts/subagent_monitor.py не трогается, обёртка подставляет его в
sys.argv уже внутри процесса.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RUN_AGENT = SCRIPTS / "run_agent.sh"
SECRET = "nvapi-argv-key-test-secret-0001"


class RunAgentMonitorArgvTest(unittest.TestCase):
    """run_agent.sh: ключ монитора через env процесса, не через argv."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = RUN_AGENT.read_text(encoding="utf-8")

    def test_source_has_no_api_key_flag_in_monitor_argv(self) -> None:
        # Регрессия argv-утечки: буквального "--api-key" в вызове монитора
        # быть не должно, env-префикс с ключом -- быть должен.
        self.assertNotIn('--api-key "${MONITOR_API_KEY}"', self.source)
        self.assertNotRegex(
            self.source, r"--api-key[ \\]+\$\{MONITOR_API_KEY\}"
        )
        self.assertIn('MONITOR_API_KEY="${MONITOR_API_KEY}" python3 -', self.source)

    def _run_with_stub(self, tmp: Path) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
        """Запустить run_agent.sh с stub-питоном и дождаться старта монитора.

        Stub python3: heredoc-вызовы ($1 = "-") исполняет настоящим
        интерпретатором (иначе обёртка монитора рекурсивно вызовет саму
        себя), остальные вызовы (run_chain и пр.) логирует и завершает.
        """
        stub = tmp / "bin" / "python3"
        stub.parent.mkdir(parents=True)
        stub_log = tmp / "stub.log"
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'if [ "$1" = "-" ]; then exec '
            f"{sys.executable} "
            '"$@"; fi\n'
            'printf \'%s\\0\' "$@" >> "$STUB_LOG"\n'
            "# run_chain-stub: держим run_agent.sh живым, пока тест читает\n"
            "# /proc/<monitor>/cmdline; TERM от trap'а его досылает.\n"
            'if [ "$1" != "-" ]; then sleep 6; fi\n'
            "exit 0\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
        (tmp / "ws").mkdir()
        (tmp / "out").mkdir()
        (tmp / "cwd").mkdir()
        prompt = tmp / "prompt.txt"
        prompt.write_text("task", encoding="utf-8")
        run_log = tmp / "run.log"
        env = dict(os.environ)
        env.update({
            "PATH": f"{stub.parent}:{env.get('PATH', '/usr/bin:/bin')}",
            "STUB_LOG": str(stub_log),
            "HERMES_BASE_URL": "",
            "HERMES_SUBAGENT_BASE_URL": "",
            "FREELLMAPI_KEY": "",
            "NVIDIA_API_KEY": SECRET,
        })
        proc = subprocess.Popen(
            ["bash", str(RUN_AGENT), str(tmp), str(tmp / "ws"), str(tmp / "out"),
             str(prompt), "target", "1", "deadbeef"],
            cwd=tmp / "cwd", env=env,
            stdout=run_log.open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
        )
        # Ждём строку с PID фонового монитора и живой /proc/<pid> (до 10с).
        deadline = time.time() + 10.0
        monitor_pid = ""
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            text = run_log.read_text(encoding="utf-8") if run_log.exists() else ""
            if "Subagent monitor started (PID: " in text:
                marker = text.split("Subagent monitor started (PID: ", 1)[1]
                digits = "".join(ch for ch in marker if ch.isdigit())
                if digits:
                    candidate = digits.split("\n")[0][:9]
                    if Path(f"/proc/{candidate}/cmdline").exists():
                        monitor_pid = candidate
                        break
            time.sleep(0.05)
        return proc, run_log, Path(f"/proc/{monitor_pid}") if monitor_pid else Path("/proc/0")

    @unittest.skipIf(not os.path.exists("/proc/self/cmdline"), "requires /proc")
    def test_monitor_cmdline_has_no_secret_and_environ_has_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc, run_log, monitor_dir = self._run_with_stub(root)
            try:
                self.assertTrue(
                    (monitor_dir / "cmdline").exists(),
                    f"monitor did not start; log:\n{run_log.read_text(encoding='utf-8')}",
                )
                cmdline = (monitor_dir / "cmdline").read_bytes().split(b"\0")
                argv = [item.decode("utf-8", "replace") for item in cmdline if item]
                self.assertFalse(
                    [item for item in argv if SECRET in item],
                    f"secret leaked into monitor argv: {argv}",
                )
                self.assertFalse(
                    [item for item in argv if item == "--api-key"],
                    f"--api-key flag must not be in monitor argv: {argv}",
                )
                environ = (monitor_dir / "environ").read_bytes().split(b"\0")
                env_entries = [item.decode("utf-8", "replace") for item in environ if item]
                self.assertIn(
                    f"MONITOR_API_KEY={SECRET}",
                    env_entries,
                    "monitor must receive the key via MONITOR_API_KEY environment",
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def test_monitor_shutdown_is_bounded(self) -> None:
        # trap-cleanup логика не менялась: после фикса монитор всё ещё гасится
        # по TERM из cleanup (проверка на исходном тексте, зона trap не тронута).
        self.assertIn('kill -TERM "${MONITOR_PID}"', self.source)
        self.assertIn("trap cleanup EXIT INT TERM", self.source)


if __name__ == "__main__":
    unittest.main()
