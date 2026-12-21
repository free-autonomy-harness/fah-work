"""Таймаут-хардненинг run_chain.py / run_agent.sh (разбор run 50506992702).

Ключевые пути без ограничения по времени: reader.join() после выхода
процесса, docker rm -f без timeout, wait монитора в trap'е и host-side
git/rsync. Тесты держат короткие таймауты, чтобы red-состояние падало
за секунды, а не висело.
"""
from __future__ import annotations

import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RUN_AGENT = SCRIPTS / "run_agent.sh"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402


def reader_join_timeout(value: float) -> contextlib.ExitStack:
    """Патч константы, если она есть: на старом коде join() не ограничен."""
    stack = contextlib.ExitStack()
    if hasattr(run_chain, "READER_JOIN_TIMEOUT_SECONDS"):
        stack.enter_context(mock.patch.object(run_chain, "READER_JOIN_TIMEOUT_SECONDS", value))
    return stack


class RunStreamingJoinTest(unittest.TestCase):
    def test_reader_join_is_bounded_when_child_keeps_pipe_open(self) -> None:
        """Потомок держит stdout: run_streaming обязан вернуться, а не висеть."""
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "grandchild.pid"
            # bash выходит сразу, а фоновый sleep наследует пайпы и держит их
            # открытыми: EOF не наступит, пока он жив.
            cmd = ["bash", "-c", f"sleep 5 & echo $! > {pidfile}; exit 0"]
            started = time.monotonic()
            captured = io.StringIO()
            try:
                with reader_join_timeout(0.5), contextlib.redirect_stdout(captured):
                    proc = run_chain.run_streaming(cmd, timeout=10)
            finally:
                grandchild = int(pidfile.read_text().strip())
                with contextlib.suppress(ProcessLookupError):
                    os.kill(grandchild, signal.SIGKILL)
            elapsed = time.monotonic() - started
            self.assertEqual(proc.returncode, 0)
            # Без фикса join() ждёт sleep 5 → ~5с и assertion падает.
            self.assertLess(elapsed, 3.0)
            # С фиксом диагностика объясняет, почему вернулись раньше EOF.
            if hasattr(run_chain, "READER_JOIN_TIMEOUT_SECONDS"):
                self.assertIn("keeps stdout/stderr open", captured.getvalue())


class RunStreamingDecodingTest(unittest.TestCase):
    """Невалидный UTF-8 в выводе контейнера не должен терять вывод и убивать процесс."""

    @staticmethod
    def run_child(script: str, timeout: int = 10) -> subprocess.CompletedProcess[str]:
        return run_chain.run_streaming([sys.executable, "-c", script], timeout=timeout)

    def test_invalid_utf8_is_replaced_not_dropped(self) -> None:
        script = (
            "import sys\n"
            "sys.stdout.buffer.write(b'begin \\xff mid\\n')\n"
            "sys.stdout.buffer.flush()\n"
            "print('after')\n"
        )
        proc = self.run_child(script)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Без фикса pump умирал на первой строке: stdout пуст целиком.
        self.assertIn("begin", proc.stdout)
        self.assertIn("after", proc.stdout)
        self.assertIn("\ufffd", proc.stdout)

    def test_invalid_utf8_does_not_kill_child_with_broken_pipe(self) -> None:
        """Больше буфера пайпа: без фикса ребёнок умирает на BrokenPipe."""
        script = (
            "import sys\n"
            "sys.stdout.buffer.write(b'\\xff first\\n')\n"
            "sys.stdout.buffer.flush()\n"
            "sys.stdout.write('x' * (256 * 1024) + '\\n')\n"
            "sys.stdout.flush()\n"
            "print('tail')\n"
        )
        proc = self.run_child(script)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("tail", proc.stdout)

    def test_invalid_utf8_on_stderr_is_replaced(self) -> None:
        script = (
            "import sys\n"
            "sys.stderr.buffer.write(b'err \\xfe line\\n')\n"
            "sys.stderr.buffer.flush()\n"
            "sys.exit(2)\n"
        )
        proc = self.run_child(script)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("err", proc.stderr)
        self.assertIn("\ufffd", proc.stderr)


class JoinReadersDeadlineTest(unittest.TestCase):
    """Общий дедлайн на все pump-потоки, а не timeout на каждый."""

    def test_join_readers_uses_one_deadline_for_all(self) -> None:
        gate = threading.Event()
        readers = [
            threading.Thread(target=gate.wait, name=f"reader-{index}", daemon=True)
            for index in range(3)
        ]
        for reader in readers:
            reader.start()
        started = time.monotonic()
        try:
            stalled = run_chain._join_readers(readers, 0.5)
        finally:
            gate.set()
        elapsed = time.monotonic() - started
        self.assertEqual(sorted(stalled), ["reader-0", "reader-1", "reader-2"])
        # Старое поведение: 3 × 0.5 = 1.5s. Общий дедлайн: ~0.5s + запас.
        self.assertLess(elapsed, 0.5 + 0.5)

    def test_join_readers_reports_only_stalled(self) -> None:
        gate = threading.Event()
        finished = threading.Thread(target=lambda: None, name="finished", daemon=True)
        stalled = threading.Thread(target=gate.wait, name="stalled", daemon=True)
        finished.start()
        stalled.start()
        try:
            self.assertEqual(run_chain._join_readers([finished, stalled], 0.2), ["stalled"])
        finally:
            gate.set()

    def test_join_readers_keeps_output_read_before_deadline(self) -> None:
        """Дедлайн не трогает уже прочитанные данные: они остаются в результате."""
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "grandchild.pid"
            cmd = [
                "bash",
                "-c",
                f"echo kept-before-deadline; sleep 5 & echo $! > {pidfile}; exit 0",
            ]
            captured = io.StringIO()
            try:
                with reader_join_timeout(0.3), contextlib.redirect_stdout(captured):
                    proc = run_chain.run_streaming(cmd, timeout=10)
            finally:
                grandchild = int(pidfile.read_text().strip())
                with contextlib.suppress(ProcessLookupError):
                    os.kill(grandchild, signal.SIGKILL)
            self.assertEqual(proc.returncode, 0)
            self.assertIn("kept-before-deadline", proc.stdout)
            self.assertIn("keeps stdout/stderr open", captured.getvalue())


class Harness2ReportTimeoutTest(unittest.TestCase):
    """candidate_report.py не может висеть вечно: timeout, kill, Harness2Error."""

    @staticmethod
    def write_script(root: Path, body: str) -> Path:
        script = root / "report.py"
        script.write_text(body, encoding="utf-8")
        return script

    def test_report_within_timeout_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = self.write_script(root, "print('report-ok')\n")
            with mock.patch.dict(
                os.environ, {run_chain.HARNESS2_REPORT_ENV: str(script)}
            ), mock.patch.object(run_chain, "HARNESS2_REPORT_TIMEOUT_SECONDS", 5, create=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = run_chain.run_harness2_report(root / "run", root / "out")
        self.assertEqual(result["exit"], 0)
        self.assertEqual(result["script"], str(script))

    def test_failing_report_raises_with_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = self.write_script(
                root, "import sys\nsys.stderr.write('report boom')\nsys.exit(3)\n"
            )
            with mock.patch.dict(
                os.environ, {run_chain.HARNESS2_REPORT_ENV: str(script)}
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(run_chain.Harness2Error) as caught:
                    run_chain.run_harness2_report(root / "run", root / "out")
        self.assertIn("exit 3", str(caught.exception))
        self.assertIn("report boom", str(caught.exception))

    def test_hung_report_is_bounded_and_child_is_killed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pidfile = root / "report.pid"
            script = self.write_script(
                root,
                "import os, time\n"
                f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
                "time.sleep(8)\n",
            )
            errors: list[BaseException] = []

            def call() -> None:
                try:
                    run_chain.run_harness2_report(root / "run", root / "out")
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            with mock.patch.dict(
                os.environ, {run_chain.HARNESS2_REPORT_ENV: str(script)}
            ), mock.patch.object(run_chain, "HARNESS2_REPORT_TIMEOUT_SECONDS", 1, create=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                worker = threading.Thread(target=call, daemon=True)
                started = time.monotonic()
                worker.start()
                # Без таймаута вызов висит на sleep 8: join по 6s не дождётся.
                worker.join(timeout=6)
                elapsed = time.monotonic() - started
            self.assertFalse(worker.is_alive(), f"report не ограничен по времени ({elapsed:.1f}s)")
            self.assertLess(elapsed, 1 + 3)
            self.assertTrue(errors, "timeout не превратился в Harness2Error")
            self.assertIsInstance(errors[0], run_chain.Harness2Error)
            self.assertIn("timed out after 1s", str(errors[0]))
            pid = int(pidfile.read_text())
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                os.kill(pid, signal.SIGKILL)
                self.fail("report child still alive after the timeout")


class KillContainerTimeoutTest(unittest.TestCase):
    def test_kill_container_passes_timeout(self) -> None:
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="c1\n", stderr="")
        expected = getattr(run_chain, "CONTAINER_REMOVE_TIMEOUT_SECONDS", 60)
        with mock.patch.object(run_chain.subprocess, "run", return_value=completed) as runner:
            self.assertTrue(run_chain.kill_container("c1"))
        self.assertEqual(runner.call_args.kwargs.get("timeout"), expected)

    def test_kill_container_timeout_does_not_raise(self) -> None:
        """Зависший docker daemon: лог и False, а не исключение в heartbeat."""
        captured = io.StringIO()
        with mock.patch.object(
            run_chain.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["docker", "rm", "-f", "c1"], timeout=60),
        ), contextlib.redirect_stdout(captured):
            self.assertFalse(run_chain.kill_container("c1"))
        self.assertIn("continuing without it", captured.getvalue())

    def test_kill_container_without_name_is_noop(self) -> None:
        with mock.patch.object(run_chain.subprocess, "run") as runner:
            self.assertFalse(run_chain.kill_container(""))
        runner.assert_not_called()


class RunRouteTimeoutRemovalTest(unittest.TestCase):
    def test_timeout_path_removes_container_with_timeout(self) -> None:
        """Timeout-handler маршрута не может висеть на docker rm -f."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            route = {"name": "r", "provider": "nvidia", "model": "m", "key_env": "NVIDIA_API_KEY"}
            calls: list[tuple[list[str], dict]] = []

            def fake_run(cmd, **kwargs):
                calls.append((cmd, kwargs))
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="c\n", stderr="")

            def raise_timeout(cmd, **kwargs):
                raise subprocess.TimeoutExpired(cmd, 10, output="", stderr="")

            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                    mock.patch.object(run_chain, "reset_workspace"), \
                    mock.patch.object(run_chain.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(run_chain, "run_streaming", side_effect=raise_timeout):
                attempt = run_chain.run_route(
                    route,
                    prompt="p",
                    base=root / "base",
                    workspace=root / "ws",
                    out_dir=out,
                    timeout=10,
                    image="img",
                )
            self.assertIsNone(attempt["exit"])
            self.assertIn("timeout after 10s", attempt["error"])
            rm_calls = [(cmd, kwargs) for cmd, kwargs in calls if cmd[:2] == ["docker", "rm"]]
            self.assertTrue(rm_calls, "docker rm -f не вызван на пути таймаута")
            expected = getattr(run_chain, "CONTAINER_REMOVE_TIMEOUT_SECONDS", 60)
            self.assertEqual(rm_calls[0][1].get("timeout"), expected)


class HostCommandTimeoutTest(unittest.TestCase):
    def test_run_host_timeout_is_chain_error(self) -> None:
        with mock.patch.object(
            run_chain.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["git", "status"], timeout=600),
        ):
            with self.assertRaises(run_chain.ChainError) as caught:
                run_chain.run_host(["git", "status"], what="git status")
        self.assertIn("git status timed out after 600s", str(caught.exception))

    def test_reset_workspace_rsync_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            with mock.patch.object(run_chain.subprocess, "run", return_value=completed) as runner:
                run_chain.reset_workspace(base, Path(tmp) / "ws")
        self.assertEqual(
            runner.call_args.kwargs.get("timeout"),
            getattr(run_chain, "HOST_CMD_TIMEOUT_SECONDS", 600),
        )


class RunAgentCleanupTest(unittest.TestCase):
    """trap cleanup в run_agent.sh не должен ждать монитор без ограничения."""

    @staticmethod
    def cleanup_source() -> str:
        text = RUN_AGENT.read_text(encoding="utf-8")
        return text[text.index("# Cleanup function"):text.index("trap cleanup")]

    def run_cleanup(self, setup: str, overrides: str = "") -> subprocess.CompletedProcess[str]:
        script = "\n".join(
            ["set -u", self.cleanup_source(), overrides, setup, "cleanup", "echo CLEANUP_DONE"]
        )
        return subprocess.run(
            ["bash", "-c", script], text=True, capture_output=True, timeout=60
        )

    def test_cleanup_reaps_exited_monitor(self) -> None:
        result = self.run_cleanup("sleep 0.05 & MONITOR_PID=$!")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CLEANUP_DONE", result.stdout)

    def test_cleanup_does_not_wait_for_stuck_monitor(self) -> None:
        """Монитор не умирает: wait не вызывается, teardown продолжается."""
        overrides = "\n".join(
            [
                "sleep() { :; }",
                "kill() { return 0; }",
                "wait() { echo WAIT_CALLED; }",
            ]
        )
        result = self.run_cleanup("MONITOR_PID=$$", overrides)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CLEANUP_DONE", result.stdout)
        self.assertNotIn("WAIT_CALLED", result.stdout)
        self.assertIn("not waiting", result.stdout)


if __name__ == "__main__":
    unittest.main()
