#!/usr/bin/env python3
"""Tests for harness subagent protocol."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WORK_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from scripts import subagent_monitor  # noqa: E402
from scripts.subagent_monitor import SubagentMonitor, load_chain_models  # noqa: E402
from scripts.subagent_protocol import (  # noqa: E402
    SubagentRequest,
    SubagentResponse,
    invalid_requests,
    quarantine_request,
    validate_request,
    validate_response,
    write_request,
    pending_requests,
    read_request,
    write_response,
    read_response,
    clear_request,
    clear_response,
    SUBAGENT_HELPER_PY,
)


class SubagentProtocolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_request_creation(self) -> None:
        req = SubagentRequest.create("explore", "Find all .tsx files", "Refactoring task")
        self.assertTrue(req.id.startswith("req-"))
        self.assertEqual(req.type, "explore")
        self.assertEqual(req.task, "Find all .tsx files")
        self.assertEqual(req.context, "Refactoring task")
        self.assertIsNone(req.timeout_seconds)

    def test_request_to_json(self) -> None:
        req = SubagentRequest.create("general", "Fix bug", "")
        data = json.loads(req.to_json())
        self.assertEqual(data["type"], "general")
        self.assertEqual(data["task"], "Fix bug")
        self.assertEqual(data["context"], "")
        self.assertIsNone(data["timeout_seconds"])

    def test_response_creation(self) -> None:
        resp = SubagentResponse(id="req-abc123", status="completed", result="Done")
        self.assertEqual(resp.id, "req-abc123")
        self.assertEqual(resp.status, "completed")
        self.assertEqual(resp.result, "Done")
        self.assertIsNone(resp.error)

    def test_response_failed(self) -> None:
        resp = SubagentResponse(id="req-abc123", status="failed", error="Timeout")
        self.assertEqual(resp.status, "failed")
        self.assertEqual(resp.error, "Timeout")

    def test_response_to_json(self) -> None:
        resp = SubagentResponse(id="req-abc123", status="completed", result="OK")
        data = json.loads(resp.to_json())
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["result"], "OK")

    def test_validate_request_valid(self) -> None:
        req = SubagentRequest.create("explore", "task", "context")
        validate_request(json.loads(req.to_json()))

    def test_validate_request_missing_field(self) -> None:
        with self.assertRaises(ValueError) as cm:
            validate_request({"id": "req-1", "type": "explore"})
        self.assertIn("Missing required field: task", str(cm.exception))

    def test_validate_request_invalid_type(self) -> None:
        with self.assertRaises(ValueError) as cm:
            validate_request({"id": "req-1", "type": "invalid", "task": "test"})
        self.assertIn("Invalid type", str(cm.exception))

    def test_validate_request_invalid_timeout(self) -> None:
        with self.assertRaises(ValueError) as cm:
            validate_request({"id": "req-1", "type": "explore", "task": "test", "timeout_seconds": -1})
        self.assertIn("Field 'timeout_seconds' must be positive int", str(cm.exception))

    def test_validate_response_valid(self) -> None:
        resp = SubagentResponse(id="req-1", status="completed", result="OK")
        validate_response(json.loads(resp.to_json()))

    def test_validate_response_missing_field(self) -> None:
        with self.assertRaises(ValueError) as cm:
            validate_response({"id": "req-1"})
        self.assertIn("Missing required field: status", str(cm.exception))

    def test_validate_response_invalid_status(self) -> None:
        with self.assertRaises(ValueError) as cm:
            validate_response({"id": "req-1", "status": "invalid"})
        self.assertIn("Invalid status", str(cm.exception))

    def test_write_read_request(self) -> None:
        req = SubagentRequest.create("explore", "Find files", "Context")
        write_request(self.workspace, req)

        read = read_request(self.workspace)
        self.assertIsNotNone(read)
        self.assertEqual(read.id, req.id)
        self.assertEqual(read.type, req.type)
        self.assertEqual(read.task, req.task)
        self.assertEqual(read.context, req.context)

    def test_read_request_none_when_missing(self) -> None:
        read = read_request(self.workspace)
        self.assertIsNone(read)

    def test_clear_request(self) -> None:
        req = SubagentRequest.create("explore", "Find files", "Context")
        write_request(self.workspace, req)
        clear_request(self.workspace)
        read = read_request(self.workspace)
        self.assertIsNone(read)

    def test_write_read_response(self) -> None:
        resp = SubagentResponse(id="req-1", status="completed", result="Done")
        write_response(self.workspace, resp)

        read = read_response(self.workspace)
        self.assertIsNotNone(read)
        self.assertEqual(read.id, resp.id)
        self.assertEqual(read.status, resp.status)
        self.assertEqual(read.result, resp.result)

    def test_clear_response(self) -> None:
        resp = SubagentResponse(id="req-1", status="completed", result="Done")
        write_response(self.workspace, resp)
        clear_response(self.workspace)
        read = read_response(self.workspace)
        self.assertIsNone(read)

    def test_write_response_redacts_secret_in_error(self) -> None:
        """Секрет-подобный error маскируется в response.json (единая точка redact)."""
        secret = "tok-12345678"
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False):
            resp = SubagentResponse(
                id="req-redact", status="failed",
                error=f"invalid subagent response: NVIDIA_API_KEY={secret}",
            )
            write_response(self.workspace, resp)
        raw = (self.workspace / ".harness-subagents" / "req-redact" / "response.json").read_text(encoding="utf-8")
        self.assertNotIn(secret, raw)
        self.assertIn("***", raw)
        read = read_response(self.workspace)
        self.assertIsNotNone(read)
        self.assertEqual(read.error, "invalid subagent response: NVIDIA_API_KEY=***")

    def test_write_response_error_without_secrets_unchanged(self) -> None:
        """Error без секретов записывается как есть."""
        error = "all subagent routes failed: deadline"
        resp = SubagentResponse(id="req-clean", status="failed", error=error)
        write_response(self.workspace, resp)
        read = read_response(self.workspace)
        self.assertIsNotNone(read)
        self.assertEqual(read.error, error)

    def test_helper_py_present(self) -> None:
        self.assertIn("call_subagent", SUBAGENT_HELPER_PY)
        self.assertIn("HARNESS_WORKSPACE", SUBAGENT_HELPER_PY)
        self.assertIn(".harness-subagents", SUBAGENT_HELPER_PY)
        self.assertIn("response.json", SUBAGENT_HELPER_PY)


class QueueSymlinkContainmentTest(unittest.TestCase):
    """P2 №11: symlink в .harness-subagents не уводит запись/чтение наружу."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.workspace = self.root / "ws"
        self.workspace.mkdir()
        self.outside = self.root / "outside"
        self.outside.mkdir()
        self.queue = self.workspace / ".harness-subagents"
        self.queue.mkdir()

    def _outside_request(self) -> None:
        (self.outside / "request.json").write_text(
            json.dumps({
                "id": "req-evil",
                "type": "general",
                "task": "secret-task-from-outside",
                "route_id": "outside-route",
            }),
            encoding="utf-8",
        )

    def _evil_link(self) -> Path:
        link = self.queue / "req-evil"
        link.symlink_to(self.outside, target_is_directory=True)
        return link

    def test_write_response_does_not_follow_request_dir_symlink(self) -> None:
        self._evil_link()
        response = SubagentResponse(
            id="req-evil", status="completed", result="written", route_id="r1"
        )
        with self.assertRaises(ValueError):
            write_response(self.workspace, response)
        self.assertFalse((self.outside / "response.json").exists())
        self.assertFalse(list(self.outside.iterdir()))

    def test_pending_requests_ignores_external_request_json(self) -> None:
        self._evil_link()
        self._outside_request()
        self.assertEqual(pending_requests(self.workspace), [])
        self.assertIsNone(read_request(self.workspace, "req-evil"))
        self.assertIsNone(read_request(self.workspace))
        self.assertEqual(invalid_requests(self.workspace), [])

    def test_read_response_ignores_external_response_json(self) -> None:
        self._evil_link()
        (self.outside / "response.json").write_text(
            json.dumps({"id": "req-evil", "status": "completed", "result": "secret"}),
            encoding="utf-8",
        )
        self.assertIsNone(read_response(self.workspace, "req-evil"))
        self.assertIsNone(read_response(self.workspace))

    def test_write_request_does_not_follow_symlink(self) -> None:
        self._evil_link()
        request = SubagentRequest.create("general", "task")
        # id фиксируем, чтобы попасть в symlink-каталог req-evil.
        request.id = "req-evil"
        with self.assertRaises(ValueError):
            write_request(self.workspace, request)
        self.assertFalse((self.outside / "request.json").exists())

    def test_request_json_file_symlink_is_not_read_or_written_through(self) -> None:
        folder = self.queue / "req-filelink"
        folder.mkdir()
        victim = self.outside / "victim.json"
        victim.write_text("ORIGINAL", encoding="utf-8")
        (folder / "request.json").symlink_to(victim)
        (folder / "response.json").symlink_to(victim)
        self.assertEqual(pending_requests(self.workspace), [])
        broken = invalid_requests(self.workspace)
        self.assertEqual([entry[0] for entry in broken], ["req-filelink"])
        self.assertIsNone(read_request(self.workspace, "req-filelink"))
        self.assertIsNone(read_response(self.workspace, "req-filelink"))
        write_request(self.workspace, SubagentRequest(
            id="req-filelink", type="general", task="normal",
        ))
        self.assertFalse((folder / "request.json").is_symlink())
        self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL")
        self.assertEqual(read_request(self.workspace, "req-filelink").task, "normal")

    def test_root_queue_symlink_is_not_followed(self) -> None:
        shutil.rmtree(self.queue)
        self.queue.symlink_to(self.outside, target_is_directory=True)
        self._outside_request()
        self.assertEqual(pending_requests(self.workspace), [])
        self.assertEqual(invalid_requests(self.workspace), [])
        self.assertIsNone(read_request(self.workspace))
        self.assertIsNone(read_response(self.workspace))
        with self.assertRaises(ValueError):
            write_response(self.workspace, SubagentResponse(
                id="req-new", status="completed", result="x",
            ))
        with self.assertRaises(ValueError):
            write_request(self.workspace, SubagentRequest.create("general", "t"))
        self.assertFalse((self.outside / "response.json").exists())
        self.assertEqual(
            sorted(p.name for p in self.outside.iterdir()), ["request.json"]
        )

    def test_clear_and_quarantine_do_not_unlink_outside(self) -> None:
        self._evil_link()
        victim = self.outside / "request.json"
        self._outside_request()
        clear_request(self.workspace, "req-evil")
        clear_response(self.workspace, "req-evil")
        self.assertFalse(quarantine_request(self.workspace, "req-evil"))
        self.assertTrue(victim.exists())
        self.assertFalse((self.outside / "request.json.invalid").exists())

    def test_normal_queue_files_still_work(self) -> None:
        request = SubagentRequest.create("explore", "Find files", "ctx")
        write_request(self.workspace, request)
        self.assertEqual([r.id for r in pending_requests(self.workspace)], [request.id])
        self.assertEqual(read_request(self.workspace, request.id).task, "Find files")
        write_response(self.workspace, SubagentResponse(
            id=request.id, status="completed", result="done", route_id="r1",
        ))
        self.assertEqual(read_response(self.workspace, request.id).result, "done")
        clear_request(self.workspace, request.id)
        clear_response(self.workspace, request.id)
        self.assertEqual(pending_requests(self.workspace), [])
        self.assertIsNone(read_response(self.workspace, request.id))

    def test_monitor_run_once_ignores_symlinked_queue_entry(self) -> None:
        self._evil_link()
        self._outside_request()
        monitor = SubagentMonitor(
            workspace=self.workspace, api_key="k" * 12, models=["m/one"],
            stats_file=None,
        )
        with mock.patch.object(monitor, "_call_nvidia") as call:
            self.assertFalse(monitor.run_once())
        call.assert_not_called()
        self.assertFalse((self.outside / "response.json").exists())
        self.assertTrue((self.outside / "request.json").exists())


class SubagentStatsTest(unittest.TestCase):
    def test_default_chain_matches_main_agent_order(self) -> None:
        self.assertEqual(
            load_chain_models(),
            ["nvidia/nemotron-3.5-super-vl-120b-a12b"],
        )

    def test_monitor_uses_same_chain_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            stats = root / "out" / "subagents.json"
            monitor = SubagentMonitor(
                workspace=workspace,
                api_key="x" * 12,
                models=["first", "second"],
                stats_file=stats,
            )
            write_request(workspace, SubagentRequest.create("general", "Continue work"))
            seen: list[str] = []

            def fake_call(prompt, system_prompt, timeout, model=None, usage_cb=None):
                seen.append(str(model))
                if model == "first":
                    raise TimeoutError("stalled")
                return "continued"

            with mock.patch.object(monitor, "_call_nvidia", side_effect=fake_call):
                self.assertTrue(monitor.run_once())
            self.assertEqual(seen, ["first", "first", "first", "second"])
            data = json.loads(stats.read_text())
            self.assertEqual(data["requests"][0]["status"], "completed")
            self.assertEqual(data["requests"][0]["model"], "second")

    def test_long_subagent_uses_route_deadline_not_120_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            monitor = SubagentMonitor(workspace=workspace, api_key="x" * 12)
            request = SubagentRequest.create(
                "general", "Long task", route_id="route-long",
                deadline_epoch=time.time() + 150,
            )
            with mock.patch.object(monitor, "_call_nvidia", return_value="done"):
                response = monitor._execute_subagent(request)
            self.assertEqual(response.status, "completed")
            self.assertEqual(response.route_id, "route-long")

    def test_expired_deadline_does_not_call_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            monitor = SubagentMonitor(workspace=Path(tmp), api_key="x" * 12)
            request = SubagentRequest.create(
                "general", "Expired", deadline_epoch=time.time() - 1,
            )
            with mock.patch.object(monitor, "_call_nvidia") as call:
                response = monitor._execute_subagent(request)
            call.assert_not_called()
            self.assertEqual(response.status, "failed")
            self.assertIn("deadline", response.error)

    def test_pending_queue_preserves_unique_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            first = SubagentRequest.create("explore", "first", route_id="r1")
            second = SubagentRequest.create("review", "second", route_id="r2")
            write_request(workspace, first)
            write_request(workspace, second)
            self.assertEqual({r.id for r in pending_requests(workspace)}, {first.id, second.id})
            write_response(workspace, SubagentResponse(first.id, "completed", result="one", route_id="r1"))
            self.assertEqual(read_response(workspace, first.id).route_id, "r1")
            self.assertIsNone(read_response(workspace, second.id))

    def test_monitor_counts_calls_into_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            stats = root / "out" / "subagents.json"
            monitor = SubagentMonitor(
                workspace=workspace,
                api_key="x" * 12,
                stats_file=stats,
            )
            self.assertEqual(json.loads(stats.read_text())["calls"], 0)
            write_request(workspace, SubagentRequest.create("explore", "Find files"))
            with mock.patch.object(monitor, "_call_nvidia", return_value="found"):
                self.assertTrue(monitor.run_once())
            data = json.loads(stats.read_text())
            self.assertEqual(data["calls"], 1)
            self.assertEqual(data["by_type"], {"explore": 1})
            self.assertEqual(data["requests"][0]["status"], "completed")


class SubagentUsageAccountingTest(unittest.TestCase):
    """Сабагенты пишут usage-файлы: их вызовы/токены видны в cost-отчёте."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.monitor = SubagentMonitor(
            workspace=self.dir,
            api_key="k",
            models=["m/one", "m/two"],
            stats_file=self.dir / "subagents.json",
            usage_dir=self.dir,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_usage_recorded_per_model_with_tokens(self) -> None:
        self.monitor._record_usage("m/one", {"prompt_tokens": 100, "completion_tokens": 20})
        self.monitor._record_usage("m/one", {"prompt_tokens": 1, "completion_tokens": 2})
        self.monitor._record_usage("m/two", None)
        row = json.loads((self.dir / "usage-subagent-m-one.json").read_text(encoding="utf-8"))
        self.assertEqual(row["api_calls"], 2)
        self.assertEqual(row["input_tokens"], 101)
        self.assertEqual(row["output_tokens"], 22)
        self.assertEqual(row["route"], "subagent:m/one")
        # без usage — calls есть, токены 0, а cost_report покажет «н/д»
        other = json.loads((self.dir / "usage-subagent-m-two.json").read_text(encoding="utf-8"))
        self.assertEqual(other["api_calls"], 1)
        self.assertEqual(other["input_tokens"], 0)

    def test_call_passes_usage_to_callback(self) -> None:
        payload = {"content": "ok", "usage": {"prompt_tokens": 5, "completion_tokens": 6}, "ok": True}
        proc = mock.Mock(returncode=0, stdout=json.dumps(payload), stderr="")
        seen = []
        with mock.patch("subagent_monitor.subprocess.run", return_value=proc):
            text = self.monitor._call_nvidia("p", "s", 30, model="m/one", usage_cb=seen.append)
        self.assertEqual(text, "ok")
        self.assertEqual(seen, [{"prompt_tokens": 5, "completion_tokens": 6}])

    def test_call_invalid_response_redacts_api_key(self) -> None:
        """Невалидный ответ: api_key из stdout/stderr не всплывает в ошибке."""
        monitor = SubagentMonitor(
            workspace=self.dir, api_key="nv-secret-token-123456",
            models=["m/one"], stats_file=self.dir / "s.json", usage_dir=self.dir,
        )
        bad = mock.Mock(
            returncode=1,
            stdout="oops NVIDIA_API_KEY=nv-secret-token-123456",
            stderr="traceback",
        )
        with mock.patch("subagent_monitor.subprocess.run", return_value=bad):
            with self.assertRaises(RuntimeError) as ctx:
                monitor._call_nvidia("p", "s", 30, model="m/one")
        message = str(ctx.exception)
        self.assertIn("invalid subagent response", message)
        self.assertNotIn("nv-secret-token-123456", message)
        self.assertIn("***", message)

    def test_call_invalid_response_without_key_unchanged_shape(self) -> None:
        """Без секретов текст ошибки сохраняет тела stdout/stderr как раньше."""
        bad = mock.Mock(returncode=1, stdout="not json at all", stderr="boom")
        with mock.patch("subagent_monitor.subprocess.run", return_value=bad):
            with self.assertRaises(RuntimeError) as ctx:
                self.monitor._call_nvidia("p", "s", 30, model="m/one")
        message = str(ctx.exception)
        self.assertIn("invalid subagent response: not json at all boom", message)


class SubagentMonitorEndpointEnvTest(unittest.TestCase):
    """Монитор: router env добавляется только при base_url, иначе env прежний."""

    def _monitor_env(self, base_url: str = "") -> dict[str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            monitor = SubagentMonitor(
                workspace=Path(tmp), api_key="key-123", models=["m"], base_url=base_url,
            )
            proc = mock.Mock(returncode=0, stdout=json.dumps({"ok": True, "content": "x"}), stderr="")
            with mock.patch("subagent_monitor.subprocess.run", return_value=proc) as run:
                monitor._call_nvidia("p", "s", 30, model="m")
        return run.call_args.kwargs["env"]

    def test_legacy_env_is_exact(self) -> None:
        env = self._monitor_env()
        self.assertEqual(
            set(env),
            {"PATH", "HOME", "NVIDIA_API_KEY", "NVIDIA_SUBAGENT_HTTP_TIMEOUT"},
        )
        self.assertEqual(env["NVIDIA_API_KEY"], "key-123")
        self.assertNotIn("HERMES_BASE_URL", env)
        self.assertNotIn("FREELLMAPI_KEY", env)

    def test_router_env_adds_base_url_and_freellmapi_key(self) -> None:
        env = self._monitor_env("http://127.0.0.1:3001/v1")
        self.assertEqual(env["HERMES_BASE_URL"], "http://127.0.0.1:3001/v1")
        self.assertEqual(env["FREELLMAPI_KEY"], "key-123")
        self.assertEqual(env["NVIDIA_API_KEY"], "key-123")
        self.assertEqual(env["NVIDIA_SUBAGENT_HTTP_TIMEOUT"], "25")

    def test_cli_base_url_defaults_to_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://127.0.0.1:3001/v1"}, clear=False), \
                mock.patch("scripts.subagent_monitor.SubagentMonitor") as cls:
            code = subagent_monitor.main([
                "--workspace", tmp, "--api-key", "k",
                "--chain", str(SCRIPTS / "model_chain.json"),
            ])
        self.assertEqual(code, 0)
        self.assertEqual(cls.call_args.kwargs["base_url"], "http://127.0.0.1:3001/v1")

    def test_cli_base_url_flag_overrides_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"HERMES_BASE_URL": "http://127.0.0.1:3001/v1"}, clear=False), \
                mock.patch("scripts.subagent_monitor.SubagentMonitor") as cls:
            code = subagent_monitor.main([
                "--workspace", tmp, "--api-key", "k",
                "--chain", str(SCRIPTS / "model_chain.json"),
                "--base-url", "http://127.0.0.1:4000/v1",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(cls.call_args.kwargs["base_url"], "http://127.0.0.1:4000/v1")


class SubagentMonitorStderrRedactTest(unittest.TestCase):
    """stderr монитора не печатает сырые секреты (env-ключи/тела ошибок)."""

    SECRET = "topsecret-value-123"

    def _run_with_stderr(self, fn):
        import contextlib
        import io

        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False):
            with contextlib.redirect_stderr(stderr):
                value = fn()
        return value, stderr.getvalue()

    def test_route_failed_stderr_redacts_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            monitor = SubagentMonitor(
                workspace=Path(tmp), api_key="nv-key-abcdef123456",
                models=["m/one"], stats_file=None,
            )
            request = SubagentRequest.create(
                "general", "Task", route_id="r1",
                timeout_seconds=1, deadline_epoch=time.time() + 1,
            )
            with mock.patch.object(monitor, "_call_nvidia") as call, \
                    mock.patch("subagent_monitor.time.sleep", return_value=None):
                call.side_effect = RuntimeError(
                    f"API 400 body: HARNESS_TEST_TOKEN={self.SECRET} boom"
                )
                response, err = self._run_with_stderr(
                    lambda: monitor._execute_subagent(request)
                )
            self.assertEqual(response.status, "failed")
            self.assertIn("route failed, trying next:", err)
            self.assertIn("m/one attempt 1: RuntimeError:", err)
            self.assertIn("boom", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_route_failed_stderr_redacts_api_key_not_in_env(self) -> None:
        api_key = "nvapi-0123456789abcdef-not-in-env"
        with tempfile.TemporaryDirectory() as tmp:
            self.assertNotIn(api_key, os.environ.values())
            monitor = SubagentMonitor(
                workspace=Path(tmp), api_key=api_key,
                models=["m/one"], stats_file=None,
            )
            request = SubagentRequest.create(
                "general", "Task", route_id="r1",
                timeout_seconds=1, deadline_epoch=time.time() + 1,
            )
            with mock.patch.object(monitor, "_call_nvidia") as call, \
                    mock.patch("scripts.subagent_monitor.time.sleep", return_value=None):
                call.side_effect = RuntimeError(f"API 400 body: key={api_key} boom")
                response, err = self._run_with_stderr(
                    lambda: monitor._execute_subagent(request)
                )
            self.assertEqual(response.status, "failed")
            self.assertIn("route failed, trying next:", err)
            self.assertIn("m/one attempt 1: RuntimeError:", err)
            self.assertIn("boom", err)
            self.assertIn("***", err)
            self.assertNotIn(api_key, err)

    def test_cli_workspace_missing_stderr_redacts_secret(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / f"HARNESS_TEST_TOKEN={self.SECRET}" / "ws"
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False), \
                    mock.patch("scripts.subagent_monitor.SubagentMonitor") as cls, \
                    contextlib.redirect_stderr(stderr):
                code = subagent_monitor.main([
                    "--workspace", tmp, "--workspace", str(missing),
                    "--api-key", "k",
                    "--chain", str(SCRIPTS / "model_chain.json"),
                ])
            err = stderr.getvalue()
            self.assertEqual(code, 0)
            cls.return_value.run.assert_called_once()
            self.assertIn("workspace not created yet:", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_cli_chain_load_error_stderr_redacts_secret(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            bad_chain = Path(tmp) / f"HARNESS_TEST_TOKEN={self.SECRET}" / "chain.json"
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False), \
                    mock.patch("scripts.subagent_monitor.SubagentMonitor") as cls, \
                    contextlib.redirect_stderr(stderr):
                code = subagent_monitor.main([
                    "--workspace", tmp, "--api-key", "k",
                    "--chain", str(bad_chain),
                ])
            err = stderr.getvalue()
            self.assertEqual(code, 1)
            cls.assert_not_called()
            self.assertIn("Error: cannot load subagent chain:", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_cli_model_not_in_chain_stderr_redacts_secret(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False), \
                    mock.patch("scripts.subagent_monitor.SubagentMonitor") as cls, \
                    contextlib.redirect_stderr(stderr):
                code = subagent_monitor.main([
                    "--workspace", tmp, "--api-key", "k",
                    "--chain", str(SCRIPTS / "model_chain.json"),
                    "--model", f"HARNESS_TEST_TOKEN={self.SECRET}",
                ])
            err = stderr.getvalue()
            self.assertEqual(code, 1)
            cls.assert_not_called()
            self.assertIn("Error: --model is not in chain:", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_fatal_stderr_redacts_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            import contextlib
            import io

            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False):
                with mock.patch.object(
                    SubagentMonitor, "run",
                    side_effect=RuntimeError(
                        f"API 400 body: HARNESS_TEST_TOKEN={self.SECRET} boom"
                    ),
                ):
                    with contextlib.redirect_stderr(stderr):
                        code = subagent_monitor.main([
                            "--workspace", tmp, "--api-key", "k",
                            "--chain", str(SCRIPTS / "model_chain.json"),
                        ])
            err = stderr.getvalue()
            self.assertEqual(code, 1)
            self.assertIn("[subagent-monitor] Fatal: RuntimeError:", err)
            self.assertIn("boom", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_reject_invalid_stderr_redacts_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            root = workspace / ".harness-subagents" / "req-valid-1"
            root.mkdir(parents=True)
            (root / "request.json").write_text(
                json.dumps({
                    "id": "req-valid-1", "type": "general", "task": "t",
                    "role": f"HARNESS_TEST_TOKEN={self.SECRET}",
                }),
                encoding="utf-8",
            )
            monitor = SubagentMonitor(
                workspace=workspace, api_key="k" * 12, models=["m/one"],
                stats_file=None,
            )
            err = ""
            import contextlib
            import io
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False):
                with contextlib.redirect_stderr(stderr):
                    monitor._reject_invalid(workspace)
            err = stderr.getvalue()
            self.assertIn("Rejected invalid request req-valid-1:", err)
            self.assertIn("Unknown role tag", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_reject_invalid_request_id_with_env_secret_is_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            request_id = "req-abcdefghijklmnop"
            root = workspace / ".harness-subagents" / request_id
            root.mkdir(parents=True)
            (root / "request.json").write_text(
                json.dumps({
                    "id": request_id, "type": "general", "task": "t",
                    "role": "unknown-role",
                }),
                encoding="utf-8",
            )
            monitor = SubagentMonitor(
                workspace=workspace, api_key="k" * 12, models=["m/one"],
                stats_file=None,
            )
            import contextlib
            import io
            stderr = io.StringIO()
            with mock.patch.dict(
                os.environ, {"HARNESS_TEST_TOKEN": "abcdefghijklmnop"}, clear=False
            ):
                with contextlib.redirect_stderr(stderr):
                    monitor._reject_invalid(workspace)
            err = stderr.getvalue()
            self.assertIn("Rejected invalid request req-***:", err)
            self.assertIn("***", err)
            self.assertNotIn("abcdefghijklmnop", err)

    def test_claimed_request_stdout_redacts_request_id_secret(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            monitor = SubagentMonitor(
                workspace=workspace, api_key="k" * 12, models=["m/one"],
                stats_file=None,
            )
            request_id = "req-abcdefghijklmnop"
            request = SubagentRequest.create("general", "t")
            request.id = request_id
            response = SubagentResponse(
                id=request_id, status="completed", route_id="", result="ok"
            )
            out = io.StringIO()
            with mock.patch.dict(
                os.environ, {"HARNESS_TEST_TOKEN": "abcdefghijklmnop"}, clear=False
            ), mock.patch.object(
                monitor, "_execute_subagent", return_value=response
            ), mock.patch(
                "scripts.subagent_monitor.write_response"
            ), mock.patch.object(
                monitor, "_record"
            ), contextlib.redirect_stdout(out):
                monitor._process_claimed(request, workspace)
            text = out.getvalue()
            self.assertIn(
                "[subagent-monitor] Request req-*** (general) completed", text
            )
            self.assertNotIn("abcdefghijklmnop", text)

    def test_reject_invalid_oserror_stderr_redacts_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            bad_id = "req-valid-oserr-1"
            root = workspace / ".harness-subagents" / bad_id
            root.mkdir(parents=True)
            (root / "request.json").write_text(
                json.dumps({
                    "id": bad_id, "type": "general", "task": "t",
                    "role": "HARNESS_TEST_ROLE=unknown",
                }),
                encoding="utf-8",
            )
            monitor = SubagentMonitor(
                workspace=workspace, api_key="k" * 12, models=["m/one"],
                stats_file=None,
            )
            import contextlib
            import io
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False), \
                    mock.patch(
                        "scripts.subagent_monitor.write_response",
                        side_effect=OSError(
                            f"disk full HARNESS_TEST_TOKEN={self.SECRET}"
                        ),
                    ), \
                    contextlib.redirect_stderr(stderr):
                monitor._reject_invalid(workspace)
            err = stderr.getvalue()
            self.assertIn("Cannot write rejection for", err)
            self.assertIn("disk full", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_reject_invalid_quarantine_stderr_redacts_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            bad_id = f"req-HARNESS_TEST_TOKEN={self.SECRET}"
            root = workspace / ".harness-subagents" / bad_id
            root.mkdir(parents=True)
            (root / "request.json").write_text(
                json.dumps({"id": bad_id, "type": "general", "task": "t"}),
                encoding="utf-8",
            )
            monitor = SubagentMonitor(
                workspace=workspace, api_key="k" * 12, models=["m/one"],
                stats_file=None,
            )
            import contextlib
            import io
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False):
                with contextlib.redirect_stderr(stderr):
                    monitor._reject_invalid(workspace)
            err = stderr.getvalue()
            self.assertIn("Cannot reject invalid request", err)
            self.assertIn("quarantined: True", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)

    def test_write_stats_and_usage_oserror_redacts_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            import contextlib
            import io

            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False):
                with mock.patch(
                    "subagent_monitor.os.replace",
                    side_effect=OSError(f"disk full HARNESS_TEST_TOKEN={self.SECRET}"),
                ):
                    with contextlib.redirect_stderr(stderr):
                        monitor = SubagentMonitor(
                            workspace=root, api_key="k" * 12, models=["m/one"],
                            stats_file=root / "subs.json", usage_dir=root,
                        )
                        monitor._record_usage("m/one", None)
            err = stderr.getvalue()
            self.assertIn("cannot write stats:", err)
            self.assertIn("cannot write usage:", err)
            self.assertIn("disk full", err)
            self.assertIn("***", err)
            self.assertNotIn(self.SECRET, err)


class SubagentStatsRedactTest(unittest.TestCase):
    """stats_file (subagents.json) не пишет сырые request_id/route_id с секретом."""

    SECRET = "abcdefghijklmnop"

    def test_stats_redacts_secret_in_request_id_and_route_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stats = root / "out" / "subagents.json"
            monitor = SubagentMonitor(
                workspace=root, api_key="k" * 12, models=["m/one"],
                stats_file=stats,
            )
            request = SubagentRequest.create(
                "general", "t", route_id=f"route-{self.SECRET}",
            )
            request.id = f"req-{self.SECRET}"
            response = SubagentResponse(
                id=request.id, status="completed", route_id=request.route_id,
                result="ok",
            )
            with mock.patch.dict(
                os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False
            ):
                monitor._record(request, response, time.monotonic())
            raw = stats.read_text(encoding="utf-8")
            self.assertNotIn(self.SECRET, raw)
            data = json.loads(raw)
            self.assertEqual(data["requests"][0]["id"], "req-***")
            self.assertEqual(data["requests"][0]["route_id"], "route-***")

    def test_stats_keeps_normal_request_id_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stats = root / "out" / "subagents.json"
            monitor = SubagentMonitor(
                workspace=root, api_key="k" * 12, models=["m/one"],
                stats_file=stats,
            )
            request = SubagentRequest.create("general", "t", route_id="r1")
            request.id = "req-1234567890ab"
            response = SubagentResponse(
                id=request.id, status="completed", route_id="r1", result="ok",
            )
            with mock.patch.dict(
                os.environ, {"HARNESS_TEST_TOKEN": self.SECRET}, clear=False
            ):
                monitor._record(request, response, time.monotonic())
            data = json.loads(stats.read_text(encoding="utf-8"))
            self.assertEqual(data["requests"][0]["id"], "req-1234567890ab")
            self.assertEqual(data["requests"][0]["route_id"], "r1")


class RunAgentShTest(unittest.TestCase):
    """run_agent.sh: router-ветка монитора и fail-fast для относительного chain."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.script = SCRIPTS / "run_agent.sh"
        cls.source = cls.script.read_text(encoding="utf-8")

    def test_source_has_router_monitor_branch(self) -> None:
        self.assertIn("HERMES_SUBAGENT_BASE_URL", self.source)
        self.assertIn("--base-url", self.source)
        self.assertIn("FREELLMAPI_KEY", self.source)
        self.assertIn("host.docker.internal", self.source)
        self.assertIn("127.0.0.1", self.source)
        # --chain остаётся HERMES_CHAIN_FILE.
        self.assertIn('--chain "${HERMES_CHAIN_FILE}"', self.source)

    def _run_with_stub(self, tmp: Path, chain_value: str, *, issue: str = "1", tail: tuple[str, ...] = ()) -> tuple[subprocess.CompletedProcess, str]:
        stub = tmp / "bin" / "python3"
        stub.parent.mkdir(parents=True)
        log = tmp / "python.log"
        stub.write_text(
            "#!/usr/bin/env bash\n"
            "printf '%s\\n' \"$@\" >> \"$PYTHON_STUB_LOG\"\n"
            # Heredoc-детектор вида спеки (python3 -) должен реально выполниться;
            # настоящий интерпретатор -- по абсолютному пути, иначе stub
            # рекурсивно вызывает сам себя.
            f"if [ \"$1\" = \"-\" ]; then exec {sys.executable} \"$@\"; fi\n"
            "exit 0\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
        prompt = tmp / "prompt.txt"
        prompt.write_text("task", encoding="utf-8")
        cwd = tmp / "cwd"
        cwd.mkdir()
        env = dict(os.environ)
        env.update({
            "PATH": f"{stub.parent}:{env.get('PATH', '/usr/bin:/bin')}",
            "PYTHON_STUB_LOG": str(log),
            "HERMES_CHAIN_FILE": chain_value,
            "HERMES_BASE_URL": "",
            "HERMES_SUBAGENT_BASE_URL": "",
            "FREELLMAPI_KEY": "",
            # Без ключа монитор не стартует: проверяем только резолв chain
            # и вызов run_chain, без гонки cleanup'а фонового процесса.
            "NVIDIA_API_KEY": "",
        })
        proc = subprocess.run(
            ["bash", str(self.script), str(tmp), str(tmp / "ws"), str(tmp / "out"),
             str(prompt), "target", issue, "sha", *tail],
            cwd=cwd, env=env, capture_output=True, text=True, timeout=60,
        )
        return proc, log.read_text(encoding="utf-8") if log.exists() else ""

    def test_relative_chain_resolved_from_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc, log = self._run_with_stub(Path(tmp), "scripts/model_chain.json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(str(WORK_ROOT / "scripts" / "model_chain.json"), log)
            self.assertIn("not in CWD", proc.stdout)

    def test_missing_relative_chain_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc, log = self._run_with_stub(Path(tmp), "scripts/does-not-exist.json")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("chain file not found", proc.stderr)
            self.assertEqual(log, "")

    def test_issue_less_invocation_uses_task_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root / "task-spec.json"
            spec.write_text(
                json.dumps({"kind": "pr-fix", "repo": "o/r", "pr": 1}),
                encoding="utf-8",
            )
            proc, log = self._run_with_stub(
                root, str(SCRIPTS / "model_chain.json"), issue="", tail=("", str(spec))
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--task-spec", log)
            self.assertIn(str(spec), log)
            self.assertNotIn("--issue", log)

    def test_issue_and_task_spec_are_mutually_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root / "task-spec.json"
            spec.write_text("{}", encoding="utf-8")
            proc, log = self._run_with_stub(
                root, str(SCRIPTS / "model_chain.json"), issue="5", tail=("", str(spec))
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("mutually exclusive", proc.stderr)
            self.assertEqual(log, "")

    def test_neither_issue_nor_task_spec_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc, log = self._run_with_stub(
                Path(tmp), str(SCRIPTS / "model_chain.json"), issue=""
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("TASK_SPEC", proc.stderr)
            self.assertEqual(log, "")

    def test_review_fix_task_delegates_to_review_fix_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root / "review-fix-task.json"
            spec.write_text(
                json.dumps({"kind": "review-fix-task", "version": 1}),
                encoding="utf-8",
            )
            proc, log = self._run_with_stub(
                root, str(SCRIPTS / "model_chain.json"), issue="", tail=("", str(spec))
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("review_fix_run.py", log)
            self.assertIn("--task", log)
            self.assertIn(str(spec), log)
            self.assertNotIn("run_chain.py", log)


class AgentWorkflowSubagentParallelTest(unittest.TestCase):
    """P3: параллелизм субагентов из vars; issue-интерфейс не ломается лимитом inputs.

    ``subagent_max_parallel`` — единственный dispatch-input, ушедший в vars:
    у workflow_dispatch жёсткий лимит 10 inputs, а слот нужен task_spec. Это
    единственное изменение issue-интерфейса: остальные inputs, их defaults и
    required-флаги зафиксированы ниже, а дефолт значения прежний (4).
    """

    # Issue-путь: все dispatch-inputs, кроме переехавшего в vars
    # subagent_max_parallel. required — issue-путь: target/issue и прочие
    # прежние; issue/issue_repo/base_sha/target_repo опциональны, потому что
    # task-режим берёт их из task-spec (issue-режим проверяет plan).
    ISSUE_PATH_INPUTS = {
        "target": True,
        "issue": False,
        "base_sha": False,
        "issue_repo": False,
        "target_repo": False,
        "verify_json": False,
        "memory_mode": False,
        "key_slot": False,
        "llm": False,
    }
    INPUT_DEFAULTS = {
        "issue": "",
        "issue_repo": "",
        "task_spec": "",
        "verify_json": "[]",
        "memory_mode": "shadow",
        "key_slot": "",
        "llm": "",
        "base_sha": "",
        "target_repo": "",
    }

    @classmethod
    def setUpClass(cls) -> None:
        workflow = (
            Path(__file__).resolve().parents[1] / ".github" / "workflows" / "agent.yml"
        )
        cls.doc = yaml.safe_load(workflow.read_text(encoding="utf-8"))
        cls.on = cls.doc.get("on", cls.doc.get(True))
        cls.steps = cls.doc["jobs"]["agent"]["steps"]

    def test_input_moved_to_vars_keeps_issue_contract_and_limit(self) -> None:
        inputs = self.on["workflow_dispatch"]["inputs"]
        # Жёсткий лимит GitHub и причина переезда: слот занят task_spec.
        self.assertEqual(len(inputs), 10)
        self.assertIn("task_spec", inputs)
        self.assertNotIn("subagent_max_parallel", inputs)
        for name, required in self.ISSUE_PATH_INPUTS.items():
            with self.subTest(input=name):
                self.assertIn(name, inputs)
                self.assertEqual(bool(inputs[name].get("required")), required)
        self.assertEqual(
            {name: spec.get("default") for name, spec in inputs.items() if "default" in spec},
            self.INPUT_DEFAULTS,
        )

    def test_run_step_passes_parallelism_through_env(self) -> None:
        run_step = next(
            step for step in self.steps
            if step.get("name") == "Run Hermes model chain"
        )
        # vars первый источник, литерал '4' — fallback (прежний дефолт input).
        self.assertEqual(
            run_step["env"]["HARNESS_SUBAGENT_MAX_PARALLEL"],
            "${{ vars.HARNESS_SUBAGENT_MAX_PARALLEL || '4' }}",
        )
        # Значение не подставляется в bash напрямую.
        self.assertNotIn("${{ inputs.", run_step["run"])

    def test_invalid_parallelism_still_fails_closed(self) -> None:
        run_step = next(
            step for step in self.steps
            if step.get("name") == "Run Hermes model chain"
        )
        self.assertIn('^[1-9][0-9]*$', run_step["run"])
        self.assertIn("exit 2", run_step["run"])

    def test_no_subagent_off_switches_in_v1(self) -> None:
        keys = set(self.doc["jobs"]["agent"].get("env") or {})
        for step in self.steps:
            keys.update((step.get("env") or {}).keys())
        self.assertEqual(
            {key for key in keys if key.startswith("HARNESS_SUBAGENT_")},
            {"HARNESS_SUBAGENT_MAX_PARALLEL"},
        )


if __name__ == "__main__":
    unittest.main()
