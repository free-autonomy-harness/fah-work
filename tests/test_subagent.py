#!/usr/bin/env python3
"""Tests for harness subagent protocol."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from scripts.subagent_monitor import SubagentMonitor, load_chain_models  # noqa: E402
from scripts.subagent_protocol import (  # noqa: E402
    SubagentRequest,
    SubagentResponse,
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

    def test_helper_py_present(self) -> None:
        self.assertIn("call_subagent", SUBAGENT_HELPER_PY)
        self.assertIn("HARNESS_WORKSPACE", SUBAGENT_HELPER_PY)
        self.assertIn(".harness-subagents", SUBAGENT_HELPER_PY)
        self.assertIn("response.json", SUBAGENT_HELPER_PY)


class SubagentStatsTest(unittest.TestCase):
    def test_default_chain_matches_main_agent_order(self) -> None:
        self.assertEqual(
            load_chain_models(),
            [
                "moonshotai/kimi-k3.1-pro",
                "z-ai/glm-5.3-flash",
                "minimaxai/minimax-m3.1-flash",
                "thinkingmachines/inkling-2-small",
                "mistralai/mistral-large-4-1t-a52b",
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
            ],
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


class SubagentMonitorReviewGapsTest(unittest.TestCase):
    """Пробелы ревью монитора: мусор в usage, битый id папки, гонка last_model."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.workspace = self.dir / "workspace"
        self.workspace.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @unittest.expectedFailure
    def test_record_usage_garbage_tokens_does_not_crash(self) -> None:
        """БАГ: int() от мусорного usage-поля роняет монитор.

        ``_record_usage`` делает int(inp)/int(out) без проверки: строка или
        объект от API (``{"prompt_tokens": "n/a"}``) даёт ValueError внутри
        обработки запроса и теряет уже полученный ответ субагента.
        """
        monitor = SubagentMonitor(
            workspace=self.workspace, api_key="k", models=["m/one"],
            usage_dir=self.dir,
        )
        monitor._record_usage("m/one", {"prompt_tokens": "garbage", "completion_tokens": 5})
        row = json.loads((self.dir / "usage-subagent-m-one.json").read_text(encoding="utf-8"))
        self.assertEqual(row["api_calls"], 1)

    @unittest.expectedFailure
    def test_invalid_queue_folder_id_does_not_crash_monitor(self) -> None:
        """БАГ: папка очереди с невалидным id роняет `_reject_invalid`.

        Монитор берёт имя папки (``req-*/request.json``) как id и пытается
        записать failed-ответ через ``write_response`` → ``_validate_id``
        бросает ValueError, run_once падает и очередь больше не обслуживается.
        """
        folder = self.workspace / ".harness-subagents" / "req-bad_id"
        folder.mkdir(parents=True)
        (folder / "request.json").write_text(
            json.dumps({"id": "bad id", "type": "general", "task": "x"}),
            encoding="utf-8",
        )
        monitor = SubagentMonitor(workspace=self.workspace, api_key="k", models=["m"])
        self.assertFalse(monitor.run_once())

    @unittest.expectedFailure
    def test_parallel_requests_record_their_own_model(self) -> None:
        """БАГ: ``last_model`` — общий mutable-стейт параллельных запросов.

        ``_record`` читает self.last_model уже после того, как другой поток
        мог его перезаписать: в subagents.json запрос A помечается моделью B.
        """
        stats = self.dir / "subagents.json"
        monitor = SubagentMonitor(
            workspace=self.workspace, api_key="k",
            models=["m-a", "m-b"], stats_file=stats,
        )
        request_a = SubagentRequest.create("general", "a")
        request_b = SubagentRequest.create("general", "b")

        def models_for(request):
            return ["m-a"] if request.id == request_a.id else ["m-b"]

        monitor._models_for = models_for  # type: ignore[method-assign]
        monitor._call_nvidia = (  # type: ignore[method-assign]
            lambda prompt, system, timeout, model=None, usage_cb=None: f"ok {model}"
        )
        a_ready = threading.Event()
        b_recorded = threading.Event()
        original_record = SubagentMonitor._record

        def coordinated(monitor_self, request, response, started):
            if request.id == request_a.id:
                a_ready.set()
                if not b_recorded.wait(5):
                    raise AssertionError("request B did not get recorded in time")
            original_record(monitor_self, request, response, started)
            if request.id == request_b.id:
                b_recorded.set()

        threads = [
            threading.Thread(target=monitor._process_claimed, args=(request,))
            for request in (request_a, request_b)
        ]
        with mock.patch.object(SubagentMonitor, "_record", coordinated):
            threads[0].start()
            self.assertTrue(a_ready.wait(5))
            threads[1].start()
            for thread in threads:
                thread.join(5)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        entries = {
            entry["id"]: entry
            for entry in json.loads(stats.read_text(encoding="utf-8"))["requests"]
        }
        self.assertEqual(entries[request_a.id]["model"], "m-a")
        self.assertEqual(entries[request_b.id]["model"], "m-b")


if __name__ == "__main__":
    unittest.main()