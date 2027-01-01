"""Focused tests for work audit14: bounded O_NOFOLLOW regular-file reads and JSON bounds."""
from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import (  # noqa: E402
    json_bounds,
    model_chains,
    notify,
    publish_smoke,
    review_fix_run,
    review_fix_spec,
    smoke_model,
    subagent_monitor,
    subagent_protocol,
    task_spec,
)


class Audit14BoundedIOTests(unittest.TestCase):
    def test_read_regular_bytes_rejects_symlink_fifo_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "real.json"
            target.write_text('{"ok": true}', encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(target)
            with self.assertRaises(OSError):
                json_bounds.read_regular_bytes(link, 1024)

            fifo = root / "pipe.json"
            os.mkfifo(fifo)
            with self.assertRaises(OSError) as ctx:
                json_bounds.read_regular_bytes(fifo, 1024)
            self.assertEqual(ctx.exception.errno, errno.EINVAL)

            big = root / "big.json"
            big.write_bytes(b"x" * 100)
            with self.assertRaises(OSError) as big_ctx:
                json_bounds.read_regular_bytes(big, 50)
            self.assertEqual(big_ctx.exception.errno, errno.EFBIG)

    def test_model_chains_rejects_symlink_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "model_chain.json"
            real.write_text("[]", encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            with self.assertRaises(OSError):
                model_chains.load_chain(link)

            big = root / "big.json"
            big.write_bytes(b"[" + b" " * (model_chains.CHAIN_FILE_MAX_CHARS + 10) + b"]")
            with self.assertRaises(OSError):
                model_chains.load_chain(big)

    def test_publish_smoke_gate_rejects_symlink_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real.json"
            real.write_text('{"exit": 0}', encoding="utf-8")
            results = root / "results"
            results.mkdir()
            (results / "result-r1.json").symlink_to(real)
            with mock.patch.object(publish_smoke, "route_names", return_value=["r1"]):
                with mock.patch.dict(
                    os.environ,
                    {"GH_TOKEN": "ghp_test", "GITHUB_REPOSITORY": "owner/repo"},
                    clear=False,
                ):
                    rc = publish_smoke.main(["--results-dir", str(results)])
            self.assertEqual(rc, 1)

            (results / "result-r1.json").unlink()
            (results / "result-r1.json").write_bytes(
                b'{"exit": 0, "pad": "' + b"a" * (publish_smoke.RESULT_FILE_LIMIT + 10) + b'"}'
            )
            with mock.patch.object(publish_smoke, "route_names", return_value=["r1"]):
                with mock.patch.dict(
                    os.environ,
                    {"GH_TOKEN": "ghp_test", "GITHUB_REPOSITORY": "owner/repo"},
                    clear=False,
                ):
                    rc = publish_smoke.main(["--results-dir", str(results)])
            self.assertEqual(rc, 1)

    def test_smoke_model_chain_rejects_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "chain.json"
            real.write_text('[{"name": "r1", "model": "m1", "provider": "nvidia"}]', encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            rc = smoke_model.main(["--route", "r1", "--chain", str(link)])
            self.assertEqual(rc, 1)

    def test_task_spec_rejects_symlink_and_oversize_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real.json"
            real.write_text('{"default_branch": "main"}', encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            with self.assertRaises(task_spec.TaskSpecError):
                task_spec._load_json_object(link, "repository payload")
            with self.assertRaises(task_spec.TaskSpecError):
                task_spec.load_spec_file(link)

            big = root / "big.json"
            big.write_bytes(b"{" + b" " * (task_spec.MAX_SPEC_BYTES + 10) + b"}")
            with self.assertRaises(task_spec.TaskSpecError):
                task_spec._load_json_object(big, "repository payload")

    def test_review_fix_spec_rejects_symlink_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real.json"
            real.write_text("{}", encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            with self.assertRaises(OSError):
                review_fix_spec.load_spec(link)

            big = root / "big.json"
            big.write_bytes(b"{" + b" " * (review_fix_spec.MAX_SPEC_BYTES + 10) + b"}")
            with self.assertRaises(review_fix_spec.ReviewFixSpecError):
                review_fix_spec.load_spec(big)

    def test_review_fix_run_rejects_symlink_task_and_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real.json"
            real.write_text("[]", encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            with self.assertRaises(review_fix_run.ReviewFixRunError):
                review_fix_run.load_task(link)
            with self.assertRaises(review_fix_run.ReviewFixRunError):
                review_fix_run.load_chain(link)

    def test_subagent_protocol_from_json_rejects_non_object(self) -> None:
        with self.assertRaises(ValueError):
            subagent_protocol.SubagentResponse.from_json("[]")
        with self.assertRaises(ValueError):
            subagent_protocol.SubagentResponse.from_json("123")

    def test_subagent_monitor_load_chain_rejects_symlink_and_deep_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "chain.json"
            real.write_text("[]", encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            with self.assertRaises(OSError):
                subagent_monitor._load_chain(link)

            deep = root / "deep.json"
            deep.write_text("[" * 150 + "]" * 150, encoding="utf-8")
            with self.assertRaises(ValueError):
                subagent_monitor._load_chain(deep)

    def test_subagent_monitor_catches_value_error_from_once_stdout(self) -> None:
        huge_int_json = '{"ok": true, "x": ' + ("9" * 5000) + "}"
        fake_proc = subprocess.CompletedProcess(
            args=["python3"], returncode=0, stdout=huge_int_json + "\n", stderr=""
        )
        with tempfile.TemporaryDirectory() as tmp:
            mon = subagent_monitor.SubagentMonitor(
                workspace=Path(tmp),
                api_key="nvapi-test",
                models=["m1"],
                routes={"r1": "m1"},
                route_specs={"m1": {"name": "r1", "model": "m1", "provider": "nvidia"}},
            )
            with mock.patch.object(subagent_monitor.subprocess, "run", return_value=fake_proc):
                with self.assertRaises(RuntimeError) as ctx:
                    mon._call_nvidia("hi", "sys", timeout=5)
        self.assertIn("invalid subagent response", str(ctx.exception))

    def test_notify_main_rejects_symlink_event_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "event.json"
            real.write_text(json.dumps({"workflow_run": {"id": 1}}), encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            with mock.patch.dict(os.environ, {"GITHUB_EVENT_PATH": str(link)}, clear=False):
                rc = notify._main()
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
