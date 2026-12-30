#!/usr/bin/env python3
"""work-audit8b: subagent queue JSON reads are bounded (P3).

The workspace is writable by the untrusted agent container; a request.json or
response.json of hundreds of MB used to be read fully into memory by the host
monitor/protocol on every poll.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import subagent_protocol as protocol  # noqa: E402
from scripts.subagent_protocol import (  # noqa: E402
    QUEUE_JSON_MAX_BYTES,
    SubagentRequest,
    SubagentResponse,
    clear_request,
    invalid_requests,
    pending_requests,
    read_request,
    read_response,
    write_request,
    write_response,
)


class QueueJsonBoundsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _folder(self, request_id: str) -> Path:
        folder = self.workspace / ".harness-subagents" / request_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _oversized_request(self, request_id: str) -> None:
        folder = self._folder(request_id)
        head = b'{"id":"' + request_id.encode() + b'","type":"general","task":"'
        tail = b'"}'
        size = QUEUE_JSON_MAX_BYTES + 1024
        with (folder / "request.json").open("wb") as fh:
            fh.write(head)
            fh.write(b"a" * (size - len(head) - len(tail)))
            fh.write(tail)

    def test_oversized_request_json_is_not_loaded(self) -> None:
        request_id = "req-oversized1"
        self._oversized_request(request_id)
        self.assertEqual(read_request(self.workspace, request_id), None)
        self.assertEqual(pending_requests(self.workspace), [])
        broken = invalid_requests(self.workspace)
        self.assertEqual([item[0] for item in broken], [request_id])
        self.assertIn("exceeds", broken[0][2])
        # Файл не удалён и не перезаписан: просто пропущен до карантина/чистки.
        self.assertTrue(
            (self.workspace / ".harness-subagents" / request_id / "request.json").is_file()
        )

    def test_oversized_response_json_is_ignored(self) -> None:
        request = SubagentRequest.create("general", "t")
        write_request(self.workspace, request)
        clear_request(self.workspace, request.id)
        folder = self._folder(request.id)
        folder.joinpath("response.json").write_bytes(
            b'{"id":"' + request.id.encode() + b'","status":"completed","result":"'
            + b"a" * (QUEUE_JSON_MAX_BYTES + 1024)
            + b'"}'
        )
        self.assertEqual(read_response(self.workspace, request.id), None)
        self.assertEqual(read_response(self.workspace), None)

    def test_normal_and_large_within_limit_roundtrip(self) -> None:
        request = SubagentRequest.create("general", "x" * 200_000)
        write_request(self.workspace, request)
        loaded = pending_requests(self.workspace)
        self.assertEqual([r.id for r in loaded], [request.id])
        self.assertEqual(len(loaded[0].task), 200_000)
        write_response(
            self.workspace,
            SubagentResponse(
                id=request.id, status="completed", result="y" * 300_000
            ),
        )
        response = read_response(self.workspace, request.id)
        self.assertIsNotNone(response)
        assert response is not None
        self.assertEqual(len(response.result), 300_000)
        self.assertEqual(invalid_requests(self.workspace), [])
        self.assertEqual(json.loads(request.to_json())["id"], request.id)

    def test_helper_cap_is_sane(self) -> None:
        self.assertGreaterEqual(QUEUE_JSON_MAX_BYTES, 1024 * 1024)
        self.assertEqual(protocol.QUEUE_JSON_MAX_BYTES, QUEUE_JSON_MAX_BYTES)


if __name__ == "__main__":
    unittest.main()
