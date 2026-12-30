#!/usr/bin/env python3
"""work-audit8: bounded JSON parsing in run_chain.py.

A hostile container/out_dir JSON (deep nesting, 1e400/Infinity/NaN, >4300-digit
int) must not crash run_chain: before the fix json.loads raised RecursionError /
OverflowError / ValueError not covered by callers, escaping through main()'s
fallback (no meta.json, traceback) and breaking route/usage/stats readers.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402

DEEP_ARRAY = "[" * 100_000 + "]" * 100_000
DEEP_OBJECT = '{"a":' * 100_000 + "1" + "}" * 100_000
HUGE_INT = '{"api_calls": 1' + "0" * 5000 + "}"
INFINITY = '{"calls": 1e400}'
NAN = '{"calls": NaN}'


class LoadsJsonTest(unittest.TestCase):
    def test_valid_json_still_loads(self) -> None:
        self.assertEqual(run_chain._loads_json('{"a": [1, 2.5, "x"]}'), {"a": [1, 2.5, "x"]})

    def test_deep_nesting_is_value_error_not_recursion(self) -> None:
        for text in (DEEP_ARRAY, DEEP_OBJECT):
            with self.subTest(prefix=text[:8]):
                with self.assertRaises(ValueError):
                    run_chain._loads_json(text)

    def test_non_finite_and_huge_numbers_are_value_error(self) -> None:
        for text in (INFINITY, NAN, '{"x": Infinity}', HUGE_INT):
            with self.subTest(text=text[:20]):
                with self.assertRaises(ValueError):
                    run_chain._loads_json(text)

    def test_json_in_string_braces_does_not_count_as_depth(self) -> None:
        text = '{"s": "' + "[" * 500 + '"}'
        self.assertEqual(run_chain._loads_json(text)["s"], "[" * 500)


class ReadersBoundedTest(unittest.TestCase):
    def test_load_subagent_stats_handles_hostile_json(self) -> None:
        for text in (DEEP_ARRAY, INFINITY, NAN, '{"calls": 1e400}', '{"failed": 1e400}'):
            with self.subTest(text=text[:20]), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "subagents.json").write_text(text, encoding="utf-8")
                stats = run_chain.load_subagent_stats(out)
                self.assertEqual(stats["calls"], 0)
                self.assertEqual(stats["failed"], 0)

    def test_orchestrator_entries_handles_hostile_json(self) -> None:
        for text in (DEEP_ARRAY, HUGE_INT, '{"x": 1e400}'):
            with self.subTest(text=text[:20]), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "orchestrator.json").write_text(text, encoding="utf-8")
                self.assertEqual(run_chain.orchestrator_entries(out), [])

    def test_read_route_usage_handles_hostile_json(self) -> None:
        for text in (DEEP_ARRAY, HUGE_INT, '{"api_calls": 1e400}'):
            with self.subTest(text=text[:20]), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "usage-r.json").write_text(text, encoding="utf-8")
                self.assertEqual(run_chain.read_route_usage(out, "r"), {})

    def test_parse_stream_json_skips_hostile_lines(self) -> None:
        stdout = "\n".join([
            DEEP_OBJECT,
            HUGE_INT,
            '{"type": "system", "subtype": "init", "model": "m"}',
        ])
        events = run_chain.parse_stream_json(stdout)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "system")

    def test_transcript_supported_and_harness2_usage_handle_hostile_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "usage-r.json").write_text(INFINITY, encoding="utf-8")
            self.assertEqual(run_chain._harness2_usage(out, "r"), {})
            marker = run_chain.transcript_marker("img", out)
            marker.write_text(NAN, encoding="utf-8")
            self.assertTrue(run_chain.transcript_supported("img", out))

    def test_transcript_supported_non_dict_marker_uses_default(self) -> None:
        for text in ("[1]", '"x"', "123", "null"):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                marker = run_chain.transcript_marker("img", out)
                marker.write_text(text, encoding="utf-8")
                self.assertTrue(run_chain.transcript_supported("img", out))

    def test_transcript_supported_dict_and_broken_markers_unchanged(self) -> None:
        cases = [
            ('{"supported": false}', False),
            ('{"supported": true}', True),
            ("{broken", True),
        ]
        for text, expected in cases:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                marker = run_chain.transcript_marker("img", out)
                marker.write_text(text, encoding="utf-8")
                self.assertEqual(run_chain.transcript_supported("img", out), expected)

    def test_parse_verify_json_rejects_hostile_json_as_chain_error(self) -> None:
        for text in (DEEP_ARRAY, HUGE_INT, INFINITY):
            with self.subTest(text=text[:20]):
                with self.assertRaises(run_chain.ChainError):
                    run_chain.parse_verify_json(text)


class MainFallbackTest(unittest.TestCase):
    """main() must always write meta.json, no traceback, even with hostile out."""

    def _run_main(self, subagents_text: str) -> tuple[subprocess.CompletedProcess[str], Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        out = tmp / "out"
        out.mkdir()
        base = tmp / "base"
        base.mkdir()
        subprocess.run(["git", "init", "-q", str(base)], check=True)
        (base / "a.txt").write_text("x", encoding="utf-8")
        subprocess.run(["git", "-C", str(base), "add", "-A"], check=True)
        subprocess.run(
            ["git", "-C", str(base), "-c", "user.name=a", "-c", "user.email=a@a", "commit", "-qm", "i"],
            check=True,
        )
        prompt = tmp / "p.md"
        prompt.write_text("task", encoding="utf-8")
        (out / "subagents.json").write_text(subagents_text, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable, str(SCRIPTS / "run_chain.py"),
                "--base", str(base), "--workspace", str(tmp / "ws"), "--out", str(out),
                "--prompt", str(prompt), "--target", "t", "--issue", "1",
                "--base-sha", "abc", "--verify-json", "bad",
                "--chain", str(SCRIPTS / "model_chain.json"),
            ],
            capture_output=True, text=True,
            env={**os.environ, "NVIDIA_API_KEY": "x"},
            timeout=60,
        )
        return proc, out

    def test_main_writes_meta_and_no_traceback_with_infinite_stats(self) -> None:
        proc, out = self._run_main('{"calls": 1e400}')
        # Old code: OverflowError escaped main(), meta.json missing.
        self.assertNotIn("Traceback", proc.stderr)
        self.assertTrue((out / "meta.json").exists(), proc.stderr[-500:])
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "failed")

    def test_main_writes_meta_and_no_traceback_with_deep_stats(self) -> None:
        proc, out = self._run_main(DEEP_ARRAY)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertTrue((out / "meta.json").exists(), proc.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
