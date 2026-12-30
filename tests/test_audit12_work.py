#!/usr/bin/env python3
"""work audit12: JSON/overflow bounds, symlink writes and URL validation.

- ``scripts/test_user_scheme.py``: huge-int/NaN literals and deep JSON in the
  assembler verdict escaped as raw ``ValueError``/``RecursionError`` out of
  ``run_scheme`` (CLI traceback instead of fail-closed report); YAML int
  10**400 config values raised raw ``OverflowError`` instead of
  ``SchemeError``; deep manifest/trace JSON escaped ``summarize_session``.
- ``scripts/test_user_task.py``: ``write_issue_task`` wrote ``task.txt`` /
  ``issue.json`` via ``Path.write_text`` following planted symlinks in out/.
- ``scripts/live_url_prefix.py``: malformed IPv6 URL crashed CLI with raw
  ``ValueError`` instead of usage error rc=2.
- ``scripts/preflight_once.py`` / ``scripts/subagent_once.py``:
  ``_same_origin`` raised ``ValueError`` on a redirect ``Location`` with an
  out-of-range port instead of fail-closed False.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for entry in (str(ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import live_url_prefix as lup  # noqa: E402
import preflight_once  # noqa: E402
import subagent_once  # noqa: E402
import test_user_scheme as tus  # noqa: E402
import test_user_task as tut  # noqa: E402


def _section(**overrides) -> dict:
    section = {
        "enabled": True,
        "parallel": True,
        "candidate_timeout_seconds": 30,
        "assembler_timeout_seconds": 30,
        "candidates": [
            {
                "name": "A",
                "strategy": "explore",
                "knows_task": False,
                "max_steps": 4,
                "model_route": "x",
            },
            {
                "name": "B",
                "strategy": "goal",
                "knows_task": True,
                "max_steps": 4,
                "model_route": "x",
            },
        ],
        "assembler": {
            "strategy": "verify",
            "knows_task": True,
            "max_steps": 4,
            "model_route": "x",
        },
        "confirmation": {"min_evidence_steps": 1},
    }
    section.update(overrides)
    return section


class SchemeVerdictJsonBoundsTest(unittest.TestCase):
    def test_huge_int_literal_is_model_error(self) -> None:
        raw = (
            '{"confirmed": [], "unconfirmed": [], "rationale": "r", "z": '
            + "9" * 5000
            + "}"
        )
        with self.assertRaises(tus.SchemeError) as ctx:
            tus.parse_assembler_verdict(raw)
        self.assertEqual(ctx.exception.error_class, "model")
        self.assertEqual(ctx.exception.source, "assembler")

    def test_deep_nesting_is_model_error(self) -> None:
        depth = 100000
        raw = (
            '{"confirmed": [], "unconfirmed": [], "rationale": "r", "z": '
            + "[" * depth
            + "]" * depth
            + "}"
        )
        with self.assertRaises(tus.SchemeError) as ctx:
            tus.parse_assembler_verdict(raw)
        self.assertEqual(ctx.exception.error_class, "model")

    def test_valid_verdict_still_parses(self) -> None:
        parsed = tus.parse_assembler_verdict(
            '{"confirmed": ["a"], "unconfirmed": ["b"], "rationale": "r"}'
        )
        self.assertEqual(parsed["confirmed"], ["a"])
        self.assertEqual(parsed["rationale"], "r")


class SchemeConfigOverflowTest(unittest.TestCase):
    def test_huge_int_timeout_is_scheme_error(self) -> None:
        with self.assertRaises(tus.SchemeError) as ctx:
            tus.parse_section(_section(candidate_timeout_seconds=10**400))
        self.assertEqual(ctx.exception.source, "config")

    def test_huge_negative_max_steps_error_is_safe(self) -> None:
        bad = _section()
        bad["candidates"] = [
            {**bad["candidates"][0], "max_steps": -(10**5000)},
            bad["candidates"][1],
        ]
        with self.assertRaises(tus.SchemeError) as ctx:
            tus.parse_section(bad)
        self.assertIn("max_steps", ctx.exception.message)

    def test_summarize_session_deep_json_does_not_crash(self) -> None:
        deep = (100000, "[" * 100000 + "]" * 100000)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / tus.MANIFEST_NAME).write_text(
                '{"ok": true, "steps": 1, "evidence": [], "x": ' + deep[1] + "}",
                encoding="utf-8",
            )
            (d / tus.TRACE_NAME).write_text(
                '{"step": 0, "x": ' + deep[1] + "}\n", encoding="utf-8"
            )
            summary = tus.summarize_session(d)
        self.assertEqual(summary["events"], [])
        self.assertFalse(summary["ok"])


class TaskWriterSymlinkTest(unittest.TestCase):
    def test_planted_symlinks_are_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            victim = root / "victim.txt"
            victim.write_text("ORIGINAL\n", encoding="utf-8")
            os.symlink(victim, out / tut.TASK_NAME)
            os.symlink(victim, out / tut.ISSUE_JSON_NAME)
            self.assertTrue(tut.write_issue_task(out, {"title": "T", "body": "B"}))
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL\n")
            self.assertFalse((out / tut.TASK_NAME).is_symlink())
            self.assertFalse((out / tut.ISSUE_JSON_NAME).is_symlink())
            self.assertEqual(
                (out / tut.TASK_NAME).read_text(encoding="utf-8"), "# T\n\nB\n"
            )
            self.assertEqual(
                json.loads((out / tut.ISSUE_JSON_NAME).read_text(encoding="utf-8")),
                {"title": "T", "body": "B"},
            )


class UrlEdgeTest(unittest.TestCase):
    def test_live_url_prefix_cli_broken_ipv6_returns_2(self) -> None:
        self.assertEqual(lup.main(["https://[bad/x"]), 2)

    def test_same_origin_bad_port_is_false(self) -> None:
        for mod in (preflight_once, subagent_once):
            with self.subTest(mod=mod.__name__):
                self.assertFalse(
                    mod._same_origin("https://h/a", "https://h:99999/b")
                )
                self.assertTrue(
                    mod._same_origin("https://h/a", "https://h/b")
                )


if __name__ == "__main__":
    unittest.main()
