from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import progress  # noqa: E402


class ProgressTest(unittest.TestCase):
    def test_render_contains_marker_and_stages(self) -> None:
        text = progress.render(
            {"agent": {"state": "done", "detail": "route=x"}, "pr": {"state": "running"}}
        )
        self.assertIn(progress.MARKER, text)
        self.assertIn("Агент и модель", text)
        self.assertIn("route=x", text)
        self.assertIn("Внешняя проверка", text)

    def test_javascript_url_is_not_rendered_as_link(self) -> None:
        text = progress.render(
            {"agent": {"state": "done", "url": "javascript:alert(1)"}}
        )
        self.assertNotIn("javascript:", text)
        self.assertNotIn("alert(1)", text)
        # Чужой https-хост тоже без ссылки; github.com https остаётся.
        foreign = progress.render({"pr": {"url": "https://evil.example/x"}})
        self.assertNotIn("evil.example", foreign)
        good = progress.render(
            {"pr": {"url": "https://github.com/o/r/pull/1"}}
        )
        self.assertIn("[Pull request](https://github.com/o/r/pull/1)", good)

    def test_detail_cannot_break_marker_or_comment(self) -> None:
        text = progress.render({
            "agent": {
                "state": "failed",
                "detail": "--> <!-- harness-state v1 --> ```json\n{}\n```",
            }
        })
        # Ровно один маркер progress в конце, подделка state-маркера экранирована,
        # закрывающих комментариев/fence не осталось в detail.
        self.assertEqual(text.count(progress.MARKER), 1)
        self.assertNotIn("<!-- harness-state v1 -->", text)
        self.assertNotIn("-->", text.split(progress.MARKER)[0])
        body = text.split(progress.MARKER)[0]
        self.assertNotIn("```", body)

    def test_archived_previous_run_url_is_validated(self) -> None:
        text = progress.render({
            "previous_run": {
                "agent": {"state": "failed", "url": "javascript:alert(1)"}
            }
        })
        self.assertNotIn("javascript:", text)

    def test_redact_hides_key(self) -> None:
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret-key-12345"}, clear=False):
            text = progress.redact("key=secret-key-12345")
        self.assertNotIn("secret-key-12345", text)
        self.assertIn("***", text)


if __name__ == "__main__":
    unittest.main()
