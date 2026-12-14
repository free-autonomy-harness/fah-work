from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import notify  # noqa: E402

BOT = "free-autonomy-harness-bot[bot]"


def write_json(path: Path, payload: object) -> None:
    """Хелпер: записать JSON в файл."""
    path.write_text(json.dumps(payload), encoding="utf-8")


class AttachCostReportTest(unittest.TestCase):
    """attach_cost_report(): usage-файлы → отчёт; пусто/битое/ошибки → без падений."""

    def test_usage_files_append_report_with_totals(self) -> None:
        """Каталог с usage-файлами: к тексту добавляются «## Стоимость прогона» и «Итого»."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-alpha.json", {
                "route": "alpha",
                "model": "moonshotai/kimi-k3.1-pro",
                "api_calls": 3,
                "input_tokens": 100,
                "output_tokens": 50,
                "estimated_cost": 0.01,
            })
            write_json(artifact / "usage-beta.json", {
                "api_calls": 2,
                "prompt_tokens": 200,
                "completion_tokens": 80,
                "estimated_cost_usd": 0.02,
            })
            body = "## Harness: состояние итерации\n\nСделано: success via alpha"

            result = notify.attach_cost_report(
                body, artifact, work_run_url="https://example.test/run"
            )

            self.assertTrue(result.startswith(body))
            self.assertIn("## Стоимость прогона", result)
            self.assertIn("Итого", result)
            self.assertIn("| **Итого** | **5** | **300** | **130** | **0.03** |", result)
            self.assertIn("Прогон: https://example.test/run", result)
            # исходный текст сохранён ровно один раз, без дублей
            self.assertEqual(result.count(body), 1)

    def test_empty_or_missing_directory_body_unchanged(self) -> None:
        """Нет usage-файлов (пустой/несуществующий каталог) → текст без изменений."""
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "artifact"
            empty.mkdir()
            body = "текст уведомления"
            self.assertEqual(notify.attach_cost_report(body, empty), body)
            self.assertEqual(notify.attach_cost_report(body, Path(tmp) / "missing"), body)

    def test_broken_usage_files_do_not_crash(self) -> None:
        """Битые usage-файлы не роняют notify: отчёт с нулями вместо исключения."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            (artifact / "usage-alpha.json").write_text("{ битый json", encoding="utf-8")
            (artifact / "usage-beta.json").write_text("[]", encoding="utf-8")  # json, но не dict

            result = notify.attach_cost_report("текст уведомления", artifact)

            self.assertIn("## Стоимость прогона", result)
            self.assertIn("Итого", result)

    def test_summarize_error_is_swallowed(self) -> None:
        """Ошибка суммирования не роняет notify: возвращается исходный текст."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-alpha.json", {"api_calls": 1})
            body = "текст уведомления"
            with mock.patch.object(notify, "summarize", side_effect=RuntimeError("boom")):
                self.assertEqual(notify.attach_cost_report(body, artifact), body)
            with mock.patch.object(notify, "render_markdown", side_effect=RuntimeError("boom")):
                self.assertEqual(notify.attach_cost_report(body, artifact), body)


class SuccessNotifyCostTest(unittest.TestCase):
    """Интеграция: при успехе cost-отчёт попадает в state-комментарий issue."""

    def test_success_state_comment_contains_cost_report(self) -> None:
        """Успешный прогон: «## Стоимость прогона» и «Итого» видны в issue."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifact = tmp_path / "artifact"
            artifact.mkdir()
            (artifact / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
            write_json(artifact / "meta.json", {
                "target": "sandbox",
                "issue": 10,
                "status": "success",
                "route": "mistral",
                "model": "mistralai/mistral-large-4-1t-a52b",
                "attempts": [{"kind": "route", "route": "mistral", "exit": 0, "duration_s": 840.19}],
            })
            write_json(artifact / "usage-mistral.json", {
                "route": "mistral",
                "api_calls": 12,
                "input_tokens": 1000,
                "output_tokens": 500,
                "estimated_cost": 0.05,
            })
            event_path = tmp_path / "event.json"
            event_path.write_text(
                json.dumps(
                    {
                        "workflow_run": {
                            "id": 42,
                            "name": "agent sandbox issue-10",
                            "conclusion": "success",
                            "html_url": "https://example.test/run",
                            "repository": {"full_name": "o/harness-work"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            existing = [
                {
                    "id": 10,
                    "user": {"login": BOT},
                    "body": (
                        "text\n\n" + notify.STATE_MARKER
                        + "\n```json\n{\"iteration\":1,\"finished\":false}\n```\n"
                    ),
                },
            ]
            calls: list[tuple[str, str, dict | None]] = []

            def fake_api(method: str, path: str, token: str, data: dict | None = None):
                calls.append((method, path, data))
                if method == "GET" and "/comments?" in path:
                    return existing
                if method == "GET" and path == "/repos/o/harness-core":
                    return {"default_branch": "main"}
                return None

            env = {
                "GH_TOKEN": "x" * 12,
                "CORE_REPO": "o/harness-core",
                "WORK_REPO": "o/harness-work",
                "ARTIFACT_DIR": str(artifact),
                "GITHUB_EVENT_PATH": str(event_path),
                "HARNESS_BOT_LOGIN": BOT,
            }
            with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.object(
                notify, "dispatch_publish", return_value=True
            ), mock.patch.dict(os.environ, env, clear=False):
                self.assertEqual(notify.main(), 0)

            state_patch = next(
                d for m, p, d in calls
                if m == "PATCH" and p.endswith("/issues/comments/10")
            )
            body = state_patch["body"]
            self.assertIn("## Стоимость прогона", body)
            self.assertIn("| mistral | 12 | 1000 | 500 | 0.05 |", body)
            self.assertIn("| **Итого** | **12** | **1000** | **500** | **0.05** |", body)
            self.assertIn("Прогон: https://example.test/run", body)
            # state JSON в комментарии остаётся машиночитаемым
            self.assertIn('"run_id": "42"', body)
            state, comment_id = notify.load_marked(
                [{"id": 10, "user": {"login": BOT}, "body": body}], notify.STATE_MARKER
            )
            self.assertEqual(comment_id, 10)
            self.assertEqual(state.get("run_id"), "42")


if __name__ == "__main__":
    unittest.main()
