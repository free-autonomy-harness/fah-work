"""work audit13: notify.py артефактные JSON не роняют notify (P2/P3).

Артефакт пишет недоверенный контейнер: math.inf (1e999) в harness-state,
невалидный UTF-8 / огромный / глубокий / symlink usage-*.json и gitleaks.json,
meta.json с гигантским issue/битым JSON, duration 10**400 в meta.attempts,
глубокий JSON в state-комментарии. Всё это раньше давало сырой traceback
(notify fatal, publish не диспатчился) или читало файл хоста по symlink.
"""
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
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import notify  # noqa: E402

BOT = "free-autonomy-harness-bot[bot]"


class ArtifactJsonHelpersTest(unittest.TestCase):
    def test_load_agent_state_non_finite_iteration_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            # 1e999 — валидный JSON-литерал, json.loads даёт inf; int(inf)
            # раньше ронял notify OverflowError.
            (artifact / "harness-state.json").write_text(
                '{"iteration": 1e999, "finished": true, "summary": "ok"}',
                encoding="utf-8",
            )
            state = notify.load_agent_state(artifact)
            self.assertIs(state.get("finished"), True)
            self.assertEqual(state.get("summary"), "ok")
            self.assertNotIn("iteration", state)

    def test_load_agent_state_finite_integral_float_still_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            (artifact / "harness-state.json").write_text(
                '{"iteration": 3.0}', encoding="utf-8"
            )
            self.assertEqual(notify.load_agent_state(artifact), {"iteration": 3})

    def test_load_usage_skips_non_utf8_and_huge_int(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            (artifact / "usage-bad-bytes.json").write_bytes(b"\xff\xfe\x00garbage")
            (artifact / "usage-huge-int.json").write_text(
                '{"failure": ' + "9" * 5000 + ', "api_calls": 1}', encoding="utf-8"
            )
            (artifact / "usage-good.json").write_text(
                json.dumps({"failure": "HTTP 429", "api_calls": 4}),
                encoding="utf-8",
            )
            usage = notify.load_usage(artifact)
            self.assertEqual(list(usage), ["good"])
            self.assertEqual(usage["good"]["api_calls"], 4)

    def test_load_usage_does_not_follow_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "artifact"
            artifact.mkdir()
            host_secret = root / "host-secret.json"
            host_secret.write_text(
                json.dumps({"failure": "HOST_SECRET_MARKER", "api_calls": 9}),
                encoding="utf-8",
            )
            os.symlink(host_secret, artifact / "usage-evil.json")
            self.assertEqual(notify.load_usage(artifact), {})

    def test_load_usage_skips_oversized_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            payload = b'{"api_calls": 1}'
            (artifact / "usage-big.json").write_bytes(
                payload + b" " * (notify.ARTIFACT_JSON_MAX_BYTES + 1)
            )
            self.assertEqual(notify.load_usage(artifact), {})

    def test_gitleaks_findings_deep_json_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            (artifact / "gitleaks.json").write_text(
                "[" * 100000 + "]" * 100000, encoding="utf-8"
            )
            self.assertEqual(notify.gitleaks_findings(artifact), [])

    def test_gitleaks_findings_does_not_follow_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "artifact"
            artifact.mkdir()
            host_secret = root / "host-secret.json"
            host_secret.write_text(
                json.dumps([{"RuleID": "host-rule", "File": "host.py", "StartLine": 1}]),
                encoding="utf-8",
            )
            os.symlink(host_secret, artifact / "gitleaks.json")
            self.assertEqual(notify.gitleaks_findings(artifact), [])

    def test_read_meta_rejects_hostile_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            meta = artifact / "meta.json"
            for name, writer in (
                ("deep", lambda: meta.write_text("{" * 100000 + "}" * 100000, encoding="utf-8")),
                ("non-utf8", lambda: meta.write_bytes(b"\xff\xfe")),
                ("oversized", lambda: meta.write_bytes(
                    b'{"target":"x"}' + b" " * (notify.ARTIFACT_JSON_MAX_BYTES + 1)
                )),
                ("list", lambda: meta.write_text("[1, 2]", encoding="utf-8")),
            ):
                with self.subTest(case=name):
                    writer()
                    self.assertIsNone(notify._read_meta(artifact))

    def test_read_meta_does_not_follow_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "artifact"
            artifact.mkdir()
            host_meta = root / "host-meta.json"
            host_meta.write_text(
                json.dumps({"target": "host", "issue": 99, "status": "success"}),
                encoding="utf-8",
            )
            os.symlink(host_meta, artifact / "meta.json")
            self.assertIsNone(notify._read_meta(artifact))

    def test_summarize_routes_hostile_duration_does_not_crash(self) -> None:
        items = [
            {"kind": "route", "route": "big", "exit": 0, "duration_s": 10**400},
            {"kind": "route", "route": "inf", "exit": 0, "duration_s": float("inf")},
            {"kind": "route", "route": "ok", "exit": 0, "duration_s": 12.4},
        ]
        summary = notify.summarize_routes(items)
        self.assertEqual(summary, "big: success → inf: success → ok: success / 12 s")

    def test_load_marked_deep_json_returns_empty_state(self) -> None:
        comments = [
            {
                "id": 77,
                "user": {"login": BOT},
                "body": (
                    "x\n" + notify.STATE_MARKER + "\n```json\n"
                    + "[" * 100000 + "]" * 100000 + "\n```\n"
                ),
            }
        ]
        state, comment_id = notify.load_marked(comments, notify.STATE_MARKER)
        self.assertEqual(state, {})
        self.assertEqual(comment_id, 77)


class NotifyHostileArtifactTest(unittest.TestCase):
    """notify.main() на враждебном артефакте: без fatal, publish диспатчится."""

    def _run(self, conclusion: str = "success", meta: object | None = None) -> list:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        artifact = root / "artifact"
        artifact.mkdir()
        event_path = root / "event.json"
        event_path.write_text(
            json.dumps(
                {
                    "workflow_run": {
                        "id": 777,
                        "name": "agent sandbox issue-10",
                        "conclusion": conclusion,
                        "html_url": "https://example.test/run",
                        "repository": {"full_name": "o/harness-work"},
                    }
                }
            ),
            encoding="utf-8",
        )
        (artifact / "meta.json").write_text(
            json.dumps(
                meta
                if meta is not None
                else {
                    "target": "sandbox",
                    "issue": 10,
                    "status": "success",
                    "route": "r",
                    "model": "m",
                }
            ),
            encoding="utf-8",
        )
        calls: list[tuple[str, str, dict | None]] = []

        def fake_api(method: str, path: str, token: str, data: dict | None = None):
            calls.append((method, path, data))
            if method == "GET" and "/comments?" in path:
                return []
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
            "INTEGRATIONS_REPO": "",
        }
        with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
            os.environ, env, clear=False
        ), mock.patch.object(notify, "kick_core_dispatch"):
            self.assertEqual(notify.main(), 0)
        return calls

    @staticmethod
    def _dispatched(calls) -> bool:
        return any(
            m == "POST" and p.endswith("/actions/workflows/publish.yml/dispatches")
            for m, p, _ in calls
        )

    def test_success_run_with_non_utf8_usage_still_dispatches_publish(self) -> None:
        # Невалидный usage-*.json раньше ронял route_diagnostics → notify.main
        # ловил fatal в обход publish: успешный прогон не публиковался.
        tmp_patch = Path(self._prepare_artifact_with_usage(b"\xff\xfe"))
        calls = self._run_with_artifact(tmp_patch)
        self.assertTrue(self._dispatched(calls))

    def _prepare_artifact_with_usage(self, payload: bytes) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        artifact = Path(tmp.name)
        (artifact / "usage-kimi.json").write_bytes(payload)
        return str(artifact)

    def test_failed_run_with_infinite_iteration_marks_state(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        artifact = root / "artifact"
        artifact.mkdir()
        (artifact / "usage-kimi.json").write_bytes(b"\xff\xfe")
        (artifact / "harness-state.json").write_text(
            '{"iteration": 1e999, "finished": true}', encoding="utf-8"
        )
        event_path = root / "event.json"
        event_path.write_text(
            json.dumps(
                {
                    "workflow_run": {
                        "id": 777,
                        "name": "agent sandbox issue-10",
                        "conclusion": "failure",
                        "html_url": "https://example.test/run",
                        "repository": {"full_name": "o/harness-work"},
                    }
                }
            ),
            encoding="utf-8",
        )
        (artifact / "meta.json").write_text(
            json.dumps({"target": "sandbox", "issue": 10, "status": "success"}),
            encoding="utf-8",
        )
        calls: list[tuple[str, str, dict | None]] = []

        def fake_api(method: str, path: str, token: str, data: dict | None = None):
            calls.append((method, path, data))
            if method == "GET" and "/comments?" in path:
                return []
            return None

        env = {
            "GH_TOKEN": "x" * 12,
            "CORE_REPO": "o/harness-core",
            "WORK_REPO": "o/harness-work",
            "ARTIFACT_DIR": str(artifact),
            "GITHUB_EVENT_PATH": str(event_path),
            "HARNESS_BOT_LOGIN": BOT,
            "INTEGRATIONS_REPO": "",
        }
        import io

        with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
            os.environ, env, clear=False
        ), mock.patch.object(notify, "kick_core_dispatch"), mock.patch(
            "sys.stderr", new_callable=io.StringIO
        ) as err:
            self.assertEqual(notify.main(), 0)
        self.assertNotIn("fatal:", err.getvalue())
        state_posts = [
            d
            for m, p, d in calls
            if m == "POST"
            and p.endswith("/issues/10/comments")
            and notify.STATE_MARKER in str(d.get("body"))
        ]
        self.assertTrue(state_posts)
        body = str(state_posts[0]["body"])
        self.assertIn('"run_id": "777"', body)
        self.assertIn('"finished": true', body)
        self.assertNotIn("Infinity", body)

    def test_meta_with_non_finite_issue_falls_back_to_run_name(self) -> None:
        # 1e999 в JSON — валидный литерал (json.loads даёт inf); int(inf)
        # бросал OverflowError из notify (fatal, publish не диспатчился);
        # теперь откат на run-name.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        artifact = root / "artifact"
        artifact.mkdir()
        (artifact / "meta.json").write_text(
            '{"target": "sandbox", "issue": 1e999, "status": "success"}',
            encoding="utf-8",
        )
        event_path = root / "event.json"
        event_path.write_text(
            json.dumps(
                {
                    "workflow_run": {
                        "id": 777,
                        "name": "agent sandbox issue-10",
                        "conclusion": "success",
                        "html_url": "https://example.test/run",
                        "repository": {"full_name": "o/harness-work"},
                    }
                }
            ),
            encoding="utf-8",
        )
        calls: list[tuple[str, str, dict | None]] = []

        def fake_api(method: str, path: str, token: str, data: dict | None = None):
            calls.append((method, path, data))
            if method == "GET" and "/comments?" in path:
                return []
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
            "INTEGRATIONS_REPO": "",
        }
        with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
            os.environ, env, clear=False
        ), mock.patch.object(notify, "kick_core_dispatch"):
            self.assertEqual(notify.main(), 0)
        self.assertTrue(self._dispatched(calls))
        self.assertIn(
            ("POST", "/repos/o/harness-core/actions/workflows/publish.yml/dispatches"),
            [(m, p) for m, p, _ in calls],
        )
        dispatch = next(
            d
            for m, p, d in calls
            if m == "POST" and p.endswith("/dispatches") and d and "inputs" in d
        )
        self.assertEqual(dispatch["inputs"]["issue"], "10")

    def test_meta_with_non_list_attempts_and_files_does_not_crash(self) -> None:
        calls = self._run(
            meta={
                "target": "sandbox",
                "issue": 10,
                "status": "partial",
                "route": "r",
                "model": "m",
                "attempts": "old",
                "files": 5,
            }
        )
        self.assertTrue(self._dispatched(calls))

    def test_meta_with_list_of_non_dicts_does_not_crash(self) -> None:
        calls = self._run(
            meta={
                "target": "sandbox",
                "issue": 10,
                "status": "success",
                "route": "r",
                "model": "m",
                "attempts": ["old", 3, None],
            }
        )
        self.assertTrue(self._dispatched(calls))

    def _run_with_artifact(self, artifact_dir: str) -> list:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        event_path = root / "event.json"
        event_path.write_text(
            json.dumps(
                {
                    "workflow_run": {
                        "id": 777,
                        "name": "agent sandbox issue-10",
                        "conclusion": "success",
                        "html_url": "https://example.test/run",
                        "repository": {"full_name": "o/harness-work"},
                    }
                }
            ),
            encoding="utf-8",
        )
        Path(artifact_dir, "meta.json").write_text(
            json.dumps(
                {
                    "target": "sandbox",
                    "issue": 10,
                    "status": "success",
                    "route": "r",
                    "model": "m",
                }
            ),
            encoding="utf-8",
        )
        calls: list[tuple[str, str, dict | None]] = []

        def fake_api(method: str, path: str, token: str, data: dict | None = None):
            calls.append((method, path, data))
            if method == "GET" and "/comments?" in path:
                return []
            if method == "GET" and path == "/repos/o/harness-core":
                return {"default_branch": "main"}
            return None

        env = {
            "GH_TOKEN": "x" * 12,
            "CORE_REPO": "o/harness-core",
            "WORK_REPO": "o/harness-work",
            "ARTIFACT_DIR": str(artifact_dir),
            "GITHUB_EVENT_PATH": str(event_path),
            "HARNESS_BOT_LOGIN": BOT,
            "INTEGRATIONS_REPO": "",
        }
        with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
            os.environ, env, clear=False
        ), mock.patch.object(notify, "kick_core_dispatch"):
            self.assertEqual(notify.main(), 0)
        return calls


if __name__ == "__main__":
    unittest.main()
