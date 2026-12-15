"""P4.2: отдельный токен/repo для harness-event в fah-connection.

GH_TOKEN в notify — App-токен со scope только на core; repository_dispatch
во внешний репо отвечал бы 403. Фиксируется: выбор токена (dedicated,
пустой = skip, fallback только по явному флагу), fail-soft 403/404 и
статическая проводка workflow (отдельный token-step).
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import notify  # noqa: E402
import yaml  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "notify.yml"

EVENT = {
    "workflow_run": {
        "id": 7,
        "name": "agent sandbox issue-10",
        "conclusion": "failure",
        "html_url": "https://example.test/run",
        "repository": {"full_name": "o/harness-work"},
    }
}


def http_error(code: int, body: bytes = b'{"message": "not accessible"}') -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://api.github.com/repos/o/fah-connection/dispatches",
        code,
        "Forbidden" if code == 403 else "Not Found",
        None,
        io.BytesIO(body),
    )


class CredentialsTest(unittest.TestCase):
    def test_dedicated_token_and_repo_preferred(self) -> None:
        env = {
            "INTEGRATIONS_GH_TOKEN": "int-tok",
            "INTEGRATIONS_REPO": "o/fah-connection",
            "GH_TOKEN": "core-tok",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(
                notify.integrations_credentials(), ("int-tok", "o/fah-connection")
            )

    def test_empty_dedicated_token_is_explicit_skip_without_fallback(self) -> None:
        """Workflow передаёт переменную всегда: пустая = коннектор отключён."""
        env = {"INTEGRATIONS_GH_TOKEN": "", "GH_TOKEN": "core-tok"}
        with mock.patch.dict(os.environ, env, clear=True):
            token, _ = notify.integrations_credentials()
        self.assertEqual(token, "")

    def test_fallback_to_core_token_only_with_explicit_flag(self) -> None:
        env = {"GH_TOKEN": "core-tok"}
        with mock.patch.dict(os.environ, env, clear=True):
            token, _ = notify.integrations_credentials()
        self.assertEqual(token, "")
        env["INTEGRATIONS_ALLOW_CORE_TOKEN"] = "1"
        with mock.patch.dict(os.environ, env, clear=True):
            token, _ = notify.integrations_credentials()
        self.assertEqual(token, "core-tok")

    def test_repo_unset_is_default_empty_is_skip(self) -> None:
        with mock.patch.dict(os.environ, {"INTEGRATIONS_GH_TOKEN": "t"}, clear=True):
            _, repo = notify.integrations_credentials()
        self.assertEqual(repo, "free-autonomy-harness/fah-connection")
        env = {"INTEGRATIONS_GH_TOKEN": "t", "INTEGRATIONS_REPO": "  "}
        with mock.patch.dict(os.environ, env, clear=True):
            _, repo = notify.integrations_credentials()
        self.assertEqual(repo, "")


class KickIntegrationsTest(unittest.TestCase):
    def test_dispatch_uses_dedicated_token_repo_and_payload(self) -> None:
        calls: list[tuple[str, str, dict]] = []

        def fake_dispatch(repo: str, token: str, payload: dict) -> bool:
            calls.append((repo, token, payload))
            return True

        env = {
            "INTEGRATIONS_GH_TOKEN": "int-tok",
            "INTEGRATIONS_REPO": "o/fah-connection",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(notify, "integrations_dispatch", side_effect=fake_dispatch):
                notify.kick_integrations("publish_dispatched", "[sandbox] #10", detail="d", url="u")
        self.assertEqual(len(calls), 1)
        repo, token, payload = calls[0]
        self.assertEqual((repo, token), ("o/fah-connection", "int-tok"))
        self.assertEqual(payload["event_type"], "harness-event")
        self.assertEqual(
            payload["client_payload"],
            {"type": "publish_dispatched", "title": "[sandbox] #10", "detail": "d", "url": "u"},
        )

    def test_skip_without_token_or_repo(self) -> None:
        for env in (
            {"INTEGRATIONS_GH_TOKEN": ""},
            {"INTEGRATIONS_GH_TOKEN": "t", "INTEGRATIONS_REPO": ""},
        ):
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch.object(notify, "integrations_dispatch") as fake:
                    notify.kick_integrations("agent_failed", "t")
                fake.assert_not_called()

    def test_http_403_404_fail_soft(self) -> None:
        """403/404 от внешнего репо не поднимаются и не роняют цикл."""
        cases: list[object] = [http_error(403), http_error(404), OSError("network down")]
        for exc in cases:
            with self.subTest(exc=type(exc).__name__):
                with mock.patch("urllib.request.urlopen", side_effect=exc):
                    self.assertFalse(
                        notify.integrations_dispatch(
                            "o/fah-connection", "t", {"event_type": "harness-event"}
                        )
                    )

    def test_main_returns_0_when_integrations_fails(self) -> None:
        """Провал коннектора не меняет итог notify (очередь продолжается)."""
        with tempfile.TemporaryDirectory() as tmp:
            event_path = Path(tmp) / "event.json"
            event_path.write_text(json.dumps(EVENT), encoding="utf-8")
            env = {
                "GH_TOKEN": "x" * 12,
                "CORE_REPO": "o/harness-core",
                "WORK_REPO": "o/harness-work",
                "GITHUB_EVENT_PATH": str(event_path),
                "INTEGRATIONS_GH_TOKEN": "int-tok",
            }
            with mock.patch.object(
                notify, "integrations_dispatch", side_effect=RuntimeError("must not leak")
            ):
                with mock.patch.dict(os.environ, env, clear=False):
                    with mock.patch.object(notify, "api", side_effect=lambda *a, **k: None):
                        self.assertEqual(notify.main(), 0)


class NotifyWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.steps = cls.doc["jobs"]["notify"]["steps"]
        cls.resolve = next(s for s in cls.steps if s.get("id") == "integrations")
        cls.token = next(s for s in cls.steps if s.get("id") == "integrations-token")
        cls.core_token = next(s for s in cls.steps if s.get("id") == "core-token")
        cls.dispatch = next(
            s for s in cls.steps if (s.get("name") or "") == "Dispatch core/publish"
        )

    def test_token_step_is_separate_and_minimal(self) -> None:
        with_ = self.token["with"]
        self.assertTrue(str(self.token.get("uses", "")).startswith("actions/create-github-app-token"))
        self.assertEqual(with_["owner"], "${{ github.repository_owner }}")
        # repositories — только имя без owner, из resolve-шага.
        self.assertEqual(with_["repositories"], "${{ steps.integrations.outputs.name }}")
        self.assertNotIn("fah-connection", str(with_["repositories"]))
        self.assertEqual(with_.get("permission-actions"), "write")
        # repository_dispatch требует ещё и Contents: write (403 без него).
        self.assertEqual(with_.get("permission-contents"), "write")
        permissions = {k: v for k, v in with_.items() if k.startswith("permission-")}
        self.assertEqual(list(permissions), ["permission-contents", "permission-actions"])

    def test_token_step_is_fail_soft(self) -> None:
        self.assertTrue(self.token.get("continue-on-error"))
        self.assertEqual(self.token["if"], "steps.integrations.outputs.skip != 'true'")

    def test_resolve_applies_default_and_skip_guard(self) -> None:
        env = self.resolve["env"]
        self.assertEqual(
            env["INTEGRATIONS_REPO"],
            "${{ vars.INTEGRATIONS_REPO || 'free-autonomy-harness/fah-connection' }}",
        )
        self.assertIn('name="${INTEGRATIONS_REPO#*/}"', self.resolve["run"])
        self.assertIn("skip=true", self.resolve["run"])

    def test_core_token_not_extended_and_dispatch_uses_separate_token(self) -> None:
        # Core-токен по-прежнему только на core-репо (publish-контракт не тронут).
        self.assertEqual(
            self.core_token["with"]["repositories"], "${{ steps.core.outputs.name }}"
        )
        env = self.dispatch["env"]
        self.assertEqual(env["GH_TOKEN"], "${{ steps.core-token.outputs.token }}")
        self.assertEqual(
            env["INTEGRATIONS_GH_TOKEN"], "${{ steps.integrations-token.outputs.token }}"
        )
        self.assertIn("INTEGRATIONS_REPO", env)

    def test_resolve_precedes_token_step(self) -> None:
        ids = [s.get("id") for s in self.steps]
        self.assertLess(ids.index("integrations"), ids.index("integrations-token"))

    def test_core_repo_fallback_in_both_env_and_no_legacy_core_ref(self) -> None:
        expected = (
            "${{ vars.HARNESS_CORE_REPO || "
            "format('{0}/fah-core', github.repository_owner) }}"
        )
        values = [
            step["env"]["CORE_REPO"]
            for step in self.steps
            if isinstance(step.get("env"), dict) and "CORE_REPO" in step["env"]
        ]
        self.assertEqual(values, [expected, expected])
        self.assertNotIn("harness-core", WORKFLOW.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
