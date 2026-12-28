from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import smoke_model  # noqa: E402


class DeepSmokeTest(unittest.TestCase):
    def test_deep_smoke_verifies_small_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / "result.json"

            def fake_run_route(route, *, prompt, base, workspace, out_dir, timeout, image, reset=True):
                self.assertIn("read the existing file README.md", prompt)
                self.assertIn(smoke_model.DEEP_SMOKE_FILE, prompt)
                workspace.mkdir(parents=True, exist_ok=True)
                (workspace / smoke_model.DEEP_SMOKE_FILE).write_text(
                    smoke_model.DEEP_SMOKE_MARKER + "\n", encoding="utf-8"
                )
                (out_dir / f"route-{route['name']}.log").write_text("SMOKE-OK\n", encoding="utf-8")
                return {"exit": 0, "error": None, "route": route["name"]}

            with mock.patch.object(smoke_model, "run_route", side_effect=fake_run_route):
                rc = smoke_model.main(
                    ["--route", "nemotron-super-vl-nvidia", "--deep", "--json-out", str(result_path)]
                )

            self.assertEqual(rc, 0)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertTrue(result["deep_smoke"]["ok"])
            self.assertEqual(result["deep_smoke"]["detail"], "marker verified")

    def test_deep_smoke_rejects_missing_or_wrong_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / "result.json"

            def fake_run_route(route, *, prompt, base, workspace, out_dir, timeout, image, reset=True):
                workspace.mkdir(parents=True, exist_ok=True)
                (workspace / smoke_model.DEEP_SMOKE_FILE).write_text("wrong\n", encoding="utf-8")
                (out_dir / f"route-{route['name']}.log").write_text("SMOKE-OK\n", encoding="utf-8")
                return {"exit": 0, "error": None, "route": route["name"]}

            with mock.patch.object(smoke_model, "run_route", side_effect=fake_run_route):
                rc = smoke_model.main(
                    ["--route", "nemotron-super-vl-nvidia", "--deep", "--json-out", str(result_path)]
                )

            self.assertEqual(rc, 1)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertFalse(result["deep_smoke"]["ok"])
            self.assertIn("deep smoke failed", result["error"])

    def test_deep_smoke_rejects_symlink_to_host_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            workspace.mkdir()
            host_secret = root / "host-secret.txt"
            host_secret.write_text(smoke_model.DEEP_SMOKE_MARKER + "\nHOST-SECRET\n", encoding="utf-8")
            (workspace / smoke_model.DEEP_SMOKE_FILE).symlink_to(host_secret)
            check = smoke_model.deep_smoke_check(workspace)
            self.assertFalse(check["ok"])
            self.assertNotIn("HOST-SECRET", json.dumps(check))
            self.assertNotIn(smoke_model.DEEP_SMOKE_MARKER, json.dumps(check))

    def test_deep_smoke_rejects_oversized_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / smoke_model.DEEP_SMOKE_FILE).write_bytes(
                b"x" * (smoke_model.DEEP_SMOKE_MAX_BYTES + 1)
            )
            check = smoke_model.deep_smoke_check(workspace)
            self.assertFalse(check["ok"])
            self.assertIn("cannot read", check["detail"])

    def test_deep_smoke_and_preflight_are_mutually_exclusive(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            smoke_model.main(["--route", "nemotron-super-vl-nvidia", "--deep", "--preflight"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
