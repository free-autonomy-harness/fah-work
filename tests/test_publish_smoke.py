"""publish_smoke.py: переменная отключённых маршрутов только при зелёном smoke.

Регрессия: gate писал HERMES_DISABLED_ROUTES=none даже когда smoke-матрица
упала или часть результатов не приехала, стирая накопленный список.
Теперь fail-closed: любой missing/failed/битый результат → переменная не
трогается, а шаг завершается ненулевым кодом.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import publish_smoke  # noqa: E402
from scripts.model_chains import route_names  # noqa: E402

# gate ждёт результат по каждому маршруту всех chain-файлов: plan
# диспатчит объединение (основной + freellmapi и т.п.), а не только основной.
ROUTES = route_names()


class PublishSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name)

    def write(self, route: str, payload: object) -> None:
        (self.results / f"result-{route}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def write_all(self, exit_code: int = 0) -> None:
        for route in ROUTES:
            self.write(route, {"route": route, "exit": exit_code})

    def run_main(self) -> tuple[int, mock.Mock]:
        env = {"GH_TOKEN": "tok", "GITHUB_REPOSITORY": "o/harness-work"}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            publish_smoke, "set_variable"
        ) as set_variable:
            code = publish_smoke.main(["--results-dir", str(self.results)])
        return code, set_variable

    def test_all_results_ok_publishes_none(self) -> None:
        self.write_all()
        code, set_variable = self.run_main()
        self.assertEqual(code, 0)
        set_variable.assert_called_once_with("o/harness-work", "tok", "none")

    def test_failed_route_keeps_variable_untouched(self) -> None:
        self.write_all()
        self.write(ROUTES[0], {"route": ROUTES[0], "exit": 1, "error": "boom"})
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_missing_route_keeps_variable_untouched(self) -> None:
        self.write_all()
        (self.results / f"result-{ROUTES[-1]}.json").unlink()
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_missing_secondary_chain_route_keeps_variable_untouched(self) -> None:
        """Результат маршрута из доп. chain-файла тоже обязателен для gate."""
        primary = [
            r["name"] for r in json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
        ]
        secondary = [r for r in ROUTES if r not in primary]
        if not secondary:
            self.skipTest("нет маршрутов вне основного chain-файла")
        self.write_all()
        (self.results / f"result-{secondary[0]}.json").unlink()
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_missing_chain_files_keep_variable_untouched(self) -> None:
        """Нет основного chain-файла: exit!=0, none не выставляется."""
        with mock.patch.object(
            publish_smoke, "route_names", side_effect=FileNotFoundError("no chain")
        ):
            code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_empty_chain_set_keeps_variable_untouched(self) -> None:
        """Пустой набор маршрутов не должен превращаться в none."""
        with mock.patch.object(publish_smoke, "route_names", return_value=[]):
            code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_malformed_result_keeps_variable_untouched(self) -> None:
        self.write_all()
        (self.results / f"result-{ROUTES[0]}.json").write_text("{ не json", encoding="utf-8")
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_bool_false_exit_is_not_success(self) -> None:
        """exit=false — bool, а False == 0: старый `!= 0` пропускал fail-open."""
        self.write_all()
        self.write(ROUTES[0], {"route": ROUTES[0], "exit": False})
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_non_int_exit_codes_are_rejected(self) -> None:
        for bad in (True, "0", 0.0, None):
            with self.subTest(exit=bad):
                self.write_all()
                self.write(ROUTES[0], {"route": ROUTES[0], "exit": bad})
                code, set_variable = self.run_main()
                self.assertEqual(code, 1, f"exit={bad!r} accepted")
                set_variable.assert_not_called()

    def test_non_object_result_is_rejected(self) -> None:
        self.write_all()
        self.write(ROUTES[0], ["exit", 0])
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_oversized_result_file_is_rejected(self) -> None:
        self.write_all()
        (self.results / f"result-{ROUTES[0]}.json").write_text(
            " " * (publish_smoke.RESULT_FILE_LIMIT + 1), encoding="utf-8"
        )
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()

    def test_cross_origin_redirect_does_not_leak_token(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        seen: list[str | None] = []

        class Target(BaseHTTPRequestHandler):
            def do_PATCH(self):  # noqa: N802
                seen.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):
                return

        class Redirector(BaseHTTPRequestHandler):
            target_url = ""

            def do_PATCH(self):  # noqa: N802
                self.send_response(302)
                self.send_header("Location", self.target_url)
                self.end_headers()

            def log_message(self, *args):
                return

        target = HTTPServer(("127.0.0.1", 0), Target)
        threading.Thread(target=target.serve_forever, daemon=True).start()
        self.addCleanup(target.server_close)
        self.addCleanup(target.shutdown)
        Redirector.target_url = f"http://127.0.0.1:{target.server_port}/steal"
        redirector = HTTPServer(("127.0.0.1", 0), Redirector)
        threading.Thread(target=redirector.serve_forever, daemon=True).start()
        self.addCleanup(redirector.server_close)
        self.addCleanup(redirector.shutdown)
        old_api = publish_smoke.API
        publish_smoke.API = f"http://127.0.0.1:{redirector.server_port}"
        self.addCleanup(setattr, publish_smoke, "API", old_api)
        with self.assertRaises(RuntimeError) as ctx:
            publish_smoke.api("PATCH", "/repos/o/r/actions/variables/X", "ghp_secret_token_123456", {"value": "none"})
        self.assertIn("302", str(ctx.exception))
        self.assertEqual(seen, [])
        self.assertNotIn("ghp_secret_token_123456", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
