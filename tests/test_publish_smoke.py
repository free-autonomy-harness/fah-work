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
sys.path.insert(0, str(SCRIPTS))

import publish_smoke  # noqa: E402

ROUTES = [
    str(route["name"])
    for route in json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
]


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

    def test_malformed_result_keeps_variable_untouched(self) -> None:
        self.write_all()
        (self.results / f"result-{ROUTES[0]}.json").write_text("{ не json", encoding="utf-8")
        code, set_variable = self.run_main()
        self.assertEqual(code, 1)
        set_variable.assert_not_called()


if __name__ == "__main__":
    unittest.main()
