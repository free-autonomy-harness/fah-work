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


if __name__ == "__main__":
    unittest.main()
