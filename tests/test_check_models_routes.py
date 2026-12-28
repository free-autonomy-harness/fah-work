"""Регрессия: `check-models` принимает канонические имена маршрутов.

Живой баг (run 47694259248): валидация `route` была регуляркой
``*[!a-z0-9-]*``, а каноническое имя ``minimax-m3.1-flash-nvidia`` содержит
точку — dispatch с этой моделью падал ещё до preflight («bad route»).

Тест исполняет реальный plan-скрипт workflow в bash: канонические имена из
``scripts/model_chain.json`` обязаны приниматься, а неизвестное имя или
попытка инъекции — отвергаться.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model_chains import route_names  # noqa: E402

WF = ROOT / ".github" / "workflows" / "check-models.yml"
CHAIN = ROOT / "scripts" / "model_chain.json"

# Job-level guard: dispatch-only джобы с секретами запускаются только с main.
DISPATCH_REF_GUARD = (
    "github.event_name != 'workflow_dispatch' "
    "|| github.ref == 'refs/heads/main'"
)


def _plan_script() -> str:
    doc = yaml.safe_load(WF.read_text(encoding="utf-8")) or {}
    for step in (doc["jobs"]["plan"].get("steps") or []):
        if step.get("id") == "plan":
            return str(step["run"])
    raise AssertionError("plan step not found")


def _run(script: str, route: str) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile("r", suffix=".out", delete=False) as out:
        out_path = out.name
    try:
        env = dict(os.environ)
        env["ROUTE"] = route
        env["GITHUB_OUTPUT"] = out_path
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            env=env,
            cwd=str(ROOT),  # plan читает scripts/model_chain.json из checkout
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, Path(out_path).read_text(encoding="utf-8"), proc.stderr
    finally:
        os.unlink(out_path)


class CheckModelsRoutesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.script = _plan_script()
        self.routes_primary = [
            r["name"] for r in json.loads(CHAIN.read_text(encoding="utf-8"))
        ]
        # plan обязан видеть маршруты ВСЕХ chain-файлов, а не только основного.
        self.routes = route_names()

    def test_every_chain_route_is_accepted(self) -> None:
        for route in self.routes:
            with self.subTest(route=route):
                code, output, err = _run(self.script, route)
                self.assertEqual(code, 0, f"{route} отвергнут: {err.strip()}")
                self.assertIn(f'matrix=["{route}"]', output)

    def test_route_from_secondary_chain_file_is_accepted(self) -> None:
        """Живой баг run 50862221779: freellmapi-auto есть только в доп. файле."""
        secondary = [r for r in self.routes if r not in self.routes_primary]
        if not secondary:
            self.skipTest("нет маршрутов вне основного chain-файла")
        for route in secondary:
            with self.subTest(route=route):
                code, output, err = _run(self.script, route)
                self.assertEqual(code, 0, f"{route} отвергнут: {err.strip()}")
                self.assertIn(f'matrix=["{route}"]', output)

    def test_dotted_name_is_accepted(self) -> None:
        """Именно живой баг: точка в имени маршрута (`subq-savant-1.4-direct`).

        В боевой цепочке 2026-12-23 точечных имён не осталось (единственный
        Nemotron-маршрут), поэтому маршрут с точкой объявляется временным
        chain-файлом: whitelist обязан принимать точку из списка, а не
        regex [a-z0-9-].
        """
        extra = ROOT / "scripts" / "model_chain.zz-dotted-test.json"
        extra.write_text(
            json.dumps(
                [
                    {
                        "name": "dotted-test-route-1.4",
                        "provider": "nvidia",
                        "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                        "key_env": "NVIDIA_API_KEY",
                        "timeout_seconds": 600,
                    }
                ]
            ),
            encoding="utf-8",
        )
        self.addCleanup(extra.unlink)
        code, output, err = _run(self.script, "dotted-test-route-1.4")
        self.assertEqual(code, 0, err)
        self.assertIn('matrix=["dotted-test-route-1.4"]', output)

    def test_unknown_route_is_rejected(self) -> None:
        for route in ("not-a-route", "subq-savant-1.4", "nemotron-super-vl-nvidia "):
            with self.subTest(route=route):
                code, output, err = _run(self.script, route)
                self.assertNotEqual(code, 0, f"неизвестный route принят: {route!r}")
                self.assertIn("unknown route", err)
                self.assertNotIn("matrix=", output)

    def test_injection_attempt_is_rejected(self) -> None:
        for route in ('x"]]', 'a"] }', '$(id)'):
            with self.subTest(route=route):
                code, output, err = _run(self.script, route)
                self.assertNotEqual(code, 0, f"инъекция принята: {route!r}")
                self.assertNotIn("matrix=", output)

    def test_quoted_pair_substring_is_not_whitelisted(self) -> None:
        """Подстрочная проверка `case *"\"$ROUTE\""*` пропускала ROUTE,
        составленный из двух легальных имён: `route-a", "route-b`."""
        route_a, route_b = self.routes[0], self.routes[1]
        for route in (
            f'{route_a}", "{route_b}',
            f'{route_a}"',
            f'"{route_a}',
            f'{route_a}", "x',
        ):
            with self.subTest(route=route):
                code, output, err = _run(self.script, route)
                self.assertNotEqual(code, 0, f"обход whitelist принят: {route!r}")
                self.assertIn("unknown route", err)
                self.assertNotIn("matrix=", output)

    def test_empty_route_expands_to_all(self) -> None:
        code, output, err = _run(self.script, "")
        self.assertEqual(code, 0, err)
        matrix = json.loads(output.strip().split("matrix=", 1)[1])
        # Ровно объединение маршрутов всех chain-файлов, без дублей.
        self.assertEqual(matrix, self.routes)

    def test_whitelist_comes_from_chain_files(self) -> None:
        """Список ALL не дублируется в YAML: plan читает model_chain*.json."""
        self.assertIn("model_chains", self.script)
        self.assertIn("route_names", self.script)
        self.assertNotIn("kimi-k31-pro-nvidia", self.script)

    def test_workflow_guards(self) -> None:
        doc = yaml.safe_load(WF.read_text(encoding="utf-8")) or {}
        # Параллельный smoke не бомбит общий ключ всеми маршрутами.
        self.assertEqual(doc["jobs"]["smoke"]["strategy"]["max-parallel"], 3)
        # Один прогон check-models на набор, без гонки за переменную.
        self.assertIn("work-check-models-", doc["concurrency"]["group"])
        gate = doc["jobs"]["gate"]
        # gate сохраняет always() && !cancelled() (отменённый прогон не
        # публикует переменную), guard добавлен третьим слагаемым.
        self.assertEqual(
            gate["if"],
            f"${{{{ always() && !cancelled() && ({DISPATCH_REF_GUARD}) }}}}",
        )
        token = next(s for s in gate["steps"] if s.get("id") == "app")
        permissions = {k: v for k, v in token["with"].items() if k.startswith("permission-")}
        self.assertEqual(permissions, {"permission-actions": "write"})
        # actions:write нужен только App-токену, не GITHUB_TOKEN workflow.
        self.assertEqual(doc["permissions"], {"contents": "read"})


if __name__ == "__main__":
    unittest.main()
