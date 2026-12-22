"""model_chains.py: единый источник маршрутов из всех scripts/model_chain*.json.

Регрессия: plan в check-models и smoke_model знали только основной
model_chain.json, поэтому маршрут из дополнительной цепочки (freellmapi)
падал как «unknown route: freellmapi-auto» (живой run 50862221779).
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model_chains import (  # noqa: E402
    chain_files,
    resolve_chain_for_route,
    route_names,
)


def _chain(*names: str) -> list[dict[str, str]]:
    return [{"name": name} for name in names]


class ModelChainsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, name: str, *routes: str) -> Path:
        path = self.dir / name
        path.write_text(json.dumps(_chain(*routes)), encoding="utf-8")
        return path

    def test_chain_files_use_glob_and_put_primary_first(self) -> None:
        self.write("model_chain.json", "route-main")
        self.write("model_chain.freellmapi.json", "route-free")
        self.write("model_chain.z-extra.json", "route-extra")
        # Не chain-файлы: не подходят под model_chain*.json.
        self.write("models.json", "route-other")
        (self.dir / "model_chain.json.bak").write_text("[]", encoding="utf-8")

        names = [path.name for path in chain_files(self.dir)]

        self.assertEqual(
            names,
            ["model_chain.json", "model_chain.freellmapi.json", "model_chain.z-extra.json"],
        )

    def test_only_primary_chain_is_ok(self) -> None:
        """Дополнительных файлов может не быть: основной один — штатно."""
        primary = self.write("model_chain.json", "route-a")

        self.assertEqual(chain_files(self.dir), [primary])
        self.assertEqual(route_names(self.dir), ["route-a"])

    def test_empty_directory_is_an_error(self) -> None:
        """Не тихий пустой набор: нечем проверять результаты smoke."""
        with self.assertRaises(FileNotFoundError):
            chain_files(self.dir)
        with self.assertRaises(FileNotFoundError):
            route_names(self.dir)

    def test_missing_primary_with_secondary_is_an_error(self) -> None:
        self.write("model_chain.freellmapi.json", "route-b")

        with self.assertRaises(FileNotFoundError):
            chain_files(self.dir)
        with self.assertRaises(FileNotFoundError):
            route_names(self.dir)

    def test_route_names_union_without_duplicates(self) -> None:
        self.write("model_chain.json", "route-a", "route-b")
        self.write("model_chain.freellmapi.json", "route-c", "route-a")

        self.assertEqual(route_names(self.dir), ["route-a", "route-b", "route-c"])

    def test_resolve_route_from_primary_chain(self) -> None:
        primary = self.write("model_chain.json", "route-a")
        self.write("model_chain.freellmapi.json", "route-b")

        resolved = resolve_chain_for_route("route-a", self.dir)

        self.assertIsNotNone(resolved)
        self.assertEqual(resolved[0], primary)

    def test_resolve_route_from_secondary_chain(self) -> None:
        self.write("model_chain.json", "route-a")
        secondary = self.write("model_chain.freellmapi.json", "route-b")

        resolved = resolve_chain_for_route("route-b", self.dir)

        self.assertIsNotNone(resolved)
        self.assertEqual(resolved[0], secondary)

    def test_resolve_missing_route_is_none(self) -> None:
        self.write("model_chain.json", "route-a")

        self.assertIsNone(resolve_chain_for_route("route-absent", self.dir))

    def test_duplicate_route_prefers_primary_and_warns(self) -> None:
        primary = self.write("model_chain.json", "route-a")
        self.write("model_chain.freellmapi.json", "route-a")
        warnings: list[str] = []

        resolved = resolve_chain_for_route("route-a", self.dir, warn=warnings.append)

        self.assertIsNotNone(resolved)
        self.assertEqual(resolved[0], primary)
        self.assertEqual(len(warnings), 1)
        self.assertIn("route-a", warnings[0])
        self.assertIn("model_chain.freellmapi.json", warnings[0])
        self.assertIn("model_chain.json", warnings[0])

    def test_duplicate_among_secondary_files_is_alphabetical_and_warns(self) -> None:
        self.write("model_chain.json", "route-x")
        first = self.write("model_chain.a.json", "route-a")
        self.write("model_chain.b.json", "route-a")
        warnings: list[str] = []

        resolved = resolve_chain_for_route("route-a", self.dir, warn=warnings.append)

        self.assertIsNotNone(resolved)
        self.assertEqual(resolved[0], first)
        self.assertEqual(len(warnings), 1)

    def test_unique_route_does_not_warn(self) -> None:
        self.write("model_chain.json", "route-a")
        warnings: list[str] = []

        resolve_chain_for_route("route-a", self.dir, warn=warnings.append)

        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
