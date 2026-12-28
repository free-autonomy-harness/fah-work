"""P2 work-audit5: read_phase_answer не читает symlink из container-writable out/.

out_dir фазы (plan/) смонтирован в недоверенный контейнер: симлинк
route-<name>-answer.md -> /host/file иначе уехал бы в plan.md/ответ модели.
Контракт прежний: нет/нечитаемый ответ -> ReviewFixRunError, нормальный файл
читается и strip'ается.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import review_fix_run  # noqa: E402


class ReadPhaseAnswerTest(unittest.TestCase):
    def test_regular_answer_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "route-r-answer.md").write_text("  plan text\n", encoding="utf-8")
            self.assertEqual(review_fix_run.read_phase_answer(out, "r"), "plan text")

    def test_symlink_answer_is_not_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "plan"
            out.mkdir()
            host_secret = root / "host-secret.txt"
            host_secret.write_text("HOST SECRET\n", encoding="utf-8")
            (out / "route-r-answer.md").symlink_to(host_secret)
            with self.assertRaises(review_fix_run.ReviewFixRunError) as ctx:
                review_fix_run.read_phase_answer(out, "r")
            self.assertIn("no final answer", str(ctx.exception))
            self.assertNotIn("HOST SECRET", str(ctx.exception))

    def test_symlink_parent_dir_is_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host = root / "host"
            host.mkdir()
            (host / "route-r-answer.md").write_text("HOST SECRET\n", encoding="utf-8")
            out = root / "out"
            out.mkdir()
            (out / "plan-link").symlink_to(host, target_is_directory=True)
            with self.assertRaises(review_fix_run.ReviewFixRunError):
                review_fix_run.read_phase_answer(out / "plan-link", "r")

    def test_directory_at_answer_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "route-r-answer.md").mkdir()
            with self.assertRaises(review_fix_run.ReviewFixRunError):
                review_fix_run.read_phase_answer(out, "r")


if __name__ == "__main__":
    unittest.main()
