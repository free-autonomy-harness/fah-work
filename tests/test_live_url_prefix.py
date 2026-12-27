"""Base-префикс allowlist browser probe из live_url проекта."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import live_url_prefix as lup  # noqa: E402


class LiveUrlPrefixTest(unittest.TestCase):
    def test_base_url_with_slash_is_kept(self) -> None:
        self.assertEqual(
            lup.live_url_prefix("https://free-autonomy-harness.github.io/fain/"),
            "https://free-autonomy-harness.github.io/fain/",
        )

    def test_project_page_is_truncated_to_base_path(self) -> None:
        # Каждый живой проект daily имеет свой base-путь, не только fain.
        self.assertEqual(
            lup.live_url_prefix(
                "https://free-autonomy-harness.github.io/fah-console/index.html"
            ),
            "https://free-autonomy-harness.github.io/fah-console/",
        )

    def test_dotless_last_segment_is_a_project_directory(self) -> None:
        # Ревью #122: без завершающего / префикс не должен сужаться до host/.
        self.assertEqual(
            lup.live_url_prefix("https://free-autonomy-harness.github.io/fah-console"),
            "https://free-autonomy-harness.github.io/fah-console/",
        )
        self.assertEqual(lup.live_url_prefix("https://host/a/b"), "https://host/a/b/")

    def test_query_and_fragment_are_dropped(self) -> None:
        self.assertEqual(
            lup.live_url_prefix("https://host/fain/settings.html?token=x#top"),
            "https://host/fain/",
        )

    def test_origin_only_url_gets_root_prefix(self) -> None:
        self.assertEqual(lup.live_url_prefix("https://example.com"), "https://example.com/")

    def test_prefix_is_idempotent(self) -> None:
        once = lup.live_url_prefix("https://host/a/b/page")
        self.assertEqual(lup.live_url_prefix(once), once)

    def test_cli_prints_prefix(self) -> None:
        self.assertEqual(lup.main(["https://host/fain/"]), 0)

    def test_cli_rejects_non_https(self) -> None:
        self.assertEqual(lup.main(["http://host/fain/"]), 2)

    def test_cli_requires_one_argument(self) -> None:
        self.assertEqual(lup.main([]), 2)


if __name__ == "__main__":
    unittest.main()
