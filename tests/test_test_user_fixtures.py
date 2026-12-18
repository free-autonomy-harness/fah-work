"""Schema-тесты статических real-shape fixtures test-user (T51).

Fixtures в ``tests/fixtures/testuser_real/`` -- read-only снимки реальных
GitHub issues (TESTUSER_ACCURACY.md §6.1 / Приложение B). Fixture -- это вход:
ожидаемые результаты (resolved/completed/duplicate_of/...) живут в тестах,
а не в JSON. Этот модуль не ходит в сеть и ничего не пишет в GitHub: он
читает только локальные файлы.
"""

import hashlib
import json
import re
import socket
import unittest
from pathlib import Path
from unittest import mock

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "testuser_real"

# Поля ровно как у GitHub API issue (Приложение B); ничего своего не добавляем.
REQUIRED_FIELDS = {
    "number",
    "title",
    "body",
    "state",
    "state_reason",
    "labels",
    "created_at",
    "html_url",
}

# Реальные формы §6.1: #244/#286, пары #92-#99, #180/#182, legacy #64 и
# #48/#25 для acceptance A6.
EXPECTED_FIXTURES = {
    "fah-core-244.json",
    "fah-core-286.json",
    "fah-core-92.json",
    "fah-core-93.json",
    "fah-core-94.json",
    "fah-core-95.json",
    "fah-core-96.json",
    "fah-core-97.json",
    "fah-core-98.json",
    "fah-core-99.json",
    "fah-core-180.json",
    "fah-core-182.json",
    "fah-core-64.json",
    "fah-core-48.json",
    "fah-core-25.json",
}

ISSUE_URL_RE = re.compile(
    r"^https://github\.com/free-autonomy-harness/(?P<repo>[A-Za-z0-9_.-]+)/issues/(?P<number>\d+)$"
)
CREATED_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
STATE_REASONS = {None, "completed", "not_planned", "reopened"}

# Настоящие креды, а не прозаические слова "token"/"secret" в теле issue.
SECRET_PATTERNS = [
    ("github token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("nvidia key", re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}\b")),
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("google api key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer header", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b")),
]


def fixture_paths():
    return sorted(FIXTURES_DIR.glob("*.json"))


def load_fixtures():
    loaded = {}
    for path in fixture_paths():
        loaded[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def marker_keys(body):
    """Key'и из HTML-маркеров harness-test-user-request."""
    return re.findall(
        r'<!--\s*harness-test-user-request v1 (\{.*?\})\s*-->', body, re.S
    )


class TestTestUserFixtures(unittest.TestCase):
    def test_fixtures_directory_has_exactly_the_expected_forms(self):
        self.assertEqual(
            {path.name for path in fixture_paths()},
            EXPECTED_FIXTURES,
            "набор real-shape fixtures разошёлся с матрицей §6.1",
        )

    def test_each_fixture_is_valid_json_with_exact_api_fields(self):
        fixtures = load_fixtures()
        self.assertTrue(fixtures)
        for name, fixture in fixtures.items():
            with self.subTest(fixture=name):
                self.assertIsInstance(fixture, dict)
                self.assertEqual(
                    set(fixture),
                    REQUIRED_FIELDS,
                    "fixture = вход: только API-поля, без ожидаемых результатов",
                )

    def test_field_types_and_values_match_api_shape(self):
        for name, fixture in load_fixtures().items():
            with self.subTest(fixture=name):
                self.assertIsInstance(fixture["number"], int)
                self.assertNotIsInstance(fixture["number"], bool)
                self.assertGreater(fixture["number"], 0)

                self.assertIsInstance(fixture["title"], str)
                self.assertTrue(fixture["title"].strip())

                self.assertIsInstance(fixture["body"], str)

                self.assertIn(fixture["state"], {"open", "closed"})
                self.assertIn(fixture["state_reason"], STATE_REASONS)

                self.assertIsInstance(fixture["labels"], list)
                for label in fixture["labels"]:
                    self.assertEqual(set(label), {"name"})
                    self.assertIsInstance(label["name"], str)
                    self.assertTrue(label["name"])

                self.assertIsInstance(fixture["created_at"], str)
                self.assertRegex(fixture["created_at"], CREATED_AT_RE)

                self.assertIsInstance(fixture["html_url"], str)
                match = ISSUE_URL_RE.match(fixture["html_url"])
                self.assertIsNotNone(
                    match, f"не issue-URL: {fixture['html_url']!r}"
                )
                self.assertEqual(int(match.group("number")), fixture["number"])

    def test_file_name_identifies_repo_and_issue(self):
        for name, fixture in load_fixtures().items():
            with self.subTest(fixture=name):
                repo = ISSUE_URL_RE.match(fixture["html_url"]).group("repo")
                self.assertEqual(name, f"{repo}-{fixture['number']}.json")

    def test_no_secret_shaped_strings(self):
        for path in fixture_paths():
            text = path.read_text(encoding="utf-8")
            for label, pattern in SECRET_PATTERNS:
                with self.subTest(fixture=path.name, secret=label):
                    self.assertIsNone(
                        pattern.search(text),
                        f"{label}: похоже на настоящий секрет в {path.name}",
                    )

    def test_no_duplicate_fixtures(self):
        fixtures = load_fixtures()
        urls = [fixture["html_url"] for fixture in fixtures.values()]
        self.assertEqual(len(urls), len(set(urls)), "дубли по html_url")

        numbers = [
            (fixture["html_url"].rsplit("/", 2)[-2], fixture["number"])
            for fixture in fixtures.values()
        ]
        self.assertEqual(len(numbers), len(set(numbers)), "дубли repo+number")

        digests = [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in fixture_paths()
        ]
        self.assertEqual(len(digests), len(set(digests)), "побайтовые дубли файлов")

    def test_real_shape_markers_are_preserved_verbatim(self):
        fixtures = load_fixtures()

        # #244/#286: один и тот же marker key K (закрыты по-разному).
        keys_244 = [json.loads(m)["key"] for m in marker_keys(fixtures["fah-core-244.json"]["body"])]
        keys_286 = [json.loads(m)["key"] for m in marker_keys(fixtures["fah-core-286.json"]["body"])]
        self.assertEqual(len(keys_244), 1)
        self.assertEqual(keys_244, keys_286)

        # #180/#182: parent-маркер старого имени репо сохранён дословно.
        for name in ("fah-core-180.json", "fah-core-182.json"):
            self.assertIn(
                "Родитель: free-autonomy-harness/harness-core#48",
                fixtures[name]["body"],
            )

        # #64: legacy-форма без parent-маркера.
        self.assertNotIn("Родитель:", fixtures["fah-core-64.json"]["body"])

        # #92-#99: четыре пары ab-pair, пары не перепутаны.
        pairs = {}
        for number in range(92, 100):
            body = fixtures[f"fah-core-{number}.json"]["body"]
            markers = re.findall(r"<!-- ab-pair:(pair\d+) -->", body)
            self.assertEqual(len(markers), 1, f"#{number}: ожидался один ab-pair")
            pairs.setdefault(markers[0], []).append(number)
        self.assertEqual(len(pairs), 4)
        for marker, numbers in pairs.items():
            self.assertEqual(len(numbers), 2, f"{marker}: {numbers}")

    def test_fixtures_load_without_network(self):
        def no_network(*args, **kwargs):
            raise AssertionError("fixtures не должны требовать сеть")

        with mock.patch.object(socket, "socket", side_effect=no_network), \
                mock.patch.object(socket, "create_connection", side_effect=no_network):
            fixtures = load_fixtures()
        self.assertEqual(set(fixtures), EXPECTED_FIXTURES)


if __name__ == "__main__":
    unittest.main()
