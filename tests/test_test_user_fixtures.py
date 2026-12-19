"""Schema-тесты статических real-shape fixtures test-user (T51, ниты T73).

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

# Матрица API: open -> None|reopened, closed -> completed|not_planned.
# Любая другая пара -- ошибка снимка, а не «допустимое значение».
STATE_REASON_MATRIX = {
    "open": {None, "reopened"},
    "closed": {"completed", "not_planned"},
}

ISSUE_URL_RE = re.compile(
    r"^https://github\.com/free-autonomy-harness/(?P<repo>[A-Za-z0-9_.-]+)/issues/(?P<number>\d+)$"
)
CREATED_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

# parent-маркер спека требует ровно у этих форм (дословно, в одном экземпляре);
# у остальных fixtures его быть не должно.
PARENT_MARKERS = {
    "fah-core-180.json": "Родитель: free-autonomy-harness/harness-core#48",
    "fah-core-182.json": "Родитель: free-autonomy-harness/harness-core#48",
    "fah-core-244.json": "Родитель: free-autonomy-harness/harness-core#25",
    "fah-core-286.json": "Родитель: free-autonomy-harness/fah-core#25",
}

# #92-#99: спека требует ровно один ab-pair маркер на issue (четыре пары).
AB_PAIR_FIXTURES = {f"fah-core-{number}.json" for number in range(92, 100)}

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


def decoded_strings(value):
    """Все строки JSON-дерева (ключи и значения) после декодирования."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from decoded_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from decoded_strings(item)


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

                self.assertIn(fixture["state"], STATE_REASON_MATRIX)
                self.assertIn(
                    fixture["state_reason"],
                    STATE_REASON_MATRIX[fixture["state"]],
                    f"state={fixture['state']!r} несовместим с "
                    f"state_reason={fixture['state_reason']!r}",
                )

                self.assertIsInstance(fixture["labels"], list)
                label_names = []
                for label in fixture["labels"]:
                    self.assertIsInstance(label, dict)
                    self.assertEqual(set(label), {"name"})
                    self.assertIsInstance(label["name"], str)
                    self.assertTrue(label["name"])
                    self.assertEqual(label["name"], label["name"].strip())
                    label_names.append(label["name"])
                self.assertEqual(
                    len(label_names), len(set(label_names)), "дубли labels"
                )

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
        # Скан и raw-текста, и декодированных строк JSON: экранированные
        # последовательности не должны прятать секрет от проверки.
        for path in fixture_paths():
            fixture = json.loads(path.read_text(encoding="utf-8"))
            candidates = [("raw", path.read_text(encoding="utf-8"))]
            candidates += [("decoded", value) for value in decoded_strings(fixture)]
            for label, pattern in SECRET_PATTERNS:
                for source, text in candidates:
                    with self.subTest(
                        fixture=path.name, secret=label, source=source
                    ):
                        self.assertIsNone(
                            pattern.search(text),
                            f"{label}: похоже на настоящий секрет в "
                            f"{path.name} ({source})",
                        )

    def test_no_duplicate_fixtures(self):
        fixtures = load_fixtures()
        urls = [fixture["html_url"] for fixture in fixtures.values()]
        self.assertEqual(len(urls), len(set(urls)), "дубли по html_url")

        numbers = [
            (
                ISSUE_URL_RE.match(fixture["html_url"]).group("repo"),
                fixture["number"],
            )
            for fixture in fixtures.values()
        ]
        self.assertEqual(len(numbers), len(set(numbers)), "дубли repo+number")

        digests = [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in fixture_paths()
        ]
        self.assertEqual(len(digests), len(set(digests)), "побайтовые дубли файлов")

    def test_real_shape_markers_are_preserved_verbatim(self):
        fixtures = load_fixtures()

        # parent-маркер: ровно один там, где спека требует, и ни одного иначе.
        for name, fixture in fixtures.items():
            with self.subTest(fixture=name, marker="parent"):
                parents = re.findall(r"Родитель:[^\n]*", fixture["body"])
                expected = PARENT_MARKERS.get(name)
                if expected is None:
                    self.assertEqual(parents, [])
                else:
                    self.assertEqual(parents, [expected])

        # #244/#286: один и тот же marker key K (закрыты по-разному).
        keys_244 = [json.loads(m)["key"] for m in marker_keys(fixtures["fah-core-244.json"]["body"])]
        keys_286 = [json.loads(m)["key"] for m in marker_keys(fixtures["fah-core-286.json"]["body"])]
        self.assertEqual(len(keys_244), 1)
        self.assertEqual(len(keys_286), 1)
        self.assertEqual(keys_244, keys_286)

        # #92-#99: ровно один ab-pair на issue, четыре пары, пары не перепутаны.
        pairs = {}
        for name, fixture in fixtures.items():
            with self.subTest(fixture=name, marker="ab-pair"):
                markers = re.findall(r"<!-- ab-pair:(pair\d+) -->", fixture["body"])
                if name in AB_PAIR_FIXTURES:
                    self.assertEqual(
                        len(markers), 1, f"{name}: ожидался один ab-pair"
                    )
                    pairs.setdefault(markers[0], []).append(fixture["number"])
                else:
                    self.assertEqual(markers, [])
        self.assertEqual(len(pairs), 4)
        for marker, numbers in pairs.items():
            self.assertEqual(len(numbers), 2, f"{marker}: {numbers}")

    def test_fixtures_load_without_network(self):
        def no_network(*args, **kwargs):
            raise AssertionError("fixtures не должны требовать сеть")

        with mock.patch.object(socket, "socket", side_effect=no_network), \
                mock.patch.object(socket, "create_connection", side_effect=no_network), \
                mock.patch.object(socket, "getaddrinfo", side_effect=no_network):
            fixtures = load_fixtures()
        self.assertEqual(set(fixtures), EXPECTED_FIXTURES)


if __name__ == "__main__":
    unittest.main()
