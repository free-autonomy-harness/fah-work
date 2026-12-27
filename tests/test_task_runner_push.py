"""E2E push-гейта task-runner: bare remote, фейковый curl, без сети.

Шаги ``Verify push target ref`` и ``Push new head (PR kinds)`` гоняются как
есть из task-runner.yml:

  * open PR с head == ожидаемому -> verify ok, push даёт новый commit в ТУ ЖЕ
    ветку bare remote, patch применён;
  * closed PR / сдвинувшийся head / main / default / чужая ветка -> verify
    fail, remote не меняется;
  * пустой patch -> push fail;
  * TASK_TOKEN не попадает ни в stdout/stderr, ни в .git/config.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "task-runner.yml"
REPO = "free-autonomy-harness/fah-work"
PR = 56
BRANCH = "fix/retry"
OTHER_SHA = "f" * 40
# Синтетический маркер, собранный в рантайме: не выглядит как живой токен.
TOKEN = "sentinel" + "-task-token-value-123"


def workflow_step(name: str) -> dict:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for step in doc["jobs"]["task"]["steps"]:
        if step.get("name") == name:
            return step
    raise AssertionError(f"workflow step not found: {name}")


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


# Фейковый curl: отдаёт только два GitHub API JSON'а, которые читает гейт.
FAKE_CURL = '''\
#!/usr/bin/env python3
"""Fake curl for the push gate: writes canned PR/repo JSON to -o FILE."""
import json
import os
import sys

args = sys.argv[1:]
# P3: токен не должен быть в argv curl -- тест сверяет записанный argv.
argv_log = os.environ.get("FAKE_CURL_ARGV")
if argv_log:
    with open(argv_log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(args) + "\\n")
out = None
url = None
index = 0
while index < len(args):
    arg = args[index]
    if arg == "-K":
        # Конфиг заголовков идёт stdin'ом (-K -): вычитываем его, как curl.
        sys.stdin.read()
        index += 2
        continue
    if arg == "-o":
        out = args[index + 1]
        index += 2
        continue
    if arg == "-H":
        index += 2
        continue
    if arg.startswith("-"):
        index += 1
        continue
    url = arg
    index += 1
if out is None or url is None:
    sys.exit("fake curl: expected a URL and -o FILE")
if "/pulls/" in url:
    data = json.loads(os.environ["FAKE_PR_JSON"])
else:
    data = json.loads(os.environ["FAKE_REPO_JSON"])
with open(out, "w", encoding="utf-8") as handle:
    json.dump(data, handle)
'''


class PushGateE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "work").symlink_to(ROOT, target_is_directory=True)

        # Bare remote с исходным head в ветке PR.
        self.remote = self.root / "remote.git"
        subprocess.run(
            ["git", "init", "-q", "--bare", "-b", BRANCH, str(self.remote)],
            check=True,
        )
        seed = self.root / "seed"
        subprocess.run(
            ["git", "init", "-q", "-b", BRANCH, str(seed)], check=True
        )
        git(seed, "config", "user.name", "test")
        git(seed, "config", "user.email", "test@example.com")
        (seed / "app.txt").write_text("old\n", encoding="utf-8")
        git(seed, "add", "-A")
        git(seed, "commit", "-qm", "old head")
        git(seed, "remote", "add", "origin", str(self.remote))
        git(seed, "push", "-q", "origin", BRANCH)
        self.old_head = git(seed, "rev-parse", "HEAD")

        # Target clone на старом head + patch агента.
        self.target = self.root / "target"
        subprocess.run(
            ["git", "clone", "-q", "-b", BRANCH, str(self.remote), str(self.target)],
            check=True,
        )
        git(self.target, "config", "user.name", "test")
        git(self.target, "config", "user.email", "test@example.com")
        self.out = self.root / "out"
        self.out.mkdir()
        (self.target / "app.txt").write_text("old\nfixed\n", encoding="utf-8")
        (self.out / "patch.diff").write_text(
            git(self.target, "diff") + "\n", encoding="utf-8"
        )
        git(self.target, "checkout", "--", "app.txt")

        self.runner_temp = self.root / "runner-temp"
        self.runner_temp.mkdir()
        self.fakebin = self.root / "fakebin"
        self.fakebin.mkdir()
        curl = self.fakebin / "curl"
        curl.write_text(FAKE_CURL, encoding="utf-8")
        curl.chmod(0o755)

        self.curl_argv_log = self.root / "curl-argv.jsonl"
        self.default_env = {
            "PATH": f"{self.fakebin}:{os.environ['PATH']}",
            "RUNNER_TEMP": str(self.runner_temp),
            "TASK_TOKEN": TOKEN,
            "REPO": REPO,
            "PR": str(PR),
            "HEAD_REF": BRANCH,
            "OLD_HEAD": self.old_head,
            # git config env-протокол: remote https://github.com/<repo>.git
            # переписывается на локальный bare remote, сеть не нужна.
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.file://{self.remote}.insteadOf",
            "GIT_CONFIG_VALUE_0": f"https://github.com/{REPO}.git",
            "FAKE_CURL_ARGV": str(self.curl_argv_log),
            "FAKE_PR_JSON": json.dumps(
                {"state": "open", "head": {"sha": self.old_head, "ref": BRANCH}}
            ),
            "FAKE_REPO_JSON": json.dumps({"default_branch": "main"}),
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_step(
        self, name: str, env: dict | None = None
    ) -> subprocess.CompletedProcess:
        merged = dict(os.environ)
        merged.pop("PYTHONPATH", None)
        merged.update(self.default_env)
        merged.update(env or {})
        return subprocess.run(
            ["bash", "-c", workflow_step(name)["run"]],
            cwd=self.root,
            capture_output=True,
            text=True,
            env=merged,
            check=False,
        )

    def remote_head(self) -> str:
        return git(self.remote, "rev-parse", BRANCH)

    def assert_no_token(self, result: subprocess.CompletedProcess) -> None:
        self.assertNotIn(TOKEN, result.stdout)
        self.assertNotIn(TOKEN, result.stderr)

    def assert_verify_rejected(
        self, env: dict, contains: str = ""
    ) -> subprocess.CompletedProcess:
        result = self.run_step("Verify push target ref", env)
        self.assertNotEqual(result.returncode, 0)
        if contains:
            self.assertIn(contains, result.stderr)
        self.assert_no_token(result)
        self.assertEqual(self.remote_head(), self.old_head)
        return result

    def test_open_pr_at_expected_head_pushes_the_patch(self) -> None:
        early = self.run_step("Verify push target ref (early)")
        self.assertEqual(early.returncode, 0, early.stderr)
        self.assertIn("push ref verified", early.stdout)
        self.assert_no_token(early)

        verify = self.run_step("Verify push target ref")
        self.assertEqual(verify.returncode, 0, verify.stderr)
        self.assertIn("push ref verified", verify.stdout)
        # P3: TASK_TOKEN не попадает в argv ни одного вызова curl (ранний и
        # финальный verify) -- только в stdin конфига (-K -).
        argv_lines = self.curl_argv_log.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(argv_lines), 4)
        for line in argv_lines:
            self.assertNotIn(TOKEN, line)
            self.assertIn("-K", json.loads(line))

        push = self.run_step("Push new head (PR kinds)")
        self.assertEqual(push.returncode, 0, push.stderr)
        for result in (verify, push):
            self.assert_no_token(result)

        new_head = self.remote_head()
        self.assertNotEqual(new_head, self.old_head)
        self.assertEqual(git(self.remote, "rev-list", "--count", BRANCH), "2")

        checkout = self.root / "checkout"
        subprocess.run(
            ["git", "clone", "-q", "-b", BRANCH, str(self.remote), str(checkout)],
            check=True,
        )
        self.assertEqual(
            (checkout / "app.txt").read_text(encoding="utf-8"), "old\nfixed\n"
        )
        # Токен не осел в конфиге target: helper хранит ссылку на env.
        config = (self.target / ".git" / "config").read_text(encoding="utf-8")
        self.assertNotIn(TOKEN, config)
        self.assertIn("${TASK_TOKEN}", config)

    def test_main_branch_is_rejected(self) -> None:
        self.assert_verify_rejected(
            {
                "HEAD_REF": "main",
                "FAKE_PR_JSON": json.dumps(
                    {"state": "open", "head": {"sha": self.old_head, "ref": "main"}}
                ),
            },
            contains="protected",
        )

    def test_default_branch_is_rejected(self) -> None:
        self.assert_verify_rejected(
            {"FAKE_REPO_JSON": json.dumps({"default_branch": BRANCH})},
            contains="default branch",
        )

    def test_foreign_pr_head_branch_is_rejected(self) -> None:
        self.assert_verify_rejected(
            {
                "FAKE_PR_JSON": json.dumps(
                    {
                        "state": "open",
                        "head": {"sha": self.old_head, "ref": "someone/else"},
                    }
                )
            },
            contains="live PR head ref",
        )

    def test_closed_pr_is_rejected(self) -> None:
        self.assert_verify_rejected(
            {
                "FAKE_PR_JSON": json.dumps(
                    {
                        "state": "closed",
                        "head": {"sha": self.old_head, "ref": BRANCH},
                    }
                )
            },
            contains="not open",
        )

    def test_early_check_rejects_closed_pr_before_the_chain(self) -> None:
        """Гонка review-fix: PR смержен во время прогона.

        Ранний чек (сразу после checkout'а, до агентской цепи) обязан отклонить
        устаревшую спеку за секунды — с тем же вердиктом, что и финальный.
        """
        result = self.run_step(
            "Verify push target ref (early)",
            {
                "FAKE_PR_JSON": json.dumps(
                    {
                        "state": "closed",
                        "head": {"sha": self.old_head, "ref": BRANCH},
                    }
                )
            },
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not open", result.stderr)
        self.assert_no_token(result)
        self.assertEqual(self.remote_head(), self.old_head)

    def test_moved_pr_head_is_rejected_without_echo(self) -> None:
        result = self.assert_verify_rejected(
            {
                "FAKE_PR_JSON": json.dumps(
                    {"state": "open", "head": {"sha": OTHER_SHA, "ref": BRANCH}}
                )
            },
            contains="moved",
        )
        self.assertNotIn(OTHER_SHA, result.stderr)
        self.assertNotIn(self.old_head, result.stderr)

    def test_empty_patch_is_not_pushed(self) -> None:
        (self.out / "patch.diff").write_text("", encoding="utf-8")
        result = self.run_step("Push new head (PR kinds)")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no patch", result.stderr)
        self.assert_no_token(result)
        self.assertEqual(self.remote_head(), self.old_head)


if __name__ == "__main__":
    unittest.main()
