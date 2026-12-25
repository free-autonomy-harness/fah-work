"""T123: per-candidate memory_mode wiring in Harness² (run_chain + agent.yml)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "agent.yml"

FIXTURE_LEVELS = {"fixture/assembler": 6, "fixture/cand-a": 3, "fixture/cand-b": 1}


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=True,
    )


def route(name: str, model: str) -> dict:
    return {
        "name": name,
        "provider": "nvidia",
        "model": model,
        "key_env": "NVIDIA_API_KEY",
        "timeout_seconds": 600,
    }


ROUTES = [
    route("asm", "fixture/assembler"),
    route("cand-a", "fixture/cand-a"),
    route("cand-b", "fixture/cand-b"),
]


class Harness2MemoryModesUnitTest(unittest.TestCase):
    def test_defaults_and_custom_split(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                run_chain.harness2_memory_modes(),
                {"modes": {"A": "retrieved", "B": "baseline"}, "override": None},
            )
        with mock.patch.dict(
            os.environ, {"HARNESS2_MEMORY_MODES": "playbook,shadow"}, clear=True
        ):
            self.assertEqual(
                run_chain.harness2_memory_modes(),
                {"modes": {"A": "playbook", "B": "shadow"}, "override": None},
            )

    def test_invalid_split_fails_closed(self) -> None:
        for bad in ("baseline,baseline", "retrieved,retrieved", "retrieved", "a,b,c"):
            with self.subTest(bad=bad):
                with mock.patch.dict(
                    os.environ, {"HARNESS2_MEMORY_MODES": bad}, clear=True
                ):
                    with self.assertRaises(run_chain.Harness2Error):
                        run_chain.harness2_memory_modes()

    def test_harness_memory_mode_override(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"HARNESS_MEMORY_MODE": "playbook", "HARNESS2_MEMORY_MODES": "retrieved,baseline"},
            clear=True,
        ):
            self.assertEqual(
                run_chain.harness2_memory_modes(),
                {"modes": {"A": "playbook", "B": "playbook"}, "override": "playbook"},
            )
        with mock.patch.dict(
            os.environ, {"HARNESS_MEMORY_MODE": "bogus"}, clear=True
        ):
            with self.assertRaises(run_chain.Harness2Error):
                run_chain.harness2_memory_modes()


class Harness2PerCandidatePromptIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        git(self.base, "init", "-q")
        git(self.base, "config", "user.name", "test")
        git(self.base, "config", "user.email", "test@local")
        (self.base / "README.md").write_text("base\n", encoding="utf-8")
        git(self.base, "add", "-A")
        git(self.base, "commit", "-qm", "base")
        self.workspace = self.root / "workspace"
        self.out = self.root / "out"
        self.out.mkdir()
        self.prompt_file = self.root / "prompt.txt"
        self.prompt_file.write_text("default task prompt", encoding="utf-8")
        self.chain_file = self.root / "chain.json"
        self.chain_file.write_text(json.dumps(ROUTES), encoding="utf-8")

        allowed = mock.patch.object(
            run_chain,
            "ALLOWED_NVIDIA_MODELS",
            run_chain.ALLOWED_NVIDIA_MODELS | set(FIXTURE_LEVELS),
        )
        allowed.start()
        self.addCleanup(allowed.stop)
        levels = mock.patch.object(
            run_chain, "MODEL_CAPABILITY_LEVELS", dict(FIXTURE_LEVELS)
        )
        levels.start()
        self.addCleanup(levels.stop)

    def argv(self) -> list[str]:
        return [
            "--chain", str(self.chain_file),
            "--prompt", str(self.prompt_file),
            "--base", str(self.base),
            "--workspace", str(self.workspace),
            "--out", str(self.out),
            "--target", "sandbox",
            "--issue", "7",
            "--base-sha", "a" * 40,
        ]

    def test_per_candidate_prompts_and_ab_report(self) -> None:
        h2 = self.out / "harness2"
        (h2 / "A").mkdir(parents=True)
        (h2 / "B").mkdir(parents=True)
        (h2 / "A" / "prompt.txt").write_text(
            "task prompt\n## Structured memory (reference only)\nlesson-1",
            encoding="utf-8",
        )
        (h2 / "A" / "memory.json").write_text(
            json.dumps({"lesson_ids": ["L-1"], "snapshot_sha256": "abc"}),
            encoding="utf-8",
        )
        (h2 / "B" / "prompt.txt").write_text("task prompt", encoding="utf-8")
        (h2 / "B" / "memory.json").write_text(
            json.dumps({"lesson_ids": []}),
            encoding="utf-8",
        )

        seen_prompts: dict[str, str] = {}

        def fake_preflight(r: dict, **_kw) -> dict:
            return {"exit": 0}

        def fake_run_route(r: dict, **kwargs) -> dict:
            rid = str(kwargs.get("route_id") or "")
            ws = Path(kwargs["workspace"])
            out_dir = Path(kwargs["out_dir"])
            ws.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            if rid.startswith("h2-A-"):
                seen_prompts["A"] = kwargs["prompt"]
                (ws / "a.txt").write_text("from A\n", encoding="utf-8")
                (out_dir / f"usage-{r['name']}.json").write_text(
                    json.dumps({"api_calls": 2, "estimated_cost_usd": 0.01}),
                    encoding="utf-8",
                )
            elif rid.startswith("h2-B-"):
                seen_prompts["B"] = kwargs["prompt"]
                (ws / "b.txt").write_text("from B\n", encoding="utf-8")
                (out_dir / f"usage-{r['name']}.json").write_text(
                    json.dumps({"api_calls": 1, "estimated_cost_usd": 0.005}),
                    encoding="utf-8",
                )
            else:
                (out_dir / f"route-{r['name']}-answer.md").write_text(
                    "DECISION: A\nCandidate A used memory lesson cleanly.\n",
                    encoding="utf-8",
                )
            return {"route": r["name"], "exit": 0}

        with (
            mock.patch.dict(os.environ, {"HARNESS2_ENABLED": "1"}, clear=False),
            mock.patch.object(run_chain, "preflight_route", side_effect=fake_preflight),
            mock.patch.object(run_chain, "run_route", side_effect=fake_run_route),
        ):
            rc = run_chain.main(self.argv())

        self.assertEqual(rc, 0)
        self.assertIn("Structured memory", seen_prompts["A"])
        self.assertNotIn("Structured memory", seen_prompts["B"])

        meta_a = json.loads((h2 / "A" / "meta.json").read_text(encoding="utf-8"))
        meta_b = json.loads((h2 / "B" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta_a["memory_mode"], "retrieved")
        self.assertEqual(meta_a["memory"]["lesson_ids"], ["L-1"])
        self.assertEqual(meta_b["memory_mode"], "baseline")

        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        ab = meta["harness2"]["ab_report"]
        self.assertEqual(ab["decision"], "A")
        self.assertEqual(ab["final_patch_source"], "A")
        self.assertEqual(ab["memory_modes"]["modes"], {"A": "retrieved", "B": "baseline"})
        by_name = {c["name"]: c for c in ab["candidates"]}
        self.assertEqual(by_name["A"]["memory_mode"], "retrieved")
        self.assertEqual(by_name["B"]["memory_mode"], "baseline")
        self.assertEqual(by_name["A"]["cost_usd"], 0.01)
        self.assertEqual(by_name["B"]["cost_usd"], 0.005)

    def test_override_ignores_per_candidate_prompts(self) -> None:
        h2 = self.out / "harness2"
        (h2 / "A").mkdir(parents=True)
        (h2 / "B").mkdir(parents=True)
        (h2 / "A" / "prompt.txt").write_text("per-cand A", encoding="utf-8")
        (h2 / "B" / "prompt.txt").write_text("per-cand B", encoding="utf-8")
        seen_prompts: dict[str, str] = {}

        def fake_run_route(r: dict, **kwargs) -> dict:
            rid = str(kwargs.get("route_id") or "")
            ws = Path(kwargs["workspace"])
            out_dir = Path(kwargs["out_dir"])
            ws.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            if rid.startswith("h2-A-"):
                seen_prompts["A"] = kwargs["prompt"]
                (ws / "a.txt").write_text("from A\n", encoding="utf-8")
            elif rid.startswith("h2-B-"):
                seen_prompts["B"] = kwargs["prompt"]
                (ws / "b.txt").write_text("from B\n", encoding="utf-8")
            else:
                (out_dir / f"route-{r['name']}-answer.md").write_text(
                    "DECISION: B\nB ok\n", encoding="utf-8"
                )
            return {"route": r["name"], "exit": 0}

        with (
            mock.patch.dict(
                os.environ,
                {"HARNESS2_ENABLED": "1", "HARNESS_MEMORY_MODE": "shadow"},
                clear=False,
            ),
            mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0}),
            mock.patch.object(run_chain, "run_route", side_effect=fake_run_route),
        ):
            rc = run_chain.main(self.argv())

        self.assertEqual(rc, 0)
        self.assertTrue(seen_prompts["A"].startswith("default task prompt"))
        self.assertTrue(seen_prompts["B"].startswith("default task prompt"))
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["harness2"]["memory_modes"]["override"], "shadow")


class AgentWorkflowPerCandidateMemoryTest(unittest.TestCase):
    def test_agent_workflow_wires_harness2_memory_modes(self) -> None:
        doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        steps = doc["jobs"]["agent"]["steps"]
        prompt_step = next(s for s in steps if s.get("name") == "Build prompt")
        chain_step = next(s for s in steps if s.get("name") == "Run Hermes model chain")
        self.assertEqual(
            prompt_step["env"]["HARNESS2_MEMORY_MODES"],
            "${{ vars.HARNESS2_MEMORY_MODES || '' }}",
        )
        self.assertEqual(
            chain_step["env"]["HARNESS2_MEMORY_MODES"],
            "${{ vars.HARNESS2_MEMORY_MODES || '' }}",
        )
        self.assertIn("out/harness2/${cand}", prompt_step["run"])


if __name__ == "__main__":
    unittest.main()
