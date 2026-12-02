import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from types import SimpleNamespace

from prover_store import ProofPyramidStore
from run_prover import (
    append_log,
    ensure_root_node,
    get_next_step,
    read_recent_logs,
    strip_formatted_proof_section,
    update_rolling_summary,
)


def seed_test_primes(store: ProofPyramidStore) -> None:
    ensure_root_node(store, "Euclid's Theorem: There are infinitely many prime numbers.")
    store.insert_node("n_0002", "definition", "Prime definition", level=0, status="assumed", verification_level="axiom")
    store.insert_node("n_0003", "known_theorem", "Prime divisor exists", level=0, status="assumed", verification_level="axiom")


class TestProofPyramid(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test.db"
        self.store = ProofPyramidStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp_dir.cleanup()

    def test_seed_p_vs_np_and_validate(self) -> None:
        ensure_root_node(self.store, "Determine whether P = NP.")
        overview = self.store.get_overview()
        self.assertEqual(overview["next_node_id"], "n_0002")
        self.assertEqual(overview["root_node"]["id"], "n_0001")
        self.assertEqual(overview["node_counts"]["open"], 1)

        validation = self.store.validate_dag("n_0001")
        self.assertTrue(validation["ok"])
        self.assertFalse(validation["root_proven"])

    def test_seed_inf_primes_and_soundness_gate(self) -> None:
        seed_test_primes(self.store)

        # Cannot mark root n_0001 proven with no proof_or_notes / unproven deps
        res_empty = self.store.update_node_status("n_0001", "proven")
        self.assertFalse(res_empty["ok"])

        # Add subgoal n_0004 and attach n_0001 -> n_0004
        n4 = self.store.next_node_id()
        self.assertEqual(n4, "n_0004")
        ins = self.store.insert_node(
            n4,
            kind="lemma",
            level=5,
            statement="For any finite list of primes, N = prod(primes) + 1 has a prime factor outside the list.",
            depends_on_ids=["n_0002", "n_0003"],
        )
        self.assertTrue(ins["ok"])
        edge_res = self.store.add_edge("n_0001", n4, role="requires")
        self.assertTrue(edge_res["ok"])

        # Root cannot be proven while n_0004 is open
        blocked = self.store.update_node_status(
            "n_0001",
            "proven",
            proof_or_notes="Follows immediately from n_0004.",
        )
        self.assertFalse(blocked["ok"])

        # n_0004 is actionable because n_0002 and n_0003 are assumed
        actionable_ids = [n["id"] for n in self.store.get_actionable_frontier()]
        self.assertIn(n4, actionable_ids)
        self.assertNotIn("n_0001", actionable_ids)

        # Approve n_0004 via critic review + promotion
        rev = self.store.record_review(n4, "critic", "approve", "Sound contradiction step.")
        self.assertTrue(rev["ok"])
        promote_n4 = self.store.update_node_status(
            n4,
            "proven",
            proof_or_notes="Every prime p_i divides prod(primes), so p_i cannot divide N = prod(primes)+1.",
            verification_level="llm_reviewed",
        )
        self.assertTrue(promote_n4["ok"])

        # Now n_0001 can be marked proven
        promote_root = self.store.update_node_status(
            "n_0001",
            "proven",
            proof_or_notes="By n_0004 no finite set contains all primes.",
            verification_level="llm_reviewed",
        )
        self.assertTrue(promote_root["ok"])
        self.assertTrue(self.store.validate_dag("n_0001")["root_proven"])

    def test_cycle_detection_on_add_edge(self) -> None:
        self.store.insert_node("n_0001", "theorem", "Apex", level=10)
        self.store.insert_node("n_0002", "lemma", "Mid", level=5)
        self.store.insert_node("n_0003", "subgoal", "Leaf", level=1)

        self.assertTrue(self.store.add_edge("n_0001", "n_0002")["ok"])
        self.assertTrue(self.store.add_edge("n_0002", "n_0003")["ok"])

        cycle = self.store.add_edge("n_0003", "n_0001")
        self.assertFalse(cycle["ok"])
        self.assertIn("Cycle detected", cycle["error"])

    def test_alternative_or_branching(self) -> None:
        self.store.insert_node("n_0001", "theorem", "Apex", level=10)
        self.store.insert_node("n_0002", "strategy", "Strategy A", level=8)
        self.store.insert_node("n_0003", "strategy", "Strategy B", level=8)
        self.store.add_edge("n_0001", "n_0002", role="alternative")
        self.store.add_edge("n_0001", "n_0003", role="alternative")

        # Cannot prove n_0001 while neither alternative is proven
        self.assertFalse(
            self.store.update_node_status("n_0001", "proven", proof_or_notes="Wait")["ok"]
        )

        # Prune Strategy A, prove Strategy B
        self.assertTrue(
            self.store.update_node_status("n_0002", "pruned", prune_reason="Relativizes")["ok"]
        )
        self.assertTrue(
            self.store.update_node_status(
                "n_0003",
                "proven",
                proof_or_notes="Complete non-relativizing derivation from base axioms.",
            )["ok"]
        )
        self.assertTrue(
            self.store.update_node_status(
                "n_0001", "proven", proof_or_notes="Established via Strategy B (n_0003)."
            )["ok"]
        )

    def test_sandbox_execution_and_restrictions(self) -> None:
        seed_test_primes(self.store)
        good_code = """
```python
nid = store.next_node_id()
res = store.insert_node(nid, "subgoal", "Construct product plus one", level=4, depends_on_ids=["n_0002"])
ids = sorted([n["id"] for n in store.search_nodes()])
print(nid, res["ok"], len(ids))
```
"""
        out = self.store.run_model_code(good_code)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["stdout"], ["n_0004 True 4"])

        bad_import = "```python\nimport os\n```"
        self.assertFalse(self.store.run_model_code(bad_import)["ok"])

        bad_conn = "```python\nstore.conn.execute('DROP TABLE nodes')\n```"
        self.assertFalse(self.store.run_model_code(bad_conn)["ok"])

        bad_dunder = "```python\nprint(().__class__)\n```"
        self.assertFalse(self.store.run_model_code(bad_dunder)["ok"])

    def test_compact_log_reader_and_cli_seed_only(self) -> None:
        log_path = Path(self.tmp_dir.name) / "log.txt"
        log_path.write_text(
            json.dumps(
                {
                    "step": 1,
                    "role": "proposer",
                    "exec_result": {"ok": True, "stdout": ["ok"]},
                    "model_output": "Proposed lemma n_0008\n" + ("x" * 500),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        logs = read_recent_logs(log_path, limit=5)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["role"], "proposer")
        self.assertLessEqual(len(logs[0]["summary"]), 240)

        cli_db = Path(self.tmp_dir.name) / "cli_test.db"
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent / "run_prover.py"),
                "--db",
                str(cli_db),
                "--problem",
                "p_vs_np",
                "--seed-only",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("DAG Validation", proc.stdout)
        self.assertIn("n_0001", proc.stdout)

    def test_tail_seek_large_log_and_rolling_summary(self) -> None:
        # 1. Tail-seek test (> 70 KB log file)
        log_path = Path(self.tmp_dir.name) / "large_log.txt"
        lines = []
        for i in range(1, 201):
            lines.append(
                json.dumps(
                    {
                        "step": i,
                        "role": "proposer",
                        "exec_result": {"ok": True, "stdout": []},
                        "model_output": f"Step {i} summary " + ("a" * 350),
                    }
                )
            )
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertGreater(log_path.stat().st_size, 70000)
        tail = read_recent_logs(log_path, limit=4)
        self.assertEqual([entry["step"] for entry in tail], [197, 198, 199, 200])

        # 2. Delta query + recursive rolling summary update with fake client
        ensure_root_node(self.store, "Determine whether P = NP.")
        n2 = self.store.next_node_id()
        self.store.insert_node(
            n2,
            kind="strategy",
            level=8,
            statement="Explore geometric complexity theory approach.",
            summary="GCT strategy",
        )
        self.store.add_edge("n_0001", n2, role="alternative")

        class FakeModels:
            def generate_content(self, model, contents, config):
                payload = json.loads(contents)
                self.last_payload = payload
                return SimpleNamespace(
                    text=f"Active Strategies: {n2} GCT on n_0001.",
                    usage_metadata=SimpleNamespace(total_token_count=42),
                )

        fake_models = FakeModels()
        fake_client = SimpleNamespace(models=fake_models)

        summary, tokens, updated = update_rolling_summary(
            fake_client, "fake-model", self.store
        )
        self.assertTrue(updated)
        self.assertEqual(tokens, 42)
        self.assertIn(n2, summary)
        self.assertIn("10", fake_models.last_payload["level_histogram"])

        overview = self.store.get_overview()
        self.assertEqual(overview["rolling_summary"], summary)
        self.assertTrue(any(n["id"] == n2 for n in overview["top_skeleton"]))

        # Running again immediately with no new DAG changes skips LLM call
        _, tokens2, updated2 = update_rolling_summary(
            fake_client, "fake-model", self.store
        )
        self.assertFalse(updated2)
        self.assertEqual(tokens2, 0)

    def test_markdown_dual_log_and_persistent_step(self) -> None:
        txt_log = Path(self.tmp_dir.name) / "log.txt"
        md_log = Path(self.tmp_dir.name) / "log.md"

        # Starts at step 1 on empty DB and log
        self.assertEqual(get_next_step(self.store, txt_log), 1)

        entry = {
            "timestamp": "2026-12-01T21:00:00+00:00",
            "step": 3,
            "role": "proposer",
            "model": "gemini-3.5-flash-lite",
            "tokens_used": 120,
            "exec_result": {"ok": True, "stdout": ["Inserted n_0008"]},
            "model_output": (
                "### Subgoal\nLet $P \\neq NP$.\n"
                "```python\n"
                "store.update_node_status('n_0008', 'proven', proof_or_notes='Line 1')\n"
                "```\n\n"
                "### Formatted Proof / Notes\n"
                "For `n_0008`: let $\\epsilon > 0$ and $NW_f(x, r)$."
            ),
        }
        append_log(txt_log, entry, md_path=md_log)

        # log.md keeps the full formatted section for human reading
        md_text = md_log.read_text(encoding="utf-8")
        self.assertIn("# Proof Pyramid Run Log", md_text)
        self.assertIn("## Step 3 — Proposer", md_text)
        self.assertIn("### Formatted Proof / Notes", md_text)
        self.assertIn("$\\epsilon > 0$", md_text)

        # log.txt strips the human-only section to stay lean for Gemini
        txt_record = json.loads(txt_log.read_text(encoding="utf-8").strip())
        self.assertNotIn("### Formatted Proof / Notes", txt_record["model_output"])
        self.assertIn("store.update_node_status", txt_record["model_output"])
        self.assertEqual(
            strip_formatted_proof_section("abc\n### Formatted Proof / Notes\nxyz"),
            "abc",
        )

        # Continues from log step (3 -> 4), and respects DB last_step if higher
        self.assertEqual(get_next_step(self.store, txt_log), 4)
        self.store.set_meta("last_step", "7")
        self.assertEqual(get_next_step(self.store, txt_log), 8)


if __name__ == "__main__":
    unittest.main()
