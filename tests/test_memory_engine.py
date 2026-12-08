"""Unit & integration tests for MyceliumMemoryEngine."""

import os
import unittest

from mycelium_memory import MyceliumMemoryEngine

TEST_DB = "test_agent_memory.db"


class TestMyceliumMemoryEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._cleanup()
        self.mem = MyceliumMemoryEngine(db_path=TEST_DB)

    def tearDown(self) -> None:
        self.mem.close()
        self._cleanup()

    def _cleanup(self) -> None:
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(TEST_DB + ext):
                os.remove(TEST_DB + ext)

    def test_multihop_and_user_isolation(self) -> None:
        self.mem.remember(
            "Project Atlas is built with a FastAPI backend and PostgreSQL database.",
            user_id="alice",
        )
        self.mem.remember(
            "The FastAPI backend encountered a CORS error from the React dashboard.",
            user_id="alice",
        )
        self.mem.remember(
            "User bob uses Django and MySQL for his e-commerce service.",
            user_id="bob",
        )

        res = self.mem.recall("Why did Project Atlas have an error?", user_id="alice", top_k=3)
        contents = [m["content"] for m in res["memories"]]
        self.assertTrue(any("CORS" in c for c in contents))
        self.assertFalse(any("Django" in c for c in contents))
        self.assertTrue(len(res["bridge_chain"]) >= 1)

    def test_not_logic_gate(self) -> None:
        self.mem.remember(
            "Project Atlas is built with a FastAPI backend and PostgreSQL database.",
            user_id="alice",
        )
        self.mem.remember(
            "The FastAPI backend encountered a CORS error from the React dashboard.",
            user_id="alice",
        )
        res = self.mem.recall("Project Atlas not CORS", user_id="alice", top_k=2)
        self.assertIn("PostgreSQL", res["memories"][0]["content"])

    def test_consolidate(self) -> None:
        self.mem.remember("Temporary note for Physarum pruning test.", user_id="alice")
        stats = self.mem.consolidate()
        self.assertIn("pruned_hyphae", stats)
        self.assertGreaterEqual(stats["nodes"], 1)

    def test_synonym_semantic_bridge(self) -> None:
        self.mem.remember("Saya punya kucing persia.", user_id="alice")
        res = self.mem.recall("hewan peliharaan berbulu saya apa?", user_id="alice", top_k=2)
        contents = [m["content"] for m in res["memories"]]
        self.assertTrue(any("kucing" in c.lower() for c in contents))
        self.assertTrue(any(n.startswith("~") for n in res["matched_nodes"]))

    def test_bitemporal_invalidation(self) -> None:
        r1 = self.mem.remember("Saya suka memancing.", user_id="alice")
        r2 = self.mem.remember("Saya sudah tidak suka memancing.", user_id="alice")
        self.assertIn(r1["memory_id"], r2["superseded_ids"])

        res = self.mem.recall("apa yang saya suka memancing?", user_id="alice", top_k=3)
        self.assertGreaterEqual(len(res["memories"]), 2)
        self.assertEqual(res["memories"][0]["id"], r2["memory_id"])
        self.assertIsNone(res["memories"][0]["valid_until"])
        self.assertIsNotNone(res["memories"][1]["valid_until"])
        self.assertIn("SUPERSEDED at", res["context_prompt"])

    def test_persisted_llm_injected_synonyms(self) -> None:
        r = self.mem.remember(
            "User tinggal di apartemen dekat stasiun Sudirman.",
            user_id="alice",
            synonyms=["apartemen", "hunian", "tempat tinggal", "kost", "residence"],
        )
        self.assertEqual(r["synonyms_added"], 5)
        self.mem.close()

        # Reopen engine to verify synonym persistence in SQLite
        self.mem = MyceliumMemoryEngine(db_path=TEST_DB)
        res = self.mem.recall("dimana hunian saya?", user_id="alice", top_k=2)
        contents = [m["content"] for m in res["memories"]]
        self.assertTrue(any("apartemen" in c.lower() for c in contents))
        self.assertIn("~apartemen", res["matched_nodes"])


if __name__ == "__main__":
    unittest.main()
