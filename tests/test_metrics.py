"""Unit tests for answer metrics and their storage (no Neo4j or Ollama needed).
Run:  uv run python -m unittest tests.test_metrics -v"""
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("CHAT_MODEL", "test-model")
from graphdb import metrics, sessions


def parts(**over):
    base = {"question": "q" * 40, "history": "h" * 400, "graph": "g" * 2000, "semantic": "s" * 800,
            "communities": "c" * 400, "prompt": "p" * 4400}
    base.update(over)
    return base


class BuildMetricsTests(unittest.TestCase):
    def test_uses_ollama_counts_when_plausible(self):
        m = metrics.build_metrics({"prompt_eval_count": 1100, "eval_count": 300, "eval_duration": 6_000_000_000},
                                  {"retrieval_s": 1.234, "total_s": 9.0, "rewrite_s": None}, {"entities": []}, parts(), limit=8192)
        self.assertEqual(m["tokens"], {"prompt": 1100, "completion": 300, "total": 1400, "limit": 8192, "exact": True})
        self.assertEqual(m["speed"]["tokens_per_s"], 50.0)
        self.assertEqual(m["timing"], {"retrieval_s": 1.23, "total_s": 9.0})      # None values are dropped

    def test_cache_reduced_count_falls_back_to_estimate(self):
        m = metrics.build_metrics({"prompt_eval_count": 30, "eval_count": 10, "eval_duration": 1_000_000_000},
                                  {}, {}, parts(), limit=8192)
        self.assertFalse(m["tokens"]["exact"])
        self.assertEqual(m["tokens"]["prompt"], 1100)          # 4400 chars / 4

    def test_missing_counts_do_not_crash(self):
        m = metrics.build_metrics({}, {}, {}, parts(), limit=4096)
        self.assertIsNone(m["speed"]["tokens_per_s"])
        self.assertEqual(m["tokens"]["completion"], 0)

    def test_breakdown_adds_up_to_the_prompt_estimate(self):
        m = metrics.build_metrics({}, {}, {}, parts(), limit=8192)
        self.assertEqual(sum(m["breakdown"].values()), 1100)
        self.assertGreater(m["breakdown"]["instructions"], 0)

    def test_searched_is_kept_in_the_trace(self):
        m = metrics.build_metrics({}, {}, {"entities": ["x"]}, parts(), searched="standalone?")
        self.assertEqual(m["trace"], {"entities": ["x"], "searched": "standalone?"})


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = (sessions.DB_PATH, sessions._migrated)
        sessions.DB_PATH = Path(self.tmp.name) / "s.db"
        sessions._migrated = False

    def tearDown(self):
        sessions.DB_PATH, sessions._migrated = self.old
        self.tmp.cleanup()

    def test_metrics_round_trip(self):
        sid = sessions.create_session()["id"]
        sessions.add_message(sid, "user", "hello")
        a = sessions.add_message(sid, "assistant", status="streaming")["id"]
        sessions.finish_message(a, "hi", "done", {"tokens": {"prompt": 5}})
        msgs = sessions.get_session(sid)["messages"]
        self.assertIsNone(msgs[0]["metrics"])
        self.assertEqual(msgs[1]["metrics"], {"tokens": {"prompt": 5}})

    def test_database_from_an_earlier_version_is_upgraded(self):
        conn = sqlite3.connect(sessions.DB_PATH)
        conn.executescript("""
            CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, parent_session_id TEXT, summary TEXT,
                                   created_at REAL NOT NULL, updated_at REAL NOT NULL);
            CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'done',
                sources TEXT, rewritten_query TEXT, created_at REAL NOT NULL);
            INSERT INTO sessions VALUES ('s1', 'old chat', NULL, NULL, 1, 1);
            INSERT INTO messages VALUES ('m1', 's1', 'user', 'old question', 'done', NULL, NULL, 1);
        """)
        conn.commit(); conn.close()
        msgs = sessions.get_session("s1")["messages"]          # first access migrates
        self.assertEqual(msgs[0]["content"], "old question")
        self.assertIsNone(msgs[0]["metrics"])
        sessions.finish_message("m1", "x", "done", {"ok": 1})
        self.assertEqual(sessions.get_session("s1")["messages"][0]["metrics"], {"ok": 1})


if __name__ == "__main__":
    unittest.main()
