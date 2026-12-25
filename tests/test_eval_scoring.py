"""Unit tests for the test bed's scoring (no database needed).  Run: uv run python -m unittest tests.test_eval_scoring -v"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from eval.scoring import check, summarize


class CheckTests(unittest.TestCase):
    def test_all_groups_needed(self):
        ok, missing = check("Jack Swigert replaced him; he later flew Apollo 16.", [["swigert"], ["apollo 16"]])
        self.assertTrue(ok)
        ok, missing = check("Jack Swigert replaced him.", [["swigert"], ["apollo 16"]])
        self.assertFalse(ok)
        self.assertEqual(missing, [["apollo 16"]])

    def test_any_alternative_counts_and_case_is_ignored(self):
        self.assertTrue(check("BOEING built it", [["boeing"]])[0])
        self.assertTrue(check("about 110 kg", [["110.5", "110"]])[0])

    def test_empty_answer_fails(self):
        self.assertFalse(check("", [["x"]])[0])


class SummaryTests(unittest.TestCase):
    def test_summary(self):
        rows = [dict(mode="graph", category="direct", passed=True, judge=None, retrieval_s=1, answer_s=2, context_chars=100),
                dict(mode="graph", category="broad", passed=False, judge=None, retrieval_s=2, answer_s=3, context_chars=300),
                dict(mode="hybrid", category="direct", passed=True, judge=True, retrieval_s=1, answer_s=1, context_chars=200)]
        s = summarize(rows)
        self.assertEqual(s["graph"]["passed"], 1)
        self.assertEqual(s["graph"]["by_category"], {"direct": "1/1", "broad": "0/1"})
        self.assertEqual(s["hybrid"]["judge_passed"], 1)


class QuestionFileTests(unittest.TestCase):
    def test_question_file_is_well_formed(self):
        spec = json.load(open(os.path.join(os.path.dirname(__file__), "..", "eval", "questions_apollo.json"), encoding="utf-8"))
        qs = spec["questions"]
        self.assertEqual([q["id"] for q in qs], list(range(1, 17)))
        for q in qs:
            self.assertTrue(q["question"] and q["gold"] and q["must"])
            self.assertTrue(all(isinstance(g, list) and g for g in q["must"]))
            # the gold answer itself must satisfy its own check
            self.assertTrue(check(q["gold"], q["must"])[0], q["id"])


if __name__ == "__main__":
    unittest.main()
