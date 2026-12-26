"""Unit tests for chat memory helpers (no database or model needed).
Run:  uv run python -m unittest tests.test_conversation -v"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("CHAT_MODEL", "test-model")
from graphdb import conversation as conv


def msg(role, text, status="done"):
    return {"role": role, "content": text, "status": status}


class RecentTurnsTests(unittest.TestCase):
    def test_keeps_order_and_skips_bad_messages(self):
        turns = conv.recent_turns([msg("user", "q1"), msg("assistant", "a1"), msg("user", "q2"),
                                   msg("assistant", "boom", "error"), msg("user", "q3"), msg("assistant", "", "streaming")])
        self.assertEqual([t[1] for t in turns], ["q1", "a1", "q2", "q3"])

    def test_budget_drops_the_oldest_first(self):
        long = "x" * 400
        msgs = [msg("user", "old question"), msg("assistant", long), msg("user", "recent question"), msg("assistant", long)]
        turns = conv.recent_turns(msgs, budget_tokens=150)
        self.assertEqual(turns[0][0], "user")                      # never starts with a dangling answer
        self.assertTrue(any(t[1] == "recent question" for t in turns))
        self.assertFalse(any(t[1] == "old question" for t in turns))

    def test_long_answers_are_clipped(self):
        turns = conv.recent_turns([msg("user", "q"), msg("assistant", "y" * 5000)])
        self.assertLessEqual(len(turns[1][1]), conv.ANSWER_CLIP_CHARS + 1)

    def test_empty(self):
        self.assertEqual(conv.recent_turns([]), [])


class RewriteTests(unittest.TestCase):
    turns = [("user", "Who commanded Apollo 13?"), ("assistant", "Jim Lovell.")]

    def test_no_history_means_no_model_call(self):
        with mock.patch.object(conv, "chat") as c:
            self.assertEqual(conv.rewrite_followup([], "Who commanded Apollo 13?"), "Who commanded Apollo 13?")
            c.assert_not_called()

    def test_rewrite_is_used(self):
        with mock.patch.object(conv, "chat", return_value='"Who was on the crew of Apollo 13?"\nSome extra'):
            self.assertEqual(conv.rewrite_followup(self.turns, "and who was on the crew?"), "Who was on the crew of Apollo 13?")

    def test_failures_fall_back_to_the_original(self):
        with mock.patch.object(conv, "chat", side_effect=RuntimeError("down")):
            self.assertEqual(conv.rewrite_followup(self.turns, "and the crew?"), "and the crew?")
        with mock.patch.object(conv, "chat", return_value="   "):
            self.assertEqual(conv.rewrite_followup(self.turns, "and the crew?"), "and the crew?")
        with mock.patch.object(conv, "chat", return_value="z" * 1000):
            self.assertEqual(conv.rewrite_followup(self.turns, "and the crew?"), "and the crew?")

    def test_differs_ignores_case_and_punctuation(self):
        self.assertFalse(conv.differs("Who is X?", "who is x"))
        self.assertTrue(conv.differs("and the crew?", "Who was the crew of Apollo 13?"))
        self.assertFalse(conv.differs("q", None))


if __name__ == "__main__":
    unittest.main()
