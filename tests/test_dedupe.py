"""Unit tests for entity de-duplication (no Neo4j or Ollama needed).

Run:  uv run python -m unittest tests.test_dedupe -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("CHAT_MODEL", "test-model")

from unittest import mock

# graphdb.model connects to Neo4j when imported; these tests only need the pure functions.
with mock.patch("neo4j.GraphDatabase.driver"):
    from graphdb import dedupe
from graphdb.graph_extract import _normalize_entity_name as norm


def ent(name, typ="PERSON", mentions=1, desc=""):
    return {"name": name, "type": typ, "mentions": mentions, "description": desc, "aliases": []}


class NormalizeTests(unittest.TestCase):
    def test_article_possessive_quotes(self):
        self.assertEqual(norm("The Moon"), "moon")
        self.assertEqual(norm("Apollo 13's"), "apollo 13")
        self.assertEqual(norm('Edwin "Buzz" Aldrin'), norm("Edwin 'Buzz' Aldrin"))
        self.assertEqual(norm("O'Brien"), "o'brien")
        self.assertEqual(norm("  Neil   Armstrong "), "neil armstrong")


class GroupingTests(unittest.TestCase):
    def test_exact_groups_ignore_type(self):
        g = dedupe.exact_groups([ent("moon", "LOCATION"), ent("the moon", "LOCATION"),
                                 ent("eagle", "TECHNOLOGY"), ent("the eagle", "CONCEPT"), ent("earth", "LOCATION")])
        self.assertEqual(sorted(sorted(e["name"] for e in x) for x in g), [["eagle", "the eagle"], ["moon", "the moon"]])

    def test_candidates_need_same_type_and_no_new_number(self):
        names = [ent("moon", "LOCATION"), ent("moon landing", "EVENT"),            # different type
                 ent("apollo", "EVENT"), ent("apollo 11", "EVENT"),               # extra number
                 ent("armstrong"), ent("neil armstrong"),                         # real alias
                 ent("earth", "LOCATION"), ent("earth orbit", "LOCATION")]        # same type, needs the model
        pairs = {(s["name"], l["name"]) for s, l in dedupe.alias_candidates(names)}
        self.assertIn(("armstrong", "neil armstrong"), pairs)
        self.assertIn(("earth", "earth orbit"), pairs)
        self.assertNotIn(("moon", "moon landing"), pairs)
        self.assertNotIn(("apollo", "apollo 11"), pairs)


class PlanTests(unittest.TestCase):
    def test_canonical_is_most_mentioned(self):
        k = dedupe.pick_canonical([ent("neil armstrong", mentions=9), ent("armstrong", mentions=2)])
        self.assertEqual(k["name"], "neil armstrong")

    def test_exact_variants_merge_without_model(self):
        plan = dedupe.plan_merges([ent("moon", "LOCATION", 5), ent("the moon", "LOCATION", 1)], use_llm=False)
        self.assertEqual([(m["keep"], m["drop"]) for m in plan["merges"]], [("moon", "the moon")])

    def test_aliases_only_merge_when_model_confirms(self):
        entities = [ent("neil armstrong", mentions=9), ent("neil a. armstrong", mentions=2), ent("armstrong", mentions=3),
                    ent("earth", "LOCATION", 4), ent("earth orbit", "LOCATION", 1)]
        yes = lambda a, b: {a["name"], b["name"]} != {"earth", "earth orbit"}
        plan = dedupe.plan_merges(entities, use_llm=True, judge=yes)
        got = {(m["keep"], m["drop"]) for m in plan["merges"]}
        self.assertEqual(got, {("neil armstrong", "neil a. armstrong"), ("neil armstrong", "armstrong")})

    def test_ambiguous_short_name_is_skipped(self):
        entities = [ent("kennedy", mentions=3), ent("john f. kennedy", mentions=5), ent("robert f. kennedy", mentions=4)]
        plan = dedupe.plan_merges(entities, use_llm=True, judge=lambda a, b: True)
        self.assertEqual(plan["merges"], [])

    def test_without_model_candidates_are_only_reported(self):
        plan = dedupe.plan_merges([ent("armstrong"), ent("neil armstrong")], use_llm=False)
        self.assertEqual(plan["merges"], [])
        self.assertEqual(plan["unreviewed"], [{"short": "armstrong", "long": "neil armstrong"}])


if __name__ == "__main__":
    unittest.main()
