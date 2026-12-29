"""Unit tests for atlas-retrieval-bench."""
from __future__ import annotations

import itertools
import math
import random
import unittest

from atlas_retrieval_bench.provenance import classify_citation_provenance
from atlas_retrieval_bench.quant_rescore import dot, rescore_bounded
from atlas_retrieval_bench.retrieval import (
    retrieve_line_only,
    retrieve_sentence_to_paragraph,
)


class TestAtlasRetrievalBench(unittest.TestCase):
    def test_one_line_away_adjacent_rule_recovery(self) -> None:
        doc = {
            "doc_id": "d1",
            "full_text": (
                "Unrelated header about power budgets.\n\n"
                "Whose memory is this?\n"
                "Ownership follows the explicit provenance principal recorded at creation.\n"
            ),
        }
        line_hits = retrieve_line_only([doc], "Whose memory is this?", top_k=1)
        self.assertNotIn("Ownership follows", line_hits[0]["text"])
        s2p_hits = retrieve_sentence_to_paragraph([doc], "Whose memory is this?", top_k=1, max_chars=400)
        self.assertIn("Ownership follows the explicit provenance principal", s2p_hits[0]["paragraph_text"])

    def test_long_prefix_hit_window_and_separator_budget(self) -> None:
        long_prefix = "Introductory material. " * 24  # 552 chars > 400
        doc = {
            "doc_id": "d2",
            "full_text": (
                long_prefix
                + "When will the amberwood launch happen?\n"
                + "The launch window opens Monday.\n\n"
                + "Amberwood launch checklist requires thermal signoff before Monday.\n"
            ),
        }
        hits = retrieve_sentence_to_paragraph(
            [doc],
            "When will the amberwood launch happen?",
            top_k=3,
            max_chars=400,
            total_budget_chars=400,
            separator="\n\n",
        )
        joined = "\n\n".join(h["paragraph_text"] for h in hits)
        self.assertLessEqual(len(joined), 400)
        self.assertIn("When will the amberwood launch happen?", joined)
        self.assertIn("The launch window opens Monday.", joined)

    def test_late_rule_past_12000_chars(self) -> None:
        padding = "Unrelated background paragraph about office logistics.\n\n" * 260
        self.assertGreater(len(padding), 12000)
        doc = {
            "doc_id": "d3",
            "full_text": padding + "When does clay thermal saturation occur?\nClay thermal saturation occurs after 400 continuous kWh.\n",
        }
        hits = retrieve_sentence_to_paragraph([doc], "When does clay thermal saturation occur?", top_k=1, max_chars=400)
        self.assertIn("Clay thermal saturation occurs after 400 continuous kWh.", hits[0]["paragraph_text"])

    def test_window_around_hit_preserves_full_match_when_exact_fit(self) -> None:
        from atlas_retrieval_bench.retrieval import window_around_hit
        out = window_around_hit("filler " * 10 + "amber needle", "amber needle", 12)
        self.assertEqual(out, "amber needle")

    def test_zero_top_k_and_mismatched_vector_lengths(self) -> None:
        doc = {"doc_id": "d0", "full_text": "Amberwood launch window opens Monday.\n"}
        self.assertEqual(retrieve_sentence_to_paragraph([doc], "amberwood launch", top_k=0), [])
        self.assertEqual(retrieve_line_only([doc], "amberwood launch", top_k=0), [])
        out0 = rescore_bounded([1.0, 0.0], [[1.0, 0.0]], bits=8, top_k=0)
        self.assertEqual(out0["top_k_indices"], [])
        self.assertEqual(out0["rechecks"], 0)
        with self.assertRaises(ValueError):
            dot([1.0, 0.0], [1.0])
        with self.assertRaises(ValueError):
            rescore_bounded([1.0, 0.0], [[1.0, 0.0, 0.0]], bits=8, top_k=1)

    def test_provenance_three_source_composite_all_6_orders_and_repeated_names(self) -> None:
        a = {"rel_path": "dup.md", "quote": "amber basil cedar dahlia"}
        c = {"rel_path": "dup.md", "quote": "elm fern grape hazel"}
        b = {"rel_path": "dup.md", "quote": "amber basil cedar dahlia elm fern grape hazel"}
        for perm in itertools.permutations([a, b, c]):
            res = classify_citation_provenance(list(perm))
            self.assertEqual(res["unverified_provenance_count"], 2)
            self.assertEqual(res["likely_text_duplicate_count"], 1)
            self.assertEqual(res["verified_distinct_origin_count"], 0)
            self.assertTrue(res["provenance_uncertainty_present"])

    def test_repeated_phrase_uses_winning_occurrence_offset(self) -> None:
        doc = {
            "doc_id": "d_rep",
            "full_text": (
                "The old notice about amber launch.\nPOSTPONED.\n"
                + ("Other material. " * 32)
                + "\namber launch.\nGO MONDAY."
            ),
        }
        for budget in (32, 400):
            hits = retrieve_sentence_to_paragraph(
                [doc], "amber launch", top_k=1, max_chars=budget, total_budget_chars=budget
            )
            self.assertEqual(len(hits), 1)
            self.assertLessEqual(len(hits[0]["paragraph_text"]), budget)
            self.assertIn("GO MONDAY.", hits[0]["paragraph_text"])
            self.assertNotIn("POSTPONED.", hits[0]["paragraph_text"])

    def test_multi_passage_separator_cost_enforced(self) -> None:
        doc = {
            "doc_id": "d_sep",
            "full_text": (
                "Amber launch checklist item one requires thermal signoff.\n\n"
                "Amber launch checklist item two requires pressure signoff.\n"
            ),
        }
        hits = retrieve_sentence_to_paragraph(
            [doc], "amber launch checklist", top_k=2, max_chars=70, total_budget_chars=70, separator="\n\n"
        )
        self.assertEqual(len(hits), 2)
        joined = "\n\n".join(h["paragraph_text"] for h in hits)
        self.assertLessEqual(len(joined), 70)

    def test_quant_rescore_fp_near_tie_and_exact_tie_cases(self) -> None:
        # Exact int8 and int4 IEEE-754 1-ULP near-tie boundary cases
        out8 = rescore_bounded(
            [0.0, 0.89],
            [[1.0, 0.3661417322834646], [0.0, 0.3661417322834645]],
            bits=8,
            top_k=1,
        )
        self.assertEqual(out8["top_k_indices"], [0])

        out4 = rescore_bounded(
            [0.0, 0.95],
            [[0.51, 0.4735714285714286], [0.0, 0.47357142857142853]],
            bits=4,
            top_k=1,
        )
        self.assertEqual(out4["top_k_indices"], [0])

        # Exact tie breaks deterministically by lower candidate index
        out_tie = rescore_bounded([0.6, 0.8], [[0.6, 0.8], [0.6, 0.8]], bits=8, top_k=1)
        self.assertEqual(out_tie["top_k_indices"], [0])

    def test_provenance_conflicting_origin_and_shared_parent_flagged(self) -> None:
        cits = [
            {"rel_path": "a.md", "origin_id": "  id-1  ", "parent_sha256": "p-abc", "quote": "Alpha reading."},
            {"rel_path": "b.md", "origin_id": "id-2", "parent_sha256": " p-abc ", "quote": "Beta reading."},
        ]
        for perm in itertools.permutations(cits):
            res = classify_citation_provenance(list(perm))
            # Fail closed: both conflicting citations on the same parent are quarantined
            self.assertEqual(res["conflicting_provenance_count"], 2)
            self.assertEqual(res["verified_distinct_origin_count"], 0)
            self.assertTrue(res["provenance_uncertainty_present"])

    def test_provenance_multi_parent_origin_conflict_all_6_orders(self) -> None:
        x = "1" * 64
        y = "2" * 64
        cits = [
            {"rel_path": "s1", "origin_id": "A", "parent_sha256": x, "quote": "Alpha one."},
            {"rel_path": "s2", "origin_id": "A", "parent_sha256": y, "quote": "Alpha two."},
            {"rel_path": "s3", "origin_id": "B", "parent_sha256": y, "quote": "Beta two."},
        ]
        for perm in itertools.permutations(cits):
            res = classify_citation_provenance(list(perm))
            # Only s1 on clean parent X is verified; both citations on conflicted parent Y are quarantined
            self.assertEqual(res["verified_distinct_origin_count"], 1)
            self.assertEqual(res["verified_shared_origin_count"], 0)
            self.assertEqual(res["conflicting_provenance_count"], 2)
            self.assertTrue(res["provenance_uncertainty_present"])

    def test_provenance_parent_only_with_declared_origin_same_parent_both_orders(self) -> None:
        p = "a" * 64
        cits = [
            {"rel_path": "s1", "origin_id": "A", "parent_sha256": p, "quote": "Declared origin."},
            {"rel_path": "s2", "parent_sha256": p, "quote": "Parent-only citation."},
        ]
        for perm in itertools.permutations(cits):
            res = classify_citation_provenance(list(perm))
            self.assertEqual(res["verified_distinct_origin_count"], 1)
            self.assertEqual(res["verified_shared_origin_count"], 1)
            self.assertEqual(res["conflicting_provenance_count"], 0)
            self.assertFalse(res["provenance_uncertainty_present"])

    def test_provenance_namespace_separation_between_origin_and_parent_only(self) -> None:
        shared_str = "b" * 64
        cits = [
            {"rel_path": "s1", "origin_id": shared_str, "quote": "Declared origin id."},
            {"rel_path": "s2", "parent_sha256": shared_str, "quote": "Parent-only hash."},
        ]
        for perm in itertools.permutations(cits):
            res = classify_citation_provenance(list(perm))
            self.assertEqual(res["verified_distinct_origin_count"], 2)
            self.assertEqual(res["verified_shared_origin_count"], 0)
            self.assertEqual(res["conflicting_provenance_count"], 0)
            self.assertFalse(res["provenance_uncertainty_present"])

    def test_provenance_all_24_permutations_invariant(self) -> None:
        refs = [
            {"rel_path": "st1/a.md", "origin_id": "station-1", "quote": "The bog sensor observed five millimeters of rainfall."},
            {"rel_path": "st2/b.md", "origin_id": "station-2", "quote": "The bog sensor observed five millimeters of rainfall."},
            {"rel_path": "st1/c.md", "origin_id": "station-1", "quote": "One half centimeter was recorded."},
            {"rel_path": "unk/d.md", "quote": "The bog sensor observed five millimeters of rainfall."},
        ]
        for perm in itertools.permutations(refs):
            res = classify_citation_provenance(list(perm))
            self.assertEqual(res["verified_distinct_origin_count"], 2)
            self.assertEqual(res["verified_shared_origin_count"], 1)
            self.assertEqual(res["likely_text_duplicate_count"], 1)
            self.assertEqual(res["unverified_provenance_count"], 0)
            self.assertTrue(res["provenance_uncertainty_present"])

    def test_bounded_rescore_exact_top5_recovery(self) -> None:
        rng = random.Random(7)
        docs = []
        for _ in range(80):
            v = [rng.gauss(0.0, 1.0) for _ in range(32)]
            n = math.sqrt(sum(x * x for x in v))
            docs.append([x / n for x in v])
        q = [rng.gauss(0.0, 1.0) for _ in range(32)]
        qn = math.sqrt(sum(x * x for x in q))
        q = [x / qn for x in q]

        exact_top5 = [idx for _s, idx in sorted(((dot(q, d), i) for i, d in enumerate(docs)), key=lambda r: (-r[0], r[1]))[:5]]
        out8 = rescore_bounded(q, docs, bits=8, top_k=5)
        out4 = rescore_bounded(q, docs, bits=4, top_k=5)
        self.assertEqual(out8["top_k_indices"], exact_top5)
        self.assertEqual(out4["top_k_indices"], exact_top5)
        self.assertLess(out8["recheck_ratio"], out4["recheck_ratio"])


if __name__ == "__main__":
    unittest.main()
