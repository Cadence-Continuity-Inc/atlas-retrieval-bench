"""CLI runner for atlas-retrieval-bench emitting a deterministic SHA-256 JSON receipt."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
from typing import Any

from .provenance import classify_citation_provenance
from .quant_rescore import dot, rescore_bounded
from .retrieval import retrieve_line_only, retrieve_sentence_to_paragraph


def run_retrieval_bench() -> dict[str, Any]:
    cases = [
        (
            "Whose memory is this?",
            "Ownership follows the explicit provenance principal recorded at creation.",
            "Unrelated power budget header.\n\nWhose memory is this?\nOwnership follows the explicit provenance principal recorded at creation.\n\nOther filler paragraph.",
        ),
        (
            "When will the amberwood launch happen?",
            "The launch window opens Monday.",
            ("Introductory material. " * 24) + "When will the amberwood launch happen?\nThe launch window opens Monday.\n",
        ),
        (
            "When does clay thermal saturation occur?",
            "Clay thermal saturation occurs after 400 continuous kWh.",
            ("Unrelated office logistics paragraph.\n\n" * 350)
            + "When does clay thermal saturation occur?\nClay thermal saturation occurs after 400 continuous kWh.\n",
        ),
    ]
    line_hits = 0
    s2p_hits = 0
    for idx, (query, expected_rule, full_text) in enumerate(cases, start=1):
        doc = {"doc_id": f"case-{idx}", "full_text": full_text}
        l_res = retrieve_line_only([doc], query, top_k=1, max_chars=400)
        if l_res and expected_rule in l_res[0]["text"]:
            line_hits += 1
        p_res = retrieve_sentence_to_paragraph([doc], query, top_k=1, max_chars=400, total_budget_chars=400)
        if p_res and expected_rule in p_res[0]["paragraph_text"] and len(p_res[0]["paragraph_text"]) <= 400:
            s2p_hits += 1
    return {
        "cases": len(cases),
        "line_only_recovered": line_hits,
        "sentence_to_paragraph_recovered": s2p_hits,
    }


def run_provenance_bench() -> dict[str, Any]:
    refs = [
        {"rel_path": "st1/a.md", "origin_id": "station-1", "quote": "The bog sensor observed five millimeters of rainfall."},
        {"rel_path": "st2/b.md", "origin_id": "station-2", "quote": "The bog sensor observed five millimeters of rainfall."},
        {"rel_path": "st1/c.md", "origin_id": "station-1", "quote": "One half centimeter was recorded."},
        {"rel_path": "unk/d.md", "quote": "The bog sensor observed five millimeters of rainfall."},
    ]
    invariant = 0
    perms = list(itertools.permutations(refs))
    for perm in perms:
        res = classify_citation_provenance(list(perm))
        if (
            res["verified_distinct_origin_count"] == 2
            and res["verified_shared_origin_count"] == 1
            and res["likely_text_duplicate_count"] == 1
            and res["unverified_provenance_count"] == 0
        ):
            invariant += 1
    return {"permutations_tested": len(perms), "permutations_invariant": invariant}


def run_quant_rescore_bench(seed: int = 42, n_docs: int = 120, n_queries: int = 30, dim: int = 64) -> dict[str, Any]:
    rng = random.Random(seed)

    def _unit_vec() -> list[float]:
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    docs = [_unit_vec() for _ in range(n_docs)]
    queries = [_unit_vec() for _ in range(n_queries)]

    summary: dict[str, Any] = {}
    for bits in (8, 4):
        exact_matches = 0
        total_rechecks = 0
        total_candidates = n_docs * n_queries
        for q in queries:
            exact_top5 = [
                idx
                for _s, idx in sorted(
                    ((dot(q, d), i) for i, d in enumerate(docs)),
                    key=lambda r: (-r[0], r[1]),
                )[:5]
            ]
            out = rescore_bounded(q, docs, bits=bits, top_k=5)
            if out["top_k_indices"] == exact_top5:
                exact_matches += 1
            total_rechecks += out["rechecks"]
        summary[f"int{bits}"] = {
            "queries": n_queries,
            "exact_top5_recovered": exact_matches,
            "rechecks": total_rechecks,
            "total_comparisons": total_candidates,
            "recheck_pct": round((total_rechecks / total_candidates) * 100.0, 2),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible ATLAS retrieval, provenance, and rescoring benchmarks.")
    parser.add_argument("--json", action="store_true", help="Emit JSON receipt only")
    args = parser.parse_args()

    payload = {
        "schema": "atlas-retrieval-bench/v0.1",
        "retrieval": run_retrieval_bench(),
        "provenance": run_provenance_bench(),
        "quant_rescore": run_quant_rescore_bench(),
    }
    blob = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(blob).hexdigest()

    if args.json:
        print(json.dumps(payload, sort_keys=True, indent=2))
        return

    print("ATLAS Retrieval & Provenance Benchmark (synthetic, deterministic)")
    print(f"  Retrieval (One Line Away + >12k + 552-char prefix): line-only {payload['retrieval']['line_only_recovered']}/{payload['retrieval']['cases']} vs sentence-to-paragraph {payload['retrieval']['sentence_to_paragraph_recovered']}/{payload['retrieval']['cases']}")
    print(f"  Provenance (2-pass order invariance): {payload['provenance']['permutations_invariant']}/{payload['provenance']['permutations_tested']} permutations invariant")
    q8 = payload["quant_rescore"]["int8"]
    q4 = payload["quant_rescore"]["int4"]
    print(f"  Bounded Rescore int8: {q8['exact_top5_recovered']}/{q8['queries']} exact top-5 ({q8['recheck_pct']}% rechecked)")
    print(f"  Bounded Rescore int4: {q4['exact_top5_recovered']}/{q4['queries']} exact top-5 ({q4['recheck_pct']}% rechecked)")
    print(f"  Receipt SHA-256: {payload['receipt_sha256']}")


if __name__ == "__main__":
    main()
