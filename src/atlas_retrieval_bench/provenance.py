"""Canonicalized order-invariant 2-pass citation provenance classifier.

Trusted-input assumption:
- Explicit origin_id and parent_sha256 fields are treated as declared metadata from an
  upstream provenance pipeline; distinct declared origin_ids alone cannot independently
  prove observation independence outside that trusted metadata boundary.
- Both origin_id and parent_sha256 are stripped before fallback. If two citations declare
  different origin_ids while sharing the same parent_sha256, that conflict is explicitly
  flagged as conflicting_provenance (setting provenance_uncertainty_present = True) rather
  than silently counting both as unconflicted distinct origins.
"""
from __future__ import annotations

from typing import Any

from .retrieval import tokenize


def _shingles(text: str, k: int = 4) -> set[tuple[str, ...]]:
    toks = tokenize(text)
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _clean_opt(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def classify_citation_provenance(
    citations: list[dict[str, Any]],
    overlap_threshold: float = 0.55,
) -> dict[str, Any]:
    """Classify citations in two canonicalized passes so output is invariant across all
    input permutations, unlabeled duplicates never demote labeled origins, and metadata
    conflicts (distinct origin_ids sharing one parent_sha256) are explicitly flagged."""
    verified_shared_origin: list[dict[str, Any]] = []
    conflicting_provenance: list[dict[str, Any]] = []
    likely_text_duplicates: list[dict[str, Any]] = []
    distinct_or_unverified: list[dict[str, Any]] = []

    labeled: list[tuple[str | None, str | None, str, str, set[tuple[str, ...]]]] = []
    unlabeled: list[tuple[str, str, set[tuple[str, ...]]]] = []

    for cit in citations:
        src = str(cit.get("rel_path") or cit.get("source") or "")
        quote = str(cit.get("quote") or cit.get("text") or "")
        oid = _clean_opt(cit.get("origin_id"))
        parent = _clean_opt(cit.get("parent_sha256"))
        sh = _shingles(quote)
        if oid is not None or parent is not None:
            labeled.append((oid, parent, src, quote, sh))
        else:
            unlabeled.append((src, quote, sh))

    # Canonicalize Pass 1 with declared origin_id citations before parent-only fallbacks
    labeled.sort(key=lambda item: (0 if item[0] is not None else 1, item[0] or "", item[1] or "", item[2], item[3]))

    # Pre-collect all nonblank declared origin_ids per parent_sha256 before deduplication
    parent_declared_origins: dict[str, dict[str, str]] = {}
    for oid, parent, src, _quote, _sh in labeled:
        if oid is not None and parent is not None:
            origins_for_parent = parent_declared_origins.setdefault(parent, {})
            origins_for_parent.setdefault(oid, src)

    conflicted_parents: set[str] = {
        p for p, origins in parent_declared_origins.items() if len(origins) >= 2
    }

    seen_keys: dict[tuple[str, str], str] = {}
    seen_parent_owner: dict[str, tuple[str, str]] = {}  # parent_sha256 -> (owner_id, first_src)
    labeled_shingles: list[tuple[str, set[tuple[str, ...]]]] = []

    for oid, parent, src, _quote, sh in labeled:
        labeled_shingles.append((src, sh))

        # Fail closed: quarantine ALL citations referencing a conflicted parent_sha256
        # rather than arbitrarily trusting the lexicographically first origin_id.
        if parent is not None and parent in conflicted_parents:
            conflicting_provenance.append({
                "source": src,
                "origin_id": oid,
                "parent_sha256": parent,
                "conflicting_origin_ids": sorted(parent_declared_origins[parent].keys()),
                "status": "conflicting_provenance",
            })
            continue

        if oid is not None:
            key = ("origin", oid)
            if parent is not None:
                seen_parent_owner.setdefault(parent, (oid, src))
            if key in seen_keys:
                verified_shared_origin.append({
                    "source": src,
                    "shared_with": seen_keys[key],
                    "origin_id": oid,
                    "status": "verified_shared_origin",
                })
                continue

            seen_keys[key] = src
            distinct_or_unverified.append({
                "source": src,
                "origin_id": oid,
                "parent_sha256": parent,
                "status": "verified_distinct_origin",
            })
        else:
            assert parent is not None
            # Parent-only fallback stays in its own namespace and attaches to any existing parent owner
            if parent in seen_parent_owner:
                owner_id, owner_src = seen_parent_owner[parent]
                verified_shared_origin.append({
                    "source": src,
                    "shared_with": owner_src,
                    "origin_id": owner_id,
                    "parent_sha256": parent,
                    "status": "verified_shared_origin",
                })
                continue

            key = ("parent", parent)
            seen_keys[key] = src
            seen_parent_owner[parent] = (parent, src)
            distinct_or_unverified.append({
                "source": src,
                "origin_id": parent,
                "parent_sha256": parent,
                "status": "verified_distinct_origin",
            })

    # Canonicalize Pass 2 by (shingle_count, quote, source) so atomic sources precede composites
    unlabeled.sort(key=lambda item: (len(item[2]), item[1], item[0]))

    unlabeled_shingles: list[tuple[str, set[tuple[str, ...]]]] = []
    for src, _quote, sh in unlabeled:
        matched_dup = None
        for prev_src, prev_sh in labeled_shingles:
            if sh and prev_sh:
                containment = len(sh & prev_sh) / max(min(len(sh), len(prev_sh)), 1)
                if containment >= overlap_threshold:
                    matched_dup = prev_src
                    break
        if matched_dup is None:
            for prev_src, prev_sh in unlabeled_shingles:
                if sh and prev_sh:
                    containment = len(sh & prev_sh) / max(min(len(sh), len(prev_sh)), 1)
                    if containment >= overlap_threshold:
                        matched_dup = prev_src
                        break
        if matched_dup is not None:
            likely_text_duplicates.append({
                "source": src,
                "overlaps_with": matched_dup,
                "status": "likely_text_duplicate",
            })
        else:
            distinct_or_unverified.append({
                "source": src,
                "origin_id": None,
                "status": "unverified_distinct_text",
            })
            unlabeled_shingles.append((src, sh))

    verified_distinct_origin_count = sum(
        1 for x in distinct_or_unverified if x["status"] == "verified_distinct_origin"
    )
    unverified_provenance_count = sum(
        1 for x in distinct_or_unverified if x["status"] == "unverified_distinct_text"
    )

    return {
        "raw_citation_count": len(citations),
        "verified_shared_origin_count": len(verified_shared_origin),
        "conflicting_provenance_count": len(conflicting_provenance),
        "likely_text_duplicate_count": len(likely_text_duplicates),
        "verified_distinct_origin_count": verified_distinct_origin_count,
        "unverified_provenance_count": unverified_provenance_count,
        "distinct_or_unverified_count": len(distinct_or_unverified),
        "provenance_uncertainty_present": bool(
            unverified_provenance_count > 0
            or len(likely_text_duplicates) > 0
            or len(conflicting_provenance) > 0
        ),
        "verified_shared_origin": verified_shared_origin,
        "conflicting_provenance": conflicting_provenance,
        "likely_text_duplicates": likely_text_duplicates,
        "distinct_or_unverified": distinct_or_unverified,
    }
