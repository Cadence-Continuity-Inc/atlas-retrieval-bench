# atlas-retrieval-bench

Zero-dependency, reproducible Python benchmarks for three recurring failure modes in local AI research and retrieval systems:

1. **Sentence-to-Paragraph Retrieval ("One Line Away"):** Scores sentences across the full document (no 12k head clip), preserves the exact winning occurrence's character offsets, and expands winners to a hit-centered window of their enclosing paragraph within a strict separator-inclusive character budget (covering joined `paragraph_text`, excluding metadata). Adjacency recovery is conditional on budget fit; `window_around_hit` reserves up to 20% of `max_chars` as lead-in before an interior match, favoring text following the match when budget is tight.
2. **Canonicalized 2-Pass Citation Provenance:** Canonicalizes Pass 1 (labeled citations) and Pass 2 (unlabeled citations) before representative selection so output counts and classifications are order-invariant across input permutations. Strips both `origin_id` and `parent_sha256` before fallback and fails closed on conflicting metadata: whenever two or more distinct `origin_id` values claim the same `parent_sha256`, **all** citations referencing that conflicted parent are quarantined in `conflicting_provenance` (setting `provenance_uncertainty_present = True`) rather than arbitrarily trusting the lexicographically first ID. *Trusted-input boundary:* declared `origin_id` values are treated as upstream metadata; distinct declared IDs alone cannot independently verify observation independence, and order invariance is separate from metadata truth.
3. **Bounded Upper-Bound Vector Rescoring (`int8` vs. `int4`):** Demonstrates exact top-k ranking agreement on synthetic unit-vector fixtures using symmetric quantized document-vector first-pass scoring (keeping query vectors in float) plus a conservative quantization and IEEE-754 floating-point error bound (rechecking exact ties and near-ties). *Measurement scope:* recheck counts reflect second-pass exact dot products only (excluding reading and quantizing original vectors on each call), and this benchmark measures ranking agreement on these synthetic fixtures only, with no wall-clock speed or capacity claim.

## Quickstart (Python 3.10+, Zero External Dependencies)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m atlas_retrieval_bench.cli
PYTHONPATH=src python3 -m atlas_retrieval_bench.cli --json
```

## Design Boundaries

- **100% synthetic, deterministic test fixtures:** No private documents, no network calls, no API keys required.
- **Receipt scope:** The CLI SHA-256 receipt hashes the benchmark output payload, not the source tree; pin source files separately with `sha256sum`.

## License

MIT License (Cadence Continuity Inc.).
