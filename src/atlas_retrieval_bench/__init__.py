"""atlas-retrieval-bench: reproducible retrieval, provenance, and bounded rescoring benchmarks."""

from .provenance import classify_citation_provenance
from .quant_rescore import quantize_symmetric, rescore_bounded
from .retrieval import (
    retrieve_line_only,
    retrieve_sentence_to_paragraph,
    split_paragraphs_full_doc,
    window_around_hit,
)

__all__ = [
    "classify_citation_provenance",
    "quantize_symmetric",
    "rescore_bounded",
    "retrieve_line_only",
    "retrieve_sentence_to_paragraph",
    "split_paragraphs_full_doc",
    "window_around_hit",
]
