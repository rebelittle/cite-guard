"""Tests for cite_guard.

Run with: `uv run pytest` or `pytest -q` after `pip install -e ".[dev]"`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pytest

from cite_guard import (
    GroundingResult,
    ParsedCitation,
    check_grounding,
    parse_citations,
    validate_citations,
)


# Minimal chunk shape used across tests. cite_guard accepts any object
# with these three attributes — pydantic model, dataclass, hand-rolled
# class. We use a dataclass for the tests because it's the cheapest
# stdlib-only way to satisfy the Protocol.
@dataclass
class FakeChunk:
    document_title: str
    page: int
    paragraph: int


# ---------- parse ------------------------------------------------------------


def test_parse_single_citation():
    text = "FTI was appointed as monitor [CITE:sears_2017|3|12]."
    parsed = parse_citations(text)
    assert len(parsed) == 1
    assert parsed[0].document_title == "sears_2017"
    assert parsed[0].page == 3
    assert parsed[0].paragraph == 12


def test_parse_multiple_citations():
    text = "[CITE:doc1|1|0] then [CITE:doc2|2|3] then [CITE:doc3|10|14]"
    parsed = parse_citations(text)
    assert len(parsed) == 3
    assert [p.document_title for p in parsed] == ["doc1", "doc2", "doc3"]
    assert [p.page for p in parsed] == [1, 2, 10]
    assert [p.paragraph for p in parsed] == [0, 3, 14]


def test_parse_whitespace_inside_tag():
    text = "[CITE: doc with spaces | 7 | 2 ]"
    parsed = parse_citations(text)
    assert len(parsed) == 1
    assert parsed[0].document_title == "doc with spaces"
    assert parsed[0].page == 7
    assert parsed[0].paragraph == 2


def test_parse_no_citations_returns_empty():
    assert parse_citations("Just plain text, no tags.") == []


def test_parse_offsets_round_trip():
    """start/end positions must slice back to the literal tag text."""
    text = "AAAA [CITE:doc|1|0] BBBB"
    parsed = parse_citations(text)
    assert text[parsed[0].start : parsed[0].end] == "[CITE:doc|1|0]"


def test_parse_rejects_pipe_in_title():
    """`|` inside the title would break the format; the regex must skip it."""
    text = "[CITE:bad|title|1|0]"
    # The regex greedily matches up to a `|`, so this should not parse
    # as a valid citation at all (doc title would be empty / malformed).
    parsed = parse_citations(text)
    # If it parses, the doc title must NOT contain a pipe.
    for p in parsed:
        assert "|" not in p.document_title


# ---------- validate ---------------------------------------------------------


def test_validate_exact_match():
    chunks = [FakeChunk("Sears 2017", 3, 12)]
    parsed = parse_citations("[CITE:Sears 2017|3|12]")
    validated = validate_citations(parsed, chunks)
    assert validated[0].valid is True
    assert validated[0].chunk is chunks[0]


def test_validate_normalization_lowercases():
    chunks = [FakeChunk("SEARS 2017", 3, 12)]
    parsed = parse_citations("[CITE:sears 2017|3|12]")
    assert validate_citations(parsed, chunks)[0].valid is True


def test_validate_normalization_collapses_separators():
    """Underscores, hyphens, and whitespace all normalize to a single space."""
    chunks = [FakeChunk("sears-2017_initial-order", 3, 12)]
    parsed = parse_citations("[CITE:sears 2017 initial order|3|12]")
    assert validate_citations(parsed, chunks)[0].valid is True


def test_validate_page_must_match_exactly():
    chunks = [FakeChunk("doc", 3, 12)]
    parsed = parse_citations("[CITE:doc|4|12]")
    validated = validate_citations(parsed, chunks)
    assert validated[0].valid is False
    assert validated[0].chunk is None


def test_validate_paragraph_must_match_exactly():
    chunks = [FakeChunk("doc", 3, 12)]
    parsed = parse_citations("[CITE:doc|3|13]")
    validated = validate_citations(parsed, chunks)
    assert validated[0].valid is False


def test_validate_unknown_document_fails():
    chunks = [FakeChunk("real-doc", 1, 0)]
    parsed = parse_citations("[CITE:fabricated-doc|1|0]")
    validated = validate_citations(parsed, chunks)
    assert validated[0].valid is False


# ---------- check_grounding (full pipeline) ---------------------------------


def test_check_grounding_passes_with_all_valid_citations():
    chunks = [FakeChunk("doc-a", 1, 0), FakeChunk("doc-b", 2, 5)]
    text = "Fact one [CITE:doc-a|1|0]. Fact two [CITE:doc-b|2|5]."
    r = check_grounding(text, chunks)
    assert r.valid is True
    assert r.rejection_reason is None
    assert len(r.citations) == 2
    assert all(c.valid for c in r.citations)
    assert r.invalid_count == 0


def test_check_grounding_rejects_on_any_unmatched_citation():
    chunks = [FakeChunk("doc-a", 1, 0)]
    text = "Real [CITE:doc-a|1|0]. Fake [CITE:fabricated|99|99]."
    r = check_grounding(text, chunks)
    assert r.valid is False
    assert r.invalid_count == 1
    assert "failed to validate" in r.rejection_reason
    # The rejection reason names the first unmatched citation.
    assert "fabricated" in r.rejection_reason


def test_check_grounding_rejects_below_min_citations():
    r = check_grounding("plain text, no tags", [], min_citations=1)
    assert r.valid is False
    assert "at least 1 required" in r.rejection_reason
    assert r.citations == []


def test_check_grounding_min_citations_higher_than_default():
    chunks = [FakeChunk("doc", 1, 0)]
    r = check_grounding("only one [CITE:doc|1|0]", chunks, min_citations=2)
    assert r.valid is False
    assert "at least 2 required" in r.rejection_reason


def test_check_grounding_min_citations_zero_allows_uncited_text():
    """min_citations=0 disables the floor; ungrounded prose still passes if no tags claim a source."""
    r = check_grounding("a statement with no claims", [], min_citations=0)
    assert r.valid is True
    assert r.citations == []


def test_check_grounding_reports_first_unmatched():
    chunks = [FakeChunk("doc", 1, 0)]
    text = "[CITE:doc|1|0] [CITE:wrong|9|9] [CITE:alsowrong|8|8]"
    r = check_grounding(text, chunks)
    assert r.valid is False
    assert "wrong" in r.rejection_reason
    assert "p.9" in r.rejection_reason


def test_check_grounding_with_custom_pattern():
    """Override the default tag pattern for non-default prompt formats."""
    chunks = [FakeChunk("doc", 1, 0)]
    custom = re.compile(r"\(cite\s+([^/]+)/(\d+)/(\d+)\)")
    r = check_grounding("Fact (cite doc/1/0).", chunks, pattern=custom)
    assert r.valid is True
    assert len(r.citations) == 1


def test_protocol_accepts_arbitrary_class():
    """Any object with the three attributes satisfies the Chunk Protocol."""

    class HandRolled:
        def __init__(self, doc: str, p: int, para: int):
            self.document_title = doc
            self.page = p
            self.paragraph = para

    chunks = [HandRolled("doc", 1, 0)]
    r = check_grounding("[CITE:doc|1|0]", chunks)
    assert r.valid is True


def test_returns_documented_dataclasses():
    """The return types must be the public dataclasses, not opaque objects."""
    chunks = [FakeChunk("doc", 1, 0)]
    r = check_grounding("[CITE:doc|1|0]", chunks)
    assert isinstance(r, GroundingResult)
    assert all(hasattr(c, "parsed") and hasattr(c, "valid") for c in r.citations)
    assert isinstance(r.citations[0].parsed, ParsedCitation)
