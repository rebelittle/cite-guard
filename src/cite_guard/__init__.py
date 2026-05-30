"""cite_guard — structural citation validation for grounded LLM outputs.

The pattern: instruct the language model to mark every factual claim
with a tag of the form ``[CITE:document|page|paragraph]``. After
generation, parse every tag and verify each one points to a chunk that
was actually in the retrieval set the model was given. A single
unmatched tag rejects the whole answer.

This module is the structural validator only. It does not orchestrate
retrieval, call models, or prompt them — those are upstream concerns.
It is the small primitive that turns *"the model was instructed to be
careful"* into *"ungrounded claims are rejected in code."*

Quickstart::

    from cite_guard import check_grounding

    answer = "FTI was appointed as monitor [CITE:sears_2017|3|12]."
    result = check_grounding(answer, my_retrieval_chunks)
    if not result.valid:
        # Do NOT show the answer. Refuse with reason.
        log(result.rejection_reason)

Each chunk in ``my_retrieval_chunks`` must expose three attributes:
``document_title: str``, ``page: int``, ``paragraph: int``. Any object
that satisfies that contract works — dataclass, pydantic model,
namedtuple, hand-rolled class. See the ``Chunk`` Protocol below.

Single-file, stdlib-only, Apache 2.0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Protocol, runtime_checkable

__version__ = "0.1.0"


# Default tag pattern: [CITE:document title|page|paragraph]
# - Document title may contain spaces and most punctuation, but not the
#   pipe or square-bracket characters used as tag delimiters.
# - Page and paragraph are integers.
# - Whitespace inside the tag is tolerated.
DEFAULT_TAG_PATTERN: re.Pattern[str] = re.compile(
    r"\[CITE:\s*([^|\[\]]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\]"
)


@runtime_checkable
class Chunk(Protocol):
    """The structural contract a retrieval chunk must satisfy.

    Any object with these three attributes works. cite_guard does not
    care about chunk_id, text, score, or other fields your retriever
    carries — only the three fields used to match a citation tag.
    """

    document_title: str
    page: int
    paragraph: int


@dataclass(frozen=True)
class ParsedCitation:
    """A ``[CITE:...]`` tag extracted from generated text."""

    raw: str
    document_title: str
    page: int
    paragraph: int
    start: int  # byte offset where the tag begins in the source text
    end: int    # byte offset where the tag ends


@dataclass(frozen=True)
class ValidatedCitation:
    """A parsed citation paired with the chunk it matched (or ``None``)."""

    parsed: ParsedCitation
    chunk: Any  # the matched chunk (your type) or None if no match

    @property
    def valid(self) -> bool:
        return self.chunk is not None


@dataclass(frozen=True)
class GroundingResult:
    """The outcome of running ``check_grounding`` on a piece of text."""

    citations: list[ValidatedCitation]
    valid: bool
    rejection_reason: str | None

    @property
    def invalid_count(self) -> int:
        return sum(1 for c in self.citations if not c.valid)


# ---------- internals --------------------------------------------------------


def _normalize_title(title: str) -> str:
    """Lowercase + collapse whitespace/underscores/hyphens.

    Match-friendly: ``"Sears-2017_Initial Order"`` and
    ``"sears 2017 initial order"`` resolve to the same key.
    """
    return re.sub(r"[\s_\-]+", " ", title.strip().lower())


# ---------- public API -------------------------------------------------------


def parse_citations(
    text: str,
    *,
    pattern: re.Pattern[str] = DEFAULT_TAG_PATTERN,
) -> list[ParsedCitation]:
    """Extract every citation tag from ``text``.

    ``pattern`` must define three capture groups in order:
    ``(document_title, page, paragraph)``. Page and paragraph are
    converted to ``int`` and must parse as such. Override ``pattern``
    if your prompt format differs from ``[CITE:doc|page|paragraph]``.
    """
    out: list[ParsedCitation] = []
    for m in pattern.finditer(text):
        out.append(
            ParsedCitation(
                raw=m.group(0),
                document_title=m.group(1).strip(),
                page=int(m.group(2)),
                paragraph=int(m.group(3)),
                start=m.start(),
                end=m.end(),
            )
        )
    return out


def validate_citations(
    parsed: Iterable[ParsedCitation],
    retrieval_set: Iterable[Chunk],
) -> list[ValidatedCitation]:
    """Match each parsed citation against the retrieval set the model saw.

    A match requires (a) normalized document-title equality and (b)
    exact page and paragraph integers. Exact integers because they're
    how a human will locate the cited passage in the source document.
    """
    index: dict[tuple[str, int, int], Any] = {}
    for c in retrieval_set:
        key = (_normalize_title(c.document_title), c.page, c.paragraph)
        # First chunk wins on collision; downstream code is free to
        # decide tie-breakers if they matter to its UX.
        index.setdefault(key, c)

    out: list[ValidatedCitation] = []
    for pc in parsed:
        key = (_normalize_title(pc.document_title), pc.page, pc.paragraph)
        out.append(ValidatedCitation(parsed=pc, chunk=index.get(key)))
    return out


def check_grounding(
    answer: str,
    retrieval_set: Iterable[Chunk],
    *,
    min_citations: int = 1,
    pattern: re.Pattern[str] = DEFAULT_TAG_PATTERN,
) -> GroundingResult:
    """Run the full grounding check on ``answer`` against ``retrieval_set``.

    Rejection rules:

    1. Fewer than ``min_citations`` citation tags in the answer.
    2. Any citation tag that fails to validate against the retrieval set.

    A passing result means every tag found a matching chunk. It does
    NOT mean the answer is semantically correct — only that nothing in
    the answer claims a source that wasn't actually retrieved.

    Suggested call-site::

        result = check_grounding(answer, chunks)
        if not result.valid:
            # Do NOT surface `answer` to the user.
            refuse_with_reason(result.rejection_reason)
        else:
            show_answer(answer, citations=result.citations)
    """
    parsed = parse_citations(answer, pattern=pattern)

    if len(parsed) < min_citations:
        return GroundingResult(
            citations=[],
            valid=False,
            rejection_reason=(
                f"Answer contains {len(parsed)} citation(s); "
                f"at least {min_citations} required."
            ),
        )

    # Materialize so we can iterate twice deterministically.
    chunks_list = list(retrieval_set)
    validated = validate_citations(parsed, chunks_list)

    invalid = [v for v in validated if not v.valid]
    if invalid:
        first = invalid[0].parsed
        return GroundingResult(
            citations=validated,
            valid=False,
            rejection_reason=(
                f"{len(invalid)} citation(s) failed to validate against the "
                f"retrieval set. First unmatched: "
                f"[{first.document_title}, p.{first.page}, "
                f"¶{first.paragraph}]."
            ),
        )

    return GroundingResult(citations=validated, valid=True, rejection_reason=None)


__all__ = [
    "__version__",
    "DEFAULT_TAG_PATTERN",
    "Chunk",
    "ParsedCitation",
    "ValidatedCitation",
    "GroundingResult",
    "parse_citations",
    "validate_citations",
    "check_grounding",
]
