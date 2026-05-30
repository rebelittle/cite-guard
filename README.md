# cite-guard

**Structural citation validation for grounded LLM outputs.** Single file, stdlib-only, Apache 2.0.

```python
from cite_guard import check_grounding

answer = "FTI was appointed as monitor [CITE:sears_2017|3|12]."
result = check_grounding(answer, retrieval_chunks)

if not result.valid:
    # Refuse to surface the answer. The model claimed a source
    # that wasn't actually in what we retrieved.
    refuse(result.rejection_reason)
```

## The argument

You ask a language model to ground every claim in a retrieval set. You have two real options:

1. **Tell the model to be careful.** Prompt engineering, "you must cite," "be honest about your sources." Hope.
2. **Make it impossible for an ungrounded claim to ship.** Structural validation, in code, after generation.

`cite-guard` is (2). It is the small primitive that turns *"we instructed the model to cite its sources"* into *"claims that don't cite a retrieved source are rejected, in code, by your pipeline."*

Hybrid retrieval (vector + BM25 + rerank) is the front half of a defensible RAG system. Structural citation validation is the back half. Most legal/medical/regulated RAG pipelines ship one or the other. The ones that matter ship both.

## How it works

Prompt the model to mark every factual claim with a tag of the form `[CITE:document|page|paragraph]`. After generation, `check_grounding(answer, retrieval_chunks)` does three things:

1. **Parse** every tag out of the generated text.
2. **Match** each tag against the chunks that were actually given to the model — normalized document title equality plus exact page and paragraph integers.
3. **Reject** the whole answer if any tag fails to match, or if fewer than `min_citations` tags appear.

A passing result means every tag found a matching chunk. It does *not* mean the answer is semantically correct — only that nothing in the answer claims a source that wasn't actually retrieved. That gap (matching is structural, not semantic) is the right gap: it's the gap human reviewers exist to close.

## Install

```bash
pip install cite-guard
```

No runtime dependencies. Python ≥ 3.10.

## The Chunk contract

`cite-guard` validates citations against retrieval chunks you supply. A "chunk" is any object that exposes three attributes:

```python
class Chunk(Protocol):
    document_title: str
    page: int
    paragraph: int
```

Anything that satisfies the protocol works — dataclass, pydantic model, namedtuple, hand-rolled class:

```python
from dataclasses import dataclass

@dataclass
class MyChunk:
    document_title: str
    page: int
    paragraph: int
    # ...plus chunk_id, text, embedding, score, whatever else
    # your retriever carries. cite-guard ignores everything but
    # the three matching fields.
```

`cite-guard` does not care about chunk IDs, embeddings, scores, source URLs, or anything else your retriever produces. Only the three fields used for matching.

## Customizing the tag format

The default tag format is `[CITE:document|page|paragraph]`. If your prompts use a different shape, pass a custom regex with three capturing groups (document, page, paragraph):

```python
import re
from cite_guard import check_grounding

custom = re.compile(r"\(cite\s+([^/]+)/(\d+)/(\d+)\)")
result = check_grounding(answer, chunks, pattern=custom)
```

Page and paragraph are converted to `int` and must parse as such. If your sources use non-integer identifiers (section numbers like `3.4.2`, paragraph IDs like `12a`), this library is not the right fit out of the box — fork the matching logic in `_normalize_title` / `validate_citations` to suit.

## API

| Function / class | Purpose |
|---|---|
| `check_grounding(answer, chunks, *, min_citations=1, pattern=...)` | Full pipeline; returns `GroundingResult`. The function you'll usually call. |
| `parse_citations(text, *, pattern=...)` | Extract tags only; returns `list[ParsedCitation]`. |
| `validate_citations(parsed, chunks)` | Match parsed tags against chunks; returns `list[ValidatedCitation]`. |
| `Chunk` (Protocol) | The structural contract chunks must satisfy. |
| `ParsedCitation` | A tag extracted from text: `raw`, `document_title`, `page`, `paragraph`, `start`, `end`. |
| `ValidatedCitation` | A parsed tag + the matching chunk (or `None`). `.valid` is `True` iff a match was found. |
| `GroundingResult` | Aggregate result: `citations`, `valid`, `rejection_reason`, `invalid_count`. |

## What it isn't

- **Not a retriever.** Bring your own retrieval — vector, BM25, hybrid, knowledge graph, whatever.
- **Not an LLM client.** Bring your own model.
- **Not an evaluator.** Bring your own eval harness.
- **Not an entity-linker or knowledge graph.** Citation tags map to chunks by exact `(document, page, paragraph)` match. If you need semantic linking, this is upstream of you.
- **Not a semantic correctness check.** A passing `GroundingResult` says the citations point at retrieved chunks. It does not say the surrounding sentences faithfully describe those chunks. That is what your lawyer (or your human reviewer) is for.

## Why a standalone library

Extracted from [Aldine](https://projectaldine.com), a citation-grounded retrieval product for Canadian small-firm legal practice. The case for releasing this layer separately:

The open-source legal-AI conversation in 2026 is centered on multi-agent orchestration and prompt libraries — the front-of-house substrate. Lavern's own README (a well-engineered, public OSS legal-AI release earlier this month) describes the absence of vector retrieval as *"the obvious next move"* they haven't built. The other obvious move, less often named, is enforcing citations in code instead of in prompts. This library is that move, packaged so anyone can take the dependency.

If you're building a RAG system that has to be defensible under malpractice or regulatory exposure — legal, medical, finance, anything where a hallucinated source is the failure mode — you want this primitive in your pipeline. It's ~200 lines. Take the dependency, vendor the file, or write your own; the discipline is what matters, not the implementation.

## License

Apache 2.0. See [LICENSE](./LICENSE).

## Acknowledgments

Built as part of [Aldine](https://projectaldine.com). Released separately because the structural-validation pattern deserves to be a primitive, not a feature buried inside a vertical product.
