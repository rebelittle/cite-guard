# Changelog

All notable changes to `cite-guard`. Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] — 2026-05-30

Initial release.

### Added

- `check_grounding(answer, retrieval_set, *, min_citations=1, pattern=...)` — full validation pipeline in one call.
- `parse_citations(text, *, pattern=...)` — extract `[CITE:doc|page|paragraph]` tags.
- `validate_citations(parsed, retrieval_set)` — match parsed tags to chunks.
- `Chunk` Protocol — any object with `document_title`, `page`, `paragraph` attributes satisfies the contract.
- `ParsedCitation`, `ValidatedCitation`, `GroundingResult` — public dataclasses for inspection.
- `DEFAULT_TAG_PATTERN` — exposed for callers that want to wrap or extend the default `[CITE:...]` format.
- Apache 2.0 license.
- Stdlib-only; no runtime dependencies.
- `py.typed` marker (PEP 561) for downstream type checkers.
