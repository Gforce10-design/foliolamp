# Changelog

## Unreleased

- Added SQLite + Entity/Causal Event Graph store (`foliolamp_unified/sqlite_graph_store.py`, default `~/.local/share/foliolamp/store.sqlite` with `0600` permissions, `flock` serialization, and atomic fail-closed auto-migration from legacy `store.json`), `foliolamp_timeline` MCP tool, and 1-hop causal neighbor handoff in `foliolamp_prepare_synthesis`.
- Hardened query privacy and precision: removed guessed-ID existence oracle in `UnifiedFolioLamp.query`, filtered Korean date/generic words from sentence fallback, and replaced internal host/model defaults in `foliolamp_unified/mcp.json` with generic placeholders.
- Added optional `foliolamp_unified/` extension (Python stdlib only): single-entry Layer-1/Layer-2 knowledge engine, stdio MCP server with fail-closed `FOLIOLAMP_HOST_TRUST=cloud` `local_only` protection, and self-contained Claude/Codex plugin manifests.
- Added `.gitignore`, updated `SECURITY.md` and `README.md` to document the core vs. optional extension boundary, and included `foliolamp_unified` tests in CI.
- Minimum supported Python is now 3.10. Python 3.9 reached end of life in
  October 2025 and is no longer available on GitHub's default CI runners.
- CI tests on Python 3.10 and 3.13.

## 0.1.0 - 2026-12-18

First tagged release.

- Find references in an explicitly allowed local collection before answering.
- Read-only, standard library only, no network calls.
- Tested on Python 3.9 and 3.15 (61 tests).
- README in English, Chinese, Japanese and Korean; CONTRIBUTING guide.
