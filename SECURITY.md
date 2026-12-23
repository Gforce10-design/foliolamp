# Security

## Core (`foliolamp.py`, `foliolamp_adapter.py`, `foliolamp_sqlite.py`, `foliolamp_markdown.py`)

The FolioLamp core is a read-only local tool. It makes no network calls and only reads files inside the collection you explicitly allow.

## Optional Unified Extension (`foliolamp_unified/`)

`foliolamp_unified/` is an optional extension layer (Python standard library only) that adds:
- A local canonical SQLite graph store (stored outside the repository by default at `~/.local/share/foliolamp/store.sqlite` with `0600` permissions on DB/WAL/SHM/lock files, `flock` write serialization, symlink rejection, and atomic all-or-nothing fail-closed auto-migration from legacy `store.json`).
- An MCP stdio server defaulting to fail-closed host trust (`FOLIOLAMP_HOST_TRUST=cloud`), blocking `local_only` record content, IDs, paths, hashes, exclusion counts, and incident graph edges from read/search/timeline/vector/hybrid responses (enforced in SQL `WHERE local_only = 0` across `records_fts`, `embeddings`, `foliolamp_timeline`, and 1-hop neighbors), and rejecting cloud-host overwrites of existing `local_only` record IDs (note: rejecting a duplicate-ID write prevents overwriting a protected record rather than hiding whether that ID is protected).
- Optional loopback-only local model calls (`FOLIOLAMP_MODE=local`) and explicit opt-in HTTPS cloud API calls (`FOLIOLAMP_MODE=cloud`, `FOLIOLAMP_ALLOW_CLOUD=1`) with IP pinning (blocking private, loopback, link-local, and CGNAT `100.64.0.0/10` targets), redirect blocking, and environment-proxy bypass.

To report a vulnerability, use **Report a vulnerability** on the repository's Security tab. Please do not open a public issue.

Only the latest commit on `main` is supported.
