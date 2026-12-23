# FolioLamp · 폴리오램프

FolioLamp is a read-only local reference search tool that finds relevant sources in material you can already read, before an answer is written. It is named after a reading lamp that lights the passage you need. It runs without a model or any external service, using only the Python standard library.

Search results contain only IDs and sources. The caller that manages a data file decides its `allowed_ids` and `documents`; if access policy must be enforced across users, decide the input scope at a separate boundary that users cannot modify. All example data is synthetic.

FolioLamp 是一个只读的本地参考资料搜索工具，它会在写出答案之前，先从你已经可以阅读的资料中找出相关来源。它的名字来自照亮所需段落的阅读灯。它不使用模型或任何外部服务，仅使用 Python 标准库运行。

搜索结果只包含 ID 和来源。管理数据文件的调用方决定其 `allowed_ids` 和 `documents`；如果需要在多个用户之间强制执行访问策略，应在用户无法修改的独立边界处决定输入范围。所有示例数据均为合成数据。

FolioLamp は、回答を書く前に、すでに読めるローカル資料の中から関連する出典を見つける読み取り専用の検索ツールです。名前は、必要な一節を照らす読書灯に由来します。モデルや外部サービスを使わず、Python 標準ライブラリだけで動作します。

検索結果には ID と出典だけが含まれます。データファイルを管理する呼び出し側が `allowed_ids` と `documents` を決めます。複数のユーザー間でアクセスポリシーを強制する必要がある場合は、ユーザーが変更できない別の境界で入力範囲を決めてください。サンプルデータはすべて合成データです。

FolioLamp는 질문에 답하기 전, 읽을 수 있는 로컬 자료에서 관련 출처를 먼저 찾아 줍니다. 책의 필요한 대목을 비추는 독서등에서 이름을 따왔습니다. 모델이나 외부 서비스 없이 실행합니다.

```sh
python3 -B foliolamp.py examples/sample.json "blue orchard"
python3 -B -m unittest discover -s tests -v
```

Example output:

```bash
$ python3 -B foliolamp.py examples/sample.json "blue orchard"
[{"id": "orchard-1", "reference": "examples/sample.json#orchard-1"}]
```

프로젝트 사본에서 설치할 때는 `python3 -m pip install .`을 실행합니다. 표준 라이브러리만 사용하며, 패키지 빌드에는 setuptools가 필요합니다. 위 예제는 설치 없이도 실행할 수 있습니다.

자료 파일의 `allowed_ids`와 `documents`는 같은 파일을 관리하는 호출자가 지정합니다. 여러 사용자 사이에 접근 정책을 강제해야 한다면 사용자가 고칠 수 없는 별도 경계에서 입력 범위를 결정해야 합니다. 검색 결과는 ID와 출처만 담습니다. 예제의 자료는 모두 합성입니다.

## 질문 훅과 대체 스킬

[읽기 전용 어댑터 규격](docs/read-adapter.md)에 질문과 출처의 반환 형식을 설명했습니다. 패키지를 설치한 환경에서 소스 폴더의 합성 이벤트 세 건을 실행합니다.

```sh
python examples/question_hook.py examples/sample.json < examples/question-events.jsonl
```

첫 질문에 출처 한 건이 반환되고, 같은 턴의 재시도와 관련 없는 질문에는 출처 없이 계속 응답합니다. 훅을 지원하지 않는 호스트의 [대체 스킬](skills/foliolamp-recall/SKILL.md)은 설치된 어댑터를 직접 호출합니다.

```sh
python -I -m foliolamp_adapter examples/sample.json -- "blue orchard"
```

## Optional Unified MCP Extension (`foliolamp_unified/`)

`foliolamp_unified/` is a self-contained optional layer (Python standard library only) that keeps the core read-only tools untouched while adding:

- **Subscription-host MCP server** (`foliolamp_unified/foliolamp_mcp_server.py`, default `FOLIOLAMP_MODE=host_subscription`, `FOLIOLAMP_HOST_TRUST=cloud`): zero extra API keys, fail-closed `local_only` protection across all tools, and an atomic `0600` SQLite graph store outside the repo (`~/.local/share/foliolamp/store.sqlite`, with symlink rejection and `flock` write serialization).
- **Entity & causal timeline (`foliolamp_timeline`)**: extracts work IDs (`WL-*`, `R-*`, `PR #*`) and `#tags` (including compound Korean particles), stores typed causal/temporal edges (`caused_by`, `supersedes`, `follows`, `related_to`), returns the latest matching timeline slice in chronological order (`total_matched`, `truncated`), and attaches 1-hop causal neighbors while blocking `local_only` nodes/edges in SQL for cloud hosts.
- **SQLite FTS5 + persistent local vectors + RRF recall (per-tool signals)**: upgrades schema v1→v2 atomically with `records_fts` (FTS5 with `unicode61` + CJK bigrams + entities) and `embeddings` (float32 vectors keyed by `record_id`, `model_id`, and `sha256`, invalidated on record update), enforcing `WHERE local_only = 0` inside SQL before ranking and verifying canonical `sha256` on every returned record:
  - `foliolamp_search`: indexed SQLite FTS5 search (with Layer-1 fallback; no vector or graph expansion).
  - `foliolamp_prepare_synthesis` (and `foliolamp_query` in default `host_subscription` mode): SQLite FTS5 + 1-hop causal graph neighbors (zero extra API keys; does not call embedding models).
  - `foliolamp_query` (when `FOLIOLAMP_MODE=local` or `cloud` with `FOLIOLAMP_EMBED_MODEL` configured): 3-signal RRF hybrid recall combining SQLite FTS5 + persisted SQLite vector cosine similarity + 1-hop causal graph neighbors.
  - **Schema v1/v2 compatibility**: upgrading a v1 `store.sqlite` to v2 is automatic and atomic on first open. Do not run an older v1 server concurrently against a v2 `store.sqlite` (a running v1 server will not update `records_fts`, and restarting an older v1 server against a v2 database is rejected with `unsupported store schema version`).
- **Legacy JSON auto-migration**: when `store.sqlite` is empty and a sibling `store.json` exists, records are validated and migrated in a single all-or-nothing transaction (leaving `store.json` untouched).
  - **Fail-closed privacy vs. rejection**: records with missing/non-boolean `local_only` or missing `sha256` are migrated fail-closed as `local_only=true`; duplicate record IDs or records whose present `sha256` does not match their content abort migration with 0 rows written (`store integrity verification failed`).
  - **Re-classifying fail-closed records**: if a migrated record was marked `local_only=true` fail-closed and you intentionally want it readable by cloud hosts, start a trusted local server (`FOLIOLAMP_HOST_TRUST=local`) and re-save that record via `foliolamp_record_save` with `"local_only": false`.
  - **Do not run older servers against `store.json` after migration**: writing to `store.json` from an older server after SQLite migration will cause the two stores to diverge. Archive or remove `store.json` once you confirm `store.sqlite` is active.
  - **If migration is rejected (`store integrity verification failed`)**: back up `store.json`, remove duplicate record IDs or fix/remove records with corrupted `sha256` digests, and restart the server (or pass `--store <new-path>.sqlite` to start fresh).
- **Optional local / cloud model adapters** (`foliolamp_unified/model_provider.py`): loopback-only local servers (`FOLIOLAMP_MODE=local`) or explicit opt-in HTTPS cloud APIs (`foliolamp_unified/mcp.cloud.example.json`).
- **Self-contained plugin manifests**: `foliolamp_unified/.claude-plugin/plugin.json`, `foliolamp_unified/.codex-plugin/plugin.json`, and `foliolamp_unified/mcp.json`.

```sh
PYTHONPATH=. python3 -B -W error -m unittest discover -s foliolamp_unified -p "test_*.py" -v
```
