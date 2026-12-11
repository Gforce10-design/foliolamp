# Read-only adapter v1

The host binds an adapter to an already-authorized collection. Python integrations implement `ReadAdapter.search(query, limit)`. The adapter applies source permissions before text matching. The JSON demonstration adapter uses a local catalog and applies its allow list plus the shared visibility field. It is suitable for data controlled by the catalog owner.

The common entry point `find(adapter, query, limit=3)` accepts a UTF-8 question up to 1,024 bytes and an integer limit from 1 to 3. Results use this envelope:

```json
{"version":1,"operation":"search","status":"ok","references":[{"id":"orchard-1","reference":"examples/sample.json#orchard-1"}]}
```

The result status is `ok`, `no_results`, `access_denied`, `unavailable`, or `invalid_request`. Sources may keep stable record IDs and relative reference paths with optional fragments. Each result has exactly the source's ID and reference. The package does not ask the model to infer source permissions. It offers search as the sole operation. An adapter that handles permission revocation applies the current source policy on every call.

The demonstration read hook fixes the catalog at launch. It accepts JSON Lines with `event`, `turn`, and `question` from the host and expects `event=before_first_answer`. The host generates turn IDs and gives this example stream one conversation's lifetime. It keeps the original question and attaches the returned `references` as separate data. Every response requests `action=continue`. A repeated turn, missing result, invalid event, lookup error, or child timeout yields an empty list. Duplicate suppression keeps the most recent 256 lookup attempts for this stream: a failed or timed-out attempt still counts, a turn that leaves that window may be searched again when redelivered, and each stream starts with its own record. The example starts no listener and registers no hook with any client. Run or inspect the hook from the source checkout after installing the package.

## Question hook input limits

The hook counts up to 4,096 bytes per JSON line, including LF or CRLF when
present. A final line without LF is processed at EOF. The separate question
limit is 1,024 UTF-8 bytes after JSON decoding.

On byte 4,097 the hook emits one empty `continue` response, skips the rest
of that line through LF or EOF in bounded reads, and keeps the same turn
history. No part of that line triggers a lookup or claims a turn. The host
must finish sending the line even if it has already received the reply.
The lookup timeout does not cover input. Hosts should bound input delivery
time and recover a stalled stream using a fresh pipe. Restarting the hook
starts a new turn history.
