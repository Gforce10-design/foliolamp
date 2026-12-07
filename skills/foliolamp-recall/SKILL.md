---
name: foliolamp-recall
description: Look up citeable references in a caller-approved local catalog when the host has no question hook. Use when the user asks for sources from that catalog.
---

Use the catalog already selected by the host or explicitly supplied by the user. Pass the question as an argument to the installed adapter:

```sh
python -I -m foliolamp_adapter examples/sample.json -- "blue orchard"
```

Replace the example catalog and question with the authorized inputs. Use the returned references as citations. If the result cannot supply a citation, continue the original question and distinguish an unavailable lookup from a search with no matches. Enable one lookup path per turn.
