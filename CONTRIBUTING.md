# Contributing

Thanks for your interest in FolioLamp.

## Run the tests

```bash
python3 -B -m unittest discover -s tests -v
```

No installation or external services are needed; FolioLamp uses only the
Python standard library.

## Issues and pull requests

- For a bug, include the command you ran, the input shape (synthetic data
  only, please), and what you expected versus what happened.
- Keep pull requests small and focused, and add or update a test when
  behavior changes.
- Search results intentionally contain only IDs and sources; changes that
  widen what a result exposes need a clear reason.
