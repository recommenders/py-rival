# Contributing

```bash
pip install -e ".[dev]"
pytest            # tests
ruff check .      # lint
ruff format .     # format
mypy              # type check
```

CI runs the same checks. Conventions:

- Public functions, classes and methods have numpy-style docstrings.
- Every option that changes a reported number is a named parameter that shows up in the metric label or the protocol card.
- New metric variants need a hand-computed test (`tests/test_metrics.py`) and a reference implementation (`tests/test_reference.py`).
- Changing a default needs a reason in the defaults table of `DESIGN.md`.
