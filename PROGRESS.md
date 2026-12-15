## 2026-12-15 · Symbolic engine

From b0a3b1e on codex/rle. Local uv 0.9.18, Python 3.12.12, uv sync.
pytest -q → 6 passed (CNF validation, satisfiability and unsat core).
ssh -o BatchMode=yes homeserver → Permission denied (publickey).
Next: verified CPU MiniLM, supervised heads and shadow API.

## CPU inference and shadow service

uv sync --locked, python -m rle.assets (four verified files), python train.py
produced heads.onnx and metrics.json. Fixed pytest import path after collection failure.
pytest -q -s --tb=short → 21 passed, Starlette httpx deprecation warning.
ruff check rle tests train.py bench.py, uv pip check and uv lock --check passed.
python bench.py on Windows AMD64, warm TestClient, 30 samples per case.
RU/EN p50 without context 3.35/3.20 ms, with one pair 8.55/10.92 ms,
one-pair p95 10.14/13.88 ms. Target Debian still inaccessible via SSH.
External EN coverage 44.9%, FPR 15.09%. RU translations 38.1% coverage,
one true positive out of 18. Insufficient for release. No active monitoring.
Next: CI build, operations guide, independent native data and target checks.
