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

## Integration and release checklist

- [x] Linux CI [49598809138](https://github.com/flex5hybrid/RuCM.LogicEngine/actions/runs/49598809138) passed at ac5f7bf, including dependency metadata checks, training, tests and Docker build.
- [x] Local pytest -q --tb=short after stronger bilingual assertions → 21 passed, one deprecation warning. API, deployment and recovery guide in OPERATIONS.md.
- [x] gh pr checks 1 --watch --interval 10 passed for d4118e3 (push 49599185494 and PR 49599205359). Docker Compose started successfully, health, Russian NLI and unsat HTTP checks passed. Draft https://github.com/flex5hybrid/RuCM.LogicEngine/pull/1. Local heads.onnx SHA256 d1ca63a2976dc4c1c83d7d244b79f03122cd3ee3294aa44ab9be9e4f520be943.
- [ ] Target host CPU/RSS and rollback rehearsal. Restore noninteractive ssh homeserver authentication first. No host configuration changes.
- [ ] Obtain rights-cleared native RU fallacy data and independent claim/NLI evaluation. Expand bilingual supervision and revalidate on fresh held-out sources. Current external results preclude acceptance.
- [ ] Verify upstream notices before bundling any assets. No weights redistributed.
- [ ] Actual Community AI integration awaits repository access. Only the mock contract is tested.
- [ ] Owner review before release. No active Discord collection, merge, or tag.

## Debian 13.8 baseline at 3175755

SSH restored. Isolated ~/RuCM.LogicEngine, uv 0.9.18 (archive checksum verified),
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1, nice -n 10 uv sync --locked --python 3.12.12 -qq.
.venv/bin/python -m rle.assets && nice -n 10 .venv/bin/python train.py
produced identical metrics and identical heads.onnx SHA256 to the local baseline.
.venv/bin/pytest -q passed 21 tests in 4.04s, one Starlette warning.
.venv/bin/python bench.py on i7-6700 (30 warm in-process samples per case):
RU no context p50/p95 2.07/2.93 ms, EN 2.03/2.68 ms,
RU one pair 8.04/8.63 ms, EN 7.39/7.81 ms. Peak RSS 1189224 KiB.
Saved baseline model and metrics for rollback. Next: multilingual transfer,
real loopback HTTP measurement and rollback rehearsal. No Docker socket access.

## Shared encoder and external NLI evaluation

python train.py, python evaluate_nli.py and pytest -q --tb=short on Windows
(23 passed, one deprecation warning). Candidate on Debian reproduced metrics
and both model hashes followed by 21 earlier tests. Encoder SHA256
df1dc2ed7355bf15ff5dbdb21af246e14b17738dbb621bf4f67367bb36c55068.
MiniLM mean pooling now informs claim detection. Rejected adding pooled
features to fallacy scoring after external English FPR rose to 47.2%,
then 58.5% with pair-held calibration. Restored lexical fallacy scoring.
NLLG is development validation after these observations, not a blind test.
TERRa validation coverage 43.3%, macro F1 .363 (binary entailment).
SNLI validation stride 30 coverage 46.2%, macro F1 .515 (three classes).
python http_bench.py, ephemeral loopback with HTTP keepalive, 30 measured
after one warmup, i7-6700, process peak RSS 1185584 KiB. RU p95 64/84/92 ms
and EN 64/84/96 ms for 0/1/2 short pairs. Next: expand RU training and
verify fail-closed model loading and rollback.
