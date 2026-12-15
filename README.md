# RuCM Logic Engine (RLE)

Local-first Russian/English argument analysis service for RuCM Community AI and other clients.

**Status:** 0.1.0 development build. Shadow use only. The binary classifier misses many errors. See [measurements](metrics.json), [sources](SOURCES.md), [operations and API](OPERATIONS.md) and [release gates](PROGRESS.md).

### Quick start

From the project directory with uv 0.9.18 on x86-64:

```sh
uv sync --locked --python 3.12.12
uv run --locked python -m rle.assets
OPENBLAS_NUM_THREADS=1 uv run --locked python train.py
uv run --locked pytest -q
uv run --locked rle serve
```

The initial download includes a 428 MB model. Subsequent inference is offline. Keep the service on loopback. English and Russian are accepted. Model quality differs by language. No Discord listener is installed.

The wheel contains the service code. Prepare the model bundle from this checkout first, then point `RLE_DATA` at its directory. Startup checks the encoder, tokenizer and classifier digests. After upgrading from the initial 0.1.0 snapshot, regenerate the bundle in a fresh directory. Do not mix the original heads with the new encoder.

### Validation

* [Fallacy and claim metrics](metrics.json) include abstentions in recall. The English NLLG set has 894 positives in 1,000 examples. Precision at that prevalence should not be extrapolated to a chat stream. The short translated subset and in-project claim examples are diagnostic only.
* [NLI metrics](nli_metrics.json) use Russian TERRa and English SNLI. Their label sets differ. Russian not-entailment can also mean neutral.
* `uv run --locked python evaluate_transfer.py` translates the entire NLLG evaluation set locally with OPUS-MT, then scores the frozen model. See [the full Russian transfer report](transfer_metrics.json). This optional diagnostic downloads approximately 115 MB on first use. Unusable translations and overlap exclusions count as abstentions. Translation can alter meaning. No translated evaluation rows enter training.
* `uv run --locked python http_bench.py` measures short requests on an ephemeral loopback port. Target-host results and open acceptance items are in [PROGRESS.md](PROGRESS.md).

### Быстрый старт

Команды выше создают окружение Python 3.12, проверяют файлы, обучают классификаторы и запускают API на 127.0.0.1:8765. Примеры запросов и откат описаны в [инструкции](OPERATIONS.md). Модель выдаёт предположения для проверки человеком. Автоматические санкции и наблюдение за каналами отключены.

## Requirements

- Python; AGPL-3.0 licensing for project code. Third-party datasets and models retain their own licenses.
- Target host: Debian 13 x86-64, Intel i7-6700 (4 cores / 8 threads, AVX2), 16 GB RAM, GTX 1050 Ti (4 GB), NVIDIA driver 550.163.01, Docker 26.1.5.
- CPU-first deployment using a pinned Python 3.12 container and ONNX Runtime. GPU is optional; Pascal support must be verified before enabling it. No host CUDA toolkit required for CPU inference.
- Russian and English; local inference without mandatory paid APIs.
- Apply established methods rather than organize a separate research laboratory or conduct architecture research. Maintain ordinary engineering tests, validation and release acceptance checks.
- Use publicly available training sources with verified usage rights; do not require private Discord messages or publish personal data.

## Implementation direction

1. Input validation and bounded conversation context.
2. Lightweight multilingual text classification to identify claims and candidate argumentation errors.
3. Pairwise natural language inference for contradiction/entailment candidates. Initial backend: MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli (MIT, published ONNX export).
4. Supervised multilingual fallacy classifier trained on compatible public datasets, with explicit no-fallacy examples, calibrated scores and an abstention option.
5. Formal checking only for explicitly structured propositions; no claim that natural language can be automatically converted into reliable proofs.
6. Local HTTP API, bounded queues, resource limits and Docker deployment; Community AI integration.
7. Human review for disputed findings. No automatic penalties, personal intelligence scores or public shaming.

## Public data candidates

- CoCoLoFa: https://github.com/Crowd-AI-Lab/cocolofa (English comments, including no-fallacy cases).
- LOGIC: https://github.com/causalNLP/logical-fallacy (fallacy categories).
- RuFal: https://huggingface.co/datasets/benmshultz/RuFal_fallacy_detection (Russian-domain examples; verify language fields and rights).
- MAFALDA: https://github.com/ChadiHelwe/MAFALDA (independent annotated evaluation).
- XNLI: https://huggingface.co/datasets/facebook/xnli (multilingual NLI).

These are candidate sources, not a claim that all have compatible licenses or have been downloaded. Import only after checking licenses and provenance. Keep training and evaluation sources separated, preserve attribution and exclude restricted data.

## Acceptance

Require unit and integration tests, held-out Russian and English evaluation, per-class precision/recall, abstention and false-positive reporting, target-host resource and latency measurements, and reproducible deployment instructions. No claim of production readiness or guaranteed accuracy until verified.

The engine assesses arguments, not people. A model prediction is not a proof.


### Controlled-text formalization

The shadow endpoint `POST /v1/formalize` and CLI `rle formalize` propose
a bounded propositional abstraction from explicit bilingual, line-separated
premises and conclusion. Z3 verifies that abstraction only. Optional
bidirectional NLI alias hints require human confirmation and never change
the symbolic result. Unsupported free-form arguments abstain. See
[OPERATIONS.md](OPERATIONS.md) for syntax and limitations.
