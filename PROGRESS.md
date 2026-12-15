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
- [x] SSH restored. Target CPU/RSS measured and isolated application rollback rehearsed below. No host configuration changes.
- [ ] Obtain rights-cleared native RU fallacy data and independent claim evaluation. Expand bilingual supervision and revalidate on fresh held-out sources. Current external results preclude acceptance.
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

## Bilingual training checkpoint on homeserver

python translate.py produced 1406 synthetic training translations (703 pairs).
python train.py in the local environment and ~/RuCM.LogicEngine/bilingual
yielded SHA256 a3b1639364960cb92e2a3d619e8f82d9055eff66d0dac112e5dd5b875ec18067.
uv pip check passed (50 installed packages), pip-licenses --fail-on UNKNOWN
completed. Added protected review history, validation redaction, explicit
Discord consent checks and model digest verification. The first long-input test
exposed automatic tokenizer truncation. Disabled it and verified 302 tokens.
pytest -q --tb=short on Windows and .venv/bin/python -m pytest -q on Debian
passed 25 tests each (one Starlette TestClient deprecation warning).
python evaluate_nli.py matched on both systems. External English fallacy FPR
10.38%, recall 23.04%, coverage 41.7%. RU small translated subset 8/18 hits,
one false positive among just three negatives. Pending broader transfer diagnostic.

Rollback exercise on Debian, before and after restoring baseline 3175755.
Ran nice -n 10 .venv/bin/python http_bench.py in bilingual, baseline root
and bilingual again. Baseline model checked with cmp baseline/heads.onnx
data/heads.onnx. All three passed health, CNF and 186 HTTP shadow requests.
Bilingual initial p50/p95 in ms (0/1/2 pairs) RU 63.99/64.08, 79.98/80.19,
81.95/91.86, EN 64.00/64.07, 80.07/84.13, 80.12/91.92. Peak RSS 1185644 KiB.
After restoration max p95 95.91 ms, peak 1185072 KiB. No persistent server,
monitoring or live traffic. Application rollback only. Docker tested in CI.

## Wheel and extended performance checks

dc2de31 passed both Linux jobs 49604010901 and 49604025367, including
container HTTP checks, dependencies, training, NLI evaluation and tests.
uv build --wheel --out-dir data/wheels produced rucm_logic_engine-0.1.0-py3-none-any.whl
SHA-256 928eff996f826d664326e597c2952f888efac0dd716ad5603c738b5815b42f42.
On homeserver, uv export --locked --no-dev --no-emit-project --format
requirements-txt -o ../runtime.txt followed by uv venv --python 3.12.12 wheel-test.
Offline install lacked cached annotated-doc metadata. Retried uv pip install
--python wheel-test/bin/python --require-hashes -r runtime.txt, then uv pip install
--python wheel-test/bin/python --offline --no-deps rucm_logic_engine-0.1.0-py3-none-any.whl.
uv pip check --python wheel-test/bin/python passed 31 packages.

Using RLE_DATA for the bilingual model, nice -n 10 bin/python -I http_bench.py
from wheel-test reached p50/p95 223.92/231.91 ms RU (256 tokens per pair)
and 212.00/219.96 ms EN (244 tokens per pair). Eight context entries,
two selected, synthetic repeated text, 30 measured sequential requests after
one warmup per case. Short two-pair p95 91.93/95.75 ms RU/EN.
Peak process RSS 1184696 KiB including client. Not a concurrency or live test.

## Evidence selection

Added explicit connector spans and an uncertainty path for ambiguous arguments.
ruff check --fix rle tests and pytest -q --tb=short on Windows passed
34 tests with one existing Starlette warning. uv build --wheel --out-dir
data/updated produced the current development wheel SHA256
325654f95ae3f7535ea80cb7c32f07781f2cb353dbfb618136999ffd85e898ea.
Target .venv/bin/python -m pytest -q passed 34 tests with the same warning.
Installed the matching wheel into a separate runtime-only venv in bilingual,
uv pip check passed (31 packages). nice -n 10 wheel/bin/python -I http_bench.py
p95 in ms RU 64.06/84.08/91.83/224.06, EN 64.08/84.08/95.86/239.65
for zero, one, two short pairs and full context. Peak RSS 1195372 KiB.

## Transfer diagnostic and outstanding acceptance

python evaluate_transfer.py translated all 1000 NLLG records locally using
the pinned OPUS-MT conversion. No evaluation rows published or fitted.
transfer_metrics.json refers to the same frozen head digest as above.
14 filtered rows included as abstentions, 521 total abstentions. Positive
precision 89.57%, recall 27.85%, F1 42.49%, FPR 29/106 (27.36%).
EN positive precision 94.93%, recall 23.04%, F1 37.08%, FPR 11/106.
These scores are not comparable to live prevalence. Translation may change
labels. Do not combine with the 21 example subset or the English source.

Decision: development build only. Need fresh independently labeled RU
and EN claims/non-claims, native Russian fallacies and matched negatives
under explicit reusable terms, and fresh evaluation after remediation.
RuFal e6e87df8398e79e661f103bed9e0a83096d7dcf1 card rechecked,
no license declaration. No private chat data requested. Community AI live
integration awaits its repository. Access to Docker is unnecessary for
the validated Python path. No services left running or host changes made.

## Russian corpus adapters and false positives

Community AI integration deferred at the owner's request. RuFal inspected at its pinned revision. Both splits are English and reuse terms are absent from the source card. Added the Russian SuperGLUE and LOGIC-701 adapters and external fallacy validation. The first changed model passed 37 tests on Debian in 7.59 s. Full-context p95 was 247.63 ms RU and 223.95 ms EN. RCB validation had 220 pairs, 46.4% coverage and no predicted contradictions. This remains a release quality gap.

The first discourse features caused 47 warnings on 98 Russian LOGIC-701 solutions, compared with four in the preceding checkpoint. Inspection implicated temporal, result and contrast markers. Removed those weights and retrained. MuSeRC statement/question validation provides a separate recognition check. All examined validation sets are development evidence once used to make changes.

After feature removal, local python train.py, python validate.py and pytest -q completed. 37 tests passed. NLLG EN FPR 7/106 (6.6%), translated RU FPR 20/106 (18.9%) and RU positive recall 22.6%. Russian LOGIC-701 warning count dropped from 47 to 8, compared with four at dd766bf. MuSeRC question FPR 7/100. Independent English FPR 1/20 with 30/163 positives found. This is a conservative development checkpoint with a recall regression. Remaining release gaps include native Russian fallacy validation and RCB contradiction recall.

## NLI diagnostic and optional DeBERTa backend

Review of 983176d: RCB has 30 contradiction examples and no emitted contradiction;
the aggregate report alone does not distinguish model errors from abstention.
Added `audit_nli.py` with raw argmax, confidence-only and guarded metrics,
per-class confusion matrices, guard counts, contradiction loss attribution, and
original-vs-derived MiniLM logit parity over every eligible validation pair.
The quantized mDeBERTa-v3-base-mnli-xnli ONNX candidate is pinned to its publisher
revision and both SHA-256 digests. Optional backend selection is explicit and
fails closed if assets are missing; MiniLM remains the default. Reports identify
the NLI model separately from the fallacy head. Added tests and CI diagnostics.
No claims of improved accuracy, new trained weights, or completed CI at this
checkpoint. These already-inspected validation sets are development diagnostics,
not blind release evidence. Next: inspect stage metrics, validate the candidate
on fresh held-out sources, and replace the binary lexical fallacy classifier
with supervised contextual classification using rights-cleared training data.
Community AI integration remains deferred.

The CI pipeline now also downloads the pinned optional backend, executes the
same comparison on the three diagnostic corpora, uploads aggregate comparison
results, and smoke-tests the selected backend through Engine.analyze. The
default path remains MiniLM. Added routing and fail-closed configuration tests.
The CI run and model comparison are pending; no target-host measurement has
been made for this candidate.


## Verified NLI diagnosis and explicit inference

GitHub Actions push run 49611922314 at d7b88fb completed successfully
(42 tests, one existing warning; lint, both ONNX models, Docker smoke checks).
RCB: MiniLM raw argmax misses 28 of 30 contradictions; the two remaining
correct argmax decisions are suppressed by context guards. Original vs
derived MiniLM logits match exactly on 219 eligible RCB pairs and 331 SNLI
pairs. Removing guards or lowering thresholds alone cannot solve this.
Macro F1 (raw / guarded): RCB MiniLM .2302/.1288, DeBERTa .3465/.1921;
TERRa guarded .3628 vs .3769; SNLI guarded .5154 vs .4040.
The optional model is operational, not sufficiently reliable to promote.
Keep MiniLM default; no automatic actions. CI comparisons are not blind tests.

Added a separate explicit CNF inference endpoint and CLI with actual
countermodels, separate inconsistent-premises status, and bounded Z3 checks.
Tests cover modus ponens/tollens, affirming the consequent, denying the
antecedent, multi-clause conclusions, tautologies and countermodel validity.
No claim that natural-language text is automatically formalized.
New tests are pending CI at the time of this entry.


## Contextual supervised candidate

Both CI runs at 9d8b0b7 (49613171236 and 49613188675) succeeded; push log
shows 56 tests passed, one existing warning. Added rights-cleared Argotario
adapter (English, CC0; pinned Git blob; filter matching intended/voted labels
with at least three votes; no author IDs), topic-grouped development split,
and a separate full-encoder MiniLM fine-tuning command. The five fallacy
subtypes come from Argotario; existing bilingual contrastive pairs provide
binary supervision via partial-label marginal loss rather than fabricated
subtype annotations. No existing external NLLG/RCB/Saluteface validation
rows are used for training. Added a bounded, separate CPU GitHub Actions
training job with optional ONNX export and logits parity check. Main
runtime, locked dependencies and production backend remain unchanged.
Training job is pending; no new accuracy, trained artifact or bilingual
subtype capability is claimed. Native RU subtype evaluation remains open.


## First contextual training result and correction

Run 49614824246 succeeded at 4cd9f48. On 91 Argotario English topic-held-out
records, binary precision .8594, recall .8088, F1 .8333; false positives
9/23 (.3913). Six-class accuracy .3407, macro F1 .1977. Three subtypes had
zero recall. ONNX parity maximum absolute error 2.98e-7. These results are
not directly comparable with NLLG and do not qualify for production.
Both normal validate runs failed on three lint findings in train_contextual.py;
no downstream normal tests ran. Fixed all three exact findings.

The original partial marginal loss could reinforce whichever positive subtype
already dominated. Replaced it with independent binary and conditional
subtype outputs; untyped examples give zero direct gradient to subtype logits.
Training now uses three epochs; the export returns six normalized joint
log-probabilities. Added external binary diagnostics on NLLG English, its
small translated Russian subset and Saluteface English with fixed .7/.3
abstention thresholds, and overlength/overlap rows counted as abstentions.
All are development evidence, not independent release validation.
New training, ONNX export and normal CI are pending. No production backend
change or deployment. Native Russian subtype validation remains open.


## Owner's isolated Debian preview acceptance

The owner manually deployed 9d8b0b7 on the target home server and submitted
two synthetic Russian examples through Swagger. Both responses reported
heads b08b055c and MiniLM NLI 79f8cda2. The hasty generalization from two
players to the whole community was correctly segmented but labeled
no_fallacy (positive score .1850945): a known false negative. The two
opposing claims about voice chat improving/worsening roleplay quality
produced a contradiction candidate (.9273739), truth remained unverified,
and the standalone fallacy head abstained (.3197223). This does not prove
a violation by any participant or establish a real-world fact.

Added structural and contradiction regression tests plus a strict expected
failure for the missed generalization. These synthetic development examples
must not enter training. The marker must be removed after the fix; an
unexpected pass deliberately requires review. Both normal CI runs at
a04f83f succeeded (49616705058, 49616717196); contextual training
49616704967 was still running when checked. New regression tests are pending
CI. No changes to the running preview or production configuration.


### Additional manual acceptance cases

The same home-server preview correctly abstained on explicit opinion revision
(caution=revision, fallacy score .1539555), flagged an ad hominem argument
(.7189866), and accepted a valid conclusion restricted to the surveyed sample
(.2934323). The last two scores are near the binary decision boundaries;
neither establishes robustness or calibration. Four of five selected manual
cases met their expected outcomes; hasty generalization is still a known
false negative. These are development smoke cases, not a population estimate.
Added all three as API regression tests, without changing production logic or
training data. CI for these new tests is not yet verified.

The repeated home-server request reproduces exactly the original generalization
false negative (.1850945); no runtime change was applied to that preview.
Run 49619569810 failed at Ruff ISC004 in the valid sample regression fixture.
Parenthesized the adjacent strings without changing the test input. The test
suite still requires a successful rerun. No threshold or model change here.


## Three-epoch candidate outcome and next bounded iteration

Run 49616704967 succeeded. Argotario EN six-class accuracy .3956 and macro F1
.3029 (previous .3407/.1977); hasty generalization and red herring recall
still zero. Binary precision/recall .8235/.8235 and FPR 12/23=.5217 at
argmax. At fixed .7/.3, NLLG EN precision .9124, recall .6174, FPR .50;
translated RU subset precision .8421, recall .8889, FPR 3/3; Saluteface EN
precision .9831, recall .7117, FPR 2/20. ONNX parity error 1.43e-6.
Reject promotion: high prevalence inflates precision and false positive
rates are unacceptable. No runtime model change. Normal validation at
ba7551d succeeded, 64 passed, 1 expected failure, 1 warning, Docker passed.

Next iteration: add typed translation of Argotario (same existing pinned
OPUS-MT), two repeats of bilingual typed rows plus existing binary data,
and a topic-disjoint calibration partition before training. Select a positive
threshold per language only on calibration against precision >= .90, recall
>= .70, FPR <= .03; keep fixed threshold baseline and abstention denominators.
If no feasible threshold exists, report failure instead of silently lowering
requirements. Report Wilson upper bound for FPR to expose tiny negative sample
limitations. Thresholds never automatically promote a model. Russian labels
remain translated, not native. Full translated dev diagnostics are separate;
external metrics remain development only. All new code and training await CI.


## V3 results and V4 contrastive training

Run 49622670953 completed successfully. NLLG EN fixed .7 threshold precision
.9030, recall .8333, FPR .7547 (V2 .9124/.6174/.50). Translated NLLG RU
subset: .85/.9444/1.0 (3 negatives); Saluteface EN .968/.7423/.20.
Argotario EN six-class accuracy .3516, macro F1 .2855; RU translated .3077,
.2270. Hasty generalization recall 2/11 in both languages; red herring zero.
Calibration returned no feasible threshold in either language; at .7 EN
40 TP/10 FP, 18 negatives, RU 40 TP/9 FP, 17 negatives. ONNX parity error
2.38e-6. Reject promotion. Normal CI: 69 passed, 1 xfailed, 1 warning.

V4 keeps the same data partitions and external diagnostics, adds conservative
mutual lexical matching of opposite-label synthetic rows (source has no pair
IDs), pair-preserving batches and pairwise logistic ranking loss, weighted
binary CE (negative class weight 2), and explicit premise/conclusion pair
encoding where one unambiguous supported connective is present. The latter
is a heuristic input representation, not automatic formal proof. Ranking
uses matched training examples only, no held-out or owner smoke examples.
Negative cost and ranking weight .5 are fixed engineering choices, not tuned
on external diagnostics. All three changes together prevent attribution of
any change to one factor. Tests check matching, pair batch integrity and
ranking gradient; new CI and metrics pending. No API/runtime change.


## V4 result and V5 evidence layer

V4 training 49626455164 and validation 49626455127/49626468010 succeeded.
73 tests passed, 1 xfailed, 1 warning. EN/RU approximate matched pairs
238/135. Calibration at .7 EN precision .8889, recall .6038, FPR .2222;
RU .8788/.5472/.2353. NLLG EN .9100/.6790/.5660, translated RU subset
.875/.7778/.6667, Saluteface EN .9881/.5092/.05. Neither language has a
feasible threshold; ONNX parity 4.77e-7. EN hasty generalization recall
5/11, translated RU 2/11. No promotion.

V5 adds an advisory structural review layer to the existing shadow API
without retraining or altering its legacy binary score. It identifies
limited premise/conclusion patterns for sample-to-population, temporal
causality and personal attack, returns evidence spans and review questions,
and distinguishes structural-only, model-only and overlapping signals.
No hard verdict from keyword matches, no manufactured confidence and no
automatic action. Owner's original generalization now has a regression
assertion for a structural review signal; the original binary xfail remains.
Add disconfirming/qualified examples and guard tests. Extend existing
training and validation diagnostic reports with model/structure/union/
intersection candidate metrics. The patterns and decision states are
engineering choices, not externally validated semantic parsers. The new
layer uses the existing deployed classifier, not V4; no trained V4 weights
were retained by CI. New CI and quality measurements are pending.


## V5 validation and V6 semantic-scheme candidate

V5 validation 49634513115 and PR 49634525007 passed: 90 tests, 1 xfailed,
1 warning, Docker healthy. Structural NLLG EN review found 1/894 positives
and 0/106 negatives, already found by the legacy model; translated RU 0/18,
Saluteface 0/163. Union adds no external recall. No claim of improved
general accuracy. Original owner example has a structural signal but the
binary classifier remains unchanged.

V6 evaluates established NLI-based zero-shot classification: bilingual
descriptions of six argument schemes, full-text input (no required explicit
connector), maximum entailment score, abstention on low support or ties.
This is semantic matching to descriptions, not proof of invalid reasoning;
neutral or contradiction toward a scheme description does not establish
validity. Compare fixed .85 raw and guarded review rates, typed recall,
per-language calibration on held topics, external binary diagnostics and
sequential inference latency with the two already pinned NLI backends.
No new training or publication of user data; no model selection on external
sets. English and translated Russian are separate; failed translations
count as abstentions. Causal error is outside the Argotario taxonomy and
reported separately. Existing API unchanged. CI matrices are bounded,
aggregate-only and not a separate research lab. Template wording and
threshold are engineering choices requiring validation. No deployment.

V6 initial validate (49638097927, 49638109103) and semantic diagnostic
(49638098206, both backends) failed before inference at Ruff I001. Corrected
both multiline imports in audit_semantic.py and tests/test_semantic_schemes.py;
no model, threshold, or evaluation change. Await rerun; no V6 metrics yet.


## V6 results and V7 neuro-symbolic candidate interface

All validation and semantic workflows at 0197f4a succeeded (49638718277,
49638733324, 49638718511); 95 passed, 1 xfailed, 1 warning, Docker healthy.
MiniLM guarded .85 recall EN 0 on all three sets; translated Argotario RU
3/68 (1/23 FP), translated NLLG RU 3/18 (1/3 FP). DeBERTa at .85 returned
no candidates on any corpus and no candidates at .7 on calibration.
Neither backend has a feasible threshold. NLLG EN p95 sequential six
descriptions: 180.36 ms MiniLM vs 1015.31 ms DeBERTa on CI. Do not promote
V6 or interpret absence of candidates as proof of validity.

V7 implements a bounded bilingual controlled-text formalization endpoint
/v1/formalize and CLI formalize. Explicit statements on separate lines,
one final conclusion marker, conditional and explicit negation are parsed
into CNF and mapped to original text spans. Exact NFC/casefold/whitespace
matching only; complex unquoted atoms, ambiguous context and unsupported
syntax abstain. Quoted atoms are opaque propositions. Z3 checks only the
proposed abstraction, returns countermodel if invalid, and requires human
confirmation; truth remains unverified. Optional existing NLI backend
proposes bidirectional entailment aliases on at most four pairs/eight
inferences after an invalid result; hints cannot merge atoms or change the
solver output. This is a conservative vertical slice, not unrestricted
semantic parsing; implicit premises, quantifiers, defeasible and statistical
reasoning are unsupported. No training or existing /v1/analyze decision
changes. Tests cover valid/invalid schemes, contradictions, countermodels,
abstention, original spans, alias invariance and HTTP routing. CI pending.
