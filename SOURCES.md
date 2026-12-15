# Provenance

The download manifest in [assets.py](rle/assets.py) fixes the upstream revisions, paths and SHA-256 values. No downloaded records or weights are in Git.

* Moritz Laurer, [multilingual-MiniLMv2-L6-mnli-xnli](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli), MIT per model card. Original ONNX graph and tokenizer used locally. Config order is entailment, neutral, contradiction. Preserve upstream notices when distributing separately.
* Navy0067, [Logical Fallacy Contrastive Pairs](https://huggingface.co/datasets/Navy0067/contrastive-pairs-for-logical-fallacy), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). English synthetic pairs, 703 valid and 703 fallacious. All assigned to training. Both sides count as claims by weak supervision.
* Chen, Greschner, Klinger, Klenk and Eger (2026), [Emotionally Charged, Logically Blurred](https://huggingface.co/datasets/nllg/arg_emo_fallacy), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Evaluation only. Map final majority label none to no_fallacy and the other five to fallacy. [translations.tsv](translations.tsv) contains project translations of selected short English arguments, identified by id_ori with id_gen −1, under the same CC BY 4.0 terms. These overlap the English evaluation, so never pool results. Labels are inherited, including debatable cases.
* [examples.tsv](examples.tsv) is original synthetic project material released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Split, language, label and pipe-separated texts. Small training, calibration and smoke-test sets from the same author. No independent quality claim.

Normalize NFKC, casefold and collapse whitespace. Exclude inputs outside 1–1000 characters. Reject later cross-split matches with at least 80% shared character five-grams relative to the larger set after punctuation removal. Paraphrases and cross-language leakage cannot be ruled out. Grouped variants stay inside each external source. No private chat data.

RuFal has no confirmed reuse license in the inspected card. No license was identified through the repository license field for LOGIC, CoCoLoFa or MAFALDA. Excluded pending explicit terms. XNLI is unsuitable as an independent test of this XNLI-trained backend.

Run `uv run pip-licenses --with-license-file --format=json > data/licenses.json` for the installed environment before redistribution. Review notices and model terms separately. The project AGPL does not replace third-party terms.

## External inference validation

* [Russian SuperGLUE, TERRa](https://huggingface.co/datasets/RussianNLP/russian_super_glue) by the Russian SuperGLUE team, MIT per dataset card. Use TERRa/val.jsonl directly inside the pinned ZIP without extracting files. All 307 Russian premise/hypothesis pairs, entailment vs not_entailment. Map both neutral and contradiction to not_entailment. This does not measure Russian contradiction precision separately.
* [Stanford SNLI](https://huggingface.co/datasets/stanfordnlp/snli) by the Stanford NLP Group, Bowman et al. (2015), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Use every thirtieth validation example starting at zero, excluding unlabeled rows, in the published class order. Neither evaluation corpus is used to fit RLE. Upstream pretraining overlap cannot be ruled out. No validation text is redistributed from these sources.
* The derived MiniLM encoder exposes a mean of the final hidden states for a single unpadded message. The original classification output is preserved for pairs. The encoder is generated locally during training, with a pinned digest.

## Russian training augmentation

[Helsinki-NLP OPUS-MT English to Russian](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru) by the Helsinki NLP group, Apache-2.0 per upstream card. Offline inference uses the [Xenova quantized conversion](https://huggingface.co/Xenova/opus-mt-en-ru). The conversion has no separate license declaration in the inspected metadata. No tokenizer or model files are redistributed. See translate.py for the revision and hashes. The tool uses greedy decoding, batches of eight and a fixed length limit. Quantized results may differ across CPUs.

[pairs_ru.jsonl](pairs_ru.jsonl) is a machine-translated adaptation of the synthetic contrastive pairs by Navy0067 above, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each line gives the zero-based source row and translated text. The labels come from the pinned English parquet. Only the training partition uses these translations. Empty, repetitive, non-Russian or collapsed pairs are filtered by train.py. This heuristic does not guarantee semantic equivalence. Do not treat inherited labels as human-verified Russian annotations. Snapshot SHA-256 with LF endings is 901a09aefc284024a19a79e4de3be4457fb3e80e8885773a19c312b0c6797d58. To regenerate a comparison copy after downloading the training sources, use uv run --locked python translate.py and inspect data/translated.jsonl. Normal training uses the committed snapshot without loading the translation model.

## Additional validation corpora

Russian SuperGLUE (MIT per dataset card) supplies DaNetQA questions and PARus plausible causal choices for training. MuSeRC validation provides question and statement proxies, and RCB validation provides three-way NLI annotations. These proxies do not provide fallacy labels. LOGIC-701 (Apache-2.0) is a synthetic solution corpus used as a control for warning frequency. SalutefaceAAC logical-fallacy-classification (Apache-2.0) supplies 183 English examples including 20 labeled sound. The optional Russian transfer test translates that source locally. Source revisions and checksums are pinned in rle/assets.py.

RuFal was approved by the project owner. The original paper describes English-language tweets, and the 595 training and 105 test records contain no Cyrillic words of three consecutive letters. Upstream reuse terms remain unconfirmed. It does not provide native Russian evaluation.

## Optional stronger NLI backend

Moritz Laurer, [mDeBERTa-v3-base-mnli-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/704310ca0bb8eb15bca150fc1e11083cd423dd02),
MIT per model card. The published config declares entailment=0, neutral=1,
contradiction=2. The publisher repository contains a quantized ONNX export and
tokenizer (about 339 MB and 16.3 MB respectively); `rle/nli.py` pins the revision
and upstream SHA-256 values. No redistribution of weights. Verify execution and
quality before promotion; selection is opt-in and not a release claim.


## Contextual candidate data

Habernal, Hannemann, Pollak, Klamm, Pauli and Gurevych, [Argotario:
Computational Argumentation Meets Serious Games (EMNLP 2017)](https://aclanthology.org/D17-2002/).
The upstream [README](https://github.com/UKPLab/argotario) explicitly releases
the English data under CC0. `rle/argotario.py` verifies the exact published
Git blob bd61fb1908c0263f84840bcda4d0d7a0f1f1044b, ignores identifiers,
requires intended/voted label agreement and at least three votes, and
holds out complete topics. Vote count is not an inter-annotator agreement
statistic. The holdout is a development measure, not a native Russian test.
Existing CC BY contrastive data and their translated adaptations provide
binary labels only. The candidate initializes from the same pinned MIT
MiniLM repository using safetensors, not pickle or remote code.

The next candidate translates Argotario examples with the existing pinned
OPUS-MT conversion, preserving topic splits and inherited labels. A separate
calibration partition is selected from non-development topics before fitting;
English and translated Russian copies of the same original stay together.
Translated duplicate/conflicting rows are removed. Translated development and
calibration are not native Russian annotation. Translation quality is not
human verified. No generated translations are committed or published.

Navyansh Singh, [Debiasing Logical Fallacy Detection for Real-World Robustness
via Counterfactually Augmented Data](https://aclanthology.org/2026.acl-srw.30/)
(ACL 2026), is the citation for the Navy0067 CC BY 4.0 synthetic dataset.
The dataset has no explicit pair IDs and its card does not guarantee row
order. The V4 ranking objective uses only mutually unique opposite-label
lexical neighbors in the same language; these are approximate matches, not
recovered ground-truth pair identities. Logistic pair ranking follows the
established RankNet objective (Burges et al., 2005). No additional external
training corpus or private data is introduced.


V6 reuses the pinned MiniLM and DeBERTa NLI weights above for zero-shot
classification via natural-language label descriptions (the established
NLI classification approach). Scheme descriptions are original project
code, not a new annotated corpus. Argotario calibration and development
topics remain separate; translated Russian is not native annotation.
NLLG and Saluteface remain external development diagnostics. The six
scheme descriptions are not a formal proof system or calibrated fallacy
probabilities.
