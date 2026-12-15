# Provenance

The download manifest in [assets.py](rle/assets.py) fixes the upstream revisions, paths and SHA-256 values. No downloaded records or weights are in Git.

* Moritz Laurer, [multilingual-MiniLMv2-L6-mnli-xnli](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli), MIT per model card. Original ONNX graph and tokenizer used locally. Config order is entailment, neutral, contradiction. Preserve upstream notices when distributing separately.
* Navy0067, [Logical Fallacy Contrastive Pairs](https://huggingface.co/datasets/Navy0067/contrastive-pairs-for-logical-fallacy), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). English synthetic pairs, 703 valid and 703 fallacious. All assigned to training. Both sides count as claims by weak supervision.
* Chen, Greschner, Klinger, Klenk and Eger (2026), [Emotionally Charged, Logically Blurred](https://huggingface.co/datasets/nllg/arg_emo_fallacy), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Evaluation only. Map final majority label none to no_fallacy and the other five to fallacy. [translations.tsv](translations.tsv) contains project translations of selected short English arguments, identified by id_ori with id_gen −1, under the same CC BY 4.0 terms. These overlap the English evaluation, so never pool results. Labels are inherited, including debatable cases.
* [examples.tsv](examples.tsv) is original synthetic project material released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Split, language, label and pipe-separated texts. Small training, calibration and smoke-test sets from the same author. No independent quality claim.

Normalize NFKC, casefold and collapse whitespace. Exclude inputs outside 1–1000 characters. Reject later cross-split matches with at least 80% shared character five-grams relative to the larger set after punctuation removal. Paraphrases and cross-language leakage cannot be ruled out. Grouped variants stay inside each external source. No private chat data.

RuFal has no confirmed reuse license in the inspected card. No license was identified through the repository license field for LOGIC, CoCoLoFa or MAFALDA. Excluded pending explicit terms. XNLI is unsuitable as an independent test of this XNLI-trained backend.

Run `uv run pip-licenses --with-license-file --format=json > data/licenses.json` for the installed environment before redistribution. Review notices and model terms separately. The project AGPL does not replace third-party terms.
