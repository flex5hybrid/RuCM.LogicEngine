"""Optional, checksum-verified stronger NLI backend. No automatic promotion."""
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .assets import HF, fetch, verified

LABELS = ("entailment", "neutral", "contradiction")
REVISION = "704310ca0bb8eb15bca150fc1e11083cd423dd02"
BASE = HF + "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/resolve/" + REVISION + "/"
FILES = {
    "deberta-nli.onnx": (
        BASE + "onnx/model_quantized.onnx",
        "27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e",
    ),
    "deberta-tokenizer.json": (
        BASE + "tokenizer.json",
        "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
    ),
}


def probabilities(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (3,) or not np.isfinite(logits).all():
        raise ValueError("invalid NLI output")
    p = np.exp(logits - logits.max())
    return dict(zip(LABELS, map(float, p / p.sum()), strict=True))


class DebertaNLI:
    model_id = FILES["deberta-nli.onnx"][1]

    def __init__(self):
        self.tokenizer = Tokenizer.from_file(
            str(verified("deberta-tokenizer.json", FILES))
        )
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(verified("deberta-nli.onnx", FILES)),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {x.name for x in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.input_names <= {
            "input_ids", "attention_mask", "token_type_ids"
        }:
            raise ValueError("unexpected DeBERTa inputs")

    def scores(self, premise, hypothesis):
        enc = self.tokenizer.encode(premise, hypothesis)
        if len(enc.ids) > 256:
            return {}
        inputs = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([enc.type_ids], dtype=np.int64),
        }
        logits = self.session.run(
            ["logits"], {k: inputs[k] for k in self.input_names}
        )[0][0]
        return probabilities(logits)


if __name__ == "__main__":
    fetch(FILES)
