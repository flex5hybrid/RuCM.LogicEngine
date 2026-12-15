"""Offline English to Russian training augmentation. No external API."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

from rle.assets import ROOT, fetch, verified
from rle.engine import session

BASE = "https://huggingface.co/Xenova/opus-mt-en-ru/resolve/e050376e960175e8ddc5cff85025dc8436cddd68/"
FILES = {
    "source.spm": (
        BASE + "source.spm",
        "16bebef1389a0b8ab452772c4e35b9e605e5713f8ac7baa71ca701394eaa086d",
    ),
    "target.spm": (
        BASE + "target.spm",
        "745998e51ba5b058e38b7ac7765c25c43ed5c1c39cc92b27163b9b2e323c9d7c",
    ),
    "vocab.json": (
        BASE + "vocab.json",
        "5cf0d95d930d8d3e783c9e2f46a72f08b43a18060dab4ddefbcb66a733efedcb",
    ),
    "encoder_model_quantized.onnx": (
        BASE + "onnx/encoder_model_quantized.onnx",
        "97f28d8295d231b7da721ded06fa8c034787df2122cd8f85b904abdc4d15bd53",
    ),
    "decoder_model_merged_quantized.onnx": (
        BASE + "onnx/decoder_model_merged_quantized.onnx",
        "7efefcd793a5663bc204224a92a123524f3dfe2ffad59e5f73d6734d1b11ad04",
    ),
}


class Translator:
    def __init__(self):
        self.vocab = json.loads((ROOT / "vocab.json").read_text("utf8"))
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.source = spm.SentencePieceProcessor(model_file=str(ROOT / "source.spm"))
        self.target = spm.SentencePieceProcessor(model_file=str(ROOT / "target.spm"))
        self.encoder = session(ROOT / "encoder_model_quantized.onnx")
        self.decoder = session(ROOT / "decoder_model_merged_quantized.onnx")

    def batch(self, texts):
        rows = [
            [
                self.vocab.get(piece, self.vocab["<unk>"])
                for piece in self.source.encode(t, out_type=str)
            ]
            + [0]
            for t in texts
        ]
        n = len(rows)
        ids = np.full((n, max(map(len, rows))), 62517, dtype=np.int64)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
        mask = (ids != 62517).astype(np.int64)
        states = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        feed = {
            x.name: np.empty((n, 8, 0, 64), dtype=np.float32)
            for x in self.decoder.get_inputs()
            if x.name.startswith("past_key_values")
        }
        feed.update(
            encoder_hidden_states=states,
            encoder_attention_mask=mask,
            input_ids=np.full((n, 1), 62517, dtype=np.int64),
        )
        done = np.zeros(n, dtype=bool)
        outputs = [[] for _ in texts]
        for step in range(min(128, 2 * ids.shape[1] + 15)):
            feed["use_cache_branch"] = np.array([step > 0])
            logits, *cache = self.decoder.run(None, feed)
            token = logits[:, -1, :62517].argmax(axis=1).astype(np.int64)
            done |= token == 0
            for i, t in enumerate(token):
                if not done[i]:
                    outputs[i].append(self.inverse[int(t)])
            if done.all():
                break
            feed["input_ids"] = token[:, None]
            for meta, value in zip(self.decoder.get_outputs()[1:], cache, strict=True):
                if not step or ".decoder." in meta.name:
                    feed[meta.name.replace("present.", "past_key_values.")] = value
        return [
            self.target.decode(pieces) if complete else ""
            for pieces, complete in zip(outputs, done)
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--argotario", action="store_true")
    args = parser.parse_args()
    fetch(FILES)
    translator = Translator()
    if args.argotario:
        from rle.argotario import records

        rows = records(calibration=True)
        with (ROOT / "argotario_ru.jsonl").open("w", encoding="utf8") as out:
            for i in range(0, len(rows), 8):
                batch = rows[i:i + 8]
                translated = translator.batch([text for _, _, text in batch])
                for row, text in zip(batch, translated, strict=True):
                    print(json.dumps([*row, text], ensure_ascii=False), file=out)
                out.flush()
        raise SystemExit(0)
    texts = pq.read_table(verified("pairs.parquet"), use_threads=False)[
        "text"
    ].to_pylist()
    with Path(ROOT / "translated.jsonl").open("w", encoding="utf8") as out:
        for i in range(0, len(texts), 8):
            for j, text in enumerate(translator.batch(texts[i : i + 8])):
                print(json.dumps([i + j, text], ensure_ascii=False), file=out)
            out.flush()
