import hashlib
import os
import urllib.request
from pathlib import Path

ROOT = Path(os.getenv("RLE_DATA", "data"))
HF = "https://huggingface.co/"
NLI = (
    HF
    + "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/resolve/0a71e92a985b6e1ad1828cf67ce9c459639c1dca/onnx/"
)
FILES = {
    "terra.zip": (
        HF
        + "datasets/RussianNLP/russian_super_glue/resolve/53cb9d7f38b34c308a2eea3f4797f9edc7947d8b/data/TERRa.zip",
        "fc7320210b5b6f7087615f13558868de55f46d5e0e365d9d82968c66e6e0dba7",
    ),
    "snli.parquet": (
        HF
        + "datasets/stanfordnlp/snli/resolve/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text/validation-00000-of-00001.parquet",
        "00f5ed8deaed007fef3022f0215b287efbab815b1bb31ac3f3ff4f4129d41ffe",
    ),
    "model.onnx": (
        NLI + "model.onnx",
        "79f8cda2b1230585a95ea0514a6f1bd21c5c986ba0529bb3261213a3e195fa6e",
    ),
    "tokenizer.json": (
        NLI + "tokenizer.json",
        "b2116c05e7305eea30394284760789681c5b3440dd4cd9a8c77539da68f9e8a6",
    ),
    "pairs.parquet": (
        HF
        + "datasets/Navy0067/contrastive-pairs-for-logical-fallacy/resolve/d2c4109959c836412125967d9fff7918c56f7d47/data/train-00000-of-00001.parquet",
        "1dd8d1af2e0ac731abf54c618f6754b8c49ecbfdd94f4c1babcf9226ce728984",
    ),
    "em.tsv": (
        HF
        + "datasets/nllg/arg_emo_fallacy/resolve/3bc107442880f80db1e1945cf42c9a389546b8f2/merged_majority.tsv",
        "48f9d77b480fa8f0907dda2f8fb82f708d3aaecf986b7061335d29c336eddeec",
    ),
}


def digest_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(name, manifest=FILES):
    path = ROOT / name
    if digest_file(path) != manifest[name][1]:
        raise ValueError(name)
    return path


def fetch(manifest):
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, (url, digest) in manifest.items():
        path = ROOT / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                tmp.open("wb") as out,
            ):
                while block := response.read(1048576):
                    out.write(block)
                    if out.tell() > 430000000:
                        raise ValueError(name)
            with tmp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(name)
            tmp.replace(path)
        print(verified(name, manifest))


if __name__ == "__main__":
    fetch(FILES)
