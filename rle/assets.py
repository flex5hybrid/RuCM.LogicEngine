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
RSG = (
    HF
    + "datasets/RussianNLP/russian_super_glue/resolve/53cb9d7f38b34c308a2eea3f4797f9edc7947d8b/data/"
)
LOGIC = (
    HF + "datasets/hivaze/LOGIC-701/resolve/772fb29780b3184b10a11cc2f0238af2cf7326aa/"
)
FILES = {
    "RCB.zip": (
        RSG + "RCB.zip",
        "9ecc0bd0cc04e04922349212452166404b5a75b67be9e6aa996c80c64beb6ddb",
    ),
    "DaNetQA.zip": (
        RSG + "DaNetQA.zip",
        "b5b4bcfe17e1eb16aa13a7aab4ca088871e27b0851468e9a07b9b528bb42fb96",
    ),
    "PARus.zip": (
        RSG + "PARus.zip",
        "7093c859a6ab07eab54c86cdd686b7b14afffee46abcd3e2d43876b1fdb8fa59",
    ),
    "MuSeRC.zip": (
        RSG + "MuSeRC.zip",
        "679d69df99113d8ca6416eda5583a81ab324f5438097216a416d09e745d2f668",
    ),
    "ru.parquet": (
        LOGIC + "ru/train-00000-of-00001.parquet",
        "4e9e76712589fbe1decfccb40c559a4b1b479f70544d341eb23db88eaba29513",
    ),
    "en.parquet": (
        LOGIC + "en/train-00000-of-00001.parquet",
        "30cd23d76daa35b14faf358971a756f617997945ec15a66d5a12196ca7126b3b",
    ),
    "sound.jsonl": (
        HF
        + "datasets/SalutefaceAAC/logical-fallacy-classification/resolve/e5e0a766600e810559371f5fd0898fa6b3d6c757/data/all.jsonl",
        "602f5145133841201638581a487dfeae80a012dff96b6fe610f80e1f75c1bf1d",
    ),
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
