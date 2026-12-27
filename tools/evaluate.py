#!/usr/bin/env python3
"""Score greedy ASR on a manifest, optionally comparing a host build of the SDK."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

from micro_asr.audio import read_wav
from micro_asr.dataset import read_manifest
from micro_asr.infer import Recognizer


def edit_distance(ref: str, hyp: str) -> int:
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def score(references: list[str], predictions: list[str]) -> dict:
    chars = sum(map(len, references))
    if not chars or len(references) != len(predictions):
        raise ValueError("need nonempty references and one prediction per clip")
    distances = [edit_distance(a, b) for a, b in zip(references, predictions)]
    return {"clips": len(references), "exact": distances.count(0), "characters": chars,
            "edits": sum(distances), "cer": sum(distances) / chars}


class Config(ct.Structure):
    _fields_ = [("sample_rate", ct.c_uint32), ("max_samples", ct.c_size_t),
                ("enable_punctuation", ct.c_int)]


@contextmanager
def host_sdk(directory: Path):
    """Keep the SDK's borrowed model and vocabulary alive until destroy."""
    lib = ct.CDLL(str((directory / "libmicro_asr.so").resolve()))
    lib.micro_asr_default_config.argtypes = [ct.POINTER(Config)]
    lib.micro_asr_default_config.restype = None
    lib.micro_asr_create.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t,
                                     ct.POINTER(Config), ct.POINTER(ct.c_void_p)]
    lib.micro_asr_transcribe.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int16), ct.c_size_t,
                                         ct.c_char_p, ct.c_size_t]
    lib.micro_asr_destroy.argtypes = [ct.c_void_p]
    lib.micro_asr_destroy.restype = None
    model = (directory / "model.bin").read_bytes()
    vocab = (directory / "vocab.txt").read_bytes()
    engine, config = ct.c_void_p(), Config()
    lib.micro_asr_default_config(ct.byref(config))
    config.enable_punctuation = 0
    status = lib.micro_asr_create(model, len(model), vocab, len(vocab), ct.byref(config), ct.byref(engine))
    if status:
        raise RuntimeError(f"micro_asr_create: {status}")

    def transcribe(samples):
        pcm = (ct.c_int16 * len(samples))(*(min(32767, round(x * 32768)) for x in samples))
        output = ct.create_string_buffer(4096)
        status = lib.micro_asr_transcribe(engine, pcm, len(pcm), output, len(output))
        if status:
            raise RuntimeError(f"micro_asr_transcribe: {status}")
        return output.value.decode("utf-8")

    try:
        yield transcribe
    finally:
        lib.micro_asr_destroy(engine)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sdk-dir", type=Path, help="directory with libmicro_asr.so, model.bin and vocab.txt")
    parser.add_argument("--report", type=Path, help="save scores and individual predictions as JSON")
    args = parser.parse_args()
    recognizer = Recognizer(args.checkpoint, punctuation=False)
    results = []
    with host_sdk(args.sdk_dir) if args.sdk_dir else nullcontext() as sdk:
        for row in read_manifest(args.manifest):
            audio = read_wav(row["audio"])
            result = {"audio": Path(row["audio"]).name, "ref": row["text"],
                      "fp32": recognizer.transcribe(audio)}
            if sdk:
                result["sdk"] = sdk(audio)
            results.append(result)
    refs = [r["ref"] for r in results]
    scores = {"fp32": score(refs, [r["fp32"] for r in results])}
    if args.sdk_dir:
        scores["sdk"] = score(refs, [r["sdk"] for r in results])
        scores["matching_transcripts"] = sum(r["fp32"] == r["sdk"] for r in results)
    print(json.dumps(scores, indent=2))
    if args.report:
        args.report.write_text(json.dumps({"scores": scores, "predictions": results},
                                          indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
