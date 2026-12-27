#!/usr/bin/env python3
"""Export a micro-asr checkpoint to the portable int8 ESP-IDF format."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


MAGIC = 0x5241534D  # little-endian bytes: MSAR
VERSION = 1


def quantize(values: list[float]) -> tuple[float, bytes]:
    maximum = max((abs(value) for value in values), default=0.0)
    scale = maximum / 127.0 if maximum else 1.0
    quantized = [max(-127, min(127, int(round(value / scale)))) for value in values]
    return scale, struct.pack(f"<{len(quantized)}b", *quantized)


def pack_q8(stream, values: list[float]) -> None:
    scale, data = quantize(values)
    stream.write(struct.pack("<If", len(values), scale))
    stream.write(data)


def pack_f32(stream, values: list[float]) -> None:
    stream.write(struct.pack("<I", len(values)))
    stream.write(struct.pack(f"<{len(values)}f", *values))


def tensor_values(state, name: str) -> list[float]:
    tensor = state[name].detach().cpu().reshape(-1)
    return [float(value) for value in tensor.tolist()]


def export(checkpoint: str, output: str, vocab_path: str | None = None) -> None:
    import torch

    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint_data["model_config"]
    frontend = checkpoint_data.get("frontend_config", {})
    state = checkpoint_data["model"]
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as stream:
        stream.write(
            struct.pack(
                "<13I",
                MAGIC,
                VERSION,
                int(frontend.get("sample_rate", 16_000)),
                int(frontend.get("n_fft", 512)),
                int(frontend.get("hop_length", 160)),
                int(frontend.get("win_length", 400)),
                int(config.get("n_mels", 40)),
                int(config["conv_channels"]),
                int(config["rnn_hidden"]),
                int(config["vocab_size"]),
                5,
                3,
                0,
            )
        )
        # Keep q8 weights and their following fp32 bias interleaved. The C++
        # loader can then validate and consume one layer at a time without a
        # second index table.
        for weight_name, bias_name in (
            ("conv1.weight", "conv1.bias"),
            ("conv2.weight", "conv2.bias"),
            ("gru.weight_ih_l0", "gru.bias_ih_l0"),
            ("gru.weight_hh_l0", "gru.bias_hh_l0"),
            ("head.weight", "head.bias"),
        ):
            pack_q8(stream, tensor_values(state, weight_name))
            pack_f32(stream, tensor_values(state, bias_name))
    vocab = checkpoint_data.get("vocab")
    if vocab_path:
        Path(vocab_path).parent.mkdir(parents=True, exist_ok=True)
        Path(vocab_path).write_text("\n".join(vocab) + "\n", encoding="utf-8")
    print(f"wrote {output_path} ({output_path.stat().st_size} bytes, int8 weights)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output", nargs="?", default="artifacts/model.bin")
    parser.add_argument("--vocab", default="artifacts/vocab.txt")
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.vocab)


if __name__ == "__main__":
    main()
