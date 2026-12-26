#!/usr/bin/env python3
"""Turn model.bin and vocab.txt into embeddable C arrays for ESP-IDF."""

from __future__ import annotations

import argparse
from pathlib import Path


def write_array(source: Path, symbol: str, output: Path) -> None:
    data = source.read_bytes()
    with output.open("w", encoding="utf-8") as stream:
        stream.write(f"#pragma once\n#include <stddef.h>\n#include <stdint.h>\n\n")
        stream.write(f"static const uint8_t {symbol}[] = {{\n")
        for offset in range(0, len(data), 16):
            stream.write("  " + ", ".join(f"0x{item:02x}" for item in data[offset : offset + 16]) + ",\n")
        stream.write("};\n")
        stream.write(f"static const size_t {symbol}_size = sizeof({symbol});\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("vocab")
    parser.add_argument("output_dir", nargs="?", default="artifacts/c_array")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_array(Path(args.model), "micro_asr_model", output / "model_data.h")
    write_array(Path(args.vocab), "micro_asr_vocab", output / "vocab_data.h")


if __name__ == "__main__":
    main()
