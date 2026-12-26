#!/usr/bin/env python3
"""Generate a deterministic, tiny algorithmic dataset for pipeline smoke tests.

The tones are not speech and must never be used as an accuracy benchmark. They
only verify WAV loading, CTC collation, checkpoint export, and CI execution.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import wave
from pathlib import Path


def write_wav(path: Path, samples: list[int], rate: int = 16_000) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack("<{}h".format(len(samples)), *samples))


def make_tone(text: str, output: Path, rate: int = 16_000) -> None:
    frequencies = {"你": 320.0, "好": 440.0, "世": 560.0, "界": 680.0, "一": 800.0, "二": 920.0}
    samples: list[int] = []
    for char in text:
        frequency = frequencies.get(char, 500.0)
        count = int(rate * 0.18)
        for index in range(count):
            envelope = min(1.0, index / 400.0, (count - index) / 400.0)
            value = int(12_000 * envelope * math.sin(2 * math.pi * frequency * index / rate))
            samples.append(value)
        samples.extend([0] * int(rate * 0.03))
    write_wav(output, samples, rate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    root = Path(args.output)
    audio = root / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    utterances = ["你好", "世界", "一二", "你好世界"]
    rows = []
    for repeat in range(args.repeat):
        for index, text in enumerate(utterances):
            name = f"{repeat:02d}_{index:02d}.wav"
            path = audio / name
            make_tone(text, path)
            rows.append({"audio": f"audio/{name}", "text": text})
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} synthetic examples to {root}")


if __name__ == "__main__":
    main()
