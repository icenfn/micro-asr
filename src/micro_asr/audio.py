"""Small standard-library WAV helpers used by the manifest dataset."""

from __future__ import annotations

import audioop
import wave


def read_wav(path: str, target_rate: int = 16_000) -> list[float]:
    """Read a PCM WAV file and return mono float samples in [-1, 1].

    8/16/24/32-bit PCM and mono/stereo inputs are accepted. Resampling uses
    the standard-library audioop implementation to keep preparation usable on
    machines without an audio package.
    """

    with wave.open(path, "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if wav.getcomptype() != "NONE":
        raise ValueError(f"compressed WAV is not supported: {path}")
    if channels > 1:
        frames = audioop.tomono(frames, width, 0.5, 0.5)
    if rate != target_rate:
        frames, _ = audioop.ratecv(frames, width, 1, rate, target_rate, None)
    if width == 1:
        return [(sample - 128) / 128.0 for sample in frames]
    scale = float(1 << (width * 8 - 1))
    values = []
    for offset in range(0, len(frames), width):
        raw = int.from_bytes(frames[offset : offset + width], "little", signed=True)
        values.append(max(-1.0, min(1.0, raw / scale)))
    return values
