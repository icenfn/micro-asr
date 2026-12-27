#!/usr/bin/env python3
"""Generate small, disjoint Mandarin command sets offline with eSpeak NG."""

import argparse
import audioop
import json
import subprocess
import tempfile
import wave
from pathlib import Path


VERBS = [("打开", "da3kai1"), ("关闭", "guan1bi4")]
ROOMS = [("客厅", "ke4ting1"), ("卧室", "wo4shi4"), ("书房", "shu1fang2"), ("厨房", "chu2fang2")]
DEVICES = [("灯", "deng1"), ("风扇", "feng1shan4"), ("空调", "kong1tiao2"), ("窗帘", "chuang1lian2")]
VOICE = "cmn-latn-pinyin"
TEST_PROFILES = [(155, 54), (180, 46), (195, 52)]
# Keep the text, speed and pitch fixed when measuring sensitivity to voice changes.
PROFILES = {
    "train": (VOICE, [(150, 42), (160, 58), (175, 50), (190, 42), (200, 58)]),
    "dev": (VOICE, [(170, 48)]),
    "test": (VOICE, TEST_PROFILES),
    "test_voice": (VOICE + "+f3", TEST_PROFILES),
}


def prompts():
    for verb, v in VERBS:
        for i, (room, r) in enumerate(ROOMS):
            for j, (device, d) in enumerate(DEVICES):
                # Hold four room/device pairs out of both training and development.
                splits = ("test", "test_voice") if i == j else ("train", "dev")
                for split in splits:
                    voice, profiles = PROFILES[split]
                    for speed, pitch in profiles:
                        text = verb + room + "的" + device
                        yield split, text, f"{v} {r} de5 {d}", voice, speed, pitch


def generate(root: Path) -> None:
    (root / "audio").mkdir(parents=True, exist_ok=True)
    rows = {split: [] for split in PROFILES}
    with tempfile.TemporaryDirectory() as tmp:
        source = str(Path(tmp) / "voice.wav")
        for split, text, pinyin, voice, speed, pitch in prompts():
            name = f"audio/{split}-{len(rows[split]):03d}.wav"
            subprocess.run([
                "espeak-ng", "-v", voice, "-s", str(speed), "-p", str(pitch),
                "-w", source, pinyin,
            ], check=True)
            with wave.open(source, "rb") as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    raise ValueError("expected PCM16 mono from espeak-ng")
                pcm = wav.readframes(wav.getnframes())
                audio, _ = audioop.ratecv(pcm, 2, 1, wav.getframerate(), 16000, None)
            with wave.open(str(root / name), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(audio)
            rows[split].append({
                "audio": name, "text": text, "voice": voice, "speed": speed, "pitch": pitch,
            })
    for split, items in rows.items():
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in items:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(items)} clips, {len({item['text'] for item in items})} phrases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/commands"))
    generate(parser.parse_args().output)
