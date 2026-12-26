"""Dataset download and AISHELL manifest preparation with disk guards."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from .dataset import build_vocab
from .text import normalize_text

AISHELL_URL = "https://www.openslr.org/resources/33/data_aishell.tgz"
AISHELL_BYTES = 15_600_000_000


def _download(url: str, destination: Path, expected_sha256: str | None = None) -> None:
    with urllib.request.urlopen(url) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)
    if expected_sha256:
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest.lower() != expected_sha256.lower():
            destination.unlink(missing_ok=True)
            raise RuntimeError("SHA-256 mismatch for downloaded archive")


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.getmembers():
        target = (destination / member.name).resolve()
        if target != destination and destination not in target.parents:
            raise RuntimeError(f"unsafe archive path: {member.name}")
    archive.extractall(destination)


def prepare_aishell(root: Path, archive: Path | None = None) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    archive = archive or root / "data_aishell.tgz"
    usage = shutil.disk_usage(root)
    if not archive.exists() and usage.free < AISHELL_BYTES:
        raise RuntimeError(
            f"refusing AISHELL download: need about {AISHELL_BYTES / 1e9:.1f} GB free, "
            f"only {usage.free / 1e9:.1f} GB available"
        )
    if not archive.exists():
        print(f"downloading {AISHELL_URL} -> {archive}")
        _download(AISHELL_URL, archive)
    extracted = root / "data_aishell"
    if not extracted.exists():
        print(f"extracting {archive}")
        with tarfile.open(archive, "r:gz") as tar:
            _safe_extract(tar, root)

    transcript = extracted / "transcript" / "aishell_transcript_v0.8.txt"
    if not transcript.exists():
        raise FileNotFoundError(f"AISHELL transcript not found at {transcript}")
    text_by_id = {}
    for line in transcript.read_text(encoding="utf-8").splitlines():
        key, text = line.split(maxsplit=1)
        text_by_id[key] = normalize_text(text)

    output = root / "aishell_manifest.jsonl"
    rows = []
    for wav in sorted((extracted / "wav").rglob("*.wav")):
        key = wav.stem
        if key in text_by_id and text_by_id[key]:
            rows.append((wav, text_by_id[key]))
    with output.open("w", encoding="utf-8") as stream:
        for wav, text in rows:
            stream.write(json.dumps({"audio": str(wav), "text": text}, ensure_ascii=False) + "\n")
    vocab = root / "vocab.txt"
    build_vocab([{"audio": str(wav), "text": text} for wav, text in rows], vocab)
    return output, vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare an open Mandarin corpus")
    parser.add_argument("--dataset", choices=("aishell",), default="aishell")
    parser.add_argument("--root", default="data/aishell")
    parser.add_argument("--archive", default="")
    args = parser.parse_args()
    if args.dataset == "aishell":
        manifest, vocab = prepare_aishell(Path(args.root), Path(args.archive) if args.archive else None)
        print(f"manifest={manifest}\nvocab={vocab}")


if __name__ == "__main__":
    main()
