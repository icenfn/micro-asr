"""JSONL manifest dataset and CTC collation."""

from __future__ import annotations

import json
from pathlib import Path

from .audio import read_wav
from .text import normalize_text


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    root = Path(path).resolve().parent
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = json.loads(line)
            if "audio" not in row or "text" not in row:
                raise ValueError(f"manifest line {line_number} needs audio and text")
            audio = Path(row["audio"])
            if not audio.is_absolute():
                audio = root / audio
            rows.append({"audio": str(audio), "text": normalize_text(row["text"])})
    return rows


def build_vocab(rows: list[dict[str, str]], output: str | Path) -> list[str]:
    chars = sorted({char for row in rows for char in row["text"] if char.strip()})
    vocab = ["<blank>"] + chars
    Path(output).write_text("\n".join(vocab) + "\n", encoding="utf-8")
    return vocab


def load_vocab(path: str | Path) -> list[str]:
    values = Path(path).read_text(encoding="utf-8").splitlines()
    if not values or values[0] != "<blank>":
        raise ValueError("vocab must start with <blank>")
    return values


def build_dataset_class():
    try:
        import torch
        from torch.utils.data import Dataset
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("install the training extra with: pip install -e '.[train]'") from exc

    class ManifestDataset(Dataset):
        def __init__(self, rows, vocab, frontend):
            self.rows = rows
            self.token_ids = {token: i for i, token in enumerate(vocab)}
            self.frontend = frontend

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            samples = torch.tensor(read_wav(row["audio"]), dtype=torch.float32)
            features = self.frontend(samples).squeeze(0)
            target = torch.tensor([self.token_ids[c] for c in row["text"]], dtype=torch.long)
            return features, target

    return ManifestDataset


def ctc_collate(batch):
    import torch

    features, targets = zip(*batch)
    feature_lengths = torch.tensor([item.shape[0] for item in features], dtype=torch.long)
    target_lengths = torch.tensor([item.shape[0] for item in targets], dtype=torch.long)
    padded_features = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
    flat_targets = torch.cat(targets)
    return padded_features, flat_targets, feature_lengths, target_lengths
