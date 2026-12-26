"""Reference inference API for a trained micro-asr checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from .audio import read_wav
from .frontend import build_frontend_class
from .model import build_model_class
from .text import greedy_ctc_decode, restore_punctuation


def _load_checkpoint(path: str | Path, device: str):
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("install the training extra with: pip install -e '.[train]'") from exc
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # compatibility with older PyTorch releases
        checkpoint = torch.load(path, map_location=device)
    Model = build_model_class()
    model = Model(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    Frontend = build_frontend_class()
    frontend = Frontend(**checkpoint.get("frontend_config", {})).to(device)
    frontend.eval()
    return checkpoint, model, frontend, torch


class Recognizer:
    """Load once and transcribe multiple short PCM/WAV segments."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu", punctuation: bool = True):
        self.device = device
        self.punctuation = punctuation
        self.checkpoint, self.model, self.frontend, self.torch = _load_checkpoint(checkpoint, device)
        self.vocab = self.checkpoint["vocab"]

    def transcribe(self, samples: list[float] | str | Path) -> str:
        if isinstance(samples, (str, Path)):
            samples = read_wav(str(samples))
        waveform = self.torch.tensor(samples, dtype=self.torch.float32, device=self.device)
        with self.torch.inference_mode():
            features = self.frontend(waveform)
            logits = self.model(features)
        indices = logits[0].argmax(dim=-1).cpu().tolist()
        text = greedy_ctc_decode(indices, self.vocab)
        return restore_punctuation(text) if self.punctuation else text


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode a WAV with a micro-asr checkpoint")
    parser.add_argument("checkpoint")
    parser.add_argument("audio")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-punctuation", action="store_true")
    args = parser.parse_args()
    recognizer = Recognizer(args.checkpoint, args.device, not args.no_punctuation)
    print(recognizer.transcribe(args.audio))


if __name__ == "__main__":
    main()
