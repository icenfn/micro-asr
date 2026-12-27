"""Low-resource CTC trainer.

Example:
    python -m micro_asr.train --manifest data/synthetic/manifest.jsonl \
      --vocab artifacts/vocab.txt --epochs 3 --batch-size 2 --max-steps 100
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .dataset import build_dataset_class, build_vocab, ctc_collate, load_vocab, read_manifest
from .frontend import build_frontend_class
from .model import build_model_class


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the compact micro-asr CTC model")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--vocab", required=True, help="vocab output path or existing vocab")
    parser.add_argument("--checkpoint", default="checkpoints/micro-asr.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means no limit")
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--cache-features", action="store_true", help="keep log-mels in RAM for small datasets")
    return parser.parse_args()


def train(args: argparse.Namespace) -> Path:
    import torch
    from torch.utils.data import DataLoader

    if args.epochs < 1 or args.max_steps < 0:
        raise ValueError("epochs must be positive and max-steps cannot be negative")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_manifest(args.manifest)
    if not rows:
        raise ValueError("manifest is empty")
    vocab_path = Path(args.vocab)
    if vocab_path.exists():
        vocab = load_vocab(vocab_path)
    else:
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        vocab = build_vocab(rows, vocab_path)

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    frontend = build_frontend_class()()
    dataset = build_dataset_class()(rows, vocab, frontend)
    if args.cache_features:
        dataset = list(dataset)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=ctc_collate)
    model = build_model_class()(
        vocab_size=len(vocab), conv_channels=args.channels, rnn_hidden=args.hidden
    ).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"parameters={parameters} clips={len(rows)} vocab={len(vocab)} device={device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.CTCLoss(blank=0)

    model.train()
    step = 0
    for epoch in range(args.epochs):
        running = 0.0
        epoch_steps = 0
        for features, targets, feature_lengths, target_lengths in loader:
            features = features.to(device)
            targets = targets.to(device)
            feature_lengths = feature_lengths.to(device)
            target_lengths = target_lengths.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, output_lengths = model(features, feature_lengths)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = criterion(log_probs, targets, output_lengths, target_lengths)
            if not torch.isfinite(loss):
                raise ValueError("non-finite CTC loss; check audio lengths, repeated labels and learning rate")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.detach())
            step += 1
            epoch_steps += 1
            if args.max_steps and step >= args.max_steps:
                break
        average = running / max(1, epoch_steps)
        print(f"epoch={epoch + 1} loss={average:.4f} device={device} steps={step}")
        if args.max_steps and step >= args.max_steps:
            break

    output = Path(args.checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": {
                "vocab_size": len(vocab),
                "n_mels": 40,
                "conv_channels": args.channels,
                "rnn_hidden": args.hidden,
            },
            "frontend_config": {
                "sample_rate": 16_000,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
                "n_mels": 40,
            },
            "vocab": vocab,
        },
        output,
    )
    Path(str(output) + ".json").write_text(
        json.dumps({"checkpoint": str(output), "vocab_size": len(vocab), "parameters": parameters,
                    "steps": step, "loss": average}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output


def main() -> None:
    args = _parse_args()
    train(args)


if __name__ == "__main__":
    main()
