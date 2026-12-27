"""Compact CTC acoustic model designed for int8 ESP32 inference."""

from __future__ import annotations


def build_model_class():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("install the training extra with: pip install -e '.[train]'") from exc

    class TinyCTC(nn.Module):
        """40-bin log-mel -> stride-2 CNN -> GRU -> character CTC logits."""

        def __init__(
            self,
            vocab_size: int,
            n_mels: int = 40,
            conv_channels: int = 64,
            rnn_hidden: int = 96,
        ):
            super().__init__()
            self.n_mels = n_mels
            self.conv_channels = conv_channels
            self.rnn_hidden = rnn_hidden
            self.conv1 = nn.Conv1d(n_mels, conv_channels, kernel_size=5, stride=2, padding=2)
            self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1)
            self.gru = nn.GRU(conv_channels, rnn_hidden, batch_first=True)
            self.head = nn.Linear(rnn_hidden, vocab_size)

        def forward(self, features, lengths=None):
            # features: [batch, frames, mel]
            x = features.transpose(1, 2)
            x = self.conv1(x).relu()
            if lengths is not None:
                lengths = (lengths + 1) // 2
                # Prevent activations beyond the end of a shorter sample from
                # entering its last valid conv2 frame through the right context.
                padding = torch.arange(x.size(2), device=x.device) >= lengths[:, None]
                x = x.masked_fill(padding[:, None, :], 0)
            x = self.conv2(x).relu()
            x = x.transpose(1, 2)
            x, _ = self.gru(x)
            logits = self.head(x)
            if lengths is None:
                return logits
            return logits, lengths

    return TinyCTC
