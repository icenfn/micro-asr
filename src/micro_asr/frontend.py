"""Torch log-mel frontend shared by training and reference inference."""

from __future__ import annotations

import math


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("install the training extra with: pip install -e '.[train]'") from exc
    return torch, nn


def hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(
    n_fft: int = 512,
    sample_rate: int = 16_000,
    n_mels: int = 40,
    f_min: float = 20.0,
    f_max: float | None = None,
):
    """Create a Slaney-style triangular mel bank as a torch tensor."""

    torch, _ = _require_torch()
    f_max = f_max or sample_rate / 2.0
    mel_points = [
        hz_to_mel(f_min) + i * (hz_to_mel(f_max) - hz_to_mel(f_min)) / (n_mels + 1)
        for i in range(n_mels + 2)
    ]
    bins = [int(math.floor((n_fft + 1) * mel_to_hz(mel) / sample_rate)) for mel in mel_points]
    bank = torch.zeros((n_mels, n_fft // 2 + 1), dtype=torch.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            bank[m - 1, left:center] = torch.arange(center - left) / (center - left)
        if right > center:
            bank[m - 1, center:right] = torch.arange(right - center, 0, -1) / (right - center)
    return bank


def build_frontend_class():
    """Build the module lazily so importing micro_asr needs no torch install."""

    torch, nn = _require_torch()

    class LogMelFrontend(nn.Module):
        def __init__(
            self,
            sample_rate: int = 16_000,
            n_fft: int = 512,
            win_length: int = 400,
            hop_length: int = 160,
            n_mels: int = 40,
        ):
            super().__init__()
            self.sample_rate = sample_rate
            self.n_fft = n_fft
            self.win_length = win_length
            self.hop_length = hop_length
            self.n_mels = n_mels
            # periodic=False matches the explicit window used by the ESP-IDF
            # frontend and makes the two implementations bit-for-bit easier to
            # compare at the frame boundary.
            self.register_buffer("window", torch.hann_window(win_length, periodic=False), persistent=False)
            self.register_buffer(
                "mel_bank",
                create_mel_filterbank(n_fft, sample_rate, n_mels),
                persistent=False,
            )

        def forward(self, waveform):
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            if waveform.dim() != 2:
                raise ValueError("waveform must have shape [samples] or [batch, samples]")
            minimum_samples = max(self.win_length, self.n_fft)
            if waveform.shape[-1] < minimum_samples:
                waveform = torch.nn.functional.pad(
                    waveform, (0, minimum_samples - waveform.shape[-1])
                )
            spectrum = torch.stft(
                waveform,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=False,
                return_complex=True,
            )
            power = spectrum.abs().square()
            mel = torch.matmul(self.mel_bank, power)
            return torch.log(mel.clamp_min(1.0e-10)).transpose(1, 2)

    return LogMelFrontend
