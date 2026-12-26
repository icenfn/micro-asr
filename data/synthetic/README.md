# Synthetic smoke dataset

Run `python tools/generate_toy_dataset.py` to create the WAV files and
`manifest.jsonl` in this directory. The samples are deterministic sine tones
mapped to a few Chinese characters. They contain no human speech and are only
for testing the data loader, training loop, and ESP32 exporter in CI.

Real Mandarin training should use AISHELL-1 or another corpus whose terms are
compatible with your use. `python -m micro_asr.prepare --dataset aishell` uses
the OpenSLR AISHELL-1 archive and refuses to start when the free-disk check is
below the expected archive size.
