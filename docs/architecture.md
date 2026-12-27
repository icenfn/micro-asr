# Architecture and research notes

## Data flow

```text
16 kHz PCM
   -> 25 ms Hann / 10 ms hop / 40 log-mel
   -> Conv1d(40, 64, k=5, stride=2) + ReLU
   -> Conv1d(64, 64, k=3) + ReLU
   -> GRU(64, 96)
   -> Linear(96, vocabulary) + greedy CTC
   -> deterministic Mandarin punctuation fallback
```

The Python frontend frames the 400-sample window with `torch.unfold` and takes
`torch.fft.rfft`, then zero-pads only on the right; this keeps the frame
boundary identical to the ESP-IDF runtime's per-frame Hann window. The ESP-IDF
component implements the same Hann window, mel bank, CNN, GRU, and CTC collapse
directly in C++. The exporter uses symmetric per-tensor int8
weights and fp32 bias values. The format is deliberately small and versioned so
the runtime can reject incompatible files before allocating activation buffers.

## Why this first architecture

- CTC removes an attention decoder and its large runtime state.
- A single GRU state is easy to port and makes a segment recognizer possible on
  ESP32-S3 without an inference framework.
- Character tokens work for Mandarin without an external word segmenter.
- The default width keeps a CPU smoke run and a small CUDA run practical.

It is an engineering baseline. It should not be presented as a competitive
Mandarin model until it has been trained and evaluated on held-out real speech.

## Punctuation

The current default is a deterministic postprocessor so the API always exposes
readable output. A learned version can use punctuation as slot labels at
character or word boundaries. Mandarin word boundaries can be produced during
training by a licensed segmenter or a small vocabulary model. The embedded API
does not require that dependency.

## Reproducible evaluation checklist

Report these values for every model release:

- CER after a single normalization rule shared by reference and hypothesis;
- model binary size in bytes, vocabulary size, and peak activation memory;
- board, CPU frequency, PSRAM mode, utterance duration, and real-time factor;
- quantization method and accuracy delta from fp32;
- punctuation F1 separately from unpunctuated CER.

The repository deliberately omits claims about accuracy until a real Mandarin
training run is available.
