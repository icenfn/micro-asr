# Research notes

## Engineering baseline

The first model uses character CTC because it removes an autoregressive decoder,
works with unaligned speech/text pairs, and has a small greedy decoder suitable
for a microcontroller. The ESP-IDF implementation mirrors the Python frontend
and encoder layer order. Accuracy claims are intentionally omitted until a real
Mandarin train/dev/test run is available.

## Public references

- Graves et al., *Connectionist Temporal Classification*, ICML 2006:
  <https://www.cs.toronto.edu/~graves/icml_2006.pdf>
- Bu et al., *AISHELL-1: An Open-Source Mandarin Speech Corpus and A Speech
  Recognition Baseline*: <https://www.openslr.org/33/>
- Kim et al., *Improved Training for End-to-End Streaming Automatic Speech
  Recognition Model with Punctuation*: <https://arxiv.org/abs/2306.01296>
- Liu et al., *A light-weight and efficient punctuation and word casing
  prediction model for on-device streaming ASR*:
  <https://arxiv.org/abs/2407.13142>
- Varela Sánchez and Martín-Coello Juárez, *Oído: Real-Time Open-Vocabulary
  Speech Recognition on a $5 Microcontroller without a Neural Accelerator*:
  <https://arxiv.org/abs/2610.13447>
- LingCoreX-AI, *LingASR*: <https://github.com/LingCoreX-AI/LingASR>

LingASR is useful as an engineering comparison for ESP32-S3 Chinese ASR. Its
public README says that the core engine and deployment models use a separate
preview license. micro-asr does not copy its code, model, dictionary, or
deployment resources.

## Planned experiments

1. Measure character error rate on AISHELL-1, THCHS-30, and FLEURS with one
   shared normalization function.
2. Compare the current CNN/GRU baseline with depthwise separable convolution,
   chunked CTC, and a cached causal encoder.
3. Add per-output-channel int8 weights, dynamic activation scales, and
   quantization-aware fine-tuning; report model bytes and accuracy delta.
4. Train a small Mandarin punctuation slot tagger from punctuated transcripts,
   keeping the deterministic fallback for deployments without that head.
5. Measure peak SRAM, PSRAM, flash reads, and real-time factor on both N16R8
   and N32R8 instead of estimating board performance from desktop runs.
