# micro_asr ESP-IDF component

This component runs the compact `TinyCTC` model exported by
`tools/export_esp32.py`. It uses only the C/C++ runtime and is intended for
ESP32-S3 N16R8/N32R8 projects. The model is read from caller-owned bytes, so it
can live in flash or PSRAM and the inference work buffers are released after a
transcription.

## Generate model resources

```bash
python tools/export_esp32.py checkpoints/micro-asr.pt artifacts/model.bin
python tools/model_to_c_array.py artifacts/model.bin artifacts/vocab.txt \
  examples/esp32s3_microphone/main/generated
```

Copy the generated `model_data.h` and `vocab_data.h` into an ESP-IDF app and
call the API shown below. The Python and C++ frontends use 16 kHz, 16-bit mono
PCM, a 25 ms Hann window, a 10 ms hop, 40 mel bins, greedy CTC decoding, and
the same stride-2 CNN/GRU layer order.

```c
#include "micro_asr.h"
#include "model_data.h"
#include "vocab_data.h"

micro_asr_config_t config;
micro_asr_default_config(&config);
micro_asr_engine_t *engine = NULL;
micro_asr_status_t status = micro_asr_create(
    micro_asr_model, micro_asr_model_size,
    (const char *)micro_asr_vocab, micro_asr_vocab_size,
    &config, &engine);

char text[1024];
if (status == MICRO_ASR_OK) {
    status = micro_asr_transcribe(engine, pcm, pcm_samples, text, sizeof(text));
}
micro_asr_destroy(engine);
```

The implementation is segment-based. Use the ESP-IDF I2S standard RX driver or
another PCM source to collect a short utterance, then submit it after VAD or a
pause. No network connection is required.
