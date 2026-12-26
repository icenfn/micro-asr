#include "micro_asr.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

constexpr uint32_t kMagic = 0x5241534d;  // "MSAR" in little endian.
constexpr uint32_t kVersion = 1;
constexpr float kPi = 3.14159265358979323846f;
constexpr size_t kMaxMels = 128;

struct TensorQ8 {
    const int8_t *data;
    size_t count;
    float scale;
};

struct TensorF32 {
    const uint8_t *data;
    size_t count;
};

struct Model {
    uint32_t sample_rate;
    uint32_t n_fft;
    uint32_t hop_length;
    uint32_t win_length;
    uint32_t n_mels;
    uint32_t conv_channels;
    uint32_t rnn_hidden;
    uint32_t vocab_size;
    uint32_t conv1_kernel;
    uint32_t conv2_kernel;
    TensorQ8 conv1_weight{};
    TensorF32 conv1_bias{};
    TensorQ8 conv2_weight{};
    TensorF32 conv2_bias{};
    TensorQ8 gru_weight_ih{};
    TensorF32 gru_bias_ih{};
    TensorQ8 gru_weight_hh{};
    TensorF32 gru_bias_hh{};
    TensorQ8 head_weight{};
    TensorF32 head_bias{};
};

struct micro_asr_engine {
    const uint8_t *model_data;
    size_t model_size;
    const char *vocab_data;
    size_t vocab_size;
    micro_asr_config_t cfg;
    Model model;
};

namespace {

bool read_u32(const uint8_t **cursor, const uint8_t *end, uint32_t *value) {
    if (static_cast<size_t>(end - *cursor) < sizeof(uint32_t)) {
        return false;
    }
    memcpy(value, *cursor, sizeof(uint32_t));
    *cursor += sizeof(uint32_t);
    return true;
}

bool read_tensor_q8(const uint8_t **cursor, const uint8_t *end, TensorQ8 *tensor) {
    uint32_t count = 0;
    if (!read_u32(cursor, end, &count) || static_cast<size_t>(end - *cursor) < sizeof(float)) {
        return false;
    }
    memcpy(&tensor->scale, *cursor, sizeof(float));
    *cursor += sizeof(float);
    if (count > static_cast<uint32_t>(end - *cursor)) {
        return false;
    }
    tensor->count = count;
    tensor->data = reinterpret_cast<const int8_t *>(*cursor);
    *cursor += count;
    return true;
}

bool read_tensor_f32(const uint8_t **cursor, const uint8_t *end, TensorF32 *tensor) {
    uint32_t count = 0;
    if (!read_u32(cursor, end, &count) || count > (static_cast<size_t>(end - *cursor) / sizeof(float))) {
        return false;
    }
    tensor->count = count;
    tensor->data = *cursor;
    *cursor += count * sizeof(float);
    return true;
}

float f32_at(const TensorF32 &tensor, size_t index) {
    float value = 0.0f;
    if (index < tensor.count) {
        memcpy(&value, tensor.data + index * sizeof(float), sizeof(float));
    }
    return value;
}

float q8_at(const TensorQ8 &tensor, size_t index) {
    return index < tensor.count ? static_cast<float>(tensor.data[index]) * tensor.scale : 0.0f;
}

float hz_to_mel(float hz) {
    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

float mel_to_hz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

float sigmoid(float value) {
    if (value < -20.0f) return 0.0f;
    if (value > 20.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-value));
}

void fft(float *real, float *imag, size_t size) {
    // The exported model uses a 512-point FFT, a power of two. The fallback
    // keeps the frontend well-defined if a future exporter selects another
    // size, at the cost of more CPU time.
    bool power_of_two = size != 0 && (size & (size - 1)) == 0;
    if (!power_of_two) {
        float *out_real = static_cast<float *>(calloc(size, sizeof(float)));
        float *out_imag = static_cast<float *>(calloc(size, sizeof(float)));
        if (!out_real || !out_imag) {
            free(out_real);
            free(out_imag);
            return;
        }
        for (size_t k = 0; k < size; ++k) {
            for (size_t n = 0; n < size; ++n) {
                float angle = -2.0f * kPi * static_cast<float>(k * n) / static_cast<float>(size);
                out_real[k] += real[n] * cosf(angle) - imag[n] * sinf(angle);
                out_imag[k] += real[n] * sinf(angle) + imag[n] * cosf(angle);
            }
        }
        memcpy(real, out_real, size * sizeof(float));
        memcpy(imag, out_imag, size * sizeof(float));
        free(out_real);
        free(out_imag);
        return;
    }

    for (size_t i = 1, j = 0; i < size; ++i) {
        size_t bit = size >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float temp = real[i];
            real[i] = real[j];
            real[j] = temp;
            temp = imag[i];
            imag[i] = imag[j];
            imag[j] = temp;
        }
    }
    for (size_t length = 2; length <= size; length <<= 1) {
        float angle = -2.0f * kPi / static_cast<float>(length);
        float step_real = cosf(angle);
        float step_imag = sinf(angle);
        for (size_t start = 0; start < size; start += length) {
            float factor_real = 1.0f;
            float factor_imag = 0.0f;
            for (size_t offset = 0; offset < length / 2; ++offset) {
                size_t left = start + offset;
                size_t right = left + length / 2;
                float product_real = factor_real * real[right] - factor_imag * imag[right];
                float product_imag = factor_real * imag[right] + factor_imag * real[right];
                float left_real = real[left];
                float left_imag = imag[left];
                real[left] = left_real + product_real;
                imag[left] = left_imag + product_imag;
                real[right] = left_real - product_real;
                imag[right] = left_imag - product_imag;
                float next_real = factor_real * step_real - factor_imag * step_imag;
                factor_imag = factor_real * step_imag + factor_imag * step_real;
                factor_real = next_real;
            }
        }
    }
}

void log_mel_frame(const micro_asr_engine *engine, const int16_t *pcm, size_t frame, float *output,
                   float *real, float *imag) {
    const Model &model = engine->model;
    memset(real, 0, model.n_fft * sizeof(float));
    memset(imag, 0, model.n_fft * sizeof(float));
    for (uint32_t index = 0; index < model.win_length && index < model.n_fft; ++index) {
        size_t sample_index = frame * model.hop_length + index;
        float sample = static_cast<float>(pcm[sample_index]) / 32768.0f;
        float window = 0.5f - 0.5f * cosf(2.0f * kPi * static_cast<float>(index) /
                                           static_cast<float>(model.win_length - 1));
        real[index] = sample * window;
    }
    fft(real, imag, model.n_fft);

    const float mel_min = hz_to_mel(20.0f);
    const float mel_max = hz_to_mel(static_cast<float>(model.sample_rate) / 2.0f);
    for (uint32_t mel = 0; mel < model.n_mels && mel < kMaxMels; ++mel) {
        float left_hz = mel_to_hz(mel_min + (mel_max - mel_min) * static_cast<float>(mel) /
                                             static_cast<float>(model.n_mels + 1));
        float center_hz = mel_to_hz(mel_min + (mel_max - mel_min) * static_cast<float>(mel + 1) /
                                               static_cast<float>(model.n_mels + 1));
        float right_hz = mel_to_hz(mel_min + (mel_max - mel_min) * static_cast<float>(mel + 2) /
                                              static_cast<float>(model.n_mels + 1));
        // The Python filterbank quantizes each edge to a frequency bin using
        // floor((n_fft + 1) * hz / sample_rate), so use the same bin edges.
        int left_bin = static_cast<int>(floorf((model.n_fft + 1) * left_hz / model.sample_rate));
        int center_bin = static_cast<int>(floorf((model.n_fft + 1) * center_hz / model.sample_rate));
        int right_bin = static_cast<int>(floorf((model.n_fft + 1) * right_hz / model.sample_rate));
        float sum = 0.0f;
        for (uint32_t bin = 0; bin <= model.n_fft / 2; ++bin) {
            float weight = 0.0f;
            if (static_cast<int>(bin) >= left_bin && static_cast<int>(bin) < center_bin && center_bin > left_bin) {
                weight = static_cast<float>(static_cast<int>(bin) - left_bin) /
                         static_cast<float>(center_bin - left_bin);
            } else if (static_cast<int>(bin) >= center_bin && static_cast<int>(bin) <= right_bin && right_bin > center_bin) {
                weight = static_cast<float>(right_bin - static_cast<int>(bin)) /
                         static_cast<float>(right_bin - center_bin);
            }
            float power = real[bin] * real[bin] + imag[bin] * imag[bin];
            sum += power * weight;
        }
        output[mel] = logf(sum > 1.0e-10f ? sum : 1.0e-10f);
    }
}

bool append_bytes(char *output, size_t capacity, size_t *length, const char *bytes, size_t count) {
    if (*length + count + 1 > capacity) return false;
    memcpy(output + *length, bytes, count);
    *length += count;
    output[*length] = '\0';
    return true;
}

size_t utf8_char_size(const char *value, size_t remaining) {
    if (remaining == 0) return 0;
    const uint8_t first = static_cast<uint8_t>(value[0]);
    if ((first & 0x80) == 0) return 1;
    if ((first & 0xe0) == 0xc0 && remaining >= 2) return 2;
    if ((first & 0xf0) == 0xe0 && remaining >= 3) return 3;
    if ((first & 0xf8) == 0xf0 && remaining >= 4) return 4;
    return 1;
}

bool marker_at(const char *value, size_t remaining) {
    static const char *markers[] = {"但是", "所以", "因此", "然后", "如果", "因为", "同时", "而且", "不过"};
    for (const char *marker : markers) {
        size_t size = strlen(marker);
        if (remaining >= size && memcmp(value, marker, size) == 0) return true;
    }
    return false;
}

bool add_punctuation(const char *raw, size_t raw_size, char *output, size_t capacity) {
    size_t length = 0;
    size_t clause_chars = 0;
    size_t offset = 0;
    while (offset < raw_size) {
        size_t remaining = raw_size - offset;
        if (marker_at(raw + offset, remaining) && clause_chars >= 6 && length > 0) {
            if (!append_bytes(output, capacity, &length, "，", strlen("，"))) return false;
            clause_chars = 0;
        }
        size_t char_size = utf8_char_size(raw + offset, remaining);
        if (char_size == 0) break;
        if (!append_bytes(output, capacity, &length, raw + offset, char_size)) return false;
        offset += char_size;
        ++clause_chars;
        if (clause_chars >= 14 && offset < raw_size) {
            if (!append_bytes(output, capacity, &length, "，", strlen("，"))) return false;
            clause_chars = 0;
        }
    }
    while (length >= strlen("，") && memcmp(output + length - strlen("，"), "，", strlen("，")) == 0) {
        length -= strlen("，");
        output[length] = '\0';
    }
    if (length > 0 && !append_bytes(output, capacity, &length, "。", strlen("。"))) return false;
    return true;
}

bool vocab_token(const micro_asr_engine *engine, uint32_t wanted, const char **token, size_t *size) {
    size_t offset = 0;
    uint32_t index = 0;
    while (offset < engine->vocab_size) {
        size_t line_start = offset;
        while (offset < engine->vocab_size && engine->vocab_data[offset] != '\n') ++offset;
        if (index == wanted) {
            *token = engine->vocab_data + line_start;
            *size = offset - line_start;
            return true;
        }
        ++index;
        if (offset < engine->vocab_size) ++offset;
    }
    return false;
}

micro_asr_status_t parse_model(micro_asr_engine *engine) {
    const uint8_t *cursor = engine->model_data;
    const uint8_t *end = engine->model_data + engine->model_size;
    uint32_t header[13]{};
    for (uint32_t &value : header) {
        if (!read_u32(&cursor, end, &value)) return MICRO_ASR_MODEL_FORMAT_ERROR;
    }
    if (header[0] != kMagic || header[1] != kVersion || header[6] > kMaxMels || header[6] == 0 ||
        header[7] == 0 || header[8] == 0 || header[9] == 0) {
        return MICRO_ASR_MODEL_FORMAT_ERROR;
    }
    Model &model = engine->model;
    model.sample_rate = header[2];
    model.n_fft = header[3];
    model.hop_length = header[4];
    model.win_length = header[5];
    model.n_mels = header[6];
    model.conv_channels = header[7];
    model.rnn_hidden = header[8];
    model.vocab_size = header[9];
    model.conv1_kernel = header[10];
    model.conv2_kernel = header[11];
    if (model.n_fft == 0 || model.hop_length == 0 || model.win_length == 0 || model.win_length > model.n_fft) {
        return MICRO_ASR_MODEL_FORMAT_ERROR;
    }
    if (!read_tensor_q8(&cursor, end, &model.conv1_weight) ||
        !read_tensor_f32(&cursor, end, &model.conv1_bias) ||
        !read_tensor_q8(&cursor, end, &model.conv2_weight) ||
        !read_tensor_f32(&cursor, end, &model.conv2_bias) ||
        !read_tensor_q8(&cursor, end, &model.gru_weight_ih) ||
        !read_tensor_f32(&cursor, end, &model.gru_bias_ih) ||
        !read_tensor_q8(&cursor, end, &model.gru_weight_hh) ||
        !read_tensor_f32(&cursor, end, &model.gru_bias_hh) ||
        !read_tensor_q8(&cursor, end, &model.head_weight) ||
        !read_tensor_f32(&cursor, end, &model.head_bias)) {
        return MICRO_ASR_MODEL_FORMAT_ERROR;
    }
    size_t expected_conv1 = static_cast<size_t>(model.conv_channels) * model.n_mels * model.conv1_kernel;
    size_t expected_conv2 = static_cast<size_t>(model.conv_channels) * model.conv_channels * model.conv2_kernel;
    size_t expected_gru_ih = static_cast<size_t>(3) * model.rnn_hidden * model.conv_channels;
    size_t expected_gru_hh = static_cast<size_t>(3) * model.rnn_hidden * model.rnn_hidden;
    size_t expected_head = static_cast<size_t>(model.vocab_size) * model.rnn_hidden;
    if (model.conv1_weight.count != expected_conv1 || model.conv1_bias.count != model.conv_channels ||
        model.conv2_weight.count != expected_conv2 || model.conv2_bias.count != model.conv_channels ||
        model.gru_weight_ih.count != expected_gru_ih || model.gru_bias_ih.count != 3 * model.rnn_hidden ||
        model.gru_weight_hh.count != expected_gru_hh || model.gru_bias_hh.count != 3 * model.rnn_hidden ||
        model.head_weight.count != expected_head || model.head_bias.count != model.vocab_size) {
        return MICRO_ASR_MODEL_FORMAT_ERROR;
    }
    return MICRO_ASR_OK;
}

}  // namespace

extern "C" {

void micro_asr_default_config(micro_asr_config_t *cfg) {
    if (!cfg) return;
    cfg->sample_rate = 16000;
    cfg->max_samples = 16000 * 8;
    cfg->enable_punctuation = 1;
}

micro_asr_status_t micro_asr_create(const uint8_t *model_data, size_t model_size, const char *vocab_data,
                                    size_t vocab_size, const micro_asr_config_t *cfg,
                                    micro_asr_engine_t **out_engine) {
    if (!model_data || model_size < 13 * sizeof(uint32_t) || !vocab_data || vocab_size == 0 || !out_engine) {
        return MICRO_ASR_INVALID_ARGUMENT;
    }
    *out_engine = nullptr;
    micro_asr_engine *engine = static_cast<micro_asr_engine *>(calloc(1, sizeof(micro_asr_engine)));
    if (!engine) return MICRO_ASR_OUT_OF_MEMORY;
    engine->model_data = model_data;
    engine->model_size = model_size;
    engine->vocab_data = vocab_data;
    engine->vocab_size = vocab_size;
    micro_asr_default_config(&engine->cfg);
    if (cfg) engine->cfg = *cfg;
    if (engine->cfg.max_samples == 0) engine->cfg.max_samples = 16000 * 8;
    micro_asr_status_t status = parse_model(engine);
    if (status != MICRO_ASR_OK || engine->model.sample_rate != engine->cfg.sample_rate) {
        free(engine);
        return status == MICRO_ASR_OK ? MICRO_ASR_INVALID_ARGUMENT : status;
    }
    if (engine->model.vocab_size == 0) {
        free(engine);
        return MICRO_ASR_MODEL_FORMAT_ERROR;
    }
    *out_engine = engine;
    return MICRO_ASR_OK;
}

micro_asr_status_t micro_asr_transcribe(micro_asr_engine_t *engine, const int16_t *pcm, size_t samples,
                                        char *output, size_t output_capacity) {
    if (!engine || !pcm || !output || output_capacity == 0) return MICRO_ASR_INVALID_ARGUMENT;
    output[0] = '\0';
    if (samples > engine->cfg.max_samples) return MICRO_ASR_INVALID_ARGUMENT;
    const Model &model = engine->model;
    if (samples < model.win_length) return MICRO_ASR_AUDIO_TOO_SHORT;
    const size_t frames = 1 + (samples - model.win_length) / model.hop_length;
    const size_t conv_frames = (frames + 1) / 2;
    float *features = static_cast<float *>(malloc(frames * model.n_mels * sizeof(float)));
    float *conv1 = static_cast<float *>(malloc(conv_frames * model.conv_channels * sizeof(float)));
    float *conv2 = static_cast<float *>(malloc(conv_frames * model.conv_channels * sizeof(float)));
    float *hidden = static_cast<float *>(calloc(model.rnn_hidden, sizeof(float)));
    float *fft_real = static_cast<float *>(malloc(model.n_fft * sizeof(float)));
    float *fft_imag = static_cast<float *>(malloc(model.n_fft * sizeof(float)));
    float *gates = static_cast<float *>(malloc(3 * model.rnn_hidden * sizeof(float)));
    char *raw = static_cast<char *>(calloc(output_capacity * 2 + 64, sizeof(char)));
    if (!features || !conv1 || !conv2 || !hidden || !fft_real || !fft_imag || !gates || !raw) {
        free(features);
        free(conv1);
        free(conv2);
        free(hidden);
        free(fft_real);
        free(fft_imag);
        free(gates);
        free(raw);
        return MICRO_ASR_OUT_OF_MEMORY;
    }

    for (size_t frame = 0; frame < frames; ++frame) {
        log_mel_frame(engine, pcm, frame, features + frame * model.n_mels, fft_real, fft_imag);
    }
    const int pad1 = static_cast<int>(model.conv1_kernel / 2);
    for (size_t time = 0; time < conv_frames; ++time) {
        for (uint32_t channel = 0; channel < model.conv_channels; ++channel) {
            float value = f32_at(model.conv1_bias, channel);
            for (uint32_t kernel = 0; kernel < model.conv1_kernel; ++kernel) {
                int input_time = static_cast<int>(time * 2 + kernel) - pad1;
                if (input_time >= 0 && static_cast<size_t>(input_time) < frames) {
                    for (uint32_t mel = 0; mel < model.n_mels; ++mel) {
                        size_t weight_index = (static_cast<size_t>(channel) * model.n_mels + mel) * model.conv1_kernel + kernel;
                        value += features[static_cast<size_t>(input_time) * model.n_mels + mel] * q8_at(model.conv1_weight, weight_index);
                    }
                }
            }
            conv1[time * model.conv_channels + channel] = value > 0.0f ? value : 0.0f;
        }
    }
    const int pad2 = static_cast<int>(model.conv2_kernel / 2);
    for (size_t time = 0; time < conv_frames; ++time) {
        for (uint32_t channel = 0; channel < model.conv_channels; ++channel) {
            float value = f32_at(model.conv2_bias, channel);
            for (uint32_t kernel = 0; kernel < model.conv2_kernel; ++kernel) {
                int input_time = static_cast<int>(time + kernel) - pad2;
                if (input_time >= 0 && static_cast<size_t>(input_time) < conv_frames) {
                    for (uint32_t input_channel = 0; input_channel < model.conv_channels; ++input_channel) {
                        size_t weight_index = (static_cast<size_t>(channel) * model.conv_channels + input_channel) * model.conv2_kernel + kernel;
                        value += conv1[static_cast<size_t>(input_time) * model.conv_channels + input_channel] * q8_at(model.conv2_weight, weight_index);
                    }
                }
            }
            conv2[time * model.conv_channels + channel] = value > 0.0f ? value : 0.0f;
        }
    }

    size_t raw_length = 0;
    uint32_t previous = 0;
    for (size_t time = 0; time < conv_frames; ++time) {
        for (uint32_t gate = 0; gate < 3 * model.rnn_hidden; ++gate) {
            float value = f32_at(model.gru_bias_ih, gate) + f32_at(model.gru_bias_hh, gate);
            for (uint32_t input = 0; input < model.conv_channels; ++input) {
                value += conv2[time * model.conv_channels + input] * q8_at(model.gru_weight_ih, static_cast<size_t>(gate) * model.conv_channels + input);
            }
            for (uint32_t input = 0; input < model.rnn_hidden; ++input) {
                value += hidden[input] * q8_at(model.gru_weight_hh, static_cast<size_t>(gate) * model.rnn_hidden + input);
            }
            gates[gate] = value;
        }
        for (uint32_t unit = 0; unit < model.rnn_hidden; ++unit) {
            float reset = sigmoid(gates[unit]);
            float update = sigmoid(gates[model.rnn_hidden + unit]);
            float candidate = f32_at(model.gru_bias_ih, 2 * model.rnn_hidden + unit) +
                             f32_at(model.gru_bias_hh, 2 * model.rnn_hidden + unit);
            for (uint32_t input = 0; input < model.conv_channels; ++input) {
                candidate += conv2[time * model.conv_channels + input] * q8_at(model.gru_weight_ih, static_cast<size_t>(2 * model.rnn_hidden + unit) * model.conv_channels + input);
            }
            float recurrent = 0.0f;
            for (uint32_t input = 0; input < model.rnn_hidden; ++input) {
                recurrent += hidden[input] * q8_at(model.gru_weight_hh, static_cast<size_t>(2 * model.rnn_hidden + unit) * model.rnn_hidden + input);
            }
            candidate = tanhf(candidate + reset * recurrent);
            hidden[unit] = (1.0f - update) * candidate + update * hidden[unit];
        }
        uint32_t best = 0;
        float best_value = f32_at(model.head_bias, 0);
        for (uint32_t token = 0; token < model.vocab_size; ++token) {
            float value = f32_at(model.head_bias, token);
            for (uint32_t unit = 0; unit < model.rnn_hidden; ++unit) {
                value += hidden[unit] * q8_at(model.head_weight, static_cast<size_t>(token) * model.rnn_hidden + unit);
            }
            if (token == 0 || value > best_value) {
                best = token;
                best_value = value;
            }
        }
        if (best != 0 && best != previous) {
            const char *token = nullptr;
            size_t token_size = 0;
            if (vocab_token(engine, best, &token, &token_size)) {
                if (raw_length + token_size + 1 >= output_capacity * 2 + 64) {
                    free(features); free(conv1); free(conv2); free(hidden);
                    free(fft_real); free(fft_imag); free(gates); free(raw);
                    return MICRO_ASR_BUFFER_TOO_SMALL;
                }
                memcpy(raw + raw_length, token, token_size);
                raw_length += token_size;
                raw[raw_length] = '\0';
            }
        }
        previous = best;
    }
    bool success = engine->cfg.enable_punctuation
                       ? add_punctuation(raw, raw_length, output, output_capacity)
                       : append_bytes(output, output_capacity, &raw_length, raw, raw_length);
    free(features);
    free(conv1);
    free(conv2);
    free(hidden);
    free(fft_real);
    free(fft_imag);
    free(gates);
    free(raw);
    return success ? MICRO_ASR_OK : MICRO_ASR_BUFFER_TOO_SMALL;
}

void micro_asr_destroy(micro_asr_engine_t *engine) {
    free(engine);
}

}  // extern "C"
