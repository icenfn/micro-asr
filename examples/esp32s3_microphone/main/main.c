#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "esp_err.h"
#include "esp_log.h"

#include "micro_asr.h"

#define TAG "micro-asr-example"
#define I2S_BCLK GPIO_NUM_5
#define I2S_WS GPIO_NUM_4
#define I2S_DIN GPIO_NUM_6
#define SAMPLE_RATE 16000
#define RECORD_SECONDS 4

/*
 * This example intentionally has no binary model checked into the repository.
 * Generate artifacts/model.bin and the C arrays described in
 * components/micro_asr/README.md, then add the generated headers and replace
 * the TODO block below. This keeps a fresh clone small and prevents an
 * untrained checkpoint from being mistaken for a benchmark model.
 */
void app_main(void) {
    i2s_chan_handle_t rx_handle = NULL;
    i2s_chan_config_t channel_config = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
    ESP_ERROR_CHECK(i2s_new_channel(&channel_config, NULL, &rx_handle));
    i2s_std_config_t standard_config = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        .slot_cfg = I2S_STD_MSB_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = I2S_BCLK,
            .ws = I2S_WS,
            .dout = I2S_GPIO_UNUSED,
            .din = I2S_DIN,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx_handle, &standard_config));
    ESP_ERROR_CHECK(i2s_channel_enable(rx_handle));

    ESP_LOGI(TAG, "I2S ready: collect %d seconds of 32-bit mono PCM", RECORD_SECONDS);
    ESP_LOGI(TAG, "Add generated model_data.h/vocab_data.h to call micro_asr_transcribe");
    uint8_t scratch[1024];
    size_t bytes_read = 0;
    while (1) {
        ESP_ERROR_CHECK(i2s_channel_read(rx_handle, scratch, sizeof(scratch), &bytes_read, portMAX_DELAY));
        (void)bytes_read;
    }
}
