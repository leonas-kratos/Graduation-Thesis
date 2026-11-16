#include "project/sensor/battery.h"

#include "adc.h"
#include "stm32f446xx.h"

enum {
    ADC_VALUE_MAX = 4095,
    ADC_SAMPLES = 16
};

#define ADC_VREF 3.3
#define ADC_SCALE 10.442
#define ADC_OFFSET 0.25

static double g_prev_voltage = 0;

double Sensor_Battery_GetVoltage(const uint32_t timeout_ms) {
    uint32_t adc_sum = 0;
    uint32_t valid_samples = 0;

    for (int i = 0; i < ADC_SAMPLES; i++) {
        if (HAL_ADC_Start(&hadc1) == HAL_OK) {
            if (HAL_ADC_PollForConversion(&hadc1, timeout_ms) == HAL_OK) {
                adc_sum += HAL_ADC_GetValue(&hadc1);
                valid_samples++;
            }
            HAL_ADC_Stop(&hadc1);
        }
    }

    if (valid_samples == 0) {
        return g_prev_voltage;
    }

    const double avg_adc = (double)adc_sum / (double)valid_samples;
    const double instant_voltage =
        (avg_adc / (double)ADC_VALUE_MAX * ADC_VREF * ADC_SCALE) + ADC_OFFSET;

    if (g_prev_voltage <= 0.1) {
        g_prev_voltage = instant_voltage;
    } else {
        g_prev_voltage = 0.80 * g_prev_voltage + 0.20 * instant_voltage;
    }
    return g_prev_voltage;
}

double Sensor_Battery_GetPrevVoltage() {
    return g_prev_voltage;
}
