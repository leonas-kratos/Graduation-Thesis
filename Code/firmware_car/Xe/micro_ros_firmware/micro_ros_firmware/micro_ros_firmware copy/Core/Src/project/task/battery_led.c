#include "project/sensor/battery.h"
#include "project/task/init.h"
#include "cmsis_os2.h"
#include "gpio.h"
#include <stdbool.h>

/*
 * ====================================================================
 * BATTERY DISPLAY VIA 5 LEDs (PC1..PC5) UPON BUTTON PRESS
 * Dựa trên code F446 từ PC Documents (STM32F446RET6)
 * ====================================================================
 * - 5 LED hiển thị mức pin: PC1, PC2, PC3, PC4, PC5 (Active-LOW)
 *     + RESET (0V)   = LED SÁNG
 *     + SET   (3.3V) = LED TẮT
 * - Nút bấm: PC9, PC10, PC11, PC12 (KEY1..KEY4) và PC13 (User Btn)
 * - Dải đo pin 3S: 11.10V (0%) -> 12.60V (100%)
 * - Thời gian sáng LED: 4 giây sau khi nhấn nút, sau đó tự tắt để tiết kiệm pin.
 * ====================================================================
 */

#define LED1_PIN   GPIO_PIN_1
#define LED2_PIN   GPIO_PIN_2
#define LED3_PIN   GPIO_PIN_3
#define LED4_PIN   GPIO_PIN_4
#define LED5_PIN   GPIO_PIN_5
#define LED_PORT   GPIOC

#define ALL_LEDS   (LED1_PIN | LED2_PIN | LED3_PIN | LED4_PIN | LED5_PIN)

#define KEY1_PIN   GPIO_PIN_9
#define KEY2_PIN   GPIO_PIN_10
#define KEY3_PIN   GPIO_PIN_11
#define KEY4_PIN   GPIO_PIN_12
#define KEY_USER   GPIO_PIN_13
#define KEY_PORT   GPIOC

#define BATTERY_VOLTAGE_MAX_MV   12600U  /* 12.60V = 100% */
#define BATTERY_VOLTAGE_MIN_MV   11100U  /* 11.10V = 0% */
#define BATTERY_SHOW_DURATION_MS 4000U   /* Sáng 4 giây */

static inline void Battery_TurnOffLEDs(void) {
    HAL_GPIO_WritePin(LED_PORT, ALL_LEDS, GPIO_PIN_SET);
}

static inline void Battery_SetLEDs(uint8_t num_on) {
    HAL_GPIO_WritePin(LED_PORT, LED1_PIN, (num_on >= 1) ? GPIO_PIN_RESET : GPIO_PIN_SET);
    HAL_GPIO_WritePin(LED_PORT, LED2_PIN, (num_on >= 2) ? GPIO_PIN_RESET : GPIO_PIN_SET);
    HAL_GPIO_WritePin(LED_PORT, LED3_PIN, (num_on >= 3) ? GPIO_PIN_RESET : GPIO_PIN_SET);
    HAL_GPIO_WritePin(LED_PORT, LED4_PIN, (num_on >= 4) ? GPIO_PIN_RESET : GPIO_PIN_SET);
    HAL_GPIO_WritePin(LED_PORT, LED5_PIN, (num_on >= 5) ? GPIO_PIN_RESET : GPIO_PIN_SET);
}

static inline bool IsAnyButtonPressed(void) {
    /* Nút bấm kéo PULL-UP: nhấn = mức LOW (GPIO_PIN_RESET) */
    if (HAL_GPIO_ReadPin(KEY_PORT, KEY1_PIN) == GPIO_PIN_RESET) return true;
    if (HAL_GPIO_ReadPin(KEY_PORT, KEY2_PIN) == GPIO_PIN_RESET) return true;
    if (HAL_GPIO_ReadPin(KEY_PORT, KEY3_PIN) == GPIO_PIN_RESET) return true;
    if (HAL_GPIO_ReadPin(KEY_PORT, KEY4_PIN) == GPIO_PIN_RESET) return true;
    if (HAL_GPIO_ReadPin(KEY_PORT, KEY_USER) == GPIO_PIN_RESET) return true;
    return false;
}

void StartBatteryLedTask(void *arg) {
    (void)arg;

    /* Tắt toàn bộ LED khi vừa cấp nguồn */
    Battery_TurnOffLEDs();

    Task_Init_WaitUntilDone();

    uint32_t show_until_tick = 0;
    bool is_displaying = false;
    uint8_t num_leds_on = 0;
    uint8_t percent = 0;
    uint32_t last_blink_tick = 0;
    bool blink_state = false;
    bool prev_btn_state = false;

    while (1) {
        uint32_t now = HAL_GetTick();
        bool current_btn_state = IsAnyButtonPressed();

        /* Bắt sườn xuống (nhấn nút mới): chuyển từ không nhấn -> nhấn */
        if (current_btn_state && !prev_btn_state) {
            /* Đọc điện áp pin từ sensor đã đo sẵn (hoàn toàn an toàn, không tranh chấp ADC) */
            double v = Sensor_Battery_GetPrevVoltage();
            if (v < 5.0) {
                /* Nếu BatteryTask chưa kịp chạy lần đầu, đọc thử 1 lần */
                v = Sensor_Battery_GetVoltage(5);
            }

            uint32_t mv = (uint32_t)(v * 1000.0);

            /* Tính phần trăm: 11.1V (0%) -> 12.6V (100%) */
            if (mv >= BATTERY_VOLTAGE_MAX_MV) {
                percent = 100;
            } else if (mv <= BATTERY_VOLTAGE_MIN_MV) {
                percent = 0;
            } else {
                percent = (uint8_t)(((mv - BATTERY_VOLTAGE_MIN_MV) * 100UL) /
                                    (BATTERY_VOLTAGE_MAX_MV - BATTERY_VOLTAGE_MIN_MV));
            }

            /*
             * 5 mức LED:
             * >= 80% (>= 12.30V) : 5 LED (PC1..PC5)
             * >= 60% (>= 12.00V) : 4 LED (PC1..PC4)
             * >= 40% (>= 11.70V) : 3 LED (PC1..PC3)
             * >= 20% (>= 11.40V) : 2 LED (PC1..PC2)
             * >  0%  (>= 11.10V) : 1 LED (PC1)
             * == 0%  (<  11.10V) : 0 LED (nhấp nháy LED1 báo cạn)
             */
            if (percent >= 80) {
                num_leds_on = 5;
            } else if (percent >= 60) {
                num_leds_on = 4;
            } else if (percent >= 40) {
                num_leds_on = 3;
            } else if (percent >= 20) {
                num_leds_on = 2;
            } else if (percent > 0) {
                num_leds_on = 1;
            } else {
                num_leds_on = 0;
            }

            Battery_SetLEDs(num_leds_on);
            show_until_tick = now + BATTERY_SHOW_DURATION_MS;
            is_displaying = true;
        }

        prev_btn_state = current_btn_state;

        /* Quản lý thời gian sáng 4 giây */
        if (is_displaying) {
            if (percent == 0) {
                if (now - last_blink_tick >= 300) {
                    last_blink_tick = now;
                    blink_state = !blink_state;
                    HAL_GPIO_WritePin(LED_PORT, LED1_PIN, blink_state ? GPIO_PIN_RESET : GPIO_PIN_SET);
                }
            }

            if (now >= show_until_tick) {
                is_displaying = false;
                Battery_TurnOffLEDs();
            }
        }

        osDelay(40);
    }
}
