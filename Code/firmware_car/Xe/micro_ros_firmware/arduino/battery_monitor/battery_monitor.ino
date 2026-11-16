#include <Arduino.h>

/**
 * ====================================================================
 * AGV BATTERY MONITOR FIRMWARE (ARDUINO - STM32F446RET6)
 * ====================================================================
 * - Chân ADC đọc điện áp pin: PA5 (ADC1_IN5)
 * - 5 LED báo mức pin: PC1, PC2, PC3, PC4, PC5
 * - ĐẶC TÍNH PHẦN CỨNG: LED mạch này là ACTIVE-LOW (Anode nối 3.3V):
 *     + LOW  (0V)   = LED SÁNG
 *     + HIGH (3.3V) = LED TẮT
 * - Chế độ: SÁNG LIÊN TỤC theo số lượng mức phần trăm
 * - Dải làm việc: 11.20V (0%) -> 12.60V (100%)
 * ====================================================================
 */

// Định nghĩa mức logic bật/tắt LED (Active LOW)
#define LED_ON   LOW
#define LED_OFF  HIGH

// Định nghĩa chân phần cứng
const int PIN_BATTERY_ADC = PA5;

// Mảng 5 chân LED trên mạch STM32 AGV
const int LED_PINS[5] = { PC1, PC2, PC3, PC4, PC5 };
const int NUM_LEDS    = 5;

// Hiệu chuẩn ADC: Hệ số scale thực tế theo áp pin thực 11.91V
const float ADC_VREF    = 3.3f;     // Điện áp tham chiếu danh định STM32 (V)
const float ADC_SCALE   = 10.442f;  // Hệ số cầu phân áp hiệu chuẩn thực tế
const float ADC_OFFSET  = 0.25f;   // Sai số bù áp (V)

// Dải điện áp pin: 11.20V đến 12.60V (Khoảng 1.40V)
const float V_BAT_MAX   = 12.60f;  // 100% pin
const float V_BAT_MIN   = 11.20f;  //   0% pin
const float V_SPAN      = V_BAT_MAX - V_BAT_MIN; // 1.40V

// 5 ngưỡng điện áp (mỗi mức 20% = 0.28V)
const float V_LEVEL_1   = 11.20f;  // 11.20V - 11.48V (0%  - 20%) -> Sáng 1 LED
const float V_LEVEL_2   = 11.48f;  // 11.48V - 11.76V (20% - 40%) -> Sáng 2 LED
const float V_LEVEL_3   = 11.76f;  // 11.76V - 12.04V (40% - 60%) -> Sáng 3 LED
const float V_LEVEL_4   = 12.04f;  // 12.04V - 12.32V (60% - 80%) -> Sáng 4 LED (12.28V nằm ở đây)
const float V_LEVEL_5   = 12.32f;  // 12.32V - 12.60V (80% - 100%)-> Sáng 5 LED

/**
 * Đọc ADC với bộ lọc lấy mẫu trung bình
 */
float readBatteryVoltage() {
    const int SAMPLES = 32;
    uint32_t sum = 0;

    for (int i = 0; i < SAMPLES; i++) {
        sum += analogRead(PIN_BATTERY_ADC);
        delayMicroseconds(100);
    }

    float raw_adc = (float)sum / (float)SAMPLES;
    float instant_voltage = (raw_adc / 4095.0f * ADC_VREF * ADC_SCALE) + ADC_OFFSET;

    // Lọc mượt IIR chống rung điện áp
    static float filtered_voltage = 0.0f;
    if (filtered_voltage <= 0.1f) {
        filtered_voltage = instant_voltage;
    } else {
        filtered_voltage = 0.85f * filtered_voltage + 0.15f * instant_voltage;
    }

    return filtered_voltage;
}

/**
 * Tính phần trăm pin trong dải 11.20V -> 12.60V
 */
float calculatePercentage(float voltage) {
    if (voltage >= V_BAT_MAX) return 100.0f;
    if (voltage <= V_BAT_MIN) return 0.0f;
    return ((voltage - V_BAT_MIN) / V_SPAN) * 100.0f;
}

/**
 * Hiệu ứng LED kiểm tra lúc khởi động (Active-LOW: LOW là SÁNG, HIGH là TẮT)
 */
void testLedStartup() {
    // Sáng đuổi từ LED 1 đến 5
    for (int i = 0; i < NUM_LEDS; i++) {
        digitalWrite(LED_PINS[i], LED_ON);
        delay(100);
    }
    delay(300);
    // Tắt đuổi từ LED 5 về 1
    for (int i = NUM_LEDS - 1; i >= 0; i--) {
        digitalWrite(LED_PINS[i], LED_OFF);
        delay(100);
    }
}

/**
 * Cập nhật LED SÁNG LIÊN TỤC theo số lượng mức:
 * - < 11.20V        : 0 LED sáng (báo cạn pin)
 * - 11.20V - 11.48V : Sáng 1 LED liên tục (PC1)
 * - 11.48V - 11.76V : Sáng 2 LED liên tục (PC1, PC2)
 * - 11.76V - 12.04V : Sáng 3 LED liên tục (PC1, PC2, PC3)
 * - 12.04V - 12.32V : Sáng 4 LED liên tục (PC1, PC2, PC3, PC4) -> [12.28V: Sáng 4 LED]
 * - >= 12.32V       : Sáng 5 LED liên tục (PC1, PC2, PC3, PC4, PC5)
 */
void updateBatteryLedsSolid(float voltage) {
    int leds_to_light = 0;

    if (voltage >= V_LEVEL_5) {
        leds_to_light = 5;
    } else if (voltage >= V_LEVEL_4) {
        leds_to_light = 4;
    } else if (voltage >= V_LEVEL_3) {
        leds_to_light = 3;
    } else if (voltage >= V_LEVEL_2) {
        leds_to_light = 2;
    } else if (voltage >= V_LEVEL_1) {
        leds_to_light = 1;
    } else {
        leds_to_light = 0; // Cạn pin (<11.2V)
    }

    // Bật số LED tương ứng SÁNG LIÊN TỤC (Active-LOW: LOW = BẬT, HIGH = TẮT)
    for (int i = 0; i < NUM_LEDS; i++) {
        if (i < leds_to_light) {
            digitalWrite(LED_PINS[i], LED_ON);   // Bật sáng
        } else {
            digitalWrite(LED_PINS[i], LED_OFF);  // Tắt
        }
    }
}

void setup() {
    Serial.begin(115200);

    // Cấu hình ADC 12-bit
    analogReadResolution(12);
    pinMode(PIN_BATTERY_ADC, INPUT_ANALOG);

    // Cấu hình 5 chân LED (ban đầu tắt hết: HIGH)
    for (int i = 0; i < NUM_LEDS; i++) {
        pinMode(LED_PINS[i], OUTPUT);
        digitalWrite(LED_PINS[i], LED_OFF);
    }

    // Chạy hiệu ứng test đèn lúc khởi động
    testLedStartup();

    delay(200);
    Serial.println("\n==============================================");
    Serial.println("  AGV STM32F446RE 5-LED BATTERY MONITOR");
    Serial.println("  Mode: SOLID DISPLAY (Active-LOW LEDs)");
    Serial.println("  Range: 11.20V (0%) -> 12.60V (100%)");
    Serial.println("==============================================");
}

void loop() {
    float voltage    = readBatteryVoltage();
    float percentage = calculatePercentage(voltage);

    // Cập nhật đèn sáng liên tục
    updateBatteryLedsSolid(voltage);

    // Xác định số LED đang sáng
    int leds_count = 0;
    if (voltage >= V_LEVEL_5) leds_count = 5;
    else if (voltage >= V_LEVEL_4) leds_count = 4;
    else if (voltage >= V_LEVEL_3) leds_count = 3;
    else if (voltage >= V_LEVEL_2) leds_count = 2;
    else if (voltage >= V_LEVEL_1) leds_count = 1;

    // In thông tin ra Serial Monitor
    Serial.print("[PIN] Dien ap: ");
    Serial.print(voltage, 2);
    Serial.print(" V | Dung luong: ");
    Serial.print(percentage, 1);
    Serial.print(" % | LED sang lien tuc: ");
    Serial.print(leds_count);
    Serial.print("/5  [");

    for (int i = 0; i < leds_count; i++) Serial.print("● ");
    for (int i = leds_count; i < NUM_LEDS; i++) Serial.print("○ ");
    Serial.print("]");

    if (leds_count == 0) {
        Serial.print("  --> CANH BAO: PIN CAN (<11.2V)!");
    }
    Serial.println();

    delay(800);
}
