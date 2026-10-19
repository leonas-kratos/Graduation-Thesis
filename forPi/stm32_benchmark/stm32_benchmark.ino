// stm32_benchmark.ino
// Tiny 1D-CNN + EKF Localization Engine on STM32F401RET6 (Nucleo-64)
#include <Arduino.h>
#include "weights.h"

// Anchor Positions in mm (Phòng 315-G2: 0x1001, 0x1002, 0x1003, 0x1004)
const float ANCHOR_X[4] = {     0.0f,     0.0f, 10236.0f, 10236.0f };
const float ANCHOR_Y[4] = {     0.0f,  5909.0f,  5909.0f,     0.0f };

// Intermediate layer buffers
static float buf_in[57];
static float act1[57][16];
static float pool1[28][16];
static float act2[28][32];
static float pool2[14][32];
static float dense_out[32];

// DWT cycle counter helper
static inline uint32_t get_cycles(void) {
    return DWT->CYCCNT;
}

// ── Tiny 1D-CNN Inference ───────────────────────────────────────────────────
void tiny_cnn_predict(const float* feat_57d, float* out_bias, int* out_class, float* out_conf) {
    // 0. Standardize
    for (int i = 0; i < 57; i++) {
        buf_in[i] = (feat_57d[i] - scaler_mean[i]) / scaler_scale[i];
    }

    // 1. Conv1D folded (5 taps, 1 in, 16 out, same padding)
    for (int i = 0; i < 57; i++) {
        for (int co = 0; co < 16; co++) {
            float sum = b_conv1[co];
            for (int k = 0; k < 5; k++) {
                int in_idx = i + k - 2;
                if (in_idx >= 0 && in_idx < 57) {
                    sum += buf_in[in_idx] * w_conv1[k * 16 + co];
                }
            }
            act1[i][co] = sum > 0.0f ? sum : 0.0f; // ReLU
        }
    }

    // MaxPool1D (size 2) -> 28 x 16
    for (int i = 0; i < 28; i++) {
        int i0 = i * 2;
        int i1 = i0 + 1;
        for (int c = 0; c < 16; c++) {
            float v0 = act1[i0][c];
            float v1 = act1[i1][c];
            pool1[i][c] = v0 > v1 ? v0 : v1;
        }
    }

    // 2. Conv1D folded (3 taps, 16 in, 32 out, same padding)
    for (int i = 0; i < 28; i++) {
        for (int co = 0; co < 32; co++) {
            float sum = b_conv2[co];
            for (int k = 0; k < 3; k++) {
                int in_idx = i + k - 1;
                if (in_idx >= 0 && in_idx < 28) {
                    for (int ci = 0; ci < 16; ci++) {
                        sum += pool1[in_idx][ci] * w_conv2[(k * 16 + ci) * 32 + co];
                    }
                }
            }
            act2[i][co] = sum > 0.0f ? sum : 0.0f; // ReLU
        }
    }

    // MaxPool1D (size 2) -> 14 x 32
    for (int i = 0; i < 14; i++) {
        int i0 = i * 2;
        int i1 = i0 + 1;
        for (int c = 0; c < 32; c++) {
            float v0 = act2[i0][c];
            float v1 = act2[i1][c];
            pool2[i][c] = v0 > v1 ? v0 : v1;
        }
    }

    // 3. Dense (448 -> 32)
    for (int co = 0; co < 32; co++) {
        float sum = b_dense[co];
        for (int fi = 0; fi < 448; fi++) {
            int t = fi / 32;
            int c = fi % 32;
            sum += pool2[t][c] * w_dense[fi * 32 + co];
        }
        dense_out[co] = sum > 0.0f ? sum : 0.0f; // ReLU
    }

    // 4. Bias Head (32 -> 1)
    float b_pred = b_bias[0];
    for (int c = 0; c < 32; c++) {
        b_pred += dense_out[c] * w_bias[c];
    }
    *out_bias = b_pred;

    // 5. Classification Head (32 -> 3)
    float logits[3];
    float max_l = -1e9f;
    for (int c = 0; c < 3; c++) {
        float sum = b_cls[c];
        for (int i = 0; i < 32; i++) {
            sum += dense_out[i] * w_cls[i * 3 + c];
        }
        logits[c] = sum;
        if (sum > max_l) max_l = sum;
    }

    // Softmax
    float exps[3];
    float sum_exp = 0.0f;
    for (int c = 0; c < 3; c++) {
        exps[c] = expf(logits[c] - max_l);
        sum_exp += exps[c];
    }
    int best_c = 0;
    float best_p = 0.0f;
    for (int c = 0; c < 3; c++) {
        float p = exps[c] / sum_exp;
        if (p > best_p) {
            best_p = p;
            best_c = c;
        }
    }
    *out_class = best_c;
    *out_conf = best_p;
}

// ── EKF State ───────────────────────────────────────────────────────────────
static float ekf_x = 301.0f;
static float ekf_y = 789.0f;
static float P00 = 200.0f, P01 = 0.0f, P10 = 0.0f, P11 = 200.0f;
const float R_base = 14400.0f; // 120 mm std squared

void ekf_reset(float init_x, float init_y) {
    ekf_x = init_x;
    ekf_y = init_y;
    P00 = 200.0f; P01 = 0.0f; P10 = 0.0f; P11 = 200.0f;
}

void ekf_step(float v, float deg, float dt_s, const float ranges_mm[4], const float biases_m[4], const int classes[4], float* pos_x, float* pos_y) {
    // 1. Prediction with robot odometry
    float theta = -deg * 0.017453292519943295f;
    float dx = v * cosf(theta) * dt_s;
    float dy = v * sinf(theta) * dt_s;
    ekf_x += dx;
    ekf_y += dy;

    float q = 45.0f * (1.0f + (v / 100.0f) * (v / 100.0f));
    P00 += q;
    P11 += q;

    // 2. Measurement Update with 4 anchors
    for (int a = 0; a < 4; a++) {
        float corr_r = ranges_mm[a] - (biases_m[a] * 1000.0f);
        if (corr_r < 10.0f) corr_r = 10.0f;

        float d_x = ekf_x - ANCHOR_X[a];
        float d_y = ekf_y - ANCHOR_Y[a];
        float dist = sqrtf(d_x * d_x + d_y * d_y);
        if (dist < 1.0f) dist = 1.0f;

        float H0 = d_x / dist;
        float H1 = d_y / dist;

        float R_k = R_base;
        if (classes[a] == 1) R_k *= 4.0f;  // Board
        if (classes[a] == 2) R_k *= 16.0f; // Table

        float S = H0 * (P00 * H0 + P01 * H1) + H1 * (P10 * H0 + P11 * H1) + R_k;
        float invS = 1.0f / S;

        float K0 = (P00 * H0 + P01 * H1) * invS;
        float K1 = (P10 * H0 + P11 * H1) * invS;

        float y_res = corr_r - dist;
        ekf_x += K0 * y_res;
        ekf_y += K1 * y_res;

        float nP00 = (1.0f - K0 * H0) * P00 - K0 * H1 * P10;
        float nP01 = (1.0f - K0 * H0) * P01 - K0 * H1 * P11;
        float nP10 = -K1 * H0 * P00 + (1.0f - K1 * H1) * P10;
        float nP11 = -K1 * H0 * P01 + (1.0f - K1 * H1) * P11;
        P00 = nP00; P01 = nP01; P10 = nP10; P11 = nP11;
    }

    *pos_x = ekf_x;
    *pos_y = ekf_y;
}

// ── Setup & Serial Command Parser ───────────────────────────────────────────
void setup() {
    Serial.begin(115200);
    while (!Serial && millis() < 1000);
    pinMode(LED_BUILTIN, OUTPUT);
    digitalWrite(LED_BUILTIN, HIGH);
    delay(100);
    digitalWrite(LED_BUILTIN, LOW);
    Serial.println(F("STM32F401RE_READY"));
}

void loop() {
    if (Serial.available()) {
        char cmd = Serial.read();

        // 'B': Run Hardware Cycle Benchmark
        if (cmd == 'B') {
            digitalWrite(LED_BUILTIN, HIGH);
            float sample_feat[57];
            for (int i = 0; i < 57; i++) sample_feat[i] = scaler_mean[i] + scaler_scale[i] * 0.05f;

            float b_out = 0.0f;
            int c_out = 0;
            float p_out = 0.0f;

            // Warm up
            for (int i = 0; i < 5; i++) tiny_cnn_predict(sample_feat, &b_out, &c_out, &p_out);

            // 100 runs
            const int N = 100;
            uint32_t t0 = get_cycles();
            for (int i = 0; i < N; i++) {
                tiny_cnn_predict(sample_feat, &b_out, &c_out, &p_out);
            }
            uint32_t cnn_cycles = (get_cycles() - t0) / N;

            // EKF timing
            float test_ranges[4] = { 2450.0f, 3120.0f, 4080.0f, 2910.0f };
            float test_biases[4] = { 0.0f, 0.0f, b_out, b_out };
            int test_classes[4] = { 0, 0, 1, 1 };
            float px, py;

            uint32_t t1 = get_cycles();
            for (int i = 0; i < N; i++) {
                ekf_step(50.0f, 0.0f, 0.05f, test_ranges, test_biases, test_classes, &px, &py);
            }
            uint32_t ekf_cycles = (get_cycles() - t1) / N;

            float clk_mhz = SystemCoreClock / 1000000.0f;
            float cnn_us = (float)cnn_cycles / clk_mhz;
            float ekf_us = (float)ekf_cycles / clk_mhz;
            float total_step_us = (cnn_us * 4.0f) + ekf_us; // 4 anchors CNN + 1 EKF

            Serial.print(F("BENCHMARK:"));
            Serial.print(clk_mhz, 1);       Serial.print(F(",")); // 0: Clock MHz
            Serial.print(cnn_cycles);       Serial.print(F(",")); // 1: CNN cycles
            Serial.print(cnn_us, 2);        Serial.print(F(",")); // 2: CNN latency us
            Serial.print(cnn_us/1000.0f,4); Serial.print(F(",")); // 3: CNN latency ms
            Serial.print(ekf_cycles);       Serial.print(F(",")); // 4: EKF cycles
            Serial.print(ekf_us, 2);        Serial.print(F(",")); // 5: EKF latency us
            Serial.print(total_step_us, 2); Serial.print(F(",")); // 6: Total step us (4 CNN + EKF)
            Serial.print(total_step_us/1000.0f, 4);               // 7: Total step ms
            Serial.println();
            digitalWrite(LED_BUILTIN, LOW);
        }
        // 'R': Reset EKF state (R <init_x> <init_y>)
        else if (cmd == 'R') {
            float ix = Serial.parseFloat();
            float iy = Serial.parseFloat();
            ekf_reset(ix, iy);
            Serial.println(F("RESET_OK"));
        }
        // 'S': Step update: S <v> <deg> <dt> <r0> <r1> <r2> <r3> <b0> <b1> <b2> <b3> <c0> <c1> <c2> <c3>
        else if (cmd == 'S') {
            float v = Serial.parseFloat();
            float deg = Serial.parseFloat();
            float dt_val = Serial.parseFloat();
            float r[4], b[4];
            int c[4];
            for (int i = 0; i < 4; i++) r[i] = Serial.parseFloat();
            for (int i = 0; i < 4; i++) b[i] = Serial.parseFloat();
            for (int i = 0; i < 4; i++) c[i] = Serial.parseInt();

            float px, py;
            uint32_t t_step0 = get_cycles();
            ekf_step(v, deg, dt_val, r, b, c, &px, &py);
            uint32_t step_cyc = get_cycles() - t_step0;
            float step_us = (float)step_cyc / (SystemCoreClock / 1000000.0f);

            Serial.print(F("POS:"));
            Serial.print(px, 2); Serial.print(F(","));
            Serial.print(py, 2); Serial.print(F(","));
            Serial.println(step_us, 2);
        }
        // 'I': Test CNN with 57 binary/float inputs
        else if (cmd == 'P') {
            Serial.println(F("PONG"));
        }
    }
}
