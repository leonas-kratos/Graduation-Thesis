#include "project/sensor/motor_encoder.h"
#include "cmsis_os2.h"
#include <math.h>

static TIM_HandleTypeDef g_port1_encoder;
static uint32_t g_left_port;
static int32_t g_pending_port1, g_pending_port2, g_pending_port3;
static volatile uint32_t g_port2_count;
static volatile uint8_t g_port2_phase;
static uint16_t g_previous_port1, g_previous_port2, g_previous_port3, g_previous_right;
static uint32_t g_last_left_read_tick, g_last_right_read_tick, g_seen_mask;
static int32_t g_last_left_count, g_last_right_count;
static int32_t g_accum_left_count = 0, g_accum_right_count = 0;

/* PA6/PA7 are ENC3/ENC4 of connector J8. TIM3 is occupied by motor PWM,
 * so decode both edges using GPIO interrupts instead of changing its clock. */
void HAL_GPIO_EXTI_Callback(uint16_t pin) {
    if (!(pin & (GPIO_PIN_6 | GPIO_PIN_7))) return;
    static const int8_t steps[16] = {
        0,-1,1,0, 1,0,0,-1, -1,0,0,1, 0,1,-1,0
    };
    const uint8_t phase = (GPIOA->IDR >> 6) & 3;
    const int8_t delta = steps[(g_port2_phase << 2) | phase];
    g_port2_count += (uint32_t)(int32_t)delta;
    g_port2_phase = phase;
}

void EXTI9_5_IRQHandler(void) {
    HAL_GPIO_EXTI_IRQHandler(GPIO_PIN_6);
    HAL_GPIO_EXTI_IRQHandler(GPIO_PIN_7);
}

static void InitEncoder(TIM_HandleTypeDef *timer, GPIO_TypeDef *port,
    uint32_t pins, uint32_t alternate) {
    timer->Init.Prescaler = 0;
    timer->Init.CounterMode = TIM_COUNTERMODE_UP;
    timer->Init.Period = UINT16_MAX;
    timer->Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
    timer->Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;
    TIM_Encoder_InitTypeDef encoder = {0};
    encoder.EncoderMode = TIM_ENCODERMODE_TI12;
    encoder.IC1Polarity = encoder.IC2Polarity = TIM_ICPOLARITY_RISING;
    encoder.IC1Selection = encoder.IC2Selection = TIM_ICSELECTION_DIRECTTI;
    encoder.IC1Prescaler = encoder.IC2Prescaler = TIM_ICPSC_DIV1;
    encoder.IC1Filter = encoder.IC2Filter = 4;
    if (HAL_TIM_Encoder_Init(timer, &encoder) != HAL_OK) Error_Handler();
    /* Apply after HAL MSP init, which otherwise sets NOPULL on TIM4/8. */
    GPIO_InitTypeDef gpio = {0};
    gpio.Pin = pins;
    gpio.Mode = GPIO_MODE_AF_PP;
    gpio.Pull = GPIO_PULLUP;
    gpio.Speed = GPIO_SPEED_FREQ_LOW;
    gpio.Alternate = alternate;
    HAL_GPIO_Init(port, &gpio);
    __HAL_TIM_SET_COUNTER(timer, 0);
    if (HAL_TIM_Encoder_Start(timer, TIM_CHANNEL_ALL) != HAL_OK) Error_Handler();
}

void Sensor_MotorEncoder_Init(void) {
    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_TIM5_CLK_ENABLE();
    g_port1_encoder.Instance = TIM5;
    /* UART4 is not initialized here: PA0/PA1 belong to TIM5 encoder. */
    InitEncoder(&g_port1_encoder, GPIOA, GPIO_PIN_0 | GPIO_PIN_1, GPIO_AF2_TIM5);
    InitEncoder(&Sensor_MotorEncoder_LEFT_HTIM, GPIOB,
        GPIO_PIN_6 | GPIO_PIN_7, GPIO_AF2_TIM4);
    InitEncoder(&Sensor_MotorEncoder_RIGHT_HTIM, GPIOC,
        GPIO_PIN_6 | GPIO_PIN_7, GPIO_AF3_TIM8);
    HAL_NVIC_DisableIRQ(EXTI9_5_IRQn);
    GPIO_InitTypeDef gpio = {0};
    gpio.Pin = GPIO_PIN_6 | GPIO_PIN_7;
    gpio.Mode = GPIO_MODE_IT_RISING_FALLING;
    gpio.Pull = GPIO_PULLUP;
    HAL_GPIO_Init(GPIOA, &gpio);
    g_port2_count = 0;
    g_port2_phase = (GPIOA->IDR >> 6) & 3;
    __HAL_GPIO_EXTI_CLEAR_IT(GPIO_PIN_6 | GPIO_PIN_7);
    HAL_NVIC_SetPriority(EXTI9_5_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(EXTI9_5_IRQn);
    g_left_port = 0;
    g_pending_port1 = g_pending_port2 = g_pending_port3 = 0;
    g_previous_port1 = g_previous_port2 = g_previous_port3 = g_previous_right = 0;
    g_last_left_count = g_last_right_count = 0;
    g_seen_mask = 0;
    g_last_left_read_tick = g_last_right_read_tick = osKernelGetTickCount();
}

static int32_t Delta16(uint16_t current, uint16_t *previous) {
    const uint16_t difference = (uint16_t)(current - *previous);
    *previous = current;
    /* Free-running counters preserve pulses arriving during a read. */
    return difference < 0x8000 ? difference : (int32_t)difference - 0x10000;
}

static int32_t ReadDelta(TIM_HandleTypeDef *timer, uint16_t *previous) {
    return Delta16((uint16_t)__HAL_TIM_GET_COUNTER(timer), previous);
}

double Sensor_MotorEncoder_GetLeftRevCount(void) {
    const int32_t port1 = Sensor_MotorEncoder_LEFT_DIRECTION *
        ReadDelta(&g_port1_encoder, &g_previous_port1);
    const int32_t port3 = Sensor_MotorEncoder_LEFT_DIRECTION *
        ReadDelta(&Sensor_MotorEncoder_LEFT_HTIM, &g_previous_port3);
    const int32_t port2 = Sensor_MotorEncoder_LEFT_DIRECTION *
        Delta16((uint16_t)g_port2_count, &g_previous_port2);
    g_last_left_count = 0;
    if (g_left_port == 1) g_last_left_count = port1;
    else if (g_left_port == 2) g_last_left_count = port2;
    else if (g_left_port == 3) g_last_left_count = port3;
    else {
        g_pending_port1 += port1;
        g_pending_port2 += port2;
        g_pending_port3 += port3;
        // Require four valid edges; prefer the J8 encoder paired with PA2/PA3 PWM.
        if (g_pending_port2 >= 4 || g_pending_port2 <= -4) {
            g_left_port = 2; g_last_left_count = g_pending_port2;
        } else if (g_pending_port3 >= 4 || g_pending_port3 <= -4) {
            g_left_port = 3; g_last_left_count = g_pending_port3;
        } else if (g_pending_port1 >= 4 || g_pending_port1 <= -4) {
            g_left_port = 1; g_last_left_count = g_pending_port1;
        }
    }
    if (g_last_left_count != 0) g_seen_mask |= 1;
    g_accum_left_count += g_last_left_count;
    return (double)g_last_left_count / Sensor_MotorEncoder_CPR;
}

double Sensor_MotorEncoder_GetRightRevCount(void) {
    g_last_right_count = Sensor_MotorEncoder_RIGHT_DIRECTION *
        ReadDelta(&Sensor_MotorEncoder_RIGHT_HTIM, &g_previous_right);
    if (g_last_right_count != 0) g_seen_mask |= 2;
    g_accum_right_count += g_last_right_count;
    return (double)g_last_right_count / Sensor_MotorEncoder_CPR;
}

double Sensor_MotorEncoder_GetLeftAngularVel(void) {
    const uint32_t now = osKernelGetTickCount();
    const uint32_t delta_ms = now - g_last_left_read_tick;
    if (delta_ms == 0) return 0.0;
    g_last_left_read_tick = now;
    return Sensor_MotorEncoder_GetLeftRevCount() / delta_ms * 2000.0 * M_PI;
}

double Sensor_MotorEncoder_GetRightAngularVel(void) {
    const uint32_t now = osKernelGetTickCount();
    const uint32_t delta_ms = now - g_last_right_read_tick;
    if (delta_ms == 0) return 0.0;
    g_last_right_read_tick = now;
    return Sensor_MotorEncoder_GetRightRevCount() / delta_ms * 2000.0 * M_PI;
}

uint32_t Sensor_MotorEncoder_GetLeftPort(void) { return g_left_port; }
uint32_t Sensor_MotorEncoder_GetSeenMask(void) { return g_seen_mask; }
void Sensor_MotorEncoder_GetLastCounts(int32_t *left, int32_t *right) {
    if (left) *left = g_last_left_count;
    if (right) *right = g_last_right_count;
}

void Sensor_MotorEncoder_GetAndClearAccumulatedCounts(int32_t *left, int32_t *right) {
    if (left) {
        *left = g_accum_left_count;
        g_accum_left_count = 0;
    }
    if (right) {
        *right = g_accum_right_count;
        g_accum_right_count = 0;
    }
}
