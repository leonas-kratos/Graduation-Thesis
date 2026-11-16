/* gialong control body and drivers; ROS receipt replaced by terminal UART. */
#include "main.h"
#include "gpio.h"
#include "tim.h"
#include "adc.h"
#include "dma.h"
#include "usart.h"
#include "i2c.h"
#include "cmsis_os2.h"
#include "control.h"
#include "motor_observer.h"
#include "../serial_control/protocol.h"
#include "project/sensor/imu.h"
#include "project/sensor/motor_encoder.h"
#include "project/sensor/battery.h"
#include <math.h>
#include <stdio.h>

#define RX_SIZE 2048u
static uint8_t g_uart_rx[RX_SIZE];
static size_t g_uart_head;
volatile uint32_t g_serial_ready, g_serial_sequence, g_serial_mode, g_serial_fault;
volatile float g_serial_left_target, g_serial_right_target, g_serial_yaw;
volatile uint32_t g_serial_encoder_mask, g_serial_imu_ready;

static void GialongWatchdogStart(void) {
    IWDG->KR = 0xcccc;
    IWDG->KR = 0x5555;
    IWDG->PR = 4;
    IWDG->RLR = 499;
    const uint32_t start = HAL_GetTick();
    while (IWDG->SR) {
        if (HAL_GetTick() - start > 100) Error_Handler();
    }
    IWDG->KR = 0xaaaa;
}

static void GialongReceiveCommands(SerialDriveParser *parser, uint32_t now) {
    if (huart1.ErrorCode != HAL_UART_ERROR_NONE) Error_Handler();
    const size_t tail = (RX_SIZE - __HAL_DMA_GET_COUNTER(huart1.hdmarx)) % RX_SIZE;
    __DMB();
    while (g_uart_head != tail) {
        SerialDriveParser_Feed(parser, g_uart_rx[g_uart_head], now);
        g_uart_head = (g_uart_head + 1) % RX_SIZE;
    }
}

static void GialongSendTelemetry(double vl, double vr, double yaw, uint32_t now) {
    int32_t left_counts, right_counts;
    Sensor_MotorEncoder_GetAndClearAccumulatedCounts(&left_counts, &right_counts);
    char text[300];
    const int length = snprintf(text, sizeof(text),
        "$STATE,BING_SERIAL,2,%lu,%lu,%lu,%.3f,%.3f,%u,%lu,%u\r\n"
        "$TEL,%.3f,%.3f,%.2f,%.2f\r\n$IMU,%.2f,%.2f\r\n"
        "$ENC,%ld,%ld,%u\r\n",
        (unsigned long)g_serial_sequence, (unsigned long)g_serial_mode,
        (unsigned long)g_serial_fault, g_gialong_left_target, g_gialong_right_target,
        (unsigned)g_serial_imu_ready, (unsigned long)now,
        (unsigned)g_serial_encoder_mask, vl, vr, yaw,
        Sensor_Battery_GetPrevVoltage(), (vl + vr) * 500, yaw,
        (long)left_counts, (long)right_counts,
        (unsigned)Sensor_MotorEncoder_GetLeftPort());
    if (length <= 0 || length >= (int)sizeof(text) ||
        HAL_UART_Transmit(&huart1, (uint8_t *)text, (uint16_t)length, 10) != HAL_OK)
        Error_Handler();
}

static void GialongDriveTask(void *argument) {
    (void)argument;
    Actuator_Motor_Init();
    Actuator_Motor_SetLeftPwmPercent(0);
    Actuator_Motor_SetRightPwmPercent(0);
    Sensor_Imu_Init();
    Sensor_Imu_CalibrateGyro();
    Sensor_MotorEncoder_Init();
    Sensor_Battery_GetVoltage(5);
    g_serial_imu_ready = Sensor_Imu_IsReady();
    SerialDriveParser parser;
    SerialDriveParser_Init(&parser);
    __HAL_UART_CLEAR_OREFLAG(&huart1);
    if (HAL_UART_Receive_DMA(&huart1, g_uart_rx, RX_SIZE) != HAL_OK) Error_Handler();
    uint32_t last_tick = osKernelGetTickCount();
    uint32_t last_tx = last_tick;
    uint32_t last_battery = last_tick;
    uint32_t accepted_sequence = 0;
    GialongWatchdogStart();
    g_serial_ready = 1;
    while (1) {
        osDelay(20);
        const uint32_t now = osKernelGetTickCount();
        double dt = (double)(now - last_tick) / 1000.0;
        if (dt <= 0.0 || dt > 0.1) dt = 0.025; /* Original gialong task policy. */
        last_tick = now;
        GialongReceiveCommands(&parser, now);
        /* Pass new UART commands to the original cache; let original TTL decide. */
        const SerialDriveCommand command = parser.command;
        if (command.received && command.sequence != accepted_sequence) {
            GialongControl_SetCommand(command.linear, command.angular, command.tick);
            accepted_sequence = command.sequence;
        }
        GialongControl_Step(dt);
        double vl = 0, vr = 0;
        GialongControl_GetMeasuredVel(&vl, &vr);
        g_serial_encoder_mask = Sensor_MotorEncoder_GetSeenMask();
        const bool timeout = (command.tick == 0 || (uint32_t)(now - command.tick) > 500);
        g_serial_mode = 0;
        if (!timeout && (fabs(command.linear) >= .01 || fabs(command.angular) >= .01)) {
            if (fabs(command.angular) < .01) g_serial_mode = command.linear > 0 ? 1 : 2;
            else if (fabs(command.linear) < .01) g_serial_mode = command.angular > 0 ? 3 : 4;
            else g_serial_mode = 5;
        }
        g_serial_sequence = accepted_sequence;
        g_serial_fault = timeout ? 1 : command.fault;
        g_serial_left_target = (float)g_gialong_left_target;
        g_serial_right_target = (float)g_gialong_right_target;
        g_serial_yaw = (float)GialongControl_GetYaw();
        if ((uint32_t)(now - last_battery) >= 1000) {
            Sensor_Battery_GetVoltage(5);
            last_battery = now;
        }
        if ((uint32_t)(now - last_tx) >= 50) {
            GialongSendTelemetry(vl, vr, GialongControl_GetYaw() * 180 / M_PI, now);
            last_tx += 50;
        }
        IWDG->KR = 0xaaaa;
    }
}

void SystemClock_Config(void) {
    RCC_OscInitTypeDef osc = {0};
    RCC_ClkInitTypeDef clock = {0};
    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);
    osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState = RCC_HSE_ON;
    osc.PLL.PLLState = RCC_PLL_ON;
    osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    osc.PLL.PLLM = 4;
    osc.PLL.PLLN = 180;
    osc.PLL.PLLP = RCC_PLLP_DIV2;
    osc.PLL.PLLQ = 2;
    osc.PLL.PLLR = 2;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK || HAL_PWREx_EnableOverDrive() != HAL_OK)
        Error_Handler();
    clock.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK |
                      RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    clock.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clock.AHBCLKDivider = RCC_SYSCLK_DIV1;
    clock.APB1CLKDivider = RCC_HCLK_DIV4;
    clock.APB2CLKDivider = RCC_HCLK_DIV2;
    if (HAL_RCC_ClockConfig(&clock, FLASH_LATENCY_5) != HAL_OK) Error_Handler();
}

void configureTimerForRunTimeStats(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= 1;
    DWT->CYCCNT = 0;
}
unsigned long getRunTimeCounterValue(void) { return DWT->CYCCNT; }
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *timer) {
    if (timer->Instance == TIM14) HAL_IncTick();
}
void Error_Handler(void) {
    if (htim2.Instance) { htim2.Instance->CCR3 = 0; htim2.Instance->CCR4 = 0; }
    if (htim3.Instance) { htim3.Instance->CCR3 = 0; htim3.Instance->CCR4 = 0; }
    if (htim9.Instance) { htim9.Instance->CCR1 = 0; htim9.Instance->CCR2 = 0; }
    __disable_irq();
    while (1) {}
}


int main(void) {
    HAL_Init();
    SystemClock_Config();
    MX_GPIO_Init();
    MX_DMA_Init();
    MX_TIM2_Init();
    MX_TIM3_Init();
    MX_TIM4_Init();
    MX_TIM8_Init();
    MX_TIM9_Init();
    MX_ADC1_Init();
    MX_I2C1_Init();
    MX_USART1_UART_Init();
    osKernelInitialize();
    const osThreadAttr_t attributes = {
        .name = "GialongDrive", .stack_size = 6144, .priority = osPriorityNormal
    };
    if (!osThreadNew(GialongDriveTask, NULL, &attributes)) Error_Handler();
    osKernelStart();
    Error_Handler();
}
