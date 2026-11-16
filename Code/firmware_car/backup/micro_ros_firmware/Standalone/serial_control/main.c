/* UART-DMA drive adapted from leonas/firmware_serial. */
#include "main.h"
#include "gpio.h"
#include "tim.h"
#include "adc.h"
#include "dma.h"
#include "usart.h"
#include "i2c.h"
#include "cmsis_os2.h"
#include "protocol.h"
#include "drive.h"
#include "../drive_5cm/encoder_selection.h"
#include "project/actuator/motor.h"
#include "project/kinematics.h"
#include "project/sensor/imu.h"
#include "project/sensor/motor_encoder.h"
#include "project/sensor/battery.h"
#include <math.h>
#include <stdio.h>

#define SERIAL_DMA_SIZE 2048u
static uint8_t g_serial_dma_rx[SERIAL_DMA_SIZE];
static size_t g_serial_dma_head;
volatile uint32_t g_serial_ready, g_serial_sequence, g_serial_mode, g_serial_fault;
volatile float g_serial_left_target, g_serial_right_target, g_serial_yaw;
volatile uint32_t g_serial_left_encoder_port, g_serial_imu_ready;
static TIM_HandleTypeDef g_port1_encoder;

static void InitPort1Encoder(void) {
    /* Connector 1 encoder: PA0/PA1 = TIM5 CH1/CH2. UART4 is unused here. */
    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_TIM5_CLK_ENABLE();
    GPIO_InitTypeDef gpio = {0};
    gpio.Pin = GPIO_PIN_0 | GPIO_PIN_1;
    gpio.Mode = GPIO_MODE_AF_PP;
    gpio.Pull = GPIO_PULLUP;
    gpio.Speed = GPIO_SPEED_FREQ_LOW;
    gpio.Alternate = GPIO_AF2_TIM5;
    HAL_GPIO_Init(GPIOA, &gpio);
    g_port1_encoder.Instance = TIM5;
    g_port1_encoder.Init.Prescaler = 0;
    g_port1_encoder.Init.CounterMode = TIM_COUNTERMODE_UP;
    g_port1_encoder.Init.Period = UINT16_MAX;
    g_port1_encoder.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
    TIM_Encoder_InitTypeDef encoder = {0};
    encoder.EncoderMode = TIM_ENCODERMODE_TI12;
    encoder.IC1Polarity = TIM_ICPOLARITY_RISING;
    encoder.IC1Selection = TIM_ICSELECTION_DIRECTTI;
    encoder.IC1Prescaler = TIM_ICPSC_DIV1;
    encoder.IC1Filter = 4;
    encoder.IC2Polarity = TIM_ICPOLARITY_RISING;
    encoder.IC2Selection = TIM_ICSELECTION_DIRECTTI;
    encoder.IC2Prescaler = TIM_ICPSC_DIV1;
    encoder.IC2Filter = 4;
    if (HAL_TIM_Encoder_Init(&g_port1_encoder, &encoder) != HAL_OK) Error_Handler();
    __HAL_TIM_SET_COUNTER(&g_port1_encoder, UINT16_MAX / 2);
    if (HAL_TIM_Encoder_Start(&g_port1_encoder, TIM_CHANNEL_ALL) != HAL_OK) Error_Handler();
}

static int32_t ReadEncoderCounts(TIM_HandleTypeDef *timer) {
    const int32_t raw = (int32_t)__HAL_TIM_GET_COUNTER(timer);
    __HAL_TIM_SET_COUNTER(timer, UINT16_MAX / 2);
    return raw - UINT16_MAX / 2;
}


static void SerialWatchdogStart(void) {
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

static void SerialReceiveCommands(SerialDriveParser *parser, uint32_t now) {
    if (huart1.ErrorCode != HAL_UART_ERROR_NONE) Error_Handler();
    /* NDTR can transiently be zero at wrap: normalize tail to [0, SIZE). */
    const size_t tail = (SERIAL_DMA_SIZE - __HAL_DMA_GET_COUNTER(huart1.hdmarx)) % SERIAL_DMA_SIZE;
    __DMB();
    while (g_serial_dma_head != tail) {
        SerialDriveParser_Feed(parser, g_serial_dma_rx[g_serial_dma_head], now);
        g_serial_dma_head = (g_serial_dma_head + 1) % SERIAL_DMA_SIZE;
    }
}

static void SerialSendTelemetry(const SerialDriveCommand *command,
    const SerialDriveOutput *out, double vl, double vr, double yaw, uint32_t now) {
    char text[300];
    const int length = snprintf(text, sizeof(text),
        "$STATE,BING_SERIAL,1,%lu,%lu,%lu,%.3f,%.3f,%u,%lu,%u\r\n"
        "$TEL,%.3f,%.3f,%.2f,%.2f\r\n$IMU,%.2f,%.2f\r\n",
        (unsigned long)command->sequence, (unsigned long)out->mode,
        (unsigned long)out->fault, out->left, out->right,
        (unsigned)g_serial_imu_ready, (unsigned long)now,
        (unsigned)g_serial_left_encoder_port, vl, vr, yaw,
        Sensor_Battery_GetPrevVoltage(), (vl + vr) * 500, yaw);
    if (length <= 0 || length >= (int)sizeof(text) ||
        HAL_UART_Transmit(&huart1, (uint8_t *)text, (uint16_t)length, 10) != HAL_OK)
        Error_Handler();
}

static void SerialDriveTask(void *argument) {
    (void)argument;
    Actuator_Motor_Init();
    Actuator_Motor_SetLeftPwmPercent(0);
    Actuator_Motor_SetRightPwmPercent(0);
    Sensor_Imu_Init();
    Sensor_Imu_CalibrateGyro();
    g_serial_imu_ready = Sensor_Imu_IsReady();
    Sensor_MotorEncoder_Init();
    InitPort1Encoder();
    Sensor_Battery_GetVoltage(5);
    SerialDriveParser parser;
    SerialDriveParser_Init(&parser);
    SerialDrive drive;
    SerialDrive_Init(&drive);
    Drive5cmEncoderSelection left_encoder = {0};
    /* Start receiving only after calibration; old startup bytes cannot drive. */
    __HAL_UART_CLEAR_OREFLAG(&huart1);
    if (HAL_UART_Receive_DMA(&huart1, g_serial_dma_rx, SERIAL_DMA_SIZE) != HAL_OK)
        Error_Handler();
    uint32_t previous = HAL_GetTick();
    uint32_t previous_tx = previous;
    uint32_t previous_battery = previous;
    SerialWatchdogStart();
    g_serial_ready = 1;
    while (1) {
        osDelay(20);
        const uint32_t now = HAL_GetTick();
        const uint32_t dt = now - previous;
        previous = now;
        SerialReceiveCommands(&parser, now);
        const SerialDriveCommand command = SerialDriveParser_Get(&parser, now);
        const int32_t left_counts = Drive5cm_SelectLeftEncoder(&left_encoder,
            ReadEncoderCounts(&g_port1_encoder), ReadEncoderCounts(&htim4));
        g_serial_left_encoder_port = left_encoder.port;
        const double circumference = 2 * M_PI * Kine_WHEEL_RADIUS;
        double vl = dt ? left_counts * circumference * 1000 / Sensor_MotorEncoder_CPR / dt : 0;
        double vr = dt ? Sensor_MotorEncoder_GetRightRevCount() * circumference * 1000 / dt : 0;
        const double max_speed = Kine_AngularVelToLinearVel(Actuator_Motor_MAX_ANGULAR_VEL);
        if (!isfinite(vl) || fabs(vl) > max_speed) vl = 0;
        if (!isfinite(vr) || fabs(vr) > max_speed) vr = 0;
        const bool imu_ok = Sensor_Imu_IsReady();
        const double gz = imu_ok ? Sensor_Imu_GetGyroZ() : 0;
        const SerialDriveOutput out = SerialDrive_Step(&drive, command.linear,
            command.angular, gz, imu_ok, dt, now, command.fault);
        Actuator_Motor_SetLeftAngularVel(Kine_LinearVelToAngularVel(out.left));
        Actuator_Motor_SetRightAngularVel(Kine_LinearVelToAngularVel(out.right));
        g_serial_sequence = command.sequence;
        g_serial_mode = out.mode;
        g_serial_fault = out.fault;
        g_serial_left_target = (float)out.left;
        g_serial_right_target = (float)out.right;
        g_serial_yaw = (float)drive.yaw;
        if ((uint32_t)(now - previous_battery) >= 1000) {
            Sensor_Battery_GetVoltage(5);
            previous_battery = now;
        }
        if ((uint32_t)(now - previous_tx) >= 50) {
            SerialSendTelemetry(&command, &out, vl, vr, drive.yaw * 180 / M_PI, now);
            previous_tx += 50; /* 40/60 ms intervals average 20 Hz on a 20 ms loop. */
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
    /* USART1 matches donor UART; UART4 stays free for connector 1 encoder. */
    MX_USART1_UART_Init();
    osKernelInitialize();
    const osThreadAttr_t attributes = {
        .name = "SerialDrive", .stack_size = 6144, .priority = osPriorityNormal
    };
    if (!osThreadNew(SerialDriveTask, NULL, &attributes)) Error_Handler();
    osKernelStart();
    Error_Handler();
}
