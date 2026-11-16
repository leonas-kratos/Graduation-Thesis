/* Standalone one-shot 50 mm forward drive. No ROS agent or cmd_vel required. */
#include "main.h"
#include "adc.h"
#include "gpio.h"
#include "i2c.h"
#include "tim.h"
#include "cmsis_os2.h"
#include "controller.h"
#include "encoder_selection.h"
#include "project/actuator/motor.h"
#include "project/kinematics.h"
#include "project/sensor/imu.h"
#include "project/sensor/motor_encoder.h"

/* Readable over SWD without resetting and repeating the run. 0 = preparing. */
volatile uint32_t g_drive5cm_result = 0;
volatile uint32_t g_drive5cm_elapsed_ms = 0;
volatile float g_drive5cm_left_m = 0;
volatile float g_drive5cm_right_m = 0;
volatile float g_drive5cm_yaw_rad = 0;
volatile uint32_t g_drive5cm_imu_ready = 0;
volatile uint32_t g_drive5cm_left_encoder_port = 0;
volatile uint32_t g_drive5cm_left_estimated = 0;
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

static void BrakeBothWheels(void) {
    /* DRV8871 IN1=IN2=HIGH: low-side brake, not reverse drive. */
    const uint32_t left = __HAL_TIM_GET_AUTORELOAD(&htim3) + 1;
    const uint32_t right = __HAL_TIM_GET_AUTORELOAD(&htim2) + 1;
    const uint32_t port1 = __HAL_TIM_GET_AUTORELOAD(&htim9) + 1;
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_3, left);
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_4, left);
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_3, right);
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_4, right);
    __HAL_TIM_SET_COMPARE(&htim9, TIM_CHANNEL_1, port1);
    __HAL_TIM_SET_COMPARE(&htim9, TIM_CHANNEL_2, port1);
}

static void DriveTask(void *argument) {
    (void)argument;
    Actuator_Motor_Init();
    Actuator_Motor_SetLeftPwmPercent(0);
    Actuator_Motor_SetRightPwmPercent(0);
    Sensor_Imu_Init();
    Sensor_Imu_CalibrateGyro();
    g_drive5cm_imu_ready = Sensor_Imu_IsReady();

    /* Leave time to put the robot on the floor after programming/reset. */
    osDelay(3000);
    Sensor_MotorEncoder_Init();
    InitPort1Encoder();
    Drive5cmEncoderSelection left_encoder = {0};
    Drive5cmController state;
    Drive5cm_Init(&state);
    const double circumference = 2.0 * M_PI * Kine_WHEEL_RADIUS;
    uint32_t previous_tick = osKernelGetTickCount();
    g_drive5cm_result = DRIVE5CM_RUNNING;
    Actuator_Motor_SetLeftAngularVel(Kine_LinearVelToAngularVel(0.12));
    Actuator_Motor_SetRightAngularVel(Kine_LinearVelToAngularVel(0.12));

    while (state.result == DRIVE5CM_RUNNING) {
        osDelay(5);
        (void)Drive5cm_SelectLeftEncoder(
            &left_encoder, ReadEncoderCounts(&g_port1_encoder), ReadEncoderCounts(&htim4)
        );
        g_drive5cm_left_encoder_port = left_encoder.port;
        const double right_delta = Sensor_MotorEncoder_GetRightRevCount() * circumference;
        const double gz = Sensor_Imu_IsReady() ? Sensor_Imu_GetGyroZ() : 0;
        const uint32_t now = osKernelGetTickCount();
        const uint32_t dt_ms = now - previous_tick;
        const double next_yaw = state.yaw_rad + gz * (double)dt_ms / 1000.0;
        g_drive5cm_left_estimated = left_encoder.port == 0 && g_drive5cm_imu_ready;
        const double left_distance = left_encoder.port != 0 || g_drive5cm_imu_ready ?
            Drive5cm_LeftDistance(&left_encoder, circumference / Sensor_MotorEncoder_CPR,
                                 state.right_m + right_delta, next_yaw, Kine_WHEEL_BASE) :
            state.left_m;
        const Drive5cmOutput output = Drive5cm_Step(
            &state, left_distance - state.left_m, right_delta, gz, dt_ms
        );
        previous_tick = now;
        g_drive5cm_elapsed_ms = state.elapsed_ms;
        g_drive5cm_left_m = (float)state.left_m;
        g_drive5cm_right_m = (float)state.right_m;
        g_drive5cm_yaw_rad = (float)state.yaw_rad;
        if (state.result != DRIVE5CM_RUNNING) break;
        Actuator_Motor_SetLeftAngularVel(Kine_LinearVelToAngularVel(output.left_mps));
        Actuator_Motor_SetRightAngularVel(Kine_LinearVelToAngularVel(output.right_mps));
    }

    BrakeBothWheels();
    osDelay(150);
    (void)Drive5cm_SelectLeftEncoder(
        &left_encoder, ReadEncoderCounts(&g_port1_encoder), ReadEncoderCounts(&htim4)
    );
    g_drive5cm_right_m += (float)(Sensor_MotorEncoder_GetRightRevCount() * circumference);
    if (left_encoder.port != 0 || g_drive5cm_imu_ready) {
        g_drive5cm_left_m = (float)Drive5cm_LeftDistance(
            &left_encoder, circumference / Sensor_MotorEncoder_CPR,
            g_drive5cm_right_m, state.yaw_rad, Kine_WHEEL_BASE
        );
    }
    g_drive5cm_left_estimated = left_encoder.port == 0 && g_drive5cm_imu_ready;
    Actuator_Motor_SetLeftPwmPercent(0);
    Actuator_Motor_SetRightPwmPercent(0);
    g_drive5cm_result = state.result;
    g_drive5cm_left_encoder_port = left_encoder.port;
    HAL_GPIO_WritePin(GPIOC, state.result == DRIVE5CM_DONE ? GPIO_PIN_5 : GPIO_PIN_1,
                      GPIO_PIN_RESET);
    /* Never retry automatically. A reset starts one new run. */
    osThreadExit();
}

static void ConfigureClock(void) {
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
    if (HAL_RCC_OscConfig(&osc) != HAL_OK || HAL_PWREx_EnableOverDrive() != HAL_OK) {
        Error_Handler();
    }
    clock.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK |
                      RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    clock.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clock.AHBCLKDivider = RCC_SYSCLK_DIV1;
    clock.APB1CLKDivider = RCC_HCLK_DIV4;
    clock.APB2CLKDivider = RCC_HCLK_DIV2;
    if (HAL_RCC_ClockConfig(&clock, FLASH_LATENCY_5) != HAL_OK) Error_Handler();
}

/* USB middleware retains this callback even in the standalone link. */
void SystemClock_Config(void) {
    ConfigureClock();
}

void configureTimerForRunTimeStats(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= 1;
    DWT->CYCCNT = 0;
}

unsigned long getRunTimeCounterValue(void) {
    return DWT->CYCCNT;
}

void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *timer) {
    if (timer->Instance == TIM14) HAL_IncTick();
}

void Error_Handler(void) {
    /* Cut all driven channels even if a startup/runtime error occurs. */
    if (htim2.Instance) { htim2.Instance->CCR3 = 0; htim2.Instance->CCR4 = 0; }
    if (htim3.Instance) { htim3.Instance->CCR3 = 0; htim3.Instance->CCR4 = 0; }
    if (htim9.Instance) { htim9.Instance->CCR1 = 0; htim9.Instance->CCR2 = 0; }
    __disable_irq();
    while (1) {}
}

int main(void) {
    HAL_Init();
    ConfigureClock();
    MX_GPIO_Init();
    MX_TIM2_Init();
    MX_TIM3_Init();
    MX_TIM4_Init();
    MX_TIM8_Init();
    MX_TIM9_Init();
    MX_ADC1_Init();
    MX_I2C1_Init();
    osKernelInitialize();
    const osThreadAttr_t attributes = {
        .name = "Drive5cm", .stack_size = 4096, .priority = osPriorityNormal
    };
    if (!osThreadNew(DriveTask, NULL, &attributes)) Error_Handler();
    osKernelStart();
    Error_Handler();
}
