/* Terminal commands over the existing ST-Link SWD connection. Boot stopped. */
#include "main.h"
#include "gpio.h"
#include "tim.h"
#include "i2c.h"
#include "cmsis_os2.h"
#include "control.h"
#include "project/actuator/motor.h"
#include "project/kinematics.h"
#include "project/sensor/imu.h"

/* ABI: input_word packs a 24-bit sequence and 8-bit command in one SWD write. */
typedef struct {
    uint32_t magic, input_word, reserved, ready, accepted_sequence, active_command;
    uint32_t fault;
    int32_t left_mmps, right_mmps;
    uint32_t uptime_ms;
} TerminalMailbox;
volatile TerminalMailbox g_terminal_mailbox = {.magic = TERMINAL_MAGIC};
_Static_assert(sizeof(TerminalMailbox) == 40, "Mailbox layout changed");

static void TerminalWatchdogStart(void) {
    /* Independent ~1 s watchdog: a hung task/fault resets into motor-off boot. */
    IWDG->KR = 0xcccc;
    IWDG->KR = 0x5555;
    IWDG->PR = 4; /* LSI / 64 */
    IWDG->RLR = 499;
    const uint32_t start = HAL_GetTick();
    while (IWDG->SR) {
        if (HAL_GetTick() - start > 100) Error_Handler();
    }
    IWDG->KR = 0xaaaa;
}

static void TerminalDriveTask(void *argument) {
    (void)argument;
    Actuator_Motor_Init();
    Actuator_Motor_SetLeftPwmPercent(0);
    Actuator_Motor_SetRightPwmPercent(0);
    Sensor_Imu_Init();
    Sensor_Imu_CalibrateGyro();
    TerminalControl state;
    TerminalControl_Init(&state);
    /* Ignore any commands received during startup/calibration. */
    state.sequence = g_terminal_mailbox.input_word >> 8;
    uint32_t previous = HAL_GetTick();
    TerminalWatchdogStart();
    g_terminal_mailbox.ready = 1;
    while (1) {
        osDelay(10);
        const uint32_t input = g_terminal_mailbox.input_word;
        const uint32_t sequence = input >> 8;
        const uint32_t command = input & 0xff;
        const double gyro_z = Sensor_Imu_IsReady() ? Sensor_Imu_GetGyroZ() : 0;
        const uint32_t now = HAL_GetTick();
        const TerminalOutput out = TerminalControl_Step(
            &state, now, sequence, command, gyro_z, now - previous);
        previous = now;
        Actuator_Motor_SetLeftAngularVel(Kine_LinearVelToAngularVel(out.left_mps));
        Actuator_Motor_SetRightAngularVel(Kine_LinearVelToAngularVel(out.right_mps));
        g_terminal_mailbox.accepted_sequence = state.sequence;
        g_terminal_mailbox.active_command = out.command;
        g_terminal_mailbox.fault = out.fault;
        g_terminal_mailbox.left_mmps = (int32_t)(out.left_mps * 1000);
        g_terminal_mailbox.right_mmps = (int32_t)(out.right_mps * 1000);
        g_terminal_mailbox.uptime_ms = now;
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
    MX_TIM2_Init();
    MX_TIM3_Init();
    MX_TIM9_Init();
    MX_I2C1_Init();
    osKernelInitialize();
    const osThreadAttr_t attributes = {
        .name = "TerminalDrive", .stack_size = 4096, .priority = osPriorityNormal
    };
    if (!osThreadNew(TerminalDriveTask, NULL, &attributes)) Error_Handler();
    osKernelStart();
    Error_Handler();
}
