#ifndef ENCODER_TEST_TIM_H
#define ENCODER_TEST_TIM_H
#include <stdint.h>
typedef struct { uint32_t marker; } TIM_TypeDef;
typedef struct { uint32_t IDR; } GPIO_TypeDef;
typedef struct {
    uint32_t Prescaler, CounterMode, Period, ClockDivision, AutoReloadPreload;
} TIM_Base_InitTypeDef;
typedef struct {
    TIM_TypeDef *Instance;
    TIM_Base_InitTypeDef Init;
    uint32_t counter;
} TIM_HandleTypeDef;
typedef struct {
    uint32_t EncoderMode, IC1Polarity, IC2Polarity, IC1Selection, IC2Selection;
    uint32_t IC1Prescaler, IC2Prescaler, IC1Filter, IC2Filter;
} TIM_Encoder_InitTypeDef;
typedef struct { uint32_t Pin, Mode, Pull, Speed, Alternate; } GPIO_InitTypeDef;
extern TIM_HandleTypeDef htim4, htim8;
extern TIM_TypeDef test_tim5;
extern GPIO_TypeDef test_gpioa, test_gpiob, test_gpioc;
#define TIM5 (&test_tim5)
#define GPIOA (&test_gpioa)
#define GPIOB (&test_gpiob)
#define GPIOC (&test_gpioc)
#define TIM_COUNTERMODE_UP 0
#define TIM_CLOCKDIVISION_DIV1 0
#define TIM_AUTORELOAD_PRELOAD_DISABLE 0
#define TIM_ENCODERMODE_TI12 3
#define TIM_ICPOLARITY_RISING 0
#define TIM_ICSELECTION_DIRECTTI 1
#define TIM_ICPSC_DIV1 0
#define TIM_CHANNEL_ALL 0xffff
#define GPIO_PIN_0 1
#define GPIO_PIN_1 2
#define GPIO_PIN_6 64
#define GPIO_PIN_7 128
#define GPIO_MODE_AF_PP 2
#define GPIO_MODE_IT_RISING_FALLING 3
#define EXTI9_5_IRQn 23
#define GPIO_PULLUP 1
#define GPIO_SPEED_FREQ_LOW 0
#define GPIO_AF2_TIM5 2
#define GPIO_AF2_TIM4 2
#define GPIO_AF3_TIM8 3
#define HAL_OK 0
#define __HAL_RCC_GPIOA_CLK_ENABLE() ((void)0)
#define __HAL_RCC_GPIOB_CLK_ENABLE() ((void)0)
#define __HAL_RCC_GPIOC_CLK_ENABLE() ((void)0)
#define __HAL_RCC_TIM5_CLK_ENABLE() ((void)0)
#define __HAL_TIM_SET_COUNTER(h,v) ((h)->counter=(v))
#define __HAL_TIM_GET_COUNTER(h) ((h)->counter)
int HAL_TIM_Encoder_Init(TIM_HandleTypeDef *, TIM_Encoder_InitTypeDef *);
int HAL_TIM_Encoder_Start(TIM_HandleTypeDef *, uint32_t);
void HAL_GPIO_Init(GPIO_TypeDef *, GPIO_InitTypeDef *);
void HAL_GPIO_EXTI_IRQHandler(uint16_t);
void HAL_GPIO_EXTI_Callback(uint16_t);
void HAL_NVIC_DisableIRQ(int);
void HAL_NVIC_SetPriority(int, int, int);
void HAL_NVIC_EnableIRQ(int);
#define __HAL_GPIO_EXTI_CLEAR_IT(pin) ((void)(pin))
void Error_Handler(void);
#endif
