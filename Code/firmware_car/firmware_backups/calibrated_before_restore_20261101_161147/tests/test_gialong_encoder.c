#include "project/sensor/motor_encoder.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
TIM_HandleTypeDef htim4, htim8;
TIM_TypeDef test_tim5;
GPIO_TypeDef test_gpioa, test_gpiob, test_gpioc;
static TIM_HandleTypeDef *port1;
static uint32_t tick=100;
uint32_t osKernelGetTickCount(void) { return tick; }
void Error_Handler(void) { assert(!"HAL encoder error"); }
int HAL_TIM_Encoder_Init(TIM_HandleTypeDef *h, TIM_Encoder_InitTypeDef *c) {
    assert(c->EncoderMode==TIM_ENCODERMODE_TI12);
    assert(c->IC1Filter==4 && c->IC2Filter==4);
    assert(h->Init.Period==UINT16_MAX);
    return HAL_OK;
}
int HAL_TIM_Encoder_Start(TIM_HandleTypeDef *h, uint32_t channels) {
    assert(channels==TIM_CHANNEL_ALL);
    if (h->Instance==TIM5) port1=h;
    return HAL_OK;
}
void HAL_GPIO_Init(GPIO_TypeDef *p, GPIO_InitTypeDef *g) {
    assert(g->Pull==GPIO_PULLUP);
    p->IDR |= g->Pin;
    if (g->Mode==GPIO_MODE_IT_RISING_FALLING) {
        assert(p==GPIOA && g->Pin==192); return;
    }
    assert(g->Mode==GPIO_MODE_AF_PP);
    if (p==GPIOA) assert(g->Pin==3 && g->Alternate==GPIO_AF2_TIM5);
    else if (p==GPIOB) assert(g->Pin==192 && g->Alternate==GPIO_AF2_TIM4);
    else { assert(p==GPIOC); assert(g->Pin==192 && g->Alternate==GPIO_AF3_TIM8); }
}
void HAL_GPIO_EXTI_IRQHandler(uint16_t p) { HAL_GPIO_EXTI_Callback(p); }
void HAL_NVIC_DisableIRQ(int irq) { assert(irq==EXTI9_5_IRQn); }
void HAL_NVIC_SetPriority(int irq,int priority,int sub) {
    assert(irq==EXTI9_5_IRQn && priority==5 && sub==0);
}
void HAL_NVIC_EnableIRQ(int irq) { assert(irq==EXTI9_5_IRQn); }
static void edge(unsigned phase) {
    test_gpioa.IDR = (test_gpioa.IDR & ~192u) | (phase << 6);
    HAL_GPIO_EXTI_Callback(GPIO_PIN_6);
}
static double speed(int32_t counts) {
    return counts*2.0*M_PI/900.0/.020*(146.0/332.31);
}
int main(void) {
    Sensor_MotorEncoder_Init();
    port1->counter=28; htim8.counter=28; tick+=20;
    const double left_mm_s = Sensor_MotorEncoder_GetLeftAngularVel()*.034*1000;
    const double right_mm_s = Sensor_MotorEncoder_GetRightAngularVel()*.034*1000;
    /* The same 28 edges/20 ms used to report 332.31 mm/s. */
    assert(fabs(left_mm_s-146.0)<0.001);
    assert(fabs(right_mm_s-146.0)<0.001);
    Sensor_MotorEncoder_Init();
    assert(port1 && port1->counter==0);
    port1->counter=4; htim8.counter=6; tick+=20;
    assert(fabs(Sensor_MotorEncoder_GetLeftAngularVel()-speed(4))<1e-12);
    assert(fabs(Sensor_MotorEncoder_GetRightAngularVel()-speed(6))<1e-12);
    assert(Sensor_MotorEncoder_GetLeftPort()==1);
    assert(Sensor_MotorEncoder_GetSeenMask()==3);
    assert(port1->counter==4); /* Read must not reset/loss pulses. */
    port1->counter=65532; htim8.counter=65532; tick+=20;
    assert(fabs(Sensor_MotorEncoder_GetLeftAngularVel()-speed(-8))<1e-12);
    assert(fabs(Sensor_MotorEncoder_GetRightAngularVel()-speed(-10))<1e-12);
    int32_t l,r; Sensor_MotorEncoder_GetLastCounts(&l,&r); assert(l==-8 && r==-10);
    Sensor_MotorEncoder_Init(); htim4.counter=5; tick+=20;
    assert(fabs(Sensor_MotorEncoder_GetLeftAngularVel()-speed(5))<1e-12);
    assert(Sensor_MotorEncoder_GetLeftPort()==3);
    assert(Sensor_MotorEncoder_GetRightAngularVel()==0);
    assert(Sensor_MotorEncoder_GetSeenMask()==1);
    Sensor_MotorEncoder_Init(); htim8.counter=7; tick+=20;
    assert(Sensor_MotorEncoder_GetLeftAngularVel()==0);
    assert(Sensor_MotorEncoder_GetRightAngularVel()>0);
    assert(Sensor_MotorEncoder_GetLeftPort()==0 && Sensor_MotorEncoder_GetSeenMask()==2);
    Sensor_MotorEncoder_Init(); port1->counter=4;
    assert(Sensor_MotorEncoder_GetLeftAngularVel()==0); /* Same tick preserves counts. */
    tick+=20; assert(fabs(Sensor_MotorEncoder_GetLeftAngularVel()-speed(4))<1e-12);
    tick=UINT32_MAX-10; Sensor_MotorEncoder_Init(); port1->counter=4; tick=9;
    assert(fabs(Sensor_MotorEncoder_GetLeftAngularVel()-speed(4))<1e-12);
    Sensor_MotorEncoder_Init();
    edge(1); edge(0); edge(2); edge(3); tick+=20;
    assert(fabs(Sensor_MotorEncoder_GetLeftAngularVel()-speed(4))<1e-12);
    assert(Sensor_MotorEncoder_GetLeftPort()==2 && Sensor_MotorEncoder_GetSeenMask()==1);
    edge(2); edge(0); edge(1); edge(3); tick+=20;
    assert(fabs(Sensor_MotorEncoder_GetLeftAngularVel()-speed(-4))<1e-12);
    edge(0); edge(3); tick+=20; /* Invalid simultaneous transitions are rejected. */
    assert(Sensor_MotorEncoder_GetLeftAngularVel()==0);
    puts("encoder: GPIO quadrature + both timer ports, signs, no pulse loss and wrap passed");
}
