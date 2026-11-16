#include "control.h"
#include "motor_observer.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

/* Only the hardware/sensor boundary is substituted; run the real controller. */
#undef Actuator_Motor_SetLeftAngularVel
#undef Actuator_Motor_SetRightAngularVel
#undef Actuator_Motor_SetLeftPwmPercent
#undef Actuator_Motor_SetRightPwmPercent
static uint32_t tick;
static double left_velocity, right_velocity, left_percent, right_percent;
uint32_t osKernelGetTickCount(void) { return tick; }
bool Sensor_Imu_IsReady(void) { return true; }
double Sensor_Imu_GetGyroZ(void) { return 0; }
double Sensor_MotorEncoder_GetLeftAngularVel(void) { return 0; }
double Sensor_MotorEncoder_GetRightAngularVel(void) { return 0; }
uint32_t Sensor_MotorEncoder_GetSeenMask(void) { return 3; }
void Actuator_Motor_SetLeftAngularVel(double v) { left_velocity=v; }
void Actuator_Motor_SetRightAngularVel(double v) { right_velocity=v; }
double Actuator_Motor_LeftAngularVelToPwmPercent(double v) {
    left_velocity=v;
    return v==0 ? 0 : copysign(60.0,v);
}
double Actuator_Motor_RightAngularVelToPwmPercent(double v) {
    right_velocity=v;
    return v==0 ? 0 : copysign(60.0,v);
}
void Actuator_Motor_SetLeftPwmPercent(double v) { left_percent=v; }
void Actuator_Motor_SetRightPwmPercent(double v) { right_percent=v; }
static void check(double linear, double angular, double raw_left, double raw_right) {
    tick += 20;
    GialongControl_SetCommand(linear, angular, tick);
    GialongControl_Step(.02);
    assert(fabs(left_velocity*.034+raw_left)<1e-12);
    assert(fabs(right_velocity*.034+raw_right)<1e-12);
    assert(fabs(g_gialong_left_target-raw_left)<1e-12);
    assert(fabs(g_gialong_right_target-raw_right)<1e-12);
}
int main(void) {
    /* Run the actual PWM path before direction/speed checks below. */
    tick=20;
    GialongMotor_SetLeftPwmPercent(0);
    GialongMotor_SetRightPwmPercent(0);
    tick+=20;
    GialongMotor_SetRotationPwmPercent(-68,68,-.0356,.0356);
    assert(left_percent>0 && left_percent<=5.0);
    assert(right_percent<0 && right_percent>=-5.0);
    for (int i=0;i<15;i++) {
        const double before=left_percent;
        tick+=20;
        GialongMotor_SetRotationPwmPercent(-68,68,-.0356,.0356);
        assert(left_percent>=before && left_percent-before<=5.0+1e-12);
    }
    assert(left_percent==68 && right_percent==-68);
    tick+=20;
    GialongMotor_SetRotationPwmPercent(68,-68,.0356,-.0356);
    assert(left_percent==0 && right_percent==0); /* Coast before reversing. */
    for (int i=0;i<3;i++) {
        tick+=20;
        GialongMotor_SetRotationPwmPercent(68,-68,.0356,-.0356);
        assert(left_percent==0 && right_percent==0);
    }
    tick+=20;
    GialongMotor_SetRotationPwmPercent(68,-68,.0356,-.0356);
    assert(left_percent<0 && left_percent>=-5 && right_percent>0 && right_percent<=5);
    const double same_tick=left_percent;
    GialongMotor_SetRotationPwmPercent(68,-68,.0356,-.0356);
    assert(left_percent==same_tick);
    GialongMotor_SetLeftPwmPercent(0);
    GialongMotor_SetRightPwmPercent(0);
    assert(left_percent==0 && right_percent==0); /* STOP never ramps. */
    tick+=100; /* Same hardware direction starts from zero after stop. */
    GialongMotor_SetRotationPwmPercent(68,-68,.0356,-.0356);
    assert(fabs(left_percent)<=12.5 && fabs(right_percent)<=12.5); /* Long gaps capped at 50 ms. */
    GialongMotor_SetLeftPwmPercent(0); GialongMotor_SetRightPwmPercent(0);
    tick+=100;
    check(.36,0,.36,.36); /* Up: logical forward uses the calibrated reverse pins. */
    check(-.36,0,-.36,-.36); /* Down. */
    const double turn=15.0*2.0*M_PI/60.0*.034;
    tick+=20;
    GialongControl_SetCommand(0,1.2,tick); GialongControl_Step(.02);
    for(int i=0;i<20;i++) { tick+=20; GialongControl_SetCommand(0,1.2,tick); GialongControl_Step(.02); }
    assert(left_percent>0 && right_percent<0 && left_percent<=68);
    assert(fabs(g_gialong_left_target+turn)<1e-12);
    assert(fabs(g_gialong_right_target-turn)<1e-12);
    tick+=20;
    GialongControl_SetCommand(0,-3,tick); GialongControl_Step(.02);
    for(int i=0;i<20;i++) { tick+=20; GialongControl_SetCommand(0,-3,tick); GialongControl_Step(.02); }
    assert(left_percent<0 && right_percent>0 && right_percent<=68);
    assert(fabs(g_gialong_left_target-turn)<1e-12);
    assert(fabs(g_gialong_right_target+turn)<1e-12);
    check(.2,.5,.15625,.24375); /* Curved drive also preserves wheel speed. */
    GialongControl_SetCommand(0,0,tick);
    GialongControl_Step(.02);
    assert(left_percent==0 && right_percent==0);
    assert(g_gialong_left_target==0 && g_gialong_right_target==0);
    check(.12,0,.12,.12);
    tick+=501;
    GialongControl_Step(.02);
    assert(left_percent==0 && right_percent==0);
    assert(g_gialong_left_target==0 && g_gialong_right_target==0);
    GialongMotor_SetLeftAngularVel(100);
    GialongMotor_SetRightAngularVel(-100);
    assert(fabs(left_velocity+27.750735106709838)<1e-12);
    assert(fabs(right_velocity-27.750735106709838)<1e-12);
    assert(fabs(g_gialong_left_target-.9435249936281345)<1e-12);
    assert(fabs(g_gialong_right_target+.9435249936281345)<1e-12);
    puts("gialong motor output: directions aligned, wheel speeds preserved, STOP/TTL/limits passed");
}
