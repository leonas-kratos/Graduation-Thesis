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
void Actuator_Motor_SetLeftAngularVel(double v) { left_velocity=v; }
void Actuator_Motor_SetRightAngularVel(double v) { right_velocity=v; }
void Actuator_Motor_SetLeftPwmPercent(double v) { left_percent=v; }
void Actuator_Motor_SetRightPwmPercent(double v) { right_percent=v; }
static void check(double linear, double angular, double raw_left, double raw_right) {
    tick += 20;
    GialongControl_SetCommand(linear, angular, tick);
    GialongControl_Step(.02);
    assert(fabs(left_velocity*.034-raw_left)<1e-12);
    assert(fabs(right_velocity*.034-raw_right)<1e-12);
    assert(fabs(g_gialong_left_target+raw_left)<1e-12);
    assert(fabs(g_gialong_right_target+raw_right)<1e-12);
}
int main(void) {
    tick=100;
    check(.12,0,-.36,-.36); /* Up: opposite motor polarity, triple speed. */
    check(-.12,0,.36,.36); /* Down. */
    check(0,1.2,.60,-.60); /* Left: triple the original .20 floor. */
    check(0,-1.2,-.60,.60); /* Right. */
    check(0,3,.7875,-.7875); /* Rotation above the floor is also tripled. */
    check(.2,.5,-.46875,-.73125); /* Curved drive passes through the same output. */
    GialongControl_SetCommand(0,0,tick);
    GialongControl_Step(.02);
    assert(left_percent==0 && right_percent==0);
    assert(g_gialong_left_target==0 && g_gialong_right_target==0);
    check(.12,0,-.36,-.36);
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
    puts("gialong motor output: all four directions reversed, wheel speeds tripled, STOP/TTL/limits passed");
}
