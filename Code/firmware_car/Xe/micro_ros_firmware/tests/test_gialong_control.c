#include "control.h"
#include "project/kinematics.h"
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
static uint32_t tick;
static double gyro, wl, wr, left, right;
static double turn_left_pwm, turn_right_pwm;
static bool imu=true;
uint32_t osKernelGetTickCount(void) { return tick; }
bool Sensor_Imu_IsReady(void) { return imu; }
double Sensor_Imu_GetGyroZ(void) { return gyro; }
double Sensor_MotorEncoder_GetLeftAngularVel(void) { return wl; }
double Sensor_MotorEncoder_GetRightAngularVel(void) { return wr; }
uint32_t Sensor_MotorEncoder_GetSeenMask(void) { return 3; }
void GialongMotor_UpdateStraightFeedback(double l, double r, double dt, bool enabled) {
    (void)l; (void)r; (void)dt; (void)enabled;
}
void GialongMotor_SetLeftAngularVel(double v) { left=Kine_AngularVelToLinearVel(v); }
void GialongMotor_SetRightAngularVel(double v) { right=Kine_AngularVelToLinearVel(v); }
void GialongMotor_SetLeftPwmPercent(double v) { assert(v==0); left=0; }
void GialongMotor_SetRightPwmPercent(double v) { assert(v==0); right=0; }
void GialongMotor_SetRotationPwmPercent(double lp, double rp, double lv, double rv) {
    turn_left_pwm=lp; turn_right_pwm=rp; left=lv; right=rv;
}
static void step(double lv, double av) {
    GialongControl_SetCommand(lv,av,tick);
    GialongControl_Step(.02);
}
int main(void) {
    GialongControl_Step(.02);
    assert(left==0 && right==0);
    tick=100;
    step(.12,0);
    assert(fabs(left-.12)<1e-12 && fabs(right-.12)<1e-12);
    gyro=.5; tick=120; /* Positive raw gyro follows the calibrated left turn. */
    GialongControl_Step(.02);
    assert(left>right && fabs((left+right)/2-.12)<1e-12);
    gyro=10; tick=140;
    GialongControl_Step(.02);
    assert(fabs(left-.24)<1e-12 && fabs(right)<1e-12); /* Never reverse a wheel on forward command. */
    gyro=0; tick=160;
    step(0,0);
    tick=180; step(-.12,0);
    assert(fabs(left+.12)<1e-12 && fabs(right+.12)<1e-12);
    gyro=.5; tick=200;
    GialongControl_Step(.02);
    assert(left>right && left<=0 && right<=0); /* Same yaw correction for either drive direction. */
    gyro=10; tick=210;
    GialongControl_Step(.02);
    assert(fabs(left)<1e-12 && fabs(right+.24)<1e-12); /* No forward wheel on reverse command. */
    gyro=0; tick=220; step(0,1.2);
    const double turn_speed=15.0 * 2.0 * M_PI / 60.0 * .034;
    assert(fabs(left+turn_speed)<1e-12 && fabs(right-turn_speed)<1e-12);
    assert(turn_left_pwm<0 && turn_right_pwm>0 && fabs(turn_right_pwm)<=68);
    tick=240; step(0,-3);
    assert(fabs(left-turn_speed)<1e-12 && fabs(right+turn_speed)<1e-12);
    assert(turn_left_pwm>0 && turn_right_pwm<0 && fabs(turn_left_pwm)<=68);
    gyro=3; tick=245; step(0,-3);
    assert(turn_left_pwm==0 && turn_right_pwm==0); /* IMU detects excessive turn speed. */
    gyro=0;
    tick=260; step(.2,.5);
    assert(fabs(left-.15625)<1e-12 && fabs(right-.24375)<1e-12);
    tick=760; GialongControl_Step(.02);
    assert(left!=0 && right!=0); /* Age 500 ms is still valid in source. */
    tick=761; GialongControl_Step(.02);
    assert(left==0 && right==0);
    double yaw=GialongControl_GetYaw();
    gyro=.1; tick=780; GialongControl_Step(.02);
    assert(left==0 && fabs(GialongControl_GetYaw()-yaw)<1e-12); /* Stopped wheels cannot accumulate yaw drift. */
    imu=false; tick=800; step(.12,0);
    assert(fabs(left-.12)<1e-12 && fabs(right-.12)<1e-12);
    tick=810; step(0,1.2);
    assert(turn_left_pwm==-18 && turn_right_pwm==18); /* Bounded fallback without gyro. */
    tick=815; step(.12,0);
    wl=NAN; wr=INFINITY; tick=820; GialongControl_Step(.02);
    double measured_left, measured_right;
    GialongControl_GetMeasuredVel(&measured_left,&measured_right);
    assert(measured_left==0 && measured_right==0);
    wl=1; wr=2; tick=840; GialongControl_Step(.02);
    GialongControl_GetMeasuredVel(&measured_left,&measured_right);
    assert(measured_left==.034 && measured_right==.068);
    puts("gialong copied control: all behavior checks passed");
}
