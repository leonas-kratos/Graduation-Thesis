#include "control.h"
#include "project/kinematics.h"
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
static uint32_t tick;
static double gyro, wl, wr, left, right;
static bool imu=true;
uint32_t osKernelGetTickCount(void) { return tick; }
bool Sensor_Imu_IsReady(void) { return imu; }
double Sensor_Imu_GetGyroZ(void) { return gyro; }
double Sensor_MotorEncoder_GetLeftAngularVel(void) { return wl; }
double Sensor_MotorEncoder_GetRightAngularVel(void) { return wr; }
void GialongMotor_SetLeftAngularVel(double v) { left=Kine_AngularVelToLinearVel(v); }
void GialongMotor_SetRightAngularVel(double v) { right=Kine_AngularVelToLinearVel(v); }
void GialongMotor_SetLeftPwmPercent(double v) { assert(v==0); left=0; }
void GialongMotor_SetRightPwmPercent(double v) { assert(v==0); right=0; }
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
    gyro=.5; tick=120;
    GialongControl_Step(.02);
    assert(left>right && fabs((left+right)/2-.12)<1e-12);
    gyro=10; tick=140;
    GialongControl_Step(.02);
    assert(fabs(left-.30)<1e-12 && fabs(right+.06)<1e-12); /* Original fixed ±.18. */
    gyro=0; tick=160;
    step(0,0);
    tick=180; step(-.12,0);
    assert(fabs(left+.12)<1e-12 && fabs(right+.12)<1e-12);
    gyro=.5; tick=200;
    GialongControl_Step(.02);
    assert(left<right); /* Preserve original gialong reverse branch exactly. */
    gyro=0; tick=220; step(0,1.2);
    assert(left==-.20 && right==.20); /* No inserted transition/interlock. */
    tick=240; step(0,-3);
    assert(fabs(left-.2625)<1e-12 && fabs(right+.2625)<1e-12);
    tick=260; step(.2,.5);
    assert(fabs(left-.15625)<1e-12 && fabs(right-.24375)<1e-12);
    tick=760; GialongControl_Step(.02);
    assert(left!=0 && right!=0); /* Age 500 ms is still valid in source. */
    tick=761; GialongControl_Step(.02);
    assert(left==0 && right==0);
    double yaw=GialongControl_GetYaw();
    gyro=.1; tick=780; GialongControl_Step(.02);
    assert(left==0 && fabs(GialongControl_GetYaw()-yaw-.002)<1e-12);
    imu=false; tick=800; step(.12,0);
    assert(fabs(left-.12)<1e-12 && fabs(right-.12)<1e-12);
    wl=NAN; wr=INFINITY; tick=820; GialongControl_Step(.02);
    double measured_left, measured_right;
    GialongControl_GetMeasuredVel(&measured_left,&measured_right);
    assert(measured_left==0 && measured_right==0);
    wl=1; wr=2; tick=840; GialongControl_Step(.02);
    GialongControl_GetMeasuredVel(&measured_left,&measured_right);
    assert(measured_left==.034 && measured_right==.068);
    puts("gialong copied control: all behavior checks passed");
}
