#include "motor_observer.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
/* Raw driver symbols are the hardware boundary; verify identical arguments. */
#undef Actuator_Motor_SetLeftAngularVel
#undef Actuator_Motor_SetRightAngularVel
#undef Actuator_Motor_SetLeftPwmPercent
#undef Actuator_Motor_SetRightPwmPercent
static double left_velocity, right_velocity, left_percent, right_percent;
void Actuator_Motor_SetLeftAngularVel(double v) { left_velocity=v; }
void Actuator_Motor_SetRightAngularVel(double v) { right_velocity=v; }
void Actuator_Motor_SetLeftPwmPercent(double v) { left_percent=v; }
void Actuator_Motor_SetRightPwmPercent(double v) { right_percent=v; }
int main(void) {
    GialongMotor_SetLeftAngularVel(-2.3);
    GialongMotor_SetRightAngularVel(4.5);
    assert(left_velocity==-2.3 && right_velocity==4.5);
    assert(fabs(g_gialong_left_target-(-2.3*.034))<1e-12);
    assert(fabs(g_gialong_right_target-(4.5*.034))<1e-12);
    GialongMotor_SetLeftPwmPercent(0);
    GialongMotor_SetRightPwmPercent(0);
    assert(left_percent==0 && right_percent==0);
    assert(g_gialong_left_target==0 && g_gialong_right_target==0);
    puts("gialong motor observer: command delegation unchanged");
}
