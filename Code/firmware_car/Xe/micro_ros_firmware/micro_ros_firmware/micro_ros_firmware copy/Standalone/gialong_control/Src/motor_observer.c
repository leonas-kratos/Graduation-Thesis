#include "project/actuator/motor.h"
#include "project/kinematics.h"
volatile double g_gialong_left_target, g_gialong_right_target;
void GialongMotor_SetLeftAngularVel(double velocity) {
    g_gialong_left_target = Kine_AngularVelToLinearVel(velocity);
    Actuator_Motor_SetLeftAngularVel(velocity);
}
void GialongMotor_SetRightAngularVel(double velocity) {
    g_gialong_right_target = Kine_AngularVelToLinearVel(velocity);
    Actuator_Motor_SetRightAngularVel(velocity);
}
void GialongMotor_SetLeftPwmPercent(double percent) {
    if (percent == 0) g_gialong_left_target = 0;
    Actuator_Motor_SetLeftPwmPercent(percent);
}
void GialongMotor_SetRightPwmPercent(double percent) {
    if (percent == 0) g_gialong_right_target = 0;
    Actuator_Motor_SetRightPwmPercent(percent);
}
