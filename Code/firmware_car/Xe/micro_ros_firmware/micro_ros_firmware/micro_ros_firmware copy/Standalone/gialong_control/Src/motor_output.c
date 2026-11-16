/* Vehicle adjustment requested after the exact gialong import:
 * invert both motor polarities and triple wheel angular velocity.
 * Keep the copied controller and feedforward driver unchanged.
 */
#include "project/actuator/motor.h"
#include "project/kinematics.h"

#define MOTOR_DIRECTION (-1.0)
#define MOTOR_SPEED_GAIN 3.0

volatile double g_gialong_left_target, g_gialong_right_target;

static double GialongMotorOutput_ScaledAngularVel(double velocity) {
    double scaled = velocity * MOTOR_SPEED_GAIN;
    if (scaled > Actuator_Motor_MAX_ANGULAR_VEL)
        scaled = Actuator_Motor_MAX_ANGULAR_VEL;
    if (scaled < -Actuator_Motor_MAX_ANGULAR_VEL)
        scaled = -Actuator_Motor_MAX_ANGULAR_VEL;
    return scaled;
}

void GialongMotor_SetLeftAngularVel(double velocity) {
    const double scaled = GialongMotorOutput_ScaledAngularVel(velocity);
    /* Telemetry uses the requested physical direction; raw PWM polarity differs. */
    g_gialong_left_target = Kine_AngularVelToLinearVel(scaled);
    Actuator_Motor_SetLeftAngularVel(MOTOR_DIRECTION * scaled);
}

void GialongMotor_SetRightAngularVel(double velocity) {
    const double scaled = GialongMotorOutput_ScaledAngularVel(velocity);
    g_gialong_right_target = Kine_AngularVelToLinearVel(scaled);
    Actuator_Motor_SetRightAngularVel(MOTOR_DIRECTION * scaled);
}

void GialongMotor_SetLeftPwmPercent(double percent) {
    if (percent == 0) g_gialong_left_target = 0;
    /* The controller uses this path for STOP. PWM is not a linear speed scale. */
    Actuator_Motor_SetLeftPwmPercent(MOTOR_DIRECTION * percent);
}

void GialongMotor_SetRightPwmPercent(double percent) {
    if (percent == 0) g_gialong_right_target = 0;
    Actuator_Motor_SetRightPwmPercent(MOTOR_DIRECTION * percent);
}
