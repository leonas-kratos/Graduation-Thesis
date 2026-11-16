#ifndef GIALONG_MOTOR_OBSERVER_H
#define GIALONG_MOTOR_OBSERVER_H
#include <stdbool.h>
#include "project/actuator/motor.h"
extern volatile double g_gialong_left_target, g_gialong_right_target;
void GialongMotor_UpdateStraightFeedback(double left, double right, double dt, bool enabled);
void GialongMotor_SetLeftAngularVel(double velocity);
void GialongMotor_SetRightAngularVel(double velocity);
void GialongMotor_SetLeftPwmPercent(double percent);
void GialongMotor_SetRightPwmPercent(double percent);
void GialongMotor_SetRotationPwmPercent(double left_pwm, double right_pwm,
    double left_target, double right_target);
/* Active motor_output.c converts mounted motor polarity once and preserves wheel velocity,
 * subject to the driver limit. Rotation has a bounded PWM ramp and reversal pause.
 * Historical motor_observer.c delegates the original values unchanged.
 */
#define Actuator_Motor_SetLeftAngularVel GialongMotor_SetLeftAngularVel
#define Actuator_Motor_SetRightAngularVel GialongMotor_SetRightAngularVel
#define Actuator_Motor_SetLeftPwmPercent GialongMotor_SetLeftPwmPercent
#define Actuator_Motor_SetRightPwmPercent GialongMotor_SetRightPwmPercent
#endif
