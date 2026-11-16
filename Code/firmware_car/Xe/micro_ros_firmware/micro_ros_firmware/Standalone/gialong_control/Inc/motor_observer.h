#ifndef GIALONG_MOTOR_OBSERVER_H
#define GIALONG_MOTOR_OBSERVER_H
#include "project/actuator/motor.h"
extern volatile double g_gialong_left_target, g_gialong_right_target;
void GialongMotor_SetLeftAngularVel(double velocity);
void GialongMotor_SetRightAngularVel(double velocity);
void GialongMotor_SetLeftPwmPercent(double percent);
void GialongMotor_SetRightPwmPercent(double percent);
/* Keep the copied control body unchanged; select the motor adapter at build time.
 * Active motor_output.c reverses driver polarity and triples wheel velocity.
 * Historical motor_observer.c delegates the original values unchanged.
 */
#define Actuator_Motor_SetLeftAngularVel GialongMotor_SetLeftAngularVel
#define Actuator_Motor_SetRightAngularVel GialongMotor_SetRightAngularVel
#define Actuator_Motor_SetLeftPwmPercent GialongMotor_SetLeftPwmPercent
#define Actuator_Motor_SetRightPwmPercent GialongMotor_SetRightPwmPercent
#endif
