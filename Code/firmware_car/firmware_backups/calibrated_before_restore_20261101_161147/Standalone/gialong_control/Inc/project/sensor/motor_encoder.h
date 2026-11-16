#ifndef SENSOR_MOTOR_ENCODER_H
#define SENSOR_MOTOR_ENCODER_H

#include "tim.h"

/* Effective counts/revolution calibrated from actual 146 mm/s versus the
 * old $IMU cruise reading 332.31 mm/s. This is an empirical distance scale,
 * not a claim that the encoder physically has this non-integer CPR.
 * Apply at the encoder conversion once, so speed feedback and $IMU agree. */
#define Sensor_MotorEncoder_NOMINAL_CPR 900.0
#define Sensor_MotorEncoder_SPEED_SCALE (146.0 / 332.31)
#define Sensor_MotorEncoder_CPR \
    (Sensor_MotorEncoder_NOMINAL_CPR / Sensor_MotorEncoder_SPEED_SCALE)

#define Sensor_MotorEncoder_LEFT_HTIM htim4
#define Sensor_MotorEncoder_RIGHT_HTIM htim8
#define Sensor_MotorEncoder_LEFT_DIRECTION (+1)
#define Sensor_MotorEncoder_RIGHT_DIRECTION (+1)

void Sensor_MotorEncoder_Init(void);
// Unit: revolution
double Sensor_MotorEncoder_GetLeftRevCount();
// Unit: revolution
double Sensor_MotorEncoder_GetRightRevCount();
// Unit: rad/s
double Sensor_MotorEncoder_GetLeftAngularVel();
// Unit: rad/s
double Sensor_MotorEncoder_GetRightAngularVel();
uint32_t Sensor_MotorEncoder_GetLeftPort(void);
uint32_t Sensor_MotorEncoder_GetSeenMask(void);
void Sensor_MotorEncoder_GetLastCounts(int32_t *left, int32_t *right);

#endif
