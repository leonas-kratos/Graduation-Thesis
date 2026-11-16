#ifndef SENSOR_MOTOR_ENCODER_H
#define SENSOR_MOTOR_ENCODER_H

#include "tim.h"

#define Sensor_MotorEncoder_CPR 2060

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
void Sensor_MotorEncoder_GetAndClearAccumulatedCounts(int32_t *left, int32_t *right);

#endif
