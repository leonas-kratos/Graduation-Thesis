#ifndef SENSOR_IMU_H
#define SENSOR_IMU_H

#include "vector3.h"
#include <stdbool.h>

void Sensor_Imu_Init(void);
void Sensor_Imu_CalibrateGyro(void);
bool Sensor_Imu_IsReady(void);
double Sensor_Imu_GetGyroZ(void);

// Unit: m/(s^2)
Vector3 Sensor_Imu_GetAccel(void);
// Unit: rad/s
Vector3 Sensor_Imu_GetGyro(void);
// Unit: T
Vector3 Sensor_Imu_GetMag(void);

#endif
