#ifndef BING_SERIAL_DRIVE_H
#define BING_SERIAL_DRIVE_H
#include <stdbool.h>
#include <stdint.h>
enum { SERIAL_STOP, SERIAL_FORWARD, SERIAL_BACKWARD, SERIAL_LEFT, SERIAL_RIGHT,
       SERIAL_CURVE };
typedef struct {
    double yaw, target_yaw, integral;
    uint32_t requested_mode, interlock_start;
    bool heading_locked, interlock;
} SerialDrive;
typedef struct { double left, right; uint32_t mode, fault; } SerialDriveOutput;
void SerialDrive_Init(SerialDrive *state);
SerialDriveOutput SerialDrive_Step(SerialDrive *state, double linear, double angular,
    double gyro, bool imu_ok, uint32_t dt_ms, uint32_t now, uint32_t fault);
#endif
