#ifndef DRIVE_5CM_CONTROLLER_H
#define DRIVE_5CM_CONTROLLER_H

#include <stdint.h>

enum Drive5cmResult {
    DRIVE5CM_RUNNING = 1,
    DRIVE5CM_DONE,
    DRIVE5CM_STALLED,
    DRIVE5CM_SKEW,
    DRIVE5CM_REVERSED,
    DRIVE5CM_INVALID,
    DRIVE5CM_TIMEOUT,
    DRIVE5CM_HEADING_ERROR
};

typedef struct {
    double left_m;
    double right_m;
    double yaw_rad;
    uint32_t elapsed_ms;
    uint32_t left_idle_ms;
    uint32_t right_idle_ms;
    enum Drive5cmResult result;
} Drive5cmController;

typedef struct {
    double left_mps;
    double right_mps;
} Drive5cmOutput;

void Drive5cm_Init(Drive5cmController *state);
Drive5cmOutput Drive5cm_Step(
    Drive5cmController *state, double left_delta_m, double right_delta_m,
    double gyro_z_rad_s, uint32_t dt_ms
);

#endif
