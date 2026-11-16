#ifndef DRIVE_5CM_ENCODER_SELECTION_H
#define DRIVE_5CM_ENCODER_SELECTION_H

#include <stdint.h>

typedef struct {
    int32_t port1_count;
    int32_t port3_count;
    int32_t reported_count;
    uint32_t port;
} Drive5cmEncoderSelection;

/* Return signed delta counts from the first left connector with >=2 pulses. */
int32_t Drive5cm_SelectLeftEncoder(
    Drive5cmEncoderSelection *state, int32_t port1_delta, int32_t port3_delta
);

/* With no left feedback, infer travel from the right wheel and gyro heading. */
double Drive5cm_LeftDistance(
    const Drive5cmEncoderSelection *state, double meters_per_count,
    double right_m, double yaw_rad, double wheel_base_m
);

#endif
