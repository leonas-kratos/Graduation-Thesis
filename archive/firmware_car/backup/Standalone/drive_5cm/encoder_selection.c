#include "encoder_selection.h"

int32_t Drive5cm_SelectLeftEncoder(
    Drive5cmEncoderSelection *state, int32_t port1_delta, int32_t port3_delta
) {
    state->port1_count += port1_delta;
    state->port3_count += port3_delta;
    if (state->port == 0) {
        if (state->port3_count >= 2 || state->port3_count <= -2) state->port = 3;
        else if (state->port1_count >= 2 || state->port1_count <= -2) state->port = 1;
    }
    if (state->port == 0) return 0;
    const int32_t count = state->port == 1 ? state->port1_count : state->port3_count;
    const int32_t delta = count - state->reported_count;
    state->reported_count = count;
    return delta;
}

double Drive5cm_LeftDistance(
    const Drive5cmEncoderSelection *state, double meters_per_count,
    double right_m, double yaw_rad, double wheel_base_m
) {
    if (state->port != 0) return (double)state->reported_count * meters_per_count;
    return right_m - wheel_base_m * yaw_rad;
}
