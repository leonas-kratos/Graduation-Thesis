#include "controller.h"
#include <math.h>

static double Clamp(double value, double low, double high) {
    return value < low ? low : (value > high ? high : value);
}

void Drive5cm_Init(Drive5cmController *state) {
    *state = (Drive5cmController){ .result = DRIVE5CM_RUNNING };
}

Drive5cmOutput Drive5cm_Step(
    Drive5cmController *state, double left_delta_m, double right_delta_m,
    double gyro_z_rad_s, uint32_t dt_ms
) {
    const Drive5cmOutput stop = {0};
    if (state->result != DRIVE5CM_RUNNING) return stop;
    if (!isfinite(left_delta_m) || !isfinite(right_delta_m) ||
        !isfinite(gyro_z_rad_s) || dt_ms == 0 || dt_ms > 100) {
        state->result = DRIVE5CM_INVALID;
        return stop;
    }

    state->left_m += left_delta_m;
    state->right_m += right_delta_m;
    state->yaw_rad += gyro_z_rad_s * (double)dt_ms / 1000.0;
    state->elapsed_ms += dt_ms;
    state->left_idle_ms = left_delta_m > 0 ? 0 : state->left_idle_ms + dt_ms;
    state->right_idle_ms = right_delta_m > 0 ? 0 : state->right_idle_ms + dt_ms;

    const double skew = state->left_m - state->right_m;
    const double distance = (state->left_m + state->right_m) * 0.5;
    if (state->left_m < -0.003 || state->right_m < -0.003) {
        state->result = DRIVE5CM_REVERSED;
    } else if (fabs(skew) > 0.010) {
        state->result = DRIVE5CM_SKEW;
    } else if (fabs(state->yaw_rad) > 0.15) {
        state->result = DRIVE5CM_HEADING_ERROR;
    /* Hardware trial measured about 2 mm travel while applying the brake. */
    } else if (distance >= 0.05 - 0.002 - 1e-9) {
        state->result = DRIVE5CM_DONE;
    } else if (state->left_idle_ms >= 200 || state->right_idle_ms >= 200) {
        state->result = DRIVE5CM_STALLED;
    } else if (state->elapsed_ms >= 1500) {
        state->result = DRIVE5CM_TIMEOUT;
    }
    if (state->result != DRIVE5CM_RUNNING) return stop;

    /* Encoder balancing plus gyro heading correction. Keep above motor deadband. */
    const double base = distance < 0.03 ? 0.12 : 0.10;
    const double correction = Clamp(
        2.0 * skew - 0.15 * state->yaw_rad - 0.015 * gyro_z_rad_s,
        -0.025, 0.025
    );
    return (Drive5cmOutput){
        .left_mps = Clamp(base - correction, 0.095, 0.15),
        .right_mps = Clamp(base + correction, 0.095, 0.15)
    };
}
