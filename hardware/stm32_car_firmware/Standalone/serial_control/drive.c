/* Adapted from leonas/firmware_serial/Core/Src/project/task/diff_drive.c. */
#include "drive.h"
#include "protocol.h"
#include <math.h>
#include <string.h>
#define SERIAL_PI 3.14159265358979323846
#define SERIAL_WHEEL_BASE .175
#define SERIAL_MIN_ROTATION_SPEED (.034 * 4.0 * 2.0 * SERIAL_PI / 60.0)

void SerialDrive_Init(SerialDrive *state) { memset(state, 0, sizeof(*state)); }

SerialDriveOutput SerialDrive_Step(SerialDrive *s, double lv, double av,
    double gz, bool imu_ok, uint32_t dt_ms, uint32_t now, uint32_t fault) {
    SerialDriveOutput out = {0, 0, SERIAL_STOP, fault};
    if (!isfinite(lv) || !isfinite(av) || !isfinite(gz) || dt_ms == 0 || dt_ms > 100 ||
        fabs(lv) > SERIAL_MAX_LINEAR_SPEED || fabs(av) > 3) out.fault = 2;
    /* Telemetry remains live even when motor commands expire. */
    if (imu_ok && isfinite(gz) && dt_ms > 0 && dt_ms <= 100)
        s->yaw = remainder(s->yaw + gz * dt_ms / 1000.0, 2 * SERIAL_PI);
    const bool straight = fabs(lv) >= .01 && fabs(av) < .01;
    const bool rotate = fabs(lv) < .01 && fabs(av) >= .01;
    uint32_t mode = SERIAL_STOP;
    if (!out.fault) {
        if (straight) mode = lv > 0 ? SERIAL_FORWARD : SERIAL_BACKWARD;
        else if (rotate) mode = av > 0 ? SERIAL_LEFT : SERIAL_RIGHT;
        else if (fabs(lv) >= .01 || fabs(av) >= .01) mode = SERIAL_CURVE;
    }
    if (mode != s->requested_mode) {
        s->heading_locked = false;
        s->integral = 0;
        if (mode && s->requested_mode) {
            s->interlock = true;
            s->interlock_start = now;
        }
        s->requested_mode = mode;
    }
    if (mode == SERIAL_STOP) {
        s->heading_locked = false;
        s->integral = 0;
        s->interlock = false;
        return out;
    }
    if (s->interlock) {
        if ((uint32_t)(now - s->interlock_start) < 100) return out;
        s->interlock = false;
    }
    out.mode = mode;
    if (straight) {
        double correction = 0;
        if (imu_ok) {
            if (!s->heading_locked) {
                s->target_yaw = s->yaw;
                s->heading_locked = true;
                s->integral = 0;
            }
            const double error = remainder(s->target_yaw - s->yaw, 2 * SERIAL_PI);
            s->integral = fmax(-.3, fmin(.3, s->integral + error * dt_ms / 1000.0));
            correction = 1.80 * error + .40 * s->integral - .08 * gz;
            /* At low speed, retain each wheel's calibrated minimum and sign. */
            const double limit = fmax(0, fmin(.18, fabs(lv) - .095));
            correction = fmax(-limit, fmin(limit, correction));
        } else { s->heading_locked = false; s->integral = 0; }
        /* Same yaw correction sign in forward AND reverse. */
        out.left = lv - correction;
        out.right = lv + correction;
    } else {
        s->heading_locked = false;
        s->integral = 0;
        if (rotate) {
            const double speed = fmax(SERIAL_MIN_ROTATION_SPEED,
                                      fabs(av) * SERIAL_WHEEL_BASE / 2);
            out.left = av > 0 ? -speed : speed;
            out.right = -out.left;
        } else {
            out.left = lv - av * SERIAL_WHEEL_BASE / 2;
            out.right = lv + av * SERIAL_WHEEL_BASE / 2;
        }
    }
    return out;
}
