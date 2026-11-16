#include "control.h"
#include <math.h>
#include <string.h>

void TerminalControl_Init(TerminalControl *state) {
    memset(state, 0, sizeof(*state));
}

TerminalOutput TerminalControl_Step(TerminalControl *s, uint32_t now,
    uint32_t sequence, uint32_t command, double gyro_z, uint32_t dt_ms) {
    TerminalOutput out = {0};
    if (sequence != s->sequence) {
        s->sequence = sequence;
        s->last_update = now;
        s->fault = 0;
        if (command > TERMINAL_RIGHT) {
            s->command = TERMINAL_STOP;
            s->fault = 2;
            s->interlock = 0;
        } else {
            if (command != s->command) {
                s->yaw = 0;
                if (command && s->command) {
                    s->interlock = 1;
                    s->interlock_start = now;
                }
            }
            s->command = command;
            if (command == TERMINAL_STOP) s->interlock = 0;
        }
    }
    if (!isfinite(gyro_z) || dt_ms == 0 || dt_ms > 100) {
        s->command = TERMINAL_STOP;
        s->fault = 2;
        s->interlock = 0;
    } else if (s->command && (uint32_t)(now - s->last_update) >= TERMINAL_TIMEOUT_MS) {
        s->command = TERMINAL_STOP;
        s->fault = 1;
        s->interlock = 0;
    }
    out.fault = s->fault;
    if (s->interlock) {
        if ((uint32_t)(now - s->interlock_start) < 100) return out;
        s->interlock = 0;
        s->yaw = 0;
    }
    out.command = s->command;
    if (s->command == TERMINAL_FORWARD || s->command == TERMINAL_BACKWARD) {
        s->yaw += gyro_z * dt_ms / 1000.0;
        const double correction = fmax(-.025, fmin(.025, .6 * s->yaw + .04 * gyro_z));
        const double speed = s->command == TERMINAL_FORWARD ? .12 : -.12;
        out.left_mps = speed + correction;
        out.right_mps = speed - correction;
    } else if (s->command == TERMINAL_LEFT) {
        out.left_mps = -.12;
        out.right_mps = .12;
    } else if (s->command == TERMINAL_RIGHT) {
        out.left_mps = .12;
        out.right_mps = -.12;
    }
    return out;
}
