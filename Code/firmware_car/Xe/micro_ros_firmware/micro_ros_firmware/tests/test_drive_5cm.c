#include "controller.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static void expect_stopped(Drive5cmOutput output) {
    assert(output.left_mps == 0.0);
    assert(output.right_mps == 0.0);
}

int main(void) {
    Drive5cmController state;
    Drive5cm_Init(&state);
    Drive5cmOutput out = Drive5cm_Step(&state, 0.0, 0.0, 0.0, 5);
    assert(state.result == DRIVE5CM_RUNNING);
    assert(out.left_mps >= 0.095 && out.right_mps >= 0.095);

    /* Brake at 48 mm, reserving the measured 2 mm stopping travel. */
    for (int i = 0; i < 100 && state.result == DRIVE5CM_RUNNING; i++) {
        out = Drive5cm_Step(&state, 0.0005, 0.0005, 0.0, 5);
    }
    assert(state.result == DRIVE5CM_DONE);
    assert(fabs(state.left_m + 0.002 - 0.05) < 1e-6);
    expect_stopped(out);
    expect_stopped(Drive5cm_Step(&state, 0, 0, 0, 5));

    /* A wheel that leads or a positive yaw gets a corrective speed split. */
    Drive5cm_Init(&state);
    out = Drive5cm_Step(&state, 0.001, 0.0005, 0, 5);
    assert(out.left_mps < out.right_mps);
    Drive5cm_Init(&state);
    out = Drive5cm_Step(&state, 0.0005, 0.0005, 0.2, 5);
    assert(out.left_mps > out.right_mps);

    /* Each encoder is required: no feedback must not turn into timed driving. */
    Drive5cm_Init(&state);
    for (int i = 0; i < 40; i++) out = Drive5cm_Step(&state, 0, 0, 0, 5);
    assert(state.result == DRIVE5CM_STALLED);
    expect_stopped(out);
    Drive5cm_Init(&state);
    for (int i = 0; i < 40 && state.result == DRIVE5CM_RUNNING; i++) {
        out = Drive5cm_Step(&state, 0.0001, 0, 0, 5);
    }
    assert(state.result == DRIVE5CM_STALLED);
    expect_stopped(out);

    Drive5cm_Init(&state);
    out = Drive5cm_Step(&state, 0.011, 0, 0, 5);
    assert(state.result == DRIVE5CM_SKEW);
    expect_stopped(out);
    Drive5cm_Init(&state);
    out = Drive5cm_Step(&state, -0.004, -0.004, 0, 5);
    assert(state.result == DRIVE5CM_REVERSED);
    expect_stopped(out);
    Drive5cm_Init(&state);
    out = Drive5cm_Step(&state, 0.001, 0.001, NAN, 5);
    assert(state.result == DRIVE5CM_INVALID);
    expect_stopped(out);
    Drive5cm_Init(&state);
    out = Drive5cm_Step(&state, 0, 0, 0, 0);
    assert(state.result == DRIVE5CM_INVALID);
    expect_stopped(out);

    /* A slow, non-stalling robot still has a bounded run duration. */
    Drive5cm_Init(&state);
    for (int i = 0; i < 300 && state.result == DRIVE5CM_RUNNING; i++) {
        out = Drive5cm_Step(&state, 0.00001, 0.00001, 0, 5);
    }
    assert(state.result == DRIVE5CM_TIMEOUT);
    expect_stopped(out);
    puts("drive_5cm: all behavior checks passed");
}
