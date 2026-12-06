#include "controller.h"
#include "encoder_selection.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static Drive5cmOutput step_without_left(
    Drive5cmController *controller, const Drive5cmEncoderSelection *encoder,
    double right_delta, double gyro
) {
    const double next_yaw = controller->yaw_rad + gyro * 0.005;
    const double left = Drive5cm_LeftDistance(
        encoder, 0.000237, controller->right_m + right_delta, next_yaw, 0.175
    );
    return Drive5cm_Step(controller, left - controller->left_m, right_delta, gyro, 5);
}

int main(void) {
    Drive5cmController controller;
    Drive5cmEncoderSelection encoder = {0};
    Drive5cm_Init(&controller);
    Drive5cmOutput output = {0};
    for (int i = 0; i < 150 && controller.result == DRIVE5CM_RUNNING; i++) {
        output = step_without_left(&controller, &encoder, 0.0005, 0.002);
    }
    assert(controller.result == DRIVE5CM_DONE);
    assert(fabs((controller.left_m + controller.right_m) * 0.5 + 0.002 - 0.05) < 0.001);
    assert(output.left_mps == 0 && output.right_mps == 0);

    Drive5cm_Init(&controller);
    for (int i = 0; i < 40; i++) {
        output = step_without_left(&controller, &encoder, 0, -0.001);
    }
    assert(controller.result == DRIVE5CM_STALLED);
    assert(output.left_mps == 0 && output.right_mps == 0);
    puts("drive_5cm: right encoder + gyro integration checks passed");
}
