#include "encoder_selection.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    Drive5cmEncoderSelection state = {0};
    assert(Drive5cm_SelectLeftEncoder(&state, 0, 0) == 0);
    assert(state.port == 0);
    assert(Drive5cm_SelectLeftEncoder(&state, 1, 0) == 0);
    assert(Drive5cm_SelectLeftEncoder(&state, 2, 0) == 3);
    assert(state.port == 1);
    assert(Drive5cm_SelectLeftEncoder(&state, 4, 20) == 4);
    assert(state.port == 1);

    state = (Drive5cmEncoderSelection){0};
    assert(Drive5cm_SelectLeftEncoder(&state, 0, 3) == 3);
    assert(state.port == 3);
    assert(Drive5cm_SelectLeftEncoder(&state, 50, 2) == 2);
    assert(state.port == 3);

    /* Preserve sign; reversed wiring must reach the controller's stop guard. */
    state = (Drive5cmEncoderSelection){0};
    assert(Drive5cm_SelectLeftEncoder(&state, -3, 0) == -3);
    assert(state.port == 1);
    state = (Drive5cmEncoderSelection){0};
    assert(Drive5cm_LeftDistance(&state, 0.001, 0.05, 0.0, 0.175) == 0.05);
    /* Differential kinematics: right - left = wheelbase * heading change. */
    assert(Drive5cm_LeftDistance(&state, 0.001, 0.05, 0.1, 0.175) < 0.033);
    assert(Drive5cm_LeftDistance(&state, 0.001, 0.05, -0.1, 0.175) > 0.067);
    (void)Drive5cm_SelectLeftEncoder(&state, 50, 0);
    assert(Drive5cm_LeftDistance(&state, 0.001, 0.08, 0.1, 0.175) == 0.05);
    puts("drive_5cm: encoder port selection checks passed");
}
