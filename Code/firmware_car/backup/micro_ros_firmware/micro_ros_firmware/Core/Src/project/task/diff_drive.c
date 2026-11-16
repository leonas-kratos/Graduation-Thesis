#include "project/ros/diff_drive_node.h"
#include "project/ros/global.h"
#include "project/actuator/motor.h"
#include "project/task/init.h"
#include "rcl/time.h"
#include "cmsis_os2.h"

void StartDiffDriveTask(void *arg) {
    (void)arg;
    Task_Init_WaitUntilDone();

    uint32_t last_tick = osKernelGetTickCount();

    while (1) {
        Ros_Lock();
        Ros_DiffDriveNode_SpinExec(RCL_MS_TO_NS(20));
        Ros_Unlock();

        const uint32_t now = osKernelGetTickCount();
        double dt = (double)(now - last_tick) / 1000.0;
        if (dt <= 0.0 || dt > 0.1) {
            dt = 0.025;
        }
        last_tick = now;

        Ros_DiffDriveNode_StepControl(dt);
        osDelay(20);
    }
}
