#include "project/ros/vel_node.h"
#include "project/task/init.h"
#include "project/ros/global.h"
#include "cmsis_os2.h"

void StartVelocityTask(void *arg) {
    (void)arg;
    Task_Init_WaitUntilDone();

    while (1) {
        Ros_Lock();
        Ros_VelNode_PublishVel();
        Ros_Unlock();
        osDelay(25);
    }
}
