#ifndef ROS_DIFF_DRIVE_NODE_H
#define ROS_DIFF_DRIVE_NODE_H

#include <stdint.h>

void Ros_DiffDriveNode_Init(void);
void Ros_DiffDriveNode_SpinExec(uint32_t timeout_ns);
void Ros_DiffDriveNode_StepControl(double dt);
void Ros_DiffDriveNode_GetMeasuredVel(double *v_left, double *v_right);
void Ros_DiffDriveNode_GetDebug(double *cmd_lv, double *cmd_av, uint32_t *last_tick);

#endif
