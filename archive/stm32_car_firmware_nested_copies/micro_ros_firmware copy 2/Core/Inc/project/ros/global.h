#ifndef ROS_GLOBAL_H
#define ROS_GLOBAL_H

#include "rcl/allocator.h"
#include "rclc/types.h"

void Ros_Init(void);
const rcl_allocator_t *Ros_GetAllocator(void);
rclc_support_t *Ros_GetSupportStruct(void);
void Ros_Lock(void);
void Ros_Unlock(void);

#endif
