#include "project/ros/global.h"
#include "project/uros/utility.h"
#include "project/utility.h"

#include "rclc/rclc.h"
#include "rmw_microros/rmw_microros.h"
#include "rmw_microros/ping.h"
#include "cmsis_os2.h"

#include "usart.h"

static rcl_allocator_t Ros_allocator = { 0 };
static rclc_support_t Ros_support = { 0 };
static osMutexId_t g_ros_mutex = NULL;

void Ros_Lock(void) {
    if (g_ros_mutex != NULL) {
        osMutexAcquire(g_ros_mutex, osWaitForever);
    }
}

void Ros_Unlock(void) {
    if (g_ros_mutex != NULL) {
        osMutexRelease(g_ros_mutex);
    }
}

void Ros_Init(void) {
    g_ros_mutex = osMutexNew(NULL);

    // Set transport
    {
        const rmw_ret_t ret = rmw_uros_set_custom_transport(
            true,
            &huart1,
            Uros_UartDmaTransport_Open,
            Uros_UartDmaTransport_Close,
            Uros_UartDmaTransport_Write,
            Uros_UartDmaTransport_Read
        );
        if (ret != RMW_RET_OK) {
            Utility_Log(Utility_LogFatal, "Failed to initialize ros transport");
            while (1) {
            }
        }
    }
    // Set Uros custom allocator
    {
        Ros_allocator.allocate = Uros_Allocate;
        Ros_allocator.deallocate = Uros_Deallocate;
        Ros_allocator.reallocate = Uros_Reallocate;
        Ros_allocator.zero_allocate = Uros_ZeroAllocate;
        if (!rcutils_set_default_allocator(&Ros_allocator)) {
            Utility_Log(Utility_LogFatal, "Failed to initialize allocator for ros");
            while (1) {
            }
        }
    }
    // Wait for micro-ROS Agent to be ready
    while (rmw_uros_ping_agent(100, 1) != RMW_RET_OK) {
        osDelay(200);
    }

    // Set support struct
    {
        const rcl_ret_t ret = rclc_support_init(&Ros_support, 0, NULL, &Ros_allocator);
        if (ret != RCL_RET_OK) {
            Utility_Log(Utility_LogFatal, "Failed to initialize support struct for ros");
            while (1) {
            }
        }
    }
    // Sync time with agent using NTP
    {
        const rmw_ret_t ret = rmw_uros_sync_session(1000);
        if (ret != RMW_RET_OK) {
            Utility_Log(Utility_LogWarning, "Failed to sync time with agent");
        }
    }
}

const rcl_allocator_t *Ros_GetAllocator(void) {
    return &Ros_allocator;
}

rclc_support_t *Ros_GetSupportStruct(void) {
    return &Ros_support;
}
