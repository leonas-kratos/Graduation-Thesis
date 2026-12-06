#include "project/task/init.h"
#include "project/ros/global.h"
#include "project/utility.h"
#include "rmw_microros/time_sync.h"
#include "rmw_microros/ping.h"
#include "cmsis_os2.h"
#include "stm32f4xx.h"

void StartTimeSyncTask(void *argument) {
    (void)argument;
    Task_Init_WaitUntilDone();

    uint32_t fail_count = 0;

    while (1) {
        osDelay(3000);

        Ros_Lock();
        rmw_ret_t ping_ret = rmw_uros_ping_agent(100, 2);
        Ros_Unlock();

        if (ping_ret == RMW_RET_OK) {
            fail_count = 0;
        } else {
            fail_count++;
            // Nếu mất kết nối với Agent quá 3 lần liên tiếp (khoảng 9-10s)
            // thì tự động Reset STM32 để khởi tạo lại micro-ROS session từ đầu khi Agent online trở lại
            if (fail_count >= 3) {
                NVIC_SystemReset();
            }
        }
    }
}
