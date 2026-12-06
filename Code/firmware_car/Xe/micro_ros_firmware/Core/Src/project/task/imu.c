#include "cmsis_os2.h"

void StartIMUTask(void *argument) {
    (void)argument;
    while (1) {
        osDelay(1000);
    }
}
