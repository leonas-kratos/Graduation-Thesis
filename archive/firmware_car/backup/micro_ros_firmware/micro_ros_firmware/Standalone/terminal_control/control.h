#ifndef TERMINAL_CONTROL_H
#define TERMINAL_CONTROL_H
#include <stdint.h>

#define TERMINAL_MAGIC 0x54454c32u
#define TERMINAL_TIMEOUT_MS 300u
enum { TERMINAL_STOP, TERMINAL_FORWARD, TERMINAL_BACKWARD,
       TERMINAL_LEFT, TERMINAL_RIGHT };
typedef struct {
    uint32_t sequence, last_update, command, fault, interlock_start;
    int interlock;
    double yaw;
} TerminalControl;
typedef struct { double left_mps, right_mps; uint32_t command, fault; } TerminalOutput;
void TerminalControl_Init(TerminalControl *state);
TerminalOutput TerminalControl_Step(TerminalControl *state, uint32_t now,
    uint32_t sequence, uint32_t command, double gyro_z, uint32_t dt_ms);
#endif
