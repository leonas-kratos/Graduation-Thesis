#include "../Standalone/terminal_control/control.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    TerminalControl s;
    TerminalControl_Init(&s);
    TerminalOutput o = TerminalControl_Step(&s, 10, 0, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_STOP && o.left_mps == 0 && o.right_mps == 0);
    o = TerminalControl_Step(&s, 20, 1, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_FORWARD && o.left_mps == .12 && o.right_mps == .12);
    o = TerminalControl_Step(&s, 200, 1, TERMINAL_BACKWARD, 0, 10);
    assert(o.command == TERMINAL_FORWARD); /* Payload alone is not a new command. */
    o = TerminalControl_Step(&s, 320, 1, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_STOP && o.fault == 1 && o.left_mps == 0);
    o = TerminalControl_Step(&s, 330, 1, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_STOP); /* Expired input cannot restart the car. */
    o = TerminalControl_Step(&s, 340, 2, TERMINAL_BACKWARD, 0, 10);
    assert(o.command == TERMINAL_BACKWARD && o.left_mps == -.12 && o.right_mps == -.12);
    o = TerminalControl_Step(&s, 350, 3, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_STOP && o.left_mps == 0);
    o = TerminalControl_Step(&s, 400, 4, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_STOP);
    o = TerminalControl_Step(&s, 450, 5, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_FORWARD);
    o = TerminalControl_Step(&s, 460, 6, TERMINAL_LEFT, 0, 10);
    assert(o.command == TERMINAL_STOP);
    o = TerminalControl_Step(&s, 560, 7, TERMINAL_LEFT, 0, 10);
    assert(o.left_mps == -.12 && o.right_mps == .12);
    o = TerminalControl_Step(&s, 570, 8, TERMINAL_RIGHT, 0, 10);
    assert(o.command == TERMINAL_STOP);
    o = TerminalControl_Step(&s, 670, 9, TERMINAL_RIGHT, 0, 10);
    assert(o.left_mps == .12 && o.right_mps == -.12);
    o = TerminalControl_Step(&s, 680, 10, TERMINAL_STOP, 0, 10);
    assert(o.left_mps == 0 && o.right_mps == 0);
    o = TerminalControl_Step(&s, 690, 11, 0xffffffffu, 0, 10);
    assert(o.command == TERMINAL_STOP && o.fault == 2);
    o = TerminalControl_Step(&s, 700, 12, TERMINAL_FORWARD, NAN, 10);
    assert(o.command == TERMINAL_STOP && o.fault == 2);
    o = TerminalControl_Step(&s, 710, 13, TERMINAL_FORWARD, 0, 101);
    assert(o.command == TERMINAL_STOP && o.fault == 2);
    TerminalControl_Init(&s);
    o = TerminalControl_Step(&s, UINT32_MAX - 100, UINT32_MAX, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_FORWARD);
    o = TerminalControl_Step(&s, 100, 0, TERMINAL_FORWARD, 1, 10);
    assert(o.command == TERMINAL_FORWARD && o.left_mps > o.right_mps);
    assert(o.left_mps <= .145 && o.right_mps >= .095);
    o = TerminalControl_Step(&s, 400, 0, TERMINAL_FORWARD, 0, 10);
    assert(o.command == TERMINAL_STOP && o.fault == 1);
    puts("terminal controller: all checks passed");
}
