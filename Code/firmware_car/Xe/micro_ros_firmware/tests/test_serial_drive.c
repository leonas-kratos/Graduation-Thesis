#include "../Standalone/serial_control/drive.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    SerialDrive s;
    SerialDrive_Init(&s);
    SerialDriveOutput o=SerialDrive_Step(&s,0,0,0,true,20,20,0);
    assert(o.mode == SERIAL_STOP && o.left == 0 && o.right == 0);
    const double old_yaw = s.yaw;
    o=SerialDrive_Step(&s,0,0,.1,true,20,30,1);
    assert(o.mode == SERIAL_STOP && fabs(s.yaw - old_yaw - .002) < 1e-9);
    o=SerialDrive_Step(&s,.12,0,0,true,20,40,0);
    assert(o.mode == SERIAL_FORWARD && o.left == .12 && o.right == .12);
    o=SerialDrive_Step(&s,.12,0,.5,true,20,60,0);
    assert(o.left > o.right && o.right >= .095 && o.left <= .145);
    o=SerialDrive_Step(&s,.12,0,0,true,20,80,0);
    assert(o.left > o.right); /* Heading PID remembers accumulated yaw. */
    o=SerialDrive_Step(&s,0,0,0,true,20,100,1);
    assert(o.left == 0 && o.right == 0 && o.fault == 1 && !s.heading_locked);
    o=SerialDrive_Step(&s,-.12,0,0,true,20,120,0);
    assert(o.mode == SERIAL_BACKWARD && o.left == -.12 && o.right == -.12);
    o=SerialDrive_Step(&s,-.12,0,.5,true,20,140,0);
    assert(o.left > o.right && o.left < 0 && o.right < 0); /* Correct backward yaw sign. */
    o=SerialDrive_Step(&s,0,1.2,0,true,20,160,0);
    assert(o.mode == SERIAL_STOP && o.left == 0);
    o=SerialDrive_Step(&s,0,1.2,0,true,20,260,0);
    assert(o.mode == SERIAL_LEFT && fabs(o.left + .105) < 1e-12 && fabs(o.right - .105) < 1e-12);
    o=SerialDrive_Step(&s,0,-1.2,0,true,20,280,0);
    assert(o.mode == SERIAL_STOP);
    o=SerialDrive_Step(&s,0,-1.2,0,true,20,380,0);
    assert(o.mode == SERIAL_RIGHT && fabs(o.left - .105) < 1e-12 && fabs(o.right + .105) < 1e-12);
    o=SerialDrive_Step(&s,0,0,0,false,20,400,0);
    assert(o.mode == SERIAL_STOP);
    o=SerialDrive_Step(&s,.12,0,0,false,20,420,0);
    assert(o.left == .12 && o.right == .12 && !s.heading_locked);
    o=SerialDrive_Step(&s,.12,0,NAN,true,20,440,0);
    assert(o.mode == SERIAL_STOP && o.fault == 2);
    o=SerialDrive_Step(&s,.12,0,0,true,101,460,0);
    assert(o.mode == SERIAL_STOP && o.fault == 2);
    SerialDrive_Init(&s);
    o=SerialDrive_Step(&s,.12,.5,0,false,20,20,0);
    assert(o.mode == SERIAL_CURVE && o.left < o.right);
    SerialDrive_Init(&s);
    for(int i=0;i<2000;i++) o=SerialDrive_Step(&s,.35,0,2,true,20,(uint32_t)(i*20),0);
    assert(fabs(s.integral) <= .3 && o.left <= .53 && o.right >= .17);
    assert(fabs(s.yaw) <= 3.141593);
    puts("serial drive: all checks passed");
}
