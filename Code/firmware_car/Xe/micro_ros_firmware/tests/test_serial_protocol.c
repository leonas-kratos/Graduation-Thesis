#include "../Standalone/serial_control/protocol.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static void feed(SerialDriveParser *p, const char *text, uint32_t now) {
    for (size_t i=0; text[i]; ++i) SerialDriveParser_Feed(p, (uint8_t)text[i], now);
}
int main(void) {
    SerialDriveParser p;
    SerialDriveParser_Init(&p);
    SerialDriveCommand c=SerialDriveParser_Get(&p, 0);
    assert(!c.received && c.linear == 0 && c.angular == 0);
    feed(&p, "CMD,VEL,0.36,", 0);
    assert(!SerialDriveParser_Get(&p,0).received);
    feed(&p, "0\r\n", 0);
    c=SerialDriveParser_Get(&p, 499);
    assert(c.received && c.linear == .36 && c.sequence == 1 && !c.fault);
    c=SerialDriveParser_Get(&p, 500);
    assert(c.linear == 0 && c.angular == 0 && c.fault == 1);
    feed(&p, "CMD,VEL,-0.36,0\n", UINT32_MAX-100);
    c=SerialDriveParser_Get(&p, 100);
    assert(c.linear == -.36 && !c.fault);
    feed(&p, "CMD,STOP\n", 110);
    c=SerialDriveParser_Get(&p, 110);
    assert(c.linear == 0 && c.angular == 0 && !c.fault);
    const char *bad[]={"CMD,VEL,nan,0\n","CMD,VEL,0,inf\n","CMD,VEL,abc,0\n",
        "CMD,VEL,.12,0junk\n","CMD,VEL,.12,0,1\n","CMD,VEL,99,0\n",
        "CMD,VEL,.12,-99\n","UNKNOWN\n"};
    for(size_t i=0;i<sizeof(bad)/sizeof(bad[0]);++i) {
        feed(&p,"CMD,VEL,.12,0\n",200);
        feed(&p,bad[i],210);
        c=SerialDriveParser_Get(&p,210);
        assert(c.linear == 0 && c.angular == 0 && c.fault == 2);
    }
    feed(&p,"CMD,VEL,.12,0\n",300);
    for(size_t i=0;i<SERIAL_LINE_SIZE+10;i++) SerialDriveParser_Feed(&p,'z',310);
    feed(&p,"CMD,VEL,.35,0\n",310); /* Overlong suffix MUST NOT become a command. */
    c=SerialDriveParser_Get(&p,310);
    assert(c.linear == 0 && c.fault == 2);
    feed(&p,"CMD,VEL,.10,1.2\n",320);
    c=SerialDriveParser_Get(&p,320);
    assert(c.linear == .10 && c.angular == 1.2 && !c.fault);
    feed(&p,"CMD,VEL,0,3\n",325);
    assert(SerialDriveParser_Get(&p,325).angular == 3 && !SerialDriveParser_Get(&p,325).fault);
    feed(&p,"w\n",330);
    assert(SerialDriveParser_Get(&p,330).linear == .12);
    feed(&p,"s\n",340);
    assert(SerialDriveParser_Get(&p,340).linear == -.12);
    feed(&p,"a\n",350);
    assert(SerialDriveParser_Get(&p,350).angular == 1.2);
    feed(&p,"d\n",360);
    assert(SerialDriveParser_Get(&p,360).angular == -1.2);
    feed(&p," \n",370);
    assert(SerialDriveParser_Get(&p,370).linear == 0 && SerialDriveParser_Get(&p,370).angular == 0);
    puts("serial parser: all checks passed");
}
