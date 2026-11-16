/* Adapted from leonas/firmware_serial/Core/Src/project/serial_comm.c. */
#include "protocol.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void SerialParserCommit(SerialDriveParser *p, double linear, double angular,
                               uint32_t now, uint32_t fault) {
    p->command = (SerialDriveCommand){linear, angular,
        p->command.sequence + 1, now, fault, true};
}

static void SerialParserLine(SerialDriveParser *p, uint32_t now) {
    p->line[p->length] = '\0';
    while (p->length && p->line[p->length - 1] == ' ') p->line[--p->length] = '\0';
    const char *line = p->line;
    double lv = 0, av = 0;
    bool valid = true;
    if (strcmp(line, "CMD,STOP") == 0 || strcmp(line, "x") == 0 ||
        strcmp(line, "X") == 0 || !p->length) {
        /* Space is STOP, even after trimming. */
    } else if (strcmp(line, "w") == 0 || strcmp(line, "W") == 0) lv = .12;
    else if (strcmp(line, "s") == 0 || strcmp(line, "S") == 0) lv = -.12;
    else if (strcmp(line, "a") == 0 || strcmp(line, "A") == 0) av = 1.2;
    else if (strcmp(line, "d") == 0 || strcmp(line, "D") == 0) av = -1.2;
    else if (strncmp(line, "CMD,VEL,", 8) == 0) {
        char *end = NULL;
        const char *start = line + 8;
        lv = strtod(start, &end);
        valid = end != start && *end == ',';
        if (valid) {
            start = end + 1;
            av = strtod(start, &end);
            valid = end != start && *end == '\0';
        }
        valid = valid && isfinite(lv) && isfinite(av) &&
            fabs(lv) <= SERIAL_MAX_LINEAR_SPEED && fabs(av) <= 3;
    } else valid = false;
    SerialParserCommit(p, valid ? lv : 0, valid ? av : 0, now, valid ? 0 : 2);
}

void SerialDriveParser_Init(SerialDriveParser *parser) {
    memset(parser, 0, sizeof(*parser));
}

void SerialDriveParser_Feed(SerialDriveParser *p, uint8_t byte, uint32_t now) {
    if (byte == '\r' || byte == '\n') {
        if (!p->dropping && p->length) SerialParserLine(p, now);
        p->length = 0;
        p->dropping = false;
    } else if (!p->dropping) {
        if (p->length < SERIAL_LINE_SIZE - 1 && byte >= 32 && byte < 127) {
            p->line[p->length++] = (char)byte;
        } else {
            /* Do not turn an oversized/corrupt frame suffix into a valid command. */
            p->dropping = true;
            p->length = 0;
            SerialParserCommit(p, 0, 0, now, 2);
        }
    }
}

SerialDriveCommand SerialDriveParser_Get(const SerialDriveParser *p, uint32_t now) {
    SerialDriveCommand command = p->command;
    if (!command.received || (uint32_t)(now - command.tick) >= SERIAL_COMMAND_TIMEOUT_MS) {
        command.linear = command.angular = 0;
        command.fault = 1;
    }
    return command;
}
