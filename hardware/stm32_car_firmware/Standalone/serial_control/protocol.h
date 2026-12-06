#ifndef BING_SERIAL_PROTOCOL_H
#define BING_SERIAL_PROTOCOL_H
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#define SERIAL_COMMAND_TIMEOUT_MS 500u
#define SERIAL_LINE_SIZE 128u
#define SERIAL_MAX_LINEAR_SPEED 0.36
typedef struct {
    double linear, angular;
    uint32_t sequence, tick, fault;
    bool received;
} SerialDriveCommand;
typedef struct {
    char line[SERIAL_LINE_SIZE];
    size_t length;
    bool dropping;
    SerialDriveCommand command;
} SerialDriveParser;
void SerialDriveParser_Init(SerialDriveParser *parser);
void SerialDriveParser_Feed(SerialDriveParser *parser, uint8_t byte, uint32_t now);
SerialDriveCommand SerialDriveParser_Get(const SerialDriveParser *parser, uint32_t now);
#endif
