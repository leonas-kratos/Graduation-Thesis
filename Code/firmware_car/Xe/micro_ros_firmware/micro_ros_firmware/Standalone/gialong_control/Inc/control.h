#ifndef GIALONG_CONTROL_H
#define GIALONG_CONTROL_H
#include <stdint.h>
void GialongControl_SetCommand(double linear, double angular, uint32_t tick);
void GialongControl_Step(double dt);
void GialongControl_GetMeasuredVel(double *left, double *right);
void GialongControl_GetCommand(double *linear, double *angular, uint32_t *tick);
double GialongControl_GetYaw(void);
#endif
