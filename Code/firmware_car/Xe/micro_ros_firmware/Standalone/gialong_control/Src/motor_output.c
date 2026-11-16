/* Convert logical vehicle directions to the mounted motors' pin polarity.
 * Apply this once to velocity and pivot PWM; telemetry stays vehicle-relative. */
#include "project/actuator/motor.h"
#include "project/kinematics.h"
#include "cmsis_os2.h"
#include <stdbool.h>
#include <stdint.h>

#define MOTOR_DIRECTION (-1.0)
#define PIVOT_PWM_RISE_PER_SECOND 250.0
#define PIVOT_PWM_FALL_PER_SECOND 400.0
#define PIVOT_REVERSE_PAUSE_MS 80u

typedef struct {
    double pwm;
    uint32_t tick, zero_since;
    int direction;
    bool initialized;
} PivotRamp;

static PivotRamp g_left_ramp, g_right_ramp;

#define STRAIGHT_SPEED_KP 18.0
#define STRAIGHT_SPEED_KI 16.0
#define STRAIGHT_SPEED_INTEGRAL_LIMIT 8.0
#define STRAIGHT_SPEED_CORRECTION_LIMIT 12.0
#define STRAIGHT_SPEED_FILTER_SECONDS 0.08

static bool g_straight_feedback;
static double g_feedback_dt;
static double g_left_measured, g_right_measured;
static double g_left_speed_integral, g_right_speed_integral;
static int g_left_drive_direction, g_right_drive_direction;

void GialongMotor_UpdateStraightFeedback(double left, double right, double dt, bool enabled) {
    enabled = enabled && isfinite(left) && isfinite(right) && isfinite(dt);
    g_feedback_dt = fmax(0.0, fmin(dt, 0.05));
    if (!enabled || !g_straight_feedback) {
        g_left_speed_integral = g_right_speed_integral = 0;
        g_left_drive_direction = g_right_drive_direction = 0;
        g_left_measured = left;
        g_right_measured = right;
    } else {
        const double alpha = g_feedback_dt / (STRAIGHT_SPEED_FILTER_SECONDS + g_feedback_dt);
        g_left_measured += alpha * (left - g_left_measured);
        g_right_measured += alpha * (right - g_right_measured);
    }
    g_straight_feedback = enabled;
}

static double CorrectStraightPwm(double pwm, double target, double measured,
    double *integral, int *previous_direction) {
    if (pwm == 0) { *integral = 0; *previous_direction = 0; return 0; }
    const int direction = target > 0 ? 1 : -1;
    if (direction != *previous_direction) *integral = 0;
    *previous_direction = direction;
    const double error = target - measured;
    *integral = fmax(-STRAIGHT_SPEED_INTEGRAL_LIMIT,
        fmin(STRAIGHT_SPEED_INTEGRAL_LIMIT, *integral + STRAIGHT_SPEED_KI * error * g_feedback_dt));
    const double correction = fmax(-STRAIGHT_SPEED_CORRECTION_LIMIT,
        fmin(STRAIGHT_SPEED_CORRECTION_LIMIT, STRAIGHT_SPEED_KP * error + *integral));
    return fmax(-100.0, fmin(100.0, pwm + correction));
}

/* Keep the pivot ramp synchronized with STOP and the straight-drive output. */
static void TrackPwm(PivotRamp *ramp, double pwm, uint32_t tick) {
    if (pwm == 0 && ramp->pwm != 0) ramp->zero_since = tick;
    if (pwm != 0) ramp->direction = pwm > 0 ? 1 : -1;
    ramp->pwm = pwm;
    ramp->tick = tick;
    ramp->initialized = true;
}

static double SmoothPivotPwm(PivotRamp *ramp, double desired, uint32_t tick) {
    if (!isfinite(desired)) desired = 0;
    desired = fmax(-100.0, fmin(100.0, desired));
    const uint32_t elapsed = ramp->initialized ? tick - ramp->tick : 0;
    const double dt = fmin(elapsed, 50u) / 1000.0;
    ramp->tick = tick;
    ramp->initialized = true;
    if (desired == 0) {
        TrackPwm(ramp, 0, tick); /* STOP and overspeed cuts are immediate. */
        return 0;
    }
    const int direction = desired > 0 ? 1 : -1;
    if (ramp->direction != 0 && direction != ramp->direction) {
        if (ramp->pwm != 0) {
            TrackPwm(ramp, 0, tick);
            return 0;
        }
        if (tick - ramp->zero_since < PIVOT_REVERSE_PAUSE_MS) return 0;
    }
    const double magnitude = fabs(ramp->pwm);
    const double requested = fabs(desired);
    const double rate = requested > magnitude ? PIVOT_PWM_RISE_PER_SECOND : PIVOT_PWM_FALL_PER_SECOND;
    const double next = magnitude + fmax(-rate * dt, fmin(rate * dt, requested - magnitude));
    TrackPwm(ramp, direction * next, tick);
    return ramp->pwm;
}

volatile double g_gialong_left_target, g_gialong_right_target;

static double GialongMotorOutput_LimitAngularVel(double velocity) {
    if (velocity > Actuator_Motor_MAX_ANGULAR_VEL)
        velocity = Actuator_Motor_MAX_ANGULAR_VEL;
    if (velocity < -Actuator_Motor_MAX_ANGULAR_VEL)
        velocity = -Actuator_Motor_MAX_ANGULAR_VEL;
    return velocity;
}

void GialongMotor_SetLeftAngularVel(double velocity) {
    const double limited = GialongMotorOutput_LimitAngularVel(velocity);
    /* Report logical forward; invert only at the hardware boundary. */
    g_gialong_left_target = Kine_AngularVelToLinearVel(limited);
    double pwm = MOTOR_DIRECTION * Actuator_Motor_LeftAngularVelToPwmPercent(MOTOR_DIRECTION * limited);
    if (g_straight_feedback) {
        pwm = CorrectStraightPwm(pwm, g_gialong_left_target, g_left_measured,
            &g_left_speed_integral, &g_left_drive_direction);
        Actuator_Motor_SetLeftPwmPercent(MOTOR_DIRECTION * pwm);
    } else Actuator_Motor_SetLeftAngularVel(MOTOR_DIRECTION * limited);
    TrackPwm(&g_left_ramp, pwm, osKernelGetTickCount());
}

void GialongMotor_SetRightAngularVel(double velocity) {
    const double limited = GialongMotorOutput_LimitAngularVel(velocity);
    g_gialong_right_target = Kine_AngularVelToLinearVel(limited);
    double pwm = MOTOR_DIRECTION * Actuator_Motor_RightAngularVelToPwmPercent(MOTOR_DIRECTION * limited);
    if (g_straight_feedback) {
        pwm = CorrectStraightPwm(pwm, g_gialong_right_target, g_right_measured,
            &g_right_speed_integral, &g_right_drive_direction);
        Actuator_Motor_SetRightPwmPercent(MOTOR_DIRECTION * pwm);
    } else Actuator_Motor_SetRightAngularVel(MOTOR_DIRECTION * limited);
    TrackPwm(&g_right_ramp, pwm, osKernelGetTickCount());
}

void GialongMotor_SetLeftPwmPercent(double percent) {
    if (percent == 0) g_gialong_left_target = 0;
    /* The controller uses this path for STOP. PWM is not a linear speed scale. */
    Actuator_Motor_SetLeftPwmPercent(MOTOR_DIRECTION * percent);
    TrackPwm(&g_left_ramp, percent, osKernelGetTickCount());
}

void GialongMotor_SetRightPwmPercent(double percent) {
    if (percent == 0) g_gialong_right_target = 0;
    Actuator_Motor_SetRightPwmPercent(MOTOR_DIRECTION * percent);
    TrackPwm(&g_right_ramp, percent, osKernelGetTickCount());
}

void GialongMotor_SetRotationPwmPercent(double left_pwm, double right_pwm,
    double left_target, double right_target) {
    g_gialong_left_target = left_target;
    g_gialong_right_target = right_target;
    const uint32_t tick = osKernelGetTickCount();
    Actuator_Motor_SetLeftPwmPercent(MOTOR_DIRECTION * SmoothPivotPwm(&g_left_ramp, left_pwm, tick));
    Actuator_Motor_SetRightPwmPercent(MOTOR_DIRECTION * SmoothPivotPwm(&g_right_ramp, right_pwm, tick));
}
