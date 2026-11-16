/* Copied from gialong/Core/Src/project/ros/diff_drive_node.c.
 * Control body below is verbatim; ROS subscriber/executor replaced with UART input.
 */
#include "control.h"
#include "motor_observer.h"
#include "project/kinematics.h"
#include "project/sensor/motor_encoder.h"
#include "project/sensor/imu.h"
#include "cmsis_os2.h"
#include <math.h>

#define HEADING_KP         1.80   // Hệ số tỷ lệ sửa hướng lái
#define HEADING_KI         0.40   // Hệ số tích phân triệt tiêu trôi tĩnh
#define HEADING_KD         0.08   // Hệ số vi phân giảm rung lắc (dùng trực tiếp gyro Z)
#define MAX_STEER_CORR     0.18   // Giới hạn sửa vận tốc bánh (m/s)

// Vận tốc bánh tối thiểu khi quay tại chỗ (đảm bảo đủ mô-men thắng ma sát sàn)
#define MIN_ROTATION_SPEED 0.20   // m/s

static double g_cmd_lv = 0.0;
static double g_cmd_av = 0.0;
static uint32_t g_last_cmd_vel_tick = 0;

static double g_latest_vl = 0.0;
static double g_latest_vr = 0.0;

// Trạng thái IMU Heading Lock
static double g_target_yaw = 0.0;
static double g_current_yaw = 0.0;
static bool   g_heading_locked = false;
static double g_heading_integral = 0.0;

void GialongControl_SetCommand(double linear, double angular, uint32_t tick) {
    g_cmd_lv = linear;
    g_cmd_av = angular;
    g_last_cmd_vel_tick = tick;
}

void GialongControl_Step(const double dt) {
    // 1. Đọc vận tốc đo được từ Encoder
    const double wl = Sensor_MotorEncoder_GetLeftAngularVel();
    const double wr = Sensor_MotorEncoder_GetRightAngularVel();
    double vl = Kine_AngularVelToLinearVel(wl);
    if (fabs(vl) > Kine_AngularVelToLinearVel(Actuator_Motor_MAX_ANGULAR_VEL) || isnan(vl)) {
        vl = 0.0;
    }
    double vr = Kine_AngularVelToLinearVel(wr);
    if (fabs(vr) > Kine_AngularVelToLinearVel(Actuator_Motor_MAX_ANGULAR_VEL) || isnan(vr)) {
        vr = 0.0;
    }
    g_latest_vl = vl;
    g_latest_vr = vr;

    // 2. Đọc vận tốc góc trục Z từ cảm biến IMU ICM-20948 (rad/s)
    double gz = 0.0;
    const bool imu_ok = Sensor_Imu_IsReady();
    if (imu_ok) {
        gz = Sensor_Imu_GetGyroZ();
        g_current_yaw += gz * dt;
    }

    // 3. Safety Watchdog & Dừng xe (khi thả phím quá 500ms hoặc lệnh dừng)
    const bool timeout = (g_last_cmd_vel_tick == 0 || (osKernelGetTickCount() - g_last_cmd_vel_tick) > 500);
    const bool stopped = (fabs(g_cmd_lv) < 0.01 && fabs(g_cmd_av) < 0.01);

    if (timeout || stopped) {
        g_heading_locked = false;
        g_heading_integral = 0.0;
        Actuator_Motor_SetLeftPwmPercent(0.0);
        Actuator_Motor_SetRightPwmPercent(0.0);
        return;
    }

    double v_left_target = 0.0;
    double v_right_target = 0.0;

    const bool is_straight = (fabs(g_cmd_lv) >= 0.01 && fabs(g_cmd_av) < 0.01);
    const bool is_rotate   = (fabs(g_cmd_lv) < 0.01 && fabs(g_cmd_av) >= 0.01);

    // =========================================================================
    // CHẾ ĐỘ 1: TIẾN / LÙI THẲNG (STRAIGHT DRIVE) - PID KHÓA HƯỚNG IMU
    // =========================================================================
    if (is_straight) {
        if (imu_ok) {
            // Khi mới bắt đầu nhấn tiến/lùi, khóa góc heading hiện tại làm mốc
            if (!g_heading_locked) {
                g_target_yaw = g_current_yaw;
                g_heading_locked = true;
                g_heading_integral = 0.0;
            }

            // Sai số góc hướng chuẩn hóa trong [-PI, PI]
            double heading_err = g_target_yaw - g_current_yaw;
            while (heading_err > M_PI)  heading_err -= 2.0 * M_PI;
            while (heading_err < -M_PI) heading_err += 2.0 * M_PI;

            // Tích phân sai số có chống bão hòa (anti-windup)
            g_heading_integral += heading_err * dt;
            if (g_heading_integral > 0.3)  g_heading_integral = 0.3;
            if (g_heading_integral < -0.3) g_heading_integral = -0.3;

            // PID Steering Correction (m/s)
            // Nếu xe lệch trái (current_yaw > target_yaw -> heading_err < 0):
            // steer_corr < 0 -> Bánh trái tăng tốc, Bánh phải giảm tốc -> Bẻ lái sang phải bù lại
            double steer_corr = (HEADING_KP * heading_err) + (HEADING_KI * g_heading_integral) - (HEADING_KD * gz);
            if (steer_corr > MAX_STEER_CORR)  steer_corr = MAX_STEER_CORR;
            if (steer_corr < -MAX_STEER_CORR) steer_corr = -MAX_STEER_CORR;

            if (g_cmd_lv > 0.0) {
                // Tiến thẳng
                v_left_target  = g_cmd_lv - steer_corr;
                v_right_target = g_cmd_lv + steer_corr;
            } else {
                // Lùi thẳng
                v_left_target  = g_cmd_lv + steer_corr;
                v_right_target = g_cmd_lv - steer_corr;
            }
        } else {
            // Trường hợp không có IMU: phát lệnh vận tốc đều cho 2 bánh
            v_left_target  = g_cmd_lv;
            v_right_target = g_cmd_lv;
        }
    }
    // =========================================================================
    // CHẾ ĐỘ 2: QUAY TẠI CHỖ (IN-PLACE ROTATION - PHÍM J / L)
    // =========================================================================
    else if (is_rotate) {
        g_heading_locked = false;
        g_heading_integral = 0.0;

        // Vận tốc dài tương ứng vận tốc góc yêu cầu: v = omega * (B / 2)
        double rot_speed = fabs(g_cmd_av) * (Kine_WHEEL_BASE / 2.0);
        if (rot_speed < MIN_ROTATION_SPEED) {
            rot_speed = MIN_ROTATION_SPEED;
        }

        if (g_cmd_av > 0.0) {
            // Quay trái (CCW): Bánh trái lùi, bánh phải tiến
            v_left_target  = -rot_speed;
            v_right_target = +rot_speed;
        } else {
            // Quay phải (CW): Bánh trái tiến, bánh phải lùi
            v_left_target  = +rot_speed;
            v_right_target = -rot_speed;
        }
    }
    // =========================================================================
    // CHẾ ĐỘ 3: VỪA CHẠY VỪA CUA (CURVED DRIVE)
    // =========================================================================
    else {
        g_heading_locked = false;
        g_heading_integral = 0.0;

        const double v_diff = g_cmd_av * (Kine_WHEEL_BASE / 2.0);
        v_left_target  = g_cmd_lv - v_diff;
        v_right_target = g_cmd_lv + v_diff;
    }

    // 4. Áp đặt trực tiếp vận tốc góc tới bộ điều khiển động cơ qua mô hình feedforward chính xác
    // Đảo dấu để tiến thẳng thành tiến thật (sửa ngược chiều)
    const double w_left  = Kine_LinearVelToAngularVel(v_left_target);
    const double w_right = Kine_LinearVelToAngularVel(v_right_target);

    Actuator_Motor_SetLeftAngularVel(w_left);
    Actuator_Motor_SetRightAngularVel(w_right);
}

void GialongControl_GetMeasuredVel(double *v_left, double *v_right) {
    if (v_left) *v_left = g_latest_vl;
    if (v_right) *v_right = g_latest_vr;
}
void GialongControl_GetCommand(double *cmd_lv, double *cmd_av, uint32_t *last_tick) {
    if (cmd_lv) *cmd_lv = g_cmd_lv;
    if (cmd_av) *cmd_av = g_cmd_av;
    if (last_tick) *last_tick = g_last_cmd_vel_tick;
}
double GialongControl_GetYaw(void) { return g_current_yaw; }
