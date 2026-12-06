#include <stdint.h>
#include <stdbool.h>
#include "usart.h"
extern volatile uint32_t g_rx_byte_count;
extern volatile int g_debug_spin_rc;
extern volatile int g_debug_take_rc;
extern volatile uint32_t g_debug_cb_count;
#include "project/ros/vel_node.h"
#include "project/actuator/motor.h"
#include "project/kinematics.h"
#include "project/ros/global.h"
#include "project/ros/diff_drive_node.h"
#include "project/sensor/imu.h"
#include "project/utility.h"

#include "geometry_msgs/msg/twist_stamped.h"
#include "rclc/node.h"
#include "rclc/publisher.h"
#include "cmsis_os2.h"

#include <math.h>

#define NODE_NAME "vel_encoder_node"

static rcl_node_t g_node = { 0 };
static rcl_publisher_t g_vel_data_pub = { 0 };

void Ros_VelNode_Init(void) {
    rclc_node_init_default(&g_node, NODE_NAME, "", Ros_GetSupportStruct());
    rclc_publisher_init_best_effort(
        &g_vel_data_pub, &g_node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(geometry_msgs, msg, TwistStamped),
        Ros_VelNode_VEL_DATA_TOPIC
    );
}

void Ros_VelNode_PublishVel(void) {
    double vl = 0.0;
    double vr = 0.0;
    Ros_DiffDriveNode_GetMeasuredVel(&vl, &vr);

    double cmd_lv = 0.0;
    double cmd_av = 0.0;
    uint32_t last_tick = 0;
    Ros_DiffDriveNode_GetDebug(&cmd_lv, &cmd_av, &last_tick);

    double linear = 0.0;
    double angular = 0.0;

    const bool is_rotating = (fabs(cmd_lv) < 0.01 && fabs(cmd_av) >= 0.01);
    const bool is_straight = (fabs(cmd_lv) >= 0.01 && fabs(cmd_av) < 0.01);
    const bool is_curved   = (fabs(cmd_lv) >= 0.01 && fabs(cmd_av) >= 0.01);

    if (is_rotating) {
        linear = 0.0;
        if (fabs(vr) > 0.02 || fabs(vl) > 0.02) {
            angular = (fabs(vl) > 0.01) ? (vr - vl) / Kine_WHEEL_BASE : (2.0 * vr) / Kine_WHEEL_BASE;
        } else {
            angular = cmd_av;
        }
    } else if (is_straight) {
        if (fabs(vr) > 0.02 || fabs(vl) > 0.02) {
            linear = (fabs(vl) > 0.01) ? (vl + vr) / 2.0 : vr;
        } else {
            linear = cmd_lv;
        }
        angular = 0.0;
    } else if (is_curved) {
        if (fabs(vr) > 0.02 || fabs(vl) > 0.02) {
            linear = (fabs(vl) > 0.01) ? (vl + vr) / 2.0 : vr;
        } else {
            linear = cmd_lv;
        }
        angular = cmd_av;
    } else {
        linear = 0.0;
        angular = 0.0;
    }

    const geometry_msgs__msg__TwistStamped msg = {
        .header.stamp = Utility_GetRosTimeStamp(),
        .header.frame_id = Utility_MakeStaticRosCString("base_link"),
        .twist.linear.x = linear,
        .twist.linear.y = (double)g_debug_take_rc,
        .twist.linear.z = vr,
        .twist.angular.x = (double)g_debug_cb_count,
        .twist.angular.y = (double)g_rx_byte_count,
        .twist.angular.z = angular,
    };
    (void)rcl_publish(&g_vel_data_pub, &msg, NULL);
}
