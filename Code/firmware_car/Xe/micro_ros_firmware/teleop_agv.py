#!/usr/bin/env python3
import sys
import math
import select
import termios
import tty
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

BANNER = """
======================================================================
  ĐIỀU KHIỂN AGV BẰNG BÀN PHÍM (HỖ TRỢ CẢ PHÍM MŨI TÊN & I/J/K/L)
======================================================================
  Di chuyển:
         [  ↑  ] hoặc [ i ] : Tiến thẳng
  [ ← ] hoặc [ j ]          [ → ] hoặc [ l ] : Xoay tại chỗ (Trái / Phải)
         [  ↓  ] hoặc [ , ] : Lùi thẳng

  Phím rẽ vừa chạy vừa lượn:
    [ u ] : Tiến + Trái      [ o ] : Tiến + Phải
    [ m ] : Lùi + Phải       [ . ] : Lùi + Trái

  Dừng xe:
    [ Phím Cách (Space) ] hoặc [ k ] hoặc [ s ] : DỪNG HẲN

  Tăng/Giảm tốc độ:
    [ w ] / [ x ] : Tăng / Giảm tốc độ tịnh tiến 10%
    [ e ] / [ c ] : Tăng / Giảm tốc độ cua 10%

  [ q ] hoặc [ Ctrl+C ] : Thoát
======================================================================
"""

MOVE_BINDINGS = {
    # Mũi tên & Phím thường
    'UP':    (1.0, 0.0),
    'DOWN':  (-1.0, 0.0),
    'LEFT':  (0.0, 1.0),
    'RIGHT': (0.0, -1.0),
    'i':     (1.0, 0.0),
    ',':     (-1.0, 0.0),
    'j':     (0.0, 1.0),
    'l':     (0.0, -1.0),
    'u':     (1.0, 1.0),
    'o':     (1.0, -1.0),
    'm':     (-1.0, -1.0),
    '.':     (-1.0, 1.0),
}

STOP_KEYS = {'k', 's', ' ', 'K', 'S'}

SPEED_BINDINGS = {
    'w': (1.1, 1.0),
    'x': (0.9, 1.0),
    'e': (1.0, 1.1),
    'c': (1.0, 0.9),
}

def getKey(settings, timeout=0.1):
    tty.setraw(sys.stdin.fileno())
    rlist, _, _ = select.select([sys.stdin], [], [], timeout)
    key = ''
    if rlist:
        key = sys.stdin.read(1)
        if key == '\x1b':  # Chuỗi escape (ví dụ phím mũi tên: \x1b[A)
            extra = sys.stdin.read(2)
            if extra == '[A':
                key = 'UP'
            elif extra == '[B':
                key = 'DOWN'
            elif extra == '[C':
                key = 'RIGHT'
            elif extra == '[D':
                key = 'LEFT'
            else:
                key = '\x1b' + extra
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

WHEEL_BASE = 0.175
WHEEL_RADIUS = 0.034
MOTOR_MIN_RPM = 4.0
MIN_TURN_RATE = (2.0 * WHEEL_RADIUS * MOTOR_MIN_RPM * 2.0 * math.pi / 60.0) / WHEEL_BASE

def main():
    settings = termios.tcgetattr(sys.stdin)
    rclpy.init()
    node = rclpy.create_node('teleop_agv_keyboard')
    
    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE
    )
    pub = node.create_publisher(Twist, '/cmd_vel', qos)

    speed = 0.35      # m/s (tốc độ khởi đầu mượt mà)
    turn = 1.0        # rad/s
    x = 0.0
    th = 0.0
    status = 0

    print(BANNER)
    print(f"-> Tiến/Lùi = {speed:.2f} m/s | Quay tại chỗ = chậm nhất ({MIN_TURN_RATE:.2f} rad/s)\n")

    try:
        while True:
            key = getKey(settings, timeout=0.1)
            
            if key in MOVE_BINDINGS:
                x, th = MOVE_BINDINGS[key]
                status += 1
            elif key in STOP_KEYS:
                x = 0.0
                th = 0.0
                status += 1
            elif key in SPEED_BINDINGS:
                speed = max(0.05, min(1.0, speed * SPEED_BINDINGS[key][0]))
                turn = max(0.1, min(3.0, turn * SPEED_BINDINGS[key][1]))
                print(f"\r[TỐC ĐỘ] Tiến/Lùi = {speed:.2f} m/s | Quay tại chỗ = chậm nhất ({MIN_TURN_RATE:.2f} rad/s) | Cua = {turn:.2f} rad/s       ", end='', flush=True)
                continue
            elif key == 'q' or key == '\x03':  # 'q' hoặc Ctrl+C
                break
            else:
                pass

            # Phát lệnh điều khiển liên tục 10Hz
            twist = Twist()
            twist.linear.x = float(x * speed)
            twist.linear.y = 0.0
            twist.linear.z = 0.0
            twist.angular.x = 0.0
            twist.angular.y = 0.0
            if x == 0.0 and th != 0.0:
                angular_speed = MIN_TURN_RATE
            else:
                angular_speed = turn
            twist.angular.z = float(th * angular_speed)
            pub.publish(twist)

            if status > 0:
                action_str = "DỪNG"
                if x > 0 and th == 0:
                    action_str = "TIẾN THẲNG"
                elif x < 0 and th == 0:
                    action_str = "LÙI THẲNG"
                elif x == 0 and th > 0:
                    action_str = "XOAY TRÁI"
                elif x == 0 and th < 0:
                    action_str = "XOAY PHẢI"
                elif x > 0 and th > 0:
                    action_str = "TIẾN + TRÁI"
                elif x > 0 and th < 0:
                    action_str = "TIẾN + PHẢI"
                elif x < 0 and th < 0:
                    action_str = "LÙI + PHẢI"
                elif x < 0 and th > 0:
                    action_str = "LÙI + TRÁI"

                print(f"\r[ĐANG LÁI] Trạng thái: {action_str:<12} | vx = {twist.linear.x:+.2f} m/s, wz = {twist.angular.z:+.2f} rad/s      ", end='', flush=True)
                status = 0

    except Exception as e:
        print(f"\nLỗi: {e}")

    finally:
        # Gửi lệnh dừng trước khi thoát
        twist = Twist()
        pub.publish(twist)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.destroy_node()
        rclpy.shutdown()
        print("\n\nĐã dừng AGV và thoát chương trình điều khiển.")

if __name__ == '__main__':
    main()
