#!/usr/bin/env python3
"""Start a new Pi mapping session before opening RViz on the PC."""
import sys

import rclpy
from std_srvs.srv import Trigger


def main():
    rclpy.init()
    node = rclpy.create_node('rviz_new_mapping_session')
    try:
        client = node.create_client(Trigger, '/agv/reset_map')
        if not client.wait_for_service(timeout_sec=15):
            print('Pi mapping service unavailable. Run make terminal on the Pi first.', file=sys.stderr)
            return 1
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=10)
        if not future.done() or future.result() is None or not future.result().success:
            print('Failed to reset the Pi map; RViz was not started.', file=sys.stderr)
            return 1
        print(future.result().message, flush=True)
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
