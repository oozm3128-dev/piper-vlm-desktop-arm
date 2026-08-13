#!/usr/bin/env python3
"""用户指令发送工具（带 planner 确认重试）

使用方式:
  ros2 run piper_vlm_bringup send_command "把球拿起来放到右边"
  或:
  python3 send_command.py "把球拿起来放到右边"

可靠性设计（修复 DDS 偶发丢指令）：
- RMW discovery 是异步的，先等订阅者建立连接再发
- 发布后订阅 /vlm_status，等待 planner 的 "Processing: <指令>" 确认
- 超时（5s）未确认则重发，最多 3 次，覆盖单条消息偶发丢失
- 收到确认立即停止；planner 端对重复指令只回确认不重复执行，
  因此重试不会导致任务重复执行
"""
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class CommandSender(Node):
    def __init__(self):
        super().__init__("command_sender")
        self._confirmed = False
        self._confirm_text = ""

    def _status_cb(self, msg):
        if msg.data == self._confirm_text:
            self._confirmed = True

    def send(self, text):
        pub = self.create_publisher(String, "user_command", 10)
        self.create_subscription(String, "vlm_status", self._status_cb, 10)
        self._confirm_text = f"Processing: {text}"
        msg = String()
        msg.data = text

        # RMW discovery 异步：等订阅者真正建立连接，避免启动即发丢
        connected = False
        for _ in range(10):
            if pub.get_subscription_count() > 0:
                connected = True
                break
            time.sleep(0.3)
        if not connected:
            self.get_logger().warn("No subscriber connected to user_command")

        # 确认重试：发布后等 planner 的 Processing 确认，超时重发
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            pub.publish(msg)
            self.get_logger().info(
                f"Command sent: '{text}' (attempt {attempt}/{max_attempts}, "
                f"subscriber={'yes' if connected else 'no'})")
            self._confirmed = False
            deadline = time.time() + 5.0
            while time.time() < deadline and not self._confirmed:
                rclpy.spin_once(self, timeout_sec=0.1)
            if self._confirmed:
                self.get_logger().info(f"Planner confirmed: '{text}'")
                time.sleep(0.5)
                return
            self.get_logger().warn(
                f"No planner confirmation within 5s, retrying...")

        self.get_logger().error(
            f"Command not confirmed by planner after "
            f"{max_attempts} attempts: '{text}'")
        time.sleep(0.5)


def main(args=None):
    if args is None:
        args = sys.argv[1:]
    if len(args) == 0:
        print("Usage: send_command.py <自然语言指令>")
        print("Example: send_command.py '把球拿起来放到右边'")
        sys.exit(1)
    command = " ".join(args)
    rclpy.init()
    sender = CommandSender()
    sender.send(command)
    sender.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
