#!/usr/bin/env python3
"""Subscribe to `servo_ctrl` and send a binary serial frame to the lower controller."""

from __future__ import annotations

import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

try:
    import serial
except ImportError as exc:  # pragma: no cover - handled at runtime
    serial = None
    SERIAL_IMPORT_ERROR = exc
else:
    SERIAL_IMPORT_ERROR = None


SERVO_COUNT = 5
FRAME_HEADER = 0x23
FRAME_TAIL = 0x27
SERVO_NAMES = [
    '储物分割板',
    '夹爪',
    '引导板',
    '电磁锁1',
    '电磁锁2',
]


class ServoController(Node):
    def __init__(self):
        super().__init__('servo_controller')

        self.declare_parameter('topic_name', '/servo_ctrl')
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('timeout', 0.1)
        self.declare_parameter('reconnect_interval', 2.0)

        self.topic_name = self.get_parameter('topic_name').value
        self.port = self.get_parameter('port').value
        self.baudrate = int(self.get_parameter('baudrate').value)
        self.timeout = float(self.get_parameter('timeout').value)
        self.reconnect_interval = float(
            self.get_parameter('reconnect_interval').value
        )

        self._serial = None
        self._last_reconnect_attempt = 0.0

        self._subscription = self.create_subscription(
            Float64MultiArray,
            self.topic_name,
            self.servo_callback,
            10,
        )

        self.get_logger().info(
            f'等待话题 {self.topic_name}，串口 {self.port}，baud={self.baudrate}'
        )
        self._open_serial()

    def _open_serial(self) -> bool:
        self._last_reconnect_attempt = time.monotonic()

        if serial is None:
            self.get_logger().error(
                f'pyserial 不可用，无法打开串口: {SERIAL_IMPORT_ERROR}'
            )
            return False

        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                write_timeout=self.timeout,
            )
        except Exception as exc:  # pragma: no cover - depends on hardware
            self._serial = None
            self.get_logger().error(f'打开串口失败 {self.port}: {exc}')
            return False

        self.get_logger().info(f'串口已打开: {self.port}')
        return True

    def _ensure_serial(self) -> bool:
        if self._serial is not None and getattr(self._serial, 'is_open', False):
            return True

        now = time.monotonic()
        if now - self._last_reconnect_attempt < self.reconnect_interval:
            return False

        return self._open_serial()

    def _close_serial(self):
        if self._serial is None:
            return

        try:
            self._serial.close()
        finally:
            self._serial = None

    def _normalize_flags(self, data):
        if len(data) < SERVO_COUNT:
            raise ValueError(f'servo_ctrl 至少需要 {SERVO_COUNT} 个数值')

        if len(data) > SERVO_COUNT:
            self.get_logger().warn(
                f'servo_ctrl 收到 {len(data)} 个值，只使用前 {SERVO_COUNT} 个'
            )

        flags = []
        for index, raw_value in enumerate(data[:SERVO_COUNT]):
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError(f'第 {index + 1} 位不是有限数值: {raw_value}')

            if abs(value - 0.0) <= 1e-6:
                flags.append(0)
                continue
            if abs(value - 1.0) <= 1e-6:
                flags.append(1)
                continue

            flag = 1 if value >= 0.5 else 0
            self.get_logger().warn(
                f'servo_ctrl 第 {index + 1} 位 {value} 不是严格的 0/1，'
                f'按 {flag} 处理'
            )
            flags.append(flag)

        return flags

    @staticmethod
    def _build_frame(flags):
        payload = [0xFF if flag else 0x00 for flag in flags]
        return bytes([FRAME_HEADER, *payload, FRAME_TAIL])

    @staticmethod
    def _frame_to_hex(frame: bytes) -> str:
        return ' '.join(f'0x{byte:02X}' for byte in frame)

    def servo_callback(self, msg: Float64MultiArray):
        try:
            flags = self._normalize_flags(msg.data)
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return

        frame = self._build_frame(flags)

        if not self._ensure_serial():
            self.get_logger().error('串口未就绪，命令未发送')
            return

        try:
            self._serial.write(frame)
            self._serial.flush()
        except Exception as exc:  # pragma: no cover - depends on hardware
            self.get_logger().error(f'串口发送失败: {exc}')
            self._close_serial()
            return

        state_text = ' '.join(
            f'{name}={flag}' for name, flag in zip(SERVO_NAMES, flags)
        )
        self.get_logger().info(
            f'已发送: {self._frame_to_hex(frame)} | {state_text}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = ServoController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._close_serial()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
