#!/usr/bin/env python3
"""Subscribe to `servo_ctrl` and send a binary serial frame to the lower controller.

第 1 位（夹爪）支持 0/1/2/3/4 五个档位，映射为 0x00/0xF1/0xF2/0xF3/0xF4；
第 2、3 位为普通开关（0x00/0xFF）；
第 4、5 位为电磁锁，上升沿触发 0.5s 脉冲。

本节点常驻独立运行（不要放进 launch 文件），终身独占串口。
串口上行流中额外解析文本指令：
  start_launch : 启动指定 launch 文件（ros2 launch）
  start_traj   : 调用指定 ROS2 服务（默认 /start_traj std_srvs/srv/Trigger）
  stop         : 向 launch 进程组发送 SIGINT（等价 Ctrl+C）
其余字节照旧作为单片机反馈发布到 feedback 话题。
"""

from __future__ import annotations

import argparse
import importlib
import logging
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
import time

import rclpy
import rclpy.logging
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Float64MultiArray, String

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
# 第一位（夹爪）档位 → 字节映射：0→0x00, 1→0xF1, 2→0xF2, 3→0xF3, 4→0xF4
GRIPPER_LEVEL_BYTES = (0x00, 0xF1, 0xF2, 0xF3, 0xF4)
GRIPPER_INDEX = 0
SERVO_NAMES = [
    '夹爪',
    '储物分割板',
    '引导板',
    '电磁锁1',
    '电磁锁2',
]
LOG_LEVELS = {
    'unset': (logging.NOTSET, rclpy.logging.LoggingSeverity.UNSET),
    'debug': (logging.DEBUG, rclpy.logging.LoggingSeverity.DEBUG),
    'info': (logging.INFO, rclpy.logging.LoggingSeverity.INFO),
    'warn': (logging.WARNING, rclpy.logging.LoggingSeverity.WARN),
    'warning': (logging.WARNING, rclpy.logging.LoggingSeverity.WARN),
    'error': (logging.ERROR, rclpy.logging.LoggingSeverity.ERROR),
    'fatal': (logging.CRITICAL, rclpy.logging.LoggingSeverity.FATAL),
}

# 串口上行文本指令
CMD_START_LAUNCH = b'start_launch'
CMD_START_TRAJ = b'start_traj'
CMD_STOP = b'stop'
CMD_KEYWORDS = (CMD_START_LAUNCH, CMD_START_TRAJ, CMD_STOP)
CMD_RAW_MAX = 1024  # 指令暂存缓冲上限（异常情况下强制刷入反馈）


def load_srv_type(type_str: str):
    """'std_srvs/srv/Trigger' -> Trigger 类"""
    pkg, sep, name = type_str.partition('/srv/')
    if not sep:
        raise ValueError(f'服务类型格式错误: {type_str}，应为 pkg/srv/Name')
    module = importlib.import_module(f'{pkg}.srv')
    return getattr(module, name)


class ServoController(Node):
    def __init__(self):
        super().__init__('servo_controller')

        self.declare_parameter('topic_name', '/servo_ctrl')
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('timeout', 1)
        self.declare_parameter('reconnect_interval', 2.0)
        self.declare_parameter('feedback_topic', '/servo_feedback')
        self.declare_parameter('feedback_timeout', 10.0)
        self.declare_parameter('feedback_poll_interval', 0.005)
        self.declare_parameter('feedback_idle_gap', 0.02)
        self.declare_parameter('feedback_max_bytes', 64)
        self.declare_parameter('clear_input_before_send', False)
        # 指令调度相关参数
        # self.declare_parameter('launch_pkg', 'qzj_bringup')
        # self.declare_parameter('launch_file', 'qzj_start_all.launch.py')
        self.declare_parameter('launch_pkg', 'qzj_description')
        self.declare_parameter('launch_file', 'display_fake_hardware.launch.py')
        self.declare_parameter('launch_extra', '')
        self.declare_parameter('service_name', '/start_traj')
        self.declare_parameter('service_type', 'std_srvs/srv/Trigger')
        self.declare_parameter('cmd_debounce', 1.0)

        self.topic_name = self.get_parameter('topic_name').value
        self.port = self.get_parameter('port').value
        self.baudrate = int(self.get_parameter('baudrate').value)
        self.timeout = float(self.get_parameter('timeout').value)
        self.reconnect_interval = float(
            self.get_parameter('reconnect_interval').value
        )
        self.feedback_topic = self.get_parameter('feedback_topic').value
        self.feedback_timeout = float(self.get_parameter('feedback_timeout').value)
        self.feedback_poll_interval = float(
            self.get_parameter('feedback_poll_interval').value
        )
        self.feedback_idle_gap = float(self.get_parameter('feedback_idle_gap').value)
        self.feedback_max_bytes = int(self.get_parameter('feedback_max_bytes').value)
        self.clear_input_before_send = bool(
            self.get_parameter('clear_input_before_send').value
        )
        self.launch_pkg = self.get_parameter('launch_pkg').value
        self.launch_file = self.get_parameter('launch_file').value
        self.launch_extra = self.get_parameter('launch_extra').value
        self.service_name = self.get_parameter('service_name').value
        self.cmd_debounce = float(self.get_parameter('cmd_debounce').value)

        self._serial = None
        self._serial_lock = threading.Lock()
        self._last_reconnect_attempt = 0.0
        self._reader_thread = None
        self._reader_running = threading.Event()
        self._feedback_buffer = bytearray()
        self._feedback_buffer_lock = threading.Lock()
        self._last_feedback_rx_time = 0.0
        self._awaiting_feedback_deadline = None
        self._awaiting_feedback_warned = False

        # 指令解析暂存（仅 reader 线程访问）
        self._cmd_raw = bytearray()
        self._last_cmd_time = {}

        # launch 子进程管理
        self._launch_proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()

        # start_traj 服务客户端
        self._srv_type = load_srv_type(self.get_parameter('service_type').value)
        self._srv_client = self.create_client(self._srv_type, self.service_name)

        # 电磁锁脉冲控制状态
        # _last_values[0] ∈ {0,1,2,3,4}（夹爪档位），其余 ∈ {0,1}
        self._last_values = [0] * SERVO_COUNT
        self._lock_off_timers = [None, None]  # 对应电磁锁1、电磁锁2

        self.feedback_pub = self.create_publisher(String, self.feedback_topic, 10)
        self._subscription = self.create_subscription(
            Float64MultiArray,
            self.topic_name,
            self.servo_callback,
            10,
        )

        self._launch_watchdog_timer = self.create_timer(0.2, self._launch_watchdog)

        self.get_logger().info(
            f'等待话题 {self.topic_name}，串口 {self.port}，baud={self.baudrate}，'
            f'反馈话题 {self.feedback_topic}，'
            f'launch={self.launch_pkg}/{self.launch_file}，'
            f'服务={self.service_name}'
        )
        self._open_serial()

    # ---------------- 串口管理 ----------------

    def _open_serial(self) -> bool:
        self._last_reconnect_attempt = time.monotonic()

        if serial is None:
            self.get_logger().error(
                f'pyserial 不可用，无法打开串口: {SERIAL_IMPORT_ERROR}'
            )
            return False

        try:
            with self._serial_lock:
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
        self._start_reader_thread()
        return True

    def _ensure_serial(self) -> bool:
        if self._serial is not None and getattr(self._serial, 'is_open', False):
            return True

        now = time.monotonic()
        if now - self._last_reconnect_attempt < self.reconnect_interval:
            return False

        return self._open_serial()

    def _start_reader_thread(self):
        thread = self._reader_thread
        if thread is not None and thread.is_alive():
            return

        self._reader_running.set()
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name='servo_serial_reader',
            daemon=True,
        )
        self._reader_thread.start()

    def _stop_reader_thread(self):
        self._reader_running.clear()
        thread = self._reader_thread
        if thread is None:
            return

        if thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._reader_thread = None

    def _close_serial(self):
        # 取消未完成的电磁锁关闭定时器
        for idx, timer in enumerate(self._lock_off_timers):
            if timer is not None and timer.is_alive():
                timer.cancel()
                self.get_logger().debug(f'已取消电磁锁{idx + 1}关闭定时器')
        self._lock_off_timers = [None, None]

        self._stop_reader_thread()

        with self._serial_lock:
            if self._serial is None:
                return

            try:
                self._serial.close()
            finally:
                self._serial = None

    # ---------------- 指令解析（串口上行流） ----------------

    def _append_feedback(self, data: bytes):
        with self._feedback_buffer_lock:
            self._feedback_buffer.extend(data)
            self._last_feedback_rx_time = time.monotonic()
            self._awaiting_feedback_deadline = None
            self._awaiting_feedback_warned = False

    def _extract_commands(self):
        """从 _cmd_raw 中剥离指令文本，其余字节转入反馈缓冲。

        支持指令跨多次读取分包到达：缓冲末尾若是某指令的前缀则保留不刷。
        """
        while True:
            best_idx, best_kw = -1, None
            for kw in CMD_KEYWORDS:
                idx = self._cmd_raw.find(kw)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx, best_kw = idx, kw

            if best_kw is not None:
                prefix = bytes(self._cmd_raw[:best_idx])
                del self._cmd_raw[:best_idx + len(best_kw)]
                if prefix:
                    self._append_feedback(prefix)
                self._dispatch_command(best_kw)
                continue

            # 无完整指令：末尾保留可能是指令前缀的字节，其余刷入反馈
            keep = 0
            for kw in CMD_KEYWORDS:
                for length in range(len(kw) - 1, 0, -1):
                    if len(self._cmd_raw) >= length \
                            and self._cmd_raw.endswith(kw[:length]):
                        keep = max(keep, length)
                        break

            flush_len = len(self._cmd_raw) - keep
            if len(self._cmd_raw) > CMD_RAW_MAX:
                # 异常保护：长时间匹配不到指令，全部刷入反馈
                flush_len, keep = len(self._cmd_raw), 0
            if flush_len > 0:
                self._append_feedback(bytes(self._cmd_raw[:flush_len]))
                del self._cmd_raw[:flush_len]
            return

    def _dispatch_command(self, kw: bytes):
        now = time.monotonic()
        if now - self._last_cmd_time.get(kw, 0.0) < self.cmd_debounce:
            return  # 防抖
        self._last_cmd_time[kw] = now

        if kw == CMD_START_LAUNCH:
            self.get_logger().info('收到串口指令 start_launch，启动 launch')
            self._start_launch()
        elif kw == CMD_START_TRAJ:
            self.get_logger().info('收到串口指令 start_traj，调用服务')
            self._call_start_traj()
        elif kw == CMD_STOP:
            self.get_logger().info('收到串口指令 stop，终止 launch')
            self._stop_launch()

    # ---------------- launch 子进程管理 ----------------

    def _start_launch(self):
        with self._proc_lock:
            if self._launch_proc is not None and self._launch_proc.poll() is None:
                self.get_logger().warn('launch 已在运行，忽略 start_launch')
                return
            cmd = ['ros2', 'launch', self.launch_pkg, self.launch_file]
            if self.launch_extra:
                cmd += shlex.split(self.launch_extra)
            self.get_logger().info(f'执行: {" ".join(cmd)}')
            # start_new_session=True → 独立进程组，stop 时可整组 SIGINT
            self._launch_proc = subprocess.Popen(cmd, start_new_session=True)

    def _stop_launch(self):
        with self._proc_lock:
            proc = self._launch_proc
            if proc is None or proc.poll() is not None:
                self.get_logger().warn('当前没有运行中的 launch')
                return
            pgid = os.getpgid(proc.pid)
            self.get_logger().info(f'向 launch 进程组 {pgid} 发送 SIGINT')
            os.killpg(pgid, signal.SIGINT)
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.get_logger().warn('SIGINT 未退出，发送 SIGTERM')
                os.killpg(pgid, signal.SIGTERM)
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.get_logger().warn('SIGTERM 未退出，发送 SIGKILL')
                    os.killpg(pgid, signal.SIGKILL)
                    proc.wait(timeout=3.0)
            self.get_logger().info(f'launch 已退出，返回码 {proc.returncode}')

    def _launch_watchdog(self):
        proc = self._launch_proc
        if proc is not None and proc.poll() is not None:
            self.get_logger().info(
                f'launch 进程已结束，返回码 {proc.returncode}'
            )
            self._launch_proc = None

    # ---------------- start_traj 服务调用 ----------------

    def _call_start_traj(self):
        if not self._srv_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error(
                f'服务 {self.service_name} 不可用（launch 未启动？）'
            )
            return
        future = self._srv_client.call_async(self._srv_type.Request())

        def _done(fut):
            try:
                resp = fut.result()
                self.get_logger().info(
                    f'服务返回: success={getattr(resp, "success", "?")} '
                    f'message="{getattr(resp, "message", "")}"'
                )
            except Exception as exc:
                self.get_logger().error(f'服务调用失败: {exc}')

        future.add_done_callback(_done)

    # ---------------- 舵机帧编解码（原有逻辑不变） ----------------

    def _normalize_values(self, data):
        """解析输入：第 1 位归一化为 0/1/2/3/4，其余位归一化为 0/1。"""
        if len(data) < SERVO_COUNT:
            raise ValueError(f'servo_ctrl 至少需要 {SERVO_COUNT} 个数值')

        if len(data) > SERVO_COUNT:
            self.get_logger().warn(
                f'servo_ctrl 收到 {len(data)} 个值，只使用前 {SERVO_COUNT} 个'
            )

        values = []
        for index, raw_value in enumerate(data[:SERVO_COUNT]):
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError(f'第 {index + 1} 位不是有限数值: {raw_value}')

            if index == GRIPPER_INDEX:
                values.append(self._normalize_gripper_level(value))
            else:
                values.append(self._normalize_binary_flag(index, value))

        return values

    def _normalize_gripper_level(self, value: float) -> int:
        """第 1 位（夹爪）：接受 0/1/2/3/4，非严格值就近取整并钳位到 [0, 4]。"""
        for level in range(len(GRIPPER_LEVEL_BYTES)):
            if abs(value - level) <= 1e-6:
                return level

        level = min(max(int(round(value)), 0), len(GRIPPER_LEVEL_BYTES) - 1)
        self.get_logger().warn(
            f'servo_ctrl 第 1 位 {value} 不是严格的 0/1/2/3/4，按 {level} 处理'
        )
        return level

    def _normalize_binary_flag(self, index: int, value: float) -> int:
        """其余位：接受 0/1，非严格值按 0.5 阈值取整。"""
        if abs(value - 0.0) <= 1e-6:
            return 0
        if abs(value - 1.0) <= 1e-6:
            return 1

        flag = 1 if value >= 0.5 else 0
        self.get_logger().warn(
            f'servo_ctrl 第 {index + 1} 位 {value} 不是严格的 0/1，'
            f'按 {flag} 处理'
        )
        return flag

    @staticmethod
    def _value_to_byte(index: int, value: int) -> int:
        """逻辑值 → 帧字节：第 1 位 0~4 → 0x00~0xF4，其余 0/1 → 0x00/0xFF。"""
        if index == GRIPPER_INDEX:
            return GRIPPER_LEVEL_BYTES[value]
        return 0xFF if value else 0x00

    @staticmethod
    def _byte_to_state(index: int, byte: int) -> int:
        """帧字节 → 显示用逻辑值（仅用于日志）。"""
        if index == GRIPPER_INDEX and byte in GRIPPER_LEVEL_BYTES:
            return GRIPPER_LEVEL_BYTES.index(byte)
        return 1 if byte == 0xFF else 0

    @staticmethod
    def _frame_to_hex(frame: bytes) -> str:
        return ' '.join(f'0x{byte:02X}' for byte in frame)

    @staticmethod
    def _frame_to_ascii(frame: bytes) -> str:
        return ''.join(chr(byte) if 32 <= byte <= 126 else '.' for byte in frame)

    def _clear_input_buffer(self):
        with self._serial_lock:
            if self._serial is None:
                return

            try:
                reset_input_buffer = getattr(self._serial, 'reset_input_buffer', None)
                if reset_input_buffer is not None:
                    reset_input_buffer()
            except Exception as exc:  # pragma: no cover - depends on hardware
                self.get_logger().warn(f'清空串口接收缓冲失败: {exc}')

    def _publish_feedback(self, feedback: bytes):
        msg = String()
        msg.data = (
            f'hex={self._frame_to_hex(feedback)} '
            f'ascii="{self._frame_to_ascii(feedback)}"'
        )
        self.feedback_pub.publish(msg)
        self.get_logger().info(f'收到单片机反馈: {msg.data}')

    def _reader_loop(self):
        while self._reader_running.is_set():
            serial_obj = self._serial
            if serial_obj is None or not getattr(serial_obj, 'is_open', False):
                self._flush_feedback_buffer_if_idle(force=False)
                time.sleep(self.feedback_poll_interval)
                continue

            try:
                with self._serial_lock:
                    waiting = int(getattr(serial_obj, 'in_waiting', 0))
                    if waiting > 0:
                        to_read = min(waiting, self.feedback_max_bytes)
                        data = serial_obj.read(to_read)
                    else:
                        data = b''
            except Exception as exc:  # pragma: no cover - depends on hardware
                self.get_logger().error(f'串口接收失败: {exc}')
                self._close_serial()
                continue

            if data:
                # 先入指令暂存，剥离 start_launch/start_traj/stop 后剩余进反馈
                self._cmd_raw.extend(data)
                self._extract_commands()
            else:
                self._flush_feedback_buffer_if_idle(force=False)
                self._warn_if_feedback_timeout()

            time.sleep(self.feedback_poll_interval)

    def _flush_feedback_buffer_if_idle(self, force: bool = False):
        if self.feedback_idle_gap <= 0.0 and not force:
            return

        now = time.monotonic()
        with self._feedback_buffer_lock:
            if not self._feedback_buffer:
                return
            if not force and now - self._last_feedback_rx_time < self.feedback_idle_gap:
                return
            feedback = bytes(self._feedback_buffer)
            self._feedback_buffer.clear()

        self._publish_feedback(feedback)

    def _warn_if_feedback_timeout(self):
        deadline = self._awaiting_feedback_deadline
        if deadline is None or self._awaiting_feedback_warned:
            return

        if time.monotonic() >= deadline:
            self._awaiting_feedback_warned = True
            self.get_logger().warn(
                f'{self.feedback_timeout:.3f}s 内未收到单片机反馈'
            )

    def _send_frame(self, payload: list, note: str = "") -> None:
        """构建并发送一帧数据（payload 为 5 字节列表）"""
        frame = bytes([FRAME_HEADER, *payload, FRAME_TAIL])

        if not self._ensure_serial():
            self.get_logger().error('串口未就绪，命令未发送')
            return

        try:
            if self.clear_input_before_send:
                self._clear_input_buffer()
            with self._serial_lock:
                self._serial.write(frame)
                self._serial.flush()
        except Exception as exc:  # pragma: no cover - depends on hardware
            self.get_logger().error(f'串口发送失败: {exc}')
            self._close_serial()
            return

        state_text = ' '.join(
            f'{name}={self._byte_to_state(index, byte)}'
            for index, (name, byte) in enumerate(zip(SERVO_NAMES, payload))
        )
        prefix = f'[{note}] ' if note else ''
        self.get_logger().info(
            f'{prefix}已发送: {self._frame_to_hex(frame)} | {state_text}'
        )
        self._awaiting_feedback_deadline = (
            time.monotonic() + self.feedback_timeout
            if self.feedback_timeout > 0.0
            else None
        )
        self._awaiting_feedback_warned = False

    def _send_lock_off(self, lock_index: int) -> None:
        """0.5s 后发送电磁锁关闭帧（对应位强制为 0x00，其余位按最近状态重建）"""
        # lock_index: 0=电磁锁1(对应 payload 索引3), 1=电磁锁2(对应 payload 索引4)
        payload = []
        for i in range(SERVO_COUNT):
            if i == 3 + lock_index:
                payload.append(0x00)
                self._last_values[i] = 0  # 更新状态为关闭
            else:
                payload.append(self._value_to_byte(i, self._last_values[i]))

        self._send_frame(payload, note=f'电磁锁{lock_index + 1}脉冲结束')

    def servo_callback(self, msg: Float64MultiArray):
        try:
            values = self._normalize_values(msg.data)
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return

        # 构建 payload：
        # 第 1 位：0/1/2/3/4 → 0x00/0xF1/0xF2/0xF3/0xF4
        # 第 2、3 位：正常 0/1 → 0x00/0xFF
        # 第 4、5 位：电磁锁上升沿脉冲
        payload = []
        for i in range(SERVO_COUNT):
            if i < 3:
                payload.append(self._value_to_byte(i, values[i]))
            else:
                # 后2位电磁锁：仅 0→1 上升沿时置 FF，并启动 0.5s 关闭定时器
                if values[i] == 1 and self._last_values[i] == 0:
                    payload.append(0xFF)
                    lock_idx = i - 3
                    timer = threading.Timer(0.5, self._send_lock_off, args=(lock_idx,))
                    timer.daemon = True
                    timer.start()
                    self._lock_off_timers[lock_idx] = timer
                    self.get_logger().info(
                        f'检测到电磁锁{lock_idx + 1}上升沿，0.5s 后自动关闭'
                    )
                else:
                    payload.append(0x00)

        self._send_frame(payload, note='指令帧')

        # 更新上一次状态
        self._last_values = values[:]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Subscribe to servo_ctrl and send a binary serial frame to the lower controller.',
    )
    parser.add_argument('--log-level', default='info', help='日志等级（debug/info/warn/error/fatal）')
    return parser


def configure_logging(log_level: str) -> rclpy.logging.LoggingSeverity:
    key = log_level.lower()
    if key not in LOG_LEVELS:
        valid_levels = ', '.join(sorted(LOG_LEVELS))
        raise ValueError(f'Unsupported log level "{log_level}". Choose from: {valid_levels}')

    python_level, ros_level = LOG_LEVELS[key]
    logging.basicConfig(
        level=python_level,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )
    return ros_level


def main(args=None):
    argv = sys.argv if args is None else [sys.argv[0], *args]
    parser = build_arg_parser()
    cli_args = parser.parse_args(remove_ros_args(argv)[1:])
    try:
        ros_log_level = configure_logging(cli_args.log_level)
    except ValueError as exc:
        parser.error(str(exc))

    rclpy.init(args=argv)
    node = ServoController()
    node.get_logger().set_level(ros_log_level)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_launch()   # 节点自身退出时连带终止 launch
        node._close_serial()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()