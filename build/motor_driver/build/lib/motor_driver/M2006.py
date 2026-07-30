#!/usr/bin/env python3
"""
Standalone synchronized DJI M2006 pair controller extracted from motor.py.

This controller always manages two M2006 motors together:
- motor id 1 -> feedback 0x201, current command slot 0
- motor id 2 -> feedback 0x202, current command slot 1

Motor 2 uses reversed raw direction so both motors share the same logical
position target and move synchronously in the same external direction.

The built-in demo uses the preset PID parameters and performs:
1. wait for both motors to come online
2. move forward 10 turns
3. move backward 10 turns
4. repeat until Ctrl+C, or an optional cycle limit is reached
"""

from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import logging
import struct
import threading
import time
from typing import Dict, Iterable, Optional

try:
    import can
except ImportError:  # pragma: no cover
    can = None

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64
except ImportError:  # pragma: no cover
    rclpy = None
    Node = None
    Float64 = None


LOGGER = logging.getLogger(__name__)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def i16(value: int) -> bytes:
    value = int(clamp(value, -32768, 32767))
    return struct.pack(">h", value)


@dataclass
class PIDGains:
    kp: float = 0.0
    ki: float = 0.0
    kd: float = 0.0
    integral_limit: float = 0.0
    output_limit: float = 0.0


class PIDController:
    def __init__(self, gains: PIDGains) -> None:
        self.gains = gains
        self.integral = 0.0
        self.previous_error: Optional[float] = None

    def reset(self) -> None:
        self.integral = 0.0
        self.previous_error = None

    def update(self, error: float, dt: float) -> float:
        if dt <= 0.0:
            dt = 1e-6

        self.integral += error * dt
        if self.gains.integral_limit > 0.0:
            self.integral = clamp(
                self.integral,
                -self.gains.integral_limit,
                self.gains.integral_limit,
            )

        derivative = 0.0
        if self.previous_error is not None:
            derivative = (error - self.previous_error) / dt
        self.previous_error = error

        output = (
            self.gains.kp * error
            + self.gains.ki * self.integral
            + self.gains.kd * derivative
        )
        if self.gains.output_limit > 0.0:
            output = clamp(output, -self.gains.output_limit, self.gains.output_limit)
        return output


@dataclass
class CANBusConfig:
    interface: str = "socketcan"
    channel: str = "can0"
    bitrate: int = 1000000
    receive_own_messages: bool = False


class CANBus:
    """Thin wrapper around python-can."""

    def __init__(self, config: CANBusConfig) -> None:
        if can is None:
            raise RuntimeError("python-can is not installed. Run: pip install python-can")
        self.config = config
        try:
            self.bus = can.Bus(
                interface=config.interface,
                channel=config.channel,
                bitrate=config.bitrate,
                receive_own_messages=config.receive_own_messages,
            )
        except OSError as exc:
            if config.interface == "pcan" and "PCANBasic" in str(exc):
                raise OSError(
                    "PCANBasic library not found: 当前 interface='pcan' 需要 PEAK "
                    "PCAN-Basic 驱动/库。若你的 USB-CAN 不是 PEAK PCAN，请把 "
                    "--interface 和 --channel 改成你的模块对应的 python-can 后端。"
                ) from exc
            if config.interface == "socketcan":
                raise OSError(
                    f"SocketCAN 接口初始化失败: interface='{config.interface}', "
                    f"channel='{config.channel}', bitrate={config.bitrate}. "
                    "如果你使用的是 CANable，请先执行 "
                    "`sudo ip link set can0 up type can bitrate 1000000`，"
                    "并确认脚本使用 `--interface socketcan --channel can0`。"
                ) from exc
            raise
        self._send_lock = threading.Lock()

    def send(self, arbitration_id: int, data: Iterable[int] | bytes) -> None:
        msg = can.Message(
            arbitration_id=arbitration_id,
            data=bytes(data),
            is_extended_id=False,
        )
        with self._send_lock:
            self.bus.send(msg)

    def recv(self, timeout: float = 0.0):
        return self.bus.recv(timeout)

    def shutdown(self) -> None:
        self.bus.shutdown()


@dataclass
class M2006Config:
    logical_id: int
    direction: int
    command_slot: int
    feedback_id: int
    gear_ratio: float = 36.0
    encoder_counts: int = 8192
    current_limit: int = 10000


@dataclass
class M2006State:
    raw_encoder: int = 0
    raw_speed_rpm: int = 0
    raw_current: int = 0
    temperature: int = 0
    total_encoder_counts: int = 0
    position_rev: float = 0.0
    velocity_rps: float = 0.0
    online: bool = False
    last_update_time: float = 0.0
    _last_raw_encoder: Optional[int] = None


class M2006Motor:
    def __init__(self, config: M2006Config) -> None:
        if config.direction not in (-1, 1):
            raise ValueError("M2006 direction must be 1 or -1")
        self.config = config
        self.state = M2006State()

    def update_feedback(self, data: bytes, now: Optional[float] = None) -> None:
        if len(data) < 7:
            return
        now = time.monotonic() if now is None else now

        raw_encoder = struct.unpack(">H", data[0:2])[0]
        raw_speed_rpm = struct.unpack(">h", data[2:4])[0]
        raw_current = struct.unpack(">h", data[4:6])[0]
        temperature = data[6]

        if self.state._last_raw_encoder is None:
            delta = 0
        else:
            delta = raw_encoder - self.state._last_raw_encoder
            half = self.config.encoder_counts // 2
            if delta > half:
                delta -= self.config.encoder_counts
            elif delta < -half:
                delta += self.config.encoder_counts

        self.state._last_raw_encoder = raw_encoder
        self.state.raw_encoder = raw_encoder
        self.state.raw_speed_rpm = raw_speed_rpm
        self.state.raw_current = raw_current
        self.state.temperature = temperature
        self.state.total_encoder_counts += delta

        direction = self.config.direction
        scale = self.config.encoder_counts * self.config.gear_ratio
        self.state.position_rev = direction * self.state.total_encoder_counts / scale
        self.state.velocity_rps = direction * raw_speed_rpm / 60.0 / self.config.gear_ratio
        self.state.online = True
        self.state.last_update_time = now

    def raw_current_command(self, logical_current: float) -> int:
        current = self.config.direction * logical_current
        return int(clamp(current, -self.config.current_limit, self.config.current_limit))

    def get_raw_angle_deg(self) -> float:
        return self.state.raw_encoder * 360.0 / self.config.encoder_counts

    def get_output_angle_deg(self) -> float:
        return self.state.position_rev * 360.0


@dataclass
class M2006PairTarget:
    position_rev: float = 0.0
    velocity_rps: float = 0.0


@dataclass
class M2006PairConfig:
    position_pid: PIDGains = field(
        default_factory=lambda: PIDGains(
            kp=25.0,
            ki=0.0,
            kd=0.0,
            integral_limit=2.0,
            output_limit=8.0,
        )
    )
    velocity_pid: PIDGains = field(
        default_factory=lambda: PIDGains(
            kp=2400.0,
            ki=120.0,
            kd=0.0,
            integral_limit=3.0,
            output_limit=9000.0,
        )
    )
    sync_position_kp: float = 6.0
    sync_velocity_kp: float = 1.0
    max_velocity_rps: float = 8.0
    offline_timeout_sec: float = 0.2


class M2006PairController:
    """Position-loop plus velocity-loop controller for the synchronized pair."""

    def __init__(
        self,
        motor_a: M2006Motor,
        motor_b: M2006Motor,
        config: Optional[M2006PairConfig] = None,
    ) -> None:
        self.motors = (motor_a, motor_b)
        self.config = config or M2006PairConfig()
        self.target = M2006PairTarget()
        self.position_pid = PIDController(self.config.position_pid)
        self.velocity_pids = {
            motor_a.config.logical_id: PIDController(self.config.velocity_pid),
            motor_b.config.logical_id: PIDController(self.config.velocity_pid),
        }
        self._target_lock = threading.Lock()

    def set_target(self, position_rev: float, velocity_rps: float = 0.0) -> None:
        with self._target_lock:
            self.target = M2006PairTarget(position_rev, velocity_rps)

    def reset(self) -> None:
        self.position_pid.reset()
        for pid in self.velocity_pids.values():
            pid.reset()

    def compute_currents(self, dt: float) -> Dict[int, int]:
        now = time.monotonic()
        for motor in self.motors:
            stale = now - motor.state.last_update_time > self.config.offline_timeout_sec
            if not motor.state.online or stale:
                return {motor.config.logical_id: 0 for motor in self.motors}

        with self._target_lock:
            target = self.target

        avg_position = sum(m.state.position_rev for m in self.motors) / 2.0
        avg_velocity = sum(m.state.velocity_rps for m in self.motors) / 2.0

        position_error = target.position_rev - avg_position
        velocity_from_position = self.position_pid.update(position_error, dt)
        base_velocity = target.velocity_rps + velocity_from_position
        base_velocity = clamp(
            base_velocity,
            -self.config.max_velocity_rps,
            self.config.max_velocity_rps,
        )

        currents: Dict[int, int] = {}
        for motor in self.motors:
            position_balance = avg_position - motor.state.position_rev
            velocity_balance = avg_velocity - motor.state.velocity_rps
            sync_velocity = (
                self.config.sync_position_kp * position_balance
                + self.config.sync_velocity_kp * velocity_balance
            )
            velocity_setpoint = clamp(
                base_velocity + sync_velocity,
                -self.config.max_velocity_rps,
                self.config.max_velocity_rps,
            )
            velocity_error = velocity_setpoint - motor.state.velocity_rps
            logical_current = self.velocity_pids[motor.config.logical_id].update(
                velocity_error,
                dt,
            )
            currents[motor.config.logical_id] = motor.raw_current_command(logical_current)
        return currents


if Node is not None and Float64 is not None:
    class M2006FeedbackTopicPublisher(Node):
        """ROS2 topic publisher for M2006 feedback angles."""

        def __init__(self) -> None:
            super().__init__("m2006_feedback_publisher")
            self._publish_lock = threading.Lock()
            self._raw_angle_publishers = {
                1: self.create_publisher(Float64, "m2006/motor1/raw_angle_deg", 10),
                2: self.create_publisher(Float64, "m2006/motor2/raw_angle_deg", 10),
            }
            self._output_angle_publishers = {
                1: self.create_publisher(Float64, "m2006/motor1/output_angle_deg", 10),
                2: self.create_publisher(Float64, "m2006/motor2/output_angle_deg", 10),
            }
            self._average_angle_publisher = self.create_publisher(
                Float64,
                "m2006/average_output_angle_deg",
                10,
            )

        def publish_feedback(self, controller: "M2006Controller", motor: M2006Motor) -> None:
            raw_angle_msg = Float64()
            raw_angle_msg.data = motor.get_raw_angle_deg()

            output_angle_msg = Float64()
            output_angle_msg.data = motor.get_output_angle_deg()

            with self._publish_lock:
                self._raw_angle_publishers[motor.config.logical_id].publish(raw_angle_msg)
                self._output_angle_publishers[motor.config.logical_id].publish(output_angle_msg)

                if all(item.state.online for item in controller.motors.values()):
                    average_angle_msg = Float64()
                    average_angle_msg.data = controller.get_average_angle_deg()
                    self._average_angle_publisher.publish(average_angle_msg)


class ROSSpinThread:
    def __init__(self, node: Optional["M2006FeedbackTopicPublisher"]) -> None:
        self.node = node
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self.node is None or rclpy is None or self._running.is_set():
            return
        self._running.set()
        self._thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _spin_loop(self) -> None:
        while self._running.is_set():
            rclpy.spin_once(self.node, timeout_sec=0.1)


class M2006Controller:
    """
    High-level synchronized controller for two M2006 motors.

    The controller coordinate is the shared output-side coordinate after
    applying the per-motor direction compensation. At startup, the current
    physical position becomes logical 0 after the first feedback frame.
    """

    def __init__(
        self,
        can_config: CANBusConfig,
        pair_config: Optional[M2006PairConfig] = None,
        control_hz: float = 200.0,
        feedback_publisher: Optional["M2006FeedbackTopicPublisher"] = None,
    ) -> None:
        self.bus = CANBus(can_config)
        self.control_hz = control_hz
        self.control_period = 1.0 / control_hz
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_control_time = time.monotonic()
        self.feedback_publisher = feedback_publisher

        self.motors = {
            1: M2006Motor(
                M2006Config(
                    logical_id=1,
                    direction=1,
                    command_slot=0,
                    feedback_id=0x205,
                )
            ),
            2: M2006Motor(
                M2006Config(
                    logical_id=2,
                    direction=-1,
                    command_slot=1,
                    feedback_id=0x206,
                )
            ),
        }
        self.pair = M2006PairController(
            self.motors[1],
            self.motors[2],
            pair_config,
        )
        self._motors_by_feedback_id = {
            motor.config.feedback_id: motor for motor in self.motors.values()
        }

    def start(self) -> None:
        if self._running.is_set():
            return
        self._running.set()
        self._last_control_time = time.monotonic()
        self._thread = threading.Thread(target=self._control_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._send_currents({1: 0, 2: 0})

    def shutdown(self) -> None:
        self.stop()
        self.bus.shutdown()

    def set_target_position_rev(self, position_rev: float, velocity_rps: float = 0.0) -> None:
        self.pair.set_target(position_rev, velocity_rps)

    def set_target_angle_deg(self, angle_deg: float, velocity_rps: float = 0.0) -> None:
        self.set_target_position_rev(angle_deg / 360.0, velocity_rps)

    def get_state(self, logical_id: int) -> M2006State:
        return self.motors[logical_id].state

    def get_average_position_rev(self) -> float:
        return sum(m.state.position_rev for m in self.motors.values()) / 2.0

    def get_average_velocity_rps(self) -> float:
        return sum(m.state.velocity_rps for m in self.motors.values()) / 2.0

    def get_average_angle_deg(self) -> float:
        return self.get_average_position_rev() * 360.0

    def wait_until_online(self, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            now = time.monotonic()
            online = True
            for motor in self.motors.values():
                if not motor.state.online:
                    online = False
                    break
                if now - motor.state.last_update_time > self.pair.config.offline_timeout_sec:
                    online = False
                    break
            if online:
                return
            time.sleep(0.01)
        raise TimeoutError("Timed out waiting for both M2006 motors to come online")

    def move_to_position_rev(
        self,
        target_rev: float,
        velocity_rps: float = 0.0,
        timeout: Optional[float] = None,
        position_tolerance_rev: float = 0.014,
        sync_tolerance_rev: float = 0.014,
        velocity_tolerance_rps: float = 0.05,
        poll_interval: float = 0.01,
    ) -> float:
        start_rev = self.get_average_position_rev()
        self.set_target_position_rev(target_rev, velocity_rps)

        if timeout is None:
            timeout = estimate_motion_timeout(
                target_rev - start_rev,
                self.pair.config.max_velocity_rps,
            )

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            states = [motor.state for motor in self.motors.values()]
            max_position_error = max(abs(state.position_rev - target_rev) for state in states)
            max_velocity = max(abs(state.velocity_rps) for state in states)
            sync_error = abs(states[0].position_rev - states[1].position_rev)

            if (
                max_position_error <= position_tolerance_rev
                and sync_error <= sync_tolerance_rev
                and max_velocity <= velocity_tolerance_rps
            ):
                return self.get_average_position_rev()
            time.sleep(poll_interval)

        raise TimeoutError(
            "Timed out waiting for synchronized M2006 move to finish: "
            f"target={target_rev:.3f} rev avg={self.get_average_position_rev():.3f} rev "
            f"sync_error={abs(self.motors[1].state.position_rev - self.motors[2].state.position_rev):.3f} rev"
        )

    def move_to_angle_deg(
        self,
        target_angle_deg: float,
        velocity_rps: float = 0.0,
        timeout: Optional[float] = None,
        position_tolerance_deg: float = 5.0,
        sync_tolerance_deg: float = 5.0,
        velocity_tolerance_rps: float = 0.05,
        poll_interval: float = 0.01,
    ) -> float:
        final_rev = self.move_to_position_rev(
            target_rev=target_angle_deg / 360.0,
            velocity_rps=velocity_rps,
            timeout=timeout,
            position_tolerance_rev=position_tolerance_deg / 360.0,
            sync_tolerance_rev=sync_tolerance_deg / 360.0,
            velocity_tolerance_rps=velocity_tolerance_rps,
            poll_interval=poll_interval,
        )
        return final_rev * 360.0

    def _control_loop(self) -> None:
        while self._running.is_set():
            loop_start = time.monotonic()
            self._drain_received_messages(loop_start)

            dt = loop_start - self._last_control_time
            self._last_control_time = loop_start
            currents = self.pair.compute_currents(dt)
            self._send_currents(currents)

            elapsed = time.monotonic() - loop_start
            sleep_time = self.control_period - elapsed
            if sleep_time > 0.0:
                time.sleep(sleep_time)

    def _drain_received_messages(self, now: float) -> None:
        while True:
            msg = self.bus.recv(timeout=0.0)
            if msg is None:
                return
            motor = self._motors_by_feedback_id.get(msg.arbitration_id)
            if motor is None:
                continue
            motor.update_feedback(bytes(msg.data), now)
            if self.feedback_publisher is not None:
                self.feedback_publisher.publish_feedback(self, motor)

    def _send_currents(self, currents: Dict[int, int]) -> None:
        slots = [0, 0, 0, 0]
        for logical_id, motor in self.motors.items():
            slots[motor.config.command_slot] = currents.get(logical_id, 0)
        data = b"".join(i16(value) for value in slots)
        self.bus.send(0x1FF, data)


def estimate_motion_timeout(delta_rev: float, max_velocity_rps: float, settle_time: float = 2.0) -> float:
    velocity = max(abs(max_velocity_rps), 0.1)
    return abs(delta_rev) / velocity + settle_time


def run_cyclic_motion(
    controller: M2006Controller,
    forward_turns: float,
    velocity_rps: float = 0.0,
    cycles: Optional[int] = None,
) -> None:
    start_rev = controller.get_average_position_rev()
    forward_target_rev = start_rev + forward_turns
    backward_target_rev = start_rev - forward_turns
    cycle_index = 0

    while cycles is None or cycle_index < cycles:
        cycle_index += 1

        print(
            f"Cycle {cycle_index}: move forward to {forward_target_rev:.3f} rev"
        )
        final_forward_rev = controller.move_to_position_rev(
            target_rev=forward_target_rev,
            velocity_rps=velocity_rps,
        )
        print(
            "Forward reached: "
            f"avg={final_forward_rev:.3f} rev "
            f"motor1={controller.get_state(1).position_rev:.3f} rev "
            f"motor2={controller.get_state(2).position_rev:.3f} rev"
        )

        print(
            f"Cycle {cycle_index}: move backward to {backward_target_rev:.3f} rev"
        )
        final_backward_rev = controller.move_to_position_rev(
            target_rev=backward_target_rev,
            velocity_rps=velocity_rps,
        )
        print(
            "Backward reached: "
            f"avg={final_backward_rev:.3f} rev "
            f"motor1={controller.get_state(1).position_rev:.3f} rev "
            f"motor2={controller.get_state(2).position_rev:.3f} rev"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synchronized M2006 dual-motor controller")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1000000)
    parser.add_argument("--control-hz", type=float, default=200.0)
    parser.add_argument(
        "--forward-turns",
        type=float,
        default=10.0,
        help="Forward and backward excursion from the startup position in turns",
    )
    parser.add_argument(
        "--velocity-rps",
        type=float,
        default=0.0,
        help="Optional feed-forward output-side speed in revolutions per second",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help="Optional number of forward-backward cycles. Default: loop until Ctrl+C",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    controller: Optional[M2006Controller] = None
    feedback_publisher: Optional["M2006FeedbackTopicPublisher"] = None
    ros_spin: Optional[ROSSpinThread] = None
    ros_initialized = False

    if rclpy is not None and Node is not None and Float64 is not None:
        rclpy.init(args=None)
        ros_initialized = True
        feedback_publisher = M2006FeedbackTopicPublisher()
        ros_spin = ROSSpinThread(feedback_publisher)
        ros_spin.start()
        LOGGER.info(
            "Publishing feedback topics: "
            "/m2006/motor1/raw_angle_deg, "
            "/m2006/motor2/raw_angle_deg, "
            "/m2006/motor1/output_angle_deg, "
            "/m2006/motor2/output_angle_deg, "
            "/m2006/average_output_angle_deg"
        )
    else:
        LOGGER.warning("rclpy/std_msgs not available, ROS2 angle topics are disabled")

    try:
        controller = M2006Controller(
            can_config=CANBusConfig(
                interface=args.interface,
                channel=args.channel,
                bitrate=args.bitrate,
            ),
            control_hz=args.control_hz,
            feedback_publisher=feedback_publisher,
        )
        controller.start()
        controller.wait_until_online()

        print(
            "Initial state: "
            f"avg_position={controller.get_average_position_rev():.4f} rev "
            f"avg_angle={controller.get_average_angle_deg():.1f} deg"
        )
        cycle_text = str(args.cycles) if args.cycles is not None else "until Ctrl+C"
        print(
            "Cyclic motion start: "
            f"forward_turns={args.forward_turns:.3f}, "
            f"velocity_rps={args.velocity_rps:.3f}, "
            f"cycles={cycle_text}"
        )
        try:
            run_cyclic_motion(
                controller=controller,
                forward_turns=args.forward_turns,
                velocity_rps=args.velocity_rps,
                cycles=args.cycles,
            )
        except KeyboardInterrupt:
            print("Cyclic motion interrupted by user")
    finally:
        if controller is not None:
            controller.shutdown()
        if ros_spin is not None:
            ros_spin.stop()
        if feedback_publisher is not None:
            feedback_publisher.destroy_node()
        if ros_initialized and rclpy is not None:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
