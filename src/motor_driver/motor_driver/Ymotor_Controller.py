#!/usr/bin/env python3
"""
ROS2 Y-axis controller built on top of the standalone 57AIM30 control class.

This node:
1. Subscribes to `y_position_ctrl` (`std_msgs/msg/Float64`) as an absolute mm target.
2. Sends the target to the 57AIM30 controller immediately on each message.
3. Publishes the current mm position to `y_position_back` at 20 Hz.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Optional
from rclpy.utilities import remove_ros_args


try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64, Float64MultiArray
except ImportError:  # pragma: no cover
    rclpy = None
    Node = None
    Float64 = None
    Float64MultiArray = None


LOGGER = logging.getLogger(__name__)


def _load_57aim30_module():
    module_path = Path(__file__).resolve().with_name("57AIM30_Controller.py")
    spec = importlib.util.spec_from_file_location(
        "motor_driver._57aim30_controller_base",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load controller module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_BASE = _load_57aim30_module()
CANBus = _BASE.CANBus
CANBusConfig = _BASE.CANBusConfig
CANopen402Config = _BASE.CANopen402Config
CANopen402Motor = _BASE.CANopen402Motor


if Node is not None and Float64 is not None and Float64MultiArray is not None:
    class YMotorControllerNode(Node):
        def __init__(
            self,
            motor: CANopen402Motor,
            rpm: float,
            command_topic: str = "y_position_ctrl",
            motion_topic: str = "y_motion_ctrl",
            feedback_topic: str = "y_position_back",
            feedback_hz: float = 80.0,
        ) -> None:
            super().__init__("ymotor_controller")
            if feedback_hz <= 0.0:
                raise ValueError("feedback_hz must be > 0")

            self._motor = motor
            self._rpm = rpm
            self._motor_lock = threading.Lock()
            self._feedback_publisher = self.create_publisher(Float64, feedback_topic, 10)
            self._command_subscription = self.create_subscription(
                Float64,
                command_topic,
                self._handle_target_position,
                10,
            )
            self._motion_subscription = self.create_subscription(
                Float64MultiArray,
                motion_topic,
                self._handle_motion_command,
                10,
            )
            self._feedback_timer = self.create_timer(1.0 / feedback_hz, self._publish_feedback)
            self._last_feedback_mm: Optional[float] = None
            self._last_feedback_warning_time = 0.0

        def _handle_target_position(self, msg: Float64) -> None:
            target_mm = float(msg.data)
            target_pulses = self._motor.mm_to_pulses(target_mm)

            try:
                with self._motor_lock:
                    self._motor.set_absolute_position(target_pulses, self._rpm)
                LOGGER.info(
                    "Received y_position_ctrl=%.3f mm, command target_pulses=%s rpm=%.1f",
                    target_mm,
                    target_pulses,
                    self._rpm,
                )
            except Exception:
                LOGGER.exception(
                    "Failed to send position command target=%.3f mm on node %s",
                    target_mm,
                    self._motor.node_id,
                )

        def _handle_motion_command(self, msg: Float64MultiArray) -> None:
            if len(msg.data) < 2:
                LOGGER.warning("Received y_motion_ctrl with insufficient data: %s", list(msg.data))
                return

            target_mm = float(msg.data[0])
            velocity_mm_s = float(msg.data[1])
            if abs(velocity_mm_s) < 1e-6:
                rpm = self._rpm
            else:
                rpm = self._velocity_mm_s_to_rpm(velocity_mm_s)
            target_pulses = self._motor.mm_to_pulses(target_mm)

            try:
                with self._motor_lock:
                    self._motor.set_absolute_position(target_pulses, rpm)
                LOGGER.info(
                    "Received y_motion_ctrl=%.3f mm velocity=%.3f mm/s rpm=%.3f",
                    target_mm,
                    velocity_mm_s,
                    rpm,
                )
            except Exception:
                LOGGER.exception(
                    "Failed to send motion command target=%.3f mm velocity=%.3f mm/s on node %s",
                    target_mm,
                    velocity_mm_s,
                    self._motor.node_id,
                )

        def _velocity_mm_s_to_rpm(self, velocity_mm_s: float) -> float:
            circumference_mm = math.pi * self._motor.config.wheel_diameter_mm
            if circumference_mm <= 0.0:
                return 0.0
            return abs(velocity_mm_s) / circumference_mm * 60.0

        def _publish_feedback(self) -> None:
            position_mm = self._read_position_mm()
            if position_mm is None:
                return

            msg = Float64()
            msg.data = position_mm
            self._feedback_publisher.publish(msg)

        def _read_position_mm(self) -> Optional[float]:
            try:
                with self._motor_lock:
                    position_pulses = self._motor.read_actual_position()
                position_mm = self._motor.pulses_to_mm(position_pulses)
                self._last_feedback_mm = position_mm
                return position_mm
            except TimeoutError as exc:
                now = time.monotonic()
                if now - self._last_feedback_warning_time >= 1.0:
                    LOGGER.warning(
                        "Feedback read timeout on node %s after %d attempts; "
                        "publishing last known position. %s",
                        self._motor.node_id,
                        self._motor.config.sdo_retry_attempts,
                        exc,
                    )
                    self._last_feedback_warning_time = now

                if self._motor.state.has_position:
                    cached_pulses = int(round(self._motor.state.actual_position))
                    cached_mm = self._motor.pulses_to_mm(cached_pulses)
                    self._last_feedback_mm = cached_mm
                    return cached_mm
                return self._last_feedback_mm
            except Exception:
                LOGGER.exception("Unexpected failure while reading Y motor position feedback")
                return self._last_feedback_mm


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ROS2 Y-axis 57AIM30 controller")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1000000)
    parser.add_argument("--node-id", type=int, default=4)
    parser.add_argument("--rpm", type=float, default=400.0)
    parser.add_argument("--pulses-per-rev", type=int, default=32768)
    parser.add_argument("--wheel-diameter-mm", type=float, default=28.6)
    parser.add_argument("--command-topic", default="y_position_ctrl")
    parser.add_argument("--motion-topic", default="y_motion_ctrl")
    parser.add_argument("--feedback-topic", default="y_position_back")
    parser.add_argument("--feedback-hz", type=float, default=40.0)
    parser.add_argument("--log-level", default="warning")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args(remove_ros_args(sys.argv)[1:])
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if rclpy is None or Node is None or Float64 is None or Float64MultiArray is None:
        raise RuntimeError("rclpy/std_msgs is not installed. ROS2 Y motor node cannot start.")

    bus = CANBus(
        CANBusConfig(
            interface=args.interface,
            channel=args.channel,
            bitrate=args.bitrate,
        )
    )
    motor = CANopen402Motor(
        CANopen402Config(
            node_id=args.node_id,
            name=f"57AIM30 node {args.node_id}",
            pulses_per_rev=args.pulses_per_rev,
            wheel_diameter_mm=args.wheel_diameter_mm,
            mode_of_operation=CANopen402Motor.MODE_POSITION,
            target_transport="sdo",
            default_profile_velocity=args.rpm,
            absolute_position=True,
        ),
        bus,
    )

    node: Optional[YMotorControllerNode] = None
    ros_initialized = False

    try:
        LOGGER.info("Initializing 57AIM30 Y controller on node %s", args.node_id)
        motor.initialize()

        initial_pulses = motor.try_read_actual_position(
            "Read initial Y motor position",
            fallback_to_cache=False,
        )
        if initial_pulses is None:
            print("Initial position: unknown (SDO read timed out)")
        else:
            initial_turns = motor.pulses_to_turns(initial_pulses)
            initial_mm = motor.pulses_to_mm(initial_pulses)
            print(
                f"Initial position: {initial_pulses} pulses "
                f"({initial_turns:.4f} turns, {initial_mm:.3f} mm)"
            )

        rclpy.init(args=None)
        ros_initialized = True
        node = YMotorControllerNode(
            motor=motor,
            rpm=args.rpm,
            command_topic=args.command_topic,
            motion_topic=args.motion_topic,
            feedback_topic=args.feedback_topic,
            feedback_hz=args.feedback_hz,
        )

        LOGGER.info(
            "Listening on %s (Float64) and %s (Float64MultiArray) and publishing %s at %.1f Hz",
            args.command_topic,
            args.motion_topic,
            args.feedback_topic,
            args.feedback_hz,
        )
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("Ctrl+C received, stopping Y motor controller")
    finally:
        if node is not None:
            node.destroy_node()
        if ros_initialized and rclpy is not None:
            rclpy.shutdown()
        try:
            motor.quick_stop()
        except Exception:
            LOGGER.exception("Quick stop failed")
        bus.shutdown()


if __name__ == "__main__":
    main()
