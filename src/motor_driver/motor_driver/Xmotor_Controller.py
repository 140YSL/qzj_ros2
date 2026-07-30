#!/usr/bin/env python3
"""
MM-based synchronized M2006 controller.

Design goals:
1. Use the startup position as relative 0 mm.
2. Accept subsequent forward/reverse targets in relative millimeters.
3. Convert linear travel through a 27 mm pulley into output-shaft motion.
4. Keep the existing synchronized dual-motor PID structure.
5. Publish ROS2 feedback in millimeters instead of degrees.
6. Accept ROS2 target commands on `x_position_ctrl`.
7. Publish the current shared position on `x_position_back` at 20 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import logging
import math
import threading
from typing import Optional
import sys
from rclpy.utilities import remove_ros_args
# 在 fixed_traj 节点代码的 main 里
import rclpy.logging
try:
    from std_msgs.msg import Float64MultiArray
except ImportError:  # pragma: no cover
    Float64MultiArray = None


try:
    from .M2006 import (
        CANBusConfig,
        Float64,
        M2006Controller as BaseM2006Controller,
        M2006Motor,
        Node,
        PIDGains,
        rclpy,
    )
except ImportError:
    from M2006 import (  # type: ignore
        CANBusConfig,
        Float64,
        M2006Controller as BaseM2006Controller,
        M2006Motor,
        Node,
        PIDGains,
        rclpy,
    )


LOGGER = logging.getLogger(__name__)


@dataclass
class XMotorPairConfig:
    position_pid: PIDGains = field(
        default_factory=lambda: PIDGains(
            kp=10.0,
            ki=0.0,
            kd=1.0,
            integral_limit=1.0,
            output_limit=8.0,
        )
    )
    velocity_pid: PIDGains = field(
        default_factory=lambda: PIDGains(
            kp=1500.0,
            ki=40.0,
            kd=0.0,
            integral_limit=2.0,
            output_limit=5000.0,
        )
    )
    sync_position_kp: float = 10.0
    sync_velocity_kp: float = 5.0
    max_velocity_rps: float = 8.0
    offline_timeout_sec: float = 0.2


class XMotorController(BaseM2006Controller):
    """
    High-level synchronized controller in linear millimeters.

    The inherited low-level controller still works in output-shaft revolutions.
    This wrapper converts between pulley travel in mm and output-shaft motion.
    """

    def __init__(
        self,
        can_config: CANBusConfig,
        pair_config: Optional[XMotorPairConfig] = None,
        control_hz: float = 400.0,
        wheel_diameter_mm: float = 27.0,
        feedback_publisher: Optional["XMotorFeedbackTopicPublisher"] = None,
    ) -> None:
        if wheel_diameter_mm <= 0.0:
            raise ValueError("wheel_diameter_mm must be > 0")
        self.wheel_diameter_mm = wheel_diameter_mm
        super().__init__(
            can_config=can_config,
            pair_config=pair_config,
            control_hz=control_hz,
            feedback_publisher=feedback_publisher,
        )

    @property
    def wheel_circumference_mm(self) -> float:
        return math.pi * self.wheel_diameter_mm

    def mm_to_output_rev(self, position_mm: float) -> float:
        return position_mm / self.wheel_circumference_mm

    def output_rev_to_mm(self, position_rev: float) -> float:
        return position_rev * self.wheel_circumference_mm

    def mmps_to_output_rps(self, velocity_mm_s: float) -> float:
        return velocity_mm_s / self.wheel_circumference_mm

    def output_rps_to_mmps(self, velocity_rps: float) -> float:
        return velocity_rps * self.wheel_circumference_mm

    def set_target_position_mm(self, position_mm: float, velocity_mm_s: float = 0.0) -> None:
        self.set_target_position_rev(
            self.mm_to_output_rev(position_mm),
            self.mmps_to_output_rps(velocity_mm_s),
        )

    def set_target_relative_position_mm(
        self,
        position_mm: float,
        velocity_mm_s: float = 0.0,
    ) -> None:
        self.set_target_position_mm(position_mm, velocity_mm_s)

    def get_position_mm(self, logical_id: int) -> float:
        return self.output_rev_to_mm(self.get_state(logical_id).position_rev)

    def get_average_position_mm(self) -> float:
        return self.output_rev_to_mm(self.get_average_position_rev())

    def get_velocity_mm_s(self, logical_id: int) -> float:
        return self.output_rps_to_mmps(self.get_state(logical_id).velocity_rps)

    def get_average_velocity_mm_s(self) -> float:
        return self.output_rps_to_mmps(self.get_average_velocity_rps())

    def move_to_position_mm(
        self,
        target_position_mm: float,
        velocity_mm_s: float = 0.0,
        timeout: Optional[float] = None,
        position_tolerance_mm: Optional[float] = None,
        sync_tolerance_mm: Optional[float] = None,
        velocity_tolerance_mm_s: Optional[float] = None,
        poll_interval: float = 0.01,
    ) -> float:
        if position_tolerance_mm is None:
            position_tolerance_mm = self.output_rev_to_mm(0.09)
        if sync_tolerance_mm is None:
            sync_tolerance_mm = self.output_rev_to_mm(0.09)
        if velocity_tolerance_mm_s is None:
            velocity_tolerance_mm_s = self.output_rps_to_mmps(0.15)

        final_rev = self.move_to_position_rev(
            target_rev=self.mm_to_output_rev(target_position_mm),
            velocity_rps=self.mmps_to_output_rps(velocity_mm_s),
            timeout=timeout,
            position_tolerance_rev=self.mm_to_output_rev(position_tolerance_mm),
            sync_tolerance_rev=self.mm_to_output_rev(sync_tolerance_mm),
            velocity_tolerance_rps=self.mmps_to_output_rps(velocity_tolerance_mm_s),
            poll_interval=poll_interval,
        )
        return self.output_rev_to_mm(final_rev)

    def move_to_relative_position_mm(
        self,
        target_position_mm: float,
        velocity_mm_s: float = 0.0,
        timeout: Optional[float] = None,
        position_tolerance_mm: Optional[float] = None,
        sync_tolerance_mm: Optional[float] = None,
        velocity_tolerance_mm_s: Optional[float] = None,
        poll_interval: float = 0.01,
    ) -> float:
        return self.move_to_position_mm(
            target_position_mm=target_position_mm,
            velocity_mm_s=velocity_mm_s,
            timeout=timeout,
            position_tolerance_mm=position_tolerance_mm,
            sync_tolerance_mm=sync_tolerance_mm,
            velocity_tolerance_mm_s=velocity_tolerance_mm_s,
            poll_interval=poll_interval,
        )


if Node is not None and Float64 is not None and Float64MultiArray is not None:
    class XMotorROSNode(Node):
        """ROS2 topic bridge for X motor control and feedback."""

        def __init__(
            self,
            velocity_mm_s: float = 0.0,
            command_topic: str = "x_position_ctrl",
            motion_topic: str = "x_motion_ctrl",
            feedback_topic: str = "x_position_back",
            feedback_hz: float = 80.0,
        ) -> None:
            super().__init__("xmotor_controller")
            if feedback_hz <= 0.0:
                raise ValueError("feedback_hz must be > 0")

            self._controller: Optional["XMotorController"] = None
            self._publish_lock = threading.Lock()
            self._velocity_mm_s = velocity_mm_s
            self._output_position_publishers = {
                1: self.create_publisher(Float64, "xmotor/motor1/output_position_mm", 10),
                2: self.create_publisher(Float64, "xmotor/motor2/output_position_mm", 10),
            }
            self._average_position_publisher = self.create_publisher(
                Float64,
                "xmotor/average_output_position_mm",
                10,
            )
            self._position_back_publisher = self.create_publisher(Float64, feedback_topic, 10)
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
            self._feedback_timer = self.create_timer(1.0 / feedback_hz, self._publish_position_back)

        def attach_controller(self, controller: "XMotorController") -> None:
            self._controller = controller

        def _handle_target_position(self, msg: Float64) -> None:
            if self._controller is None:
                LOGGER.warning("Received x_position_ctrl before controller was attached")
                return

            target_mm = float(msg.data)
            self._controller.set_target_relative_position_mm(
                position_mm=target_mm,
                velocity_mm_s=self._velocity_mm_s,
            )
            LOGGER.info(
                "Received x_position_ctrl=%.3f mm, avg_target=%.3f mm velocity=%.3f mm/s",
                target_mm,
                target_mm,
                self._velocity_mm_s,
            )

        def _handle_motion_command(self, msg: Float64MultiArray) -> None:
            if self._controller is None:
                LOGGER.warning("Received x_motion_ctrl before controller was attached")
                return
            if len(msg.data) < 2:
                LOGGER.warning("Received x_motion_ctrl with insufficient data: %s", list(msg.data))
                return

            target_mm = float(msg.data[0])
            velocity_mm_s = float(msg.data[1])
            self._controller.set_target_relative_position_mm(
                position_mm=target_mm,
                velocity_mm_s=velocity_mm_s,
            )
            LOGGER.info(
                "Received x_motion_ctrl=%.3f mm velocity=%.3f mm/s",
                target_mm,
                velocity_mm_s,
            )

        def _publish_position_back(self) -> None:
            if self._controller is None:
                return

            position_back_msg = Float64()
            position_back_msg.data = self._controller.get_average_position_mm()
            self._position_back_publisher.publish(position_back_msg)

        def publish_feedback(self, controller: "XMotorController", motor: M2006Motor) -> None:
            output_position_msg = Float64()
            output_position_msg.data = controller.output_rev_to_mm(motor.state.position_rev)

            with self._publish_lock:
                self._output_position_publishers[motor.config.logical_id].publish(
                    output_position_msg
                )

                if all(item.state.online for item in controller.motors.values()):
                    average_position_msg = Float64()
                    average_position_msg.data = controller.get_average_position_mm()
                    self._average_position_publisher.publish(average_position_msg)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MM-based synchronized M2006 controller")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1000000)
    parser.add_argument("--control-hz", type=float, default=200.0)
    # parser.add_argument("--wheel-diameter-mm", type=float, default=28.485)
    parser.add_argument("--wheel-diameter-mm", type=float, default=28.627)
    parser.add_argument(
        "--velocity-mm-s",
        type=float,
        default=0.0,
        help="Optional output-side feed-forward velocity in mm/s",
    )
    parser.add_argument("--command-topic", default="x_position_ctrl")
    parser.add_argument("--motion-topic", default="x_motion_ctrl")
    parser.add_argument("--feedback-topic", default="x_position_back")
    parser.add_argument("--feedback-hz", type=float, default=20.0)
    parser.add_argument("--log-level", default="warning")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args(remove_ros_args(sys.argv)[1:])
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if rclpy is None or Node is None or Float64 is None or Float64MultiArray is None:
        raise RuntimeError("rclpy/std_msgs is not installed. ROS2 X motor node cannot start.")

    controller: Optional[XMotorController] = None
    ros_node: Optional["XMotorROSNode"] = None
    ros_initialized = False

    try:
        rclpy.init(args=None)
        ros_initialized = True
        ros_node = XMotorROSNode(
            velocity_mm_s=args.velocity_mm_s,
            command_topic=args.command_topic,
            motion_topic=args.motion_topic,
            feedback_topic=args.feedback_topic,
            feedback_hz=args.feedback_hz,
        )

        controller = XMotorController(
            can_config=CANBusConfig(
                interface=args.interface,
                channel=args.channel,
                bitrate=args.bitrate,
            ),
            pair_config=XMotorPairConfig(),
            control_hz=args.control_hz,
            wheel_diameter_mm=args.wheel_diameter_mm,
            feedback_publisher=ros_node,
        )
        ros_node.attach_controller(controller)
        controller.start()
        controller.wait_until_online()

        print(
            "Initial relative zero captured: "
            f"avg_position={controller.get_average_position_mm():.3f} mm "
            f"wheel_diameter={args.wheel_diameter_mm:.3f} mm "
            f"circumference={controller.wheel_circumference_mm:.3f} mm"
        )
        LOGGER.info(
            "Listening on %s (Float64) and %s (Float64MultiArray) and publishing %s at %.1f Hz",
            args.command_topic,
            args.motion_topic,
            args.feedback_topic,
            args.feedback_hz,
        )
        LOGGER.info(
            "Publishing detailed feedback topics: "
            "/xmotor/motor1/output_position_mm, "
            "/xmotor/motor2/output_position_mm, "
            "/xmotor/average_output_position_mm"
        )
        rclpy.spin(ros_node)
    except KeyboardInterrupt:
        print("Ctrl+C received, stopping controller")
    finally:
        if controller is not None:
            controller.shutdown()
        if ros_node is not None:
            ros_node.destroy_node()
        if ros_initialized and rclpy is not None:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
