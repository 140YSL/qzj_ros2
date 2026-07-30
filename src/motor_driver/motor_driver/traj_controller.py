#!/usr/bin/env python3
"""Bridge trajectory commands to the three axis motor topics."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import sys
from typing import List, Optional, Tuple, cast

import rclpy
import rclpy.logging
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Float64, Float64MultiArray, MultiArrayDimension, MultiArrayLayout

try:
    from .traj_protocol import (
        AXIS_MOTION_COMMAND_DIMS,
        AXIS_MOTION_PROTOCOL_LABEL,
        LEGACY_TRAJECTORY_DIMS,
        SERVO_COMMAND_COUNT,
        TIMED_MOTION_PROTOCOL_LABEL,
        TIMED_MOTION_TRAJECTORY_DIMS,
        is_timed_motion_layout,
    )
except ImportError:
    from traj_protocol import (  # type: ignore
        AXIS_MOTION_COMMAND_DIMS,
        AXIS_MOTION_PROTOCOL_LABEL,
        LEGACY_TRAJECTORY_DIMS,
        SERVO_COMMAND_COUNT,
        TIMED_MOTION_PROTOCOL_LABEL,
        TIMED_MOTION_TRAJECTORY_DIMS,
        is_timed_motion_layout,
    )


SERVO_DWEEL_TIMES_UP = [0.9, 1.0, 1.0, 2.0, 2.0]
SERVO_DWEEL_TIMES_DOWN = [2.0, 1.0, 1.0, 2.0, 2.0]
ZERO_SERVO_BITS = (0, 0, 0, 0, 0)
# 夹爪（第1位）的张开/释放状态集合与闭合/抓握状态集合
GRIPPER_OPEN_STATES = (0, 4)
GRIPPER_CLOSE_STATES = (1, 2, 3)
AXIS_NAMES = ("x", "y", "z")
LEGACY_TRAJECTORY_MODE = "legacy_waypoints"
TIMED_TRAJECTORY_MODE = "timed_motion"

XYZPoint = Tuple[float, float, float]
ServoBits = Tuple[int, ...]
LOG_LEVELS = {
    "unset": (logging.NOTSET, rclpy.logging.LoggingSeverity.UNSET),
    "debug": (logging.DEBUG, rclpy.logging.LoggingSeverity.DEBUG),
    "info": (logging.INFO, rclpy.logging.LoggingSeverity.INFO),
    "warn": (logging.WARNING, rclpy.logging.LoggingSeverity.WARN),
    "warning": (logging.WARNING, rclpy.logging.LoggingSeverity.WARN),
    "error": (logging.ERROR, rclpy.logging.LoggingSeverity.ERROR),
    "fatal": (logging.CRITICAL, rclpy.logging.LoggingSeverity.FATAL),
}


@dataclass(frozen=True)
class LegacyWaypoint:
    x_mm: float
    y_mm: float
    z_mm: float
    servo_bits: ServoBits
    sleep_time_s: float


@dataclass(frozen=True)
class TimedMotionSample:
    x_mm: float
    y_mm: float
    z_mm: float
    vx_mm_s: float
    vy_mm_s: float
    vz_mm_s: float
    servo_bits: ServoBits
    dt_s: float


class FixedTrajectoryAxisBridge(Node):
    def __init__(self) -> None:
        super().__init__("fixed_trajectory_axis_bridge")

        self.declare_parameter("input_topic", "/fixed_trajectory")
        self.declare_parameter("x_topic", "/x_position_ctrl")
        self.declare_parameter("y_topic", "/y_position_ctrl")
        self.declare_parameter("z_topic", "/z_position_ctrl")
        self.declare_parameter("x_motion_topic", "/x_motion_ctrl")
        self.declare_parameter("y_motion_topic", "/y_motion_ctrl")
        self.declare_parameter("z_motion_topic", "/z_motion_ctrl")
        self.declare_parameter("x_feedback_topic", "/x_position_back")
        self.declare_parameter("y_feedback_topic", "/y_position_back")
        self.declare_parameter("z_feedback_topic", "/z_position_back")
        self.declare_parameter("servo_topic", "/servo_ctrl")
        self.declare_parameter("position_scale", 1000.0)
        self.declare_parameter("timed_position_scale", 1.0)
        self.declare_parameter("timed_velocity_scale", 1.0)
        self.declare_parameter("position_tolerance", 20.0)
        self.declare_parameter("feedback_timeout", 5.0)
        self.declare_parameter("arrival_check_period", 0.005)
        self.declare_parameter("stream_check_period", 0.002)
        self.declare_parameter("duplicate_holdoff_sec", 3.0)
        self.declare_parameter("initial_feedback_required", False)
        self.declare_parameter("timed_log_stride", 200)
        self.declare_parameter("stream_lag_warn_sec", 0.05)

        self.input_topic = self.get_parameter("input_topic").value
        self.x_topic = self.get_parameter("x_topic").value
        self.y_topic = self.get_parameter("y_topic").value
        self.z_topic = self.get_parameter("z_topic").value
        self.x_motion_topic = self.get_parameter("x_motion_topic").value
        self.y_motion_topic = self.get_parameter("y_motion_topic").value
        self.z_motion_topic = self.get_parameter("z_motion_topic").value
        self.x_feedback_topic = self.get_parameter("x_feedback_topic").value
        self.y_feedback_topic = self.get_parameter("y_feedback_topic").value
        self.z_feedback_topic = self.get_parameter("z_feedback_topic").value
        self.servo_topic = self.get_parameter("servo_topic").value
        self.position_scale = float(self.get_parameter("position_scale").value)
        self.timed_position_scale = float(self.get_parameter("timed_position_scale").value)
        self.timed_velocity_scale = float(self.get_parameter("timed_velocity_scale").value)
        self.position_tolerance = float(self.get_parameter("position_tolerance").value)
        self.feedback_timeout = float(self.get_parameter("feedback_timeout").value)
        self.arrival_check_period = float(self.get_parameter("arrival_check_period").value)
        self.stream_check_period = float(self.get_parameter("stream_check_period").value)
        self.duplicate_holdoff_sec = float(self.get_parameter("duplicate_holdoff_sec").value)
        self.initial_feedback_required = bool(self.get_parameter("initial_feedback_required").value)
        self.timed_log_stride = int(self.get_parameter("timed_log_stride").value)
        self.stream_lag_warn_sec = float(self.get_parameter("stream_lag_warn_sec").value)

        if self.position_tolerance < 0.0:
            raise ValueError("position_tolerance must be >= 0")
        if self.feedback_timeout <= 0.0:
            raise ValueError("feedback_timeout must be > 0")
        if self.arrival_check_period <= 0.0:
            raise ValueError("arrival_check_period must be > 0")
        if self.stream_check_period <= 0.0:
            raise ValueError("stream_check_period must be > 0")

        self.x_pub = self.create_publisher(Float64, self.x_topic, 10)
        self.y_pub = self.create_publisher(Float64, self.y_topic, 10)
        self.z_pub = self.create_publisher(Float64, self.z_topic, 10)
        self.x_motion_pub = self.create_publisher(Float64MultiArray, self.x_motion_topic, 10)
        self.y_motion_pub = self.create_publisher(Float64MultiArray, self.y_motion_topic, 10)
        self.z_motion_pub = self.create_publisher(Float64MultiArray, self.z_motion_topic, 10)
        self.servo_pub = self.create_publisher(Float64MultiArray, self.servo_topic, 10)

        self.traj_sub = self.create_subscription(
            Float64MultiArray,
            self.input_topic,
            self.trajectory_callback,
            10,
        )
        self.x_feedback_sub = self.create_subscription(
            Float64,
            self.x_feedback_topic,
            lambda msg: self.feedback_callback("x", msg),
            10,
        )
        self.y_feedback_sub = self.create_subscription(
            Float64,
            self.y_feedback_topic,
            lambda msg: self.feedback_callback("y", msg),
            10,
        )
        self.z_feedback_sub = self.create_subscription(
            Float64,
            self.z_feedback_topic,
            lambda msg: self.feedback_callback("z", msg),
            10,
        )

        self.legacy_waypoints: List[LegacyWaypoint] = []
        self.timed_samples: List[TimedMotionSample] = []
        self.trajectory_mode: Optional[str] = None
        self.current_index = 0
        self.active_target: Optional[XYZPoint] = None
        self.active_servo_bits: Optional[ServoBits] = None
        self.active_servo_required_dwells: Optional[float] = None
        self.last_servo_bits: ServoBits = ZERO_SERVO_BITS
        self.target_sent_time = None
        self.servo_sent_time = None
        self.next_sample_time_s: Optional[float] = None
        self.last_signature: Optional[Tuple[int, int, Tuple[float, ...]]] = None
        self.last_signature_time = None
        self.last_lag_warning_time_s: Optional[float] = None
        self.latest_feedback = {axis: None for axis in AXIS_NAMES}
        self.received_traj_csv_path = "/home/ubuntu/Desktop/qzj_ros2/received_trajectory.csv"
        # self.received_traj_csv_path = "/home/ysl/Desktop/qzj_ros2/received_trajectory.csv"

        self.legacy_timer = self.create_timer(self.arrival_check_period, self.legacy_waypoint_loop)
        self.motion_timer = self.create_timer(
            self.stream_check_period, self.publish_due_timed_samples
        )

        self.get_logger().info(
            f"Fixed trajectory axis bridge started: {self.input_topic} -> "
            f"legacy=({self.x_topic}, {self.y_topic}, {self.z_topic}), "
            f"timed=({self.x_motion_topic}, {self.y_motion_topic}, {self.z_motion_topic}), "
            f"legacy_scale={self.position_scale}, timed_scale={self.timed_position_scale}, "
            f"timed_velocity_scale={self.timed_velocity_scale}, tolerance={self.position_tolerance}mm"
        )

    def trajectory_callback(self, msg: Float64MultiArray) -> None:
        parsed = self.parse_trajectory(msg)
        if parsed is None:
            return

        mode, n_points, n_dims, points = parsed
        signature = (n_points, n_dims, tuple(float(value) for value in msg.data))
        if self.is_recent_duplicate(signature):
            self.last_signature_time = self.get_clock().now()
            self.get_logger().debug("忽略重复发布的相同轨迹")
            return

        self.save_trajectory_csv(mode, points)
        self.last_signature = signature
        self.last_signature_time = self.get_clock().now()
        self.reset_active_state()
        self.current_index = 0
        self.trajectory_mode = mode

        if mode == TIMED_TRAJECTORY_MODE:
            self.timed_samples = points  # type: ignore[assignment]
            self.legacy_waypoints = []
            self.get_logger().info(
                f"收到 timed motion 轨迹: {n_points} 个点，每点 {n_dims} 维，"
                "按 dt_s 连续发送各轴的目标位置和目标速度"
            )
            return

        self.legacy_waypoints = points  # type: ignore[assignment]
        self.timed_samples = []
        self.get_logger().info(
            f"收到 legacy 轨迹: {n_points} 个点，每点 {n_dims} 维，按 waypoint 模式执行"
        )
        self.publish_next_waypoint()

    def save_trajectory_csv(
        self,
        mode: str,
        points: List[LegacyWaypoint] | List[TimedMotionSample],
    ) -> None:
        try:
            with open(self.received_traj_csv_path, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)

                if mode == TIMED_TRAJECTORY_MODE:
                    writer.writerow(
                        (
                            "index",
                            "mode",
                            "x_mm",
                            "y_mm",
                            "z_mm",
                            "vx_mm_s",
                            "vy_mm_s",
                            "vz_mm_s",
                            "servo_1",
                            "servo_2",
                            "servo_3",
                            "servo_4",
                            "servo_5",
                            "dt_s",
                        )
                    )
                    samples = cast(List[TimedMotionSample], points)
                    for index, sample in enumerate(samples):
                        writer.writerow(
                            (
                                index,
                                mode,
                                f"{sample.x_mm:.6f}",
                                f"{sample.y_mm:.6f}",
                                f"{sample.z_mm:.6f}",
                                f"{sample.vx_mm_s:.6f}",
                                f"{sample.vy_mm_s:.6f}",
                                f"{sample.vz_mm_s:.6f}",
                                *sample.servo_bits,
                                f"{sample.dt_s:.6f}",
                            )
                        )
                else:
                    writer.writerow(
                        (
                            "index",
                            "mode",
                            "x_mm",
                            "y_mm",
                            "z_mm",
                            "servo_1",
                            "servo_2",
                            "servo_3",
                            "servo_4",
                            "servo_5",
                            "sleep_time_s",
                        )
                    )
                    waypoints = cast(List[LegacyWaypoint], points)
                    for index, waypoint in enumerate(waypoints):
                        writer.writerow(
                            (
                                index,
                                mode,
                                f"{waypoint.x_mm:.6f}",
                                f"{waypoint.y_mm:.6f}",
                                f"{waypoint.z_mm:.6f}",
                                *waypoint.servo_bits,
                                f"{waypoint.sleep_time_s:.6f}",
                            )
                        )

            self.get_logger().info(f"轨迹 CSV 已保存: {self.received_traj_csv_path}")
        except OSError as exc:
            self.get_logger().error(f"保存轨迹 CSV 失败: {self.received_traj_csv_path} ({exc})")

    def parse_trajectory(
        self,
        msg: Float64MultiArray,
    ) -> Optional[Tuple[str, int, int, List[LegacyWaypoint] | List[TimedMotionSample]]]:
        dim_label = None
        if msg.layout.dim and len(msg.layout.dim) >= 2:
            n_points = int(msg.layout.dim[0].size)
            n_dims = int(msg.layout.dim[1].size)
            dim_label = msg.layout.dim[1].label
        else:
            n_dims = LEGACY_TRAJECTORY_DIMS
            n_points = len(msg.data) // n_dims

        if n_points <= 0:
            self.get_logger().warn("收到空轨迹，忽略")
            return None
        if n_dims < 3:
            self.get_logger().error(f"轨迹点维度 {n_dims} 小于 3，无法提取 xyz")
            return None

        expected_values = n_points * n_dims
        if len(msg.data) < expected_values:
            self.get_logger().error(
                f"轨迹数据长度不足: data={len(msg.data)}, 期望至少 {expected_values}"
            )
            return None

        if is_timed_motion_layout(dim_label, n_dims):
            return self.parse_timed_motion_trajectory(msg, n_points, n_dims)
        return self.parse_legacy_waypoints(msg, n_points, n_dims)

    def parse_legacy_waypoints(
        self,
        msg: Float64MultiArray,
        n_points: int,
        n_dims: int,
    ) -> Optional[Tuple[str, int, int, List[LegacyWaypoint]]]:
        waypoints: List[LegacyWaypoint] = []
        for index in range(n_points):
            offset = index * n_dims
            x = float(msg.data[offset]) * self.position_scale
            y = float(msg.data[offset + 1]) * self.position_scale
            z = -float(msg.data[offset + 2]) * self.position_scale

            if not all(math.isfinite(value) for value in (x, y, z)):
                self.get_logger().error(f"轨迹点 {index + 1} 包含非有限 xyz 值，忽略整条轨迹")
                return None

            if n_dims >= 8:
                servo_dim_count = SERVO_COMMAND_COUNT
            elif n_dims > 3:
                servo_dim_count = n_dims - 3
            else:
                servo_dim_count = 0

            servo_bits = self.parse_servo_bits(
                msg.data,
                offset + 3,
                servo_dim_count,
                point_index=index,
            )
            sleep_time = 0.0
            if n_dims >= LEGACY_TRAJECTORY_DIMS:
                sleep_time = float(msg.data[offset + 8])
                if sleep_time < 0.0:
                    self.get_logger().warn(f"轨迹点 {index + 1} sleep_time={sleep_time} 为负，置为 0")
                    sleep_time = 0.0

            waypoints.append(
                LegacyWaypoint(
                    x_mm=x,
                    y_mm=y,
                    z_mm=z,
                    servo_bits=servo_bits,
                    sleep_time_s=sleep_time,
                )
            )

        return LEGACY_TRAJECTORY_MODE, n_points, n_dims, waypoints

    def parse_timed_motion_trajectory(
        self,
        msg: Float64MultiArray,
        n_points: int,
        n_dims: int,
    ) -> Optional[Tuple[str, int, int, List[TimedMotionSample]]]:
        if n_dims < TIMED_MOTION_TRAJECTORY_DIMS:
            self.get_logger().error(
                f"timed motion 协议要求至少 {TIMED_MOTION_TRAJECTORY_DIMS} 维，收到 {n_dims}"
            )
            return None

        samples: List[TimedMotionSample] = []
        for index in range(n_points):
            offset = index * n_dims
            x = float(msg.data[offset]) * self.timed_position_scale
            y = float(msg.data[offset + 1]) * self.timed_position_scale
            z = float(msg.data[offset + 2]) * self.timed_position_scale
            vx = float(msg.data[offset + 3]) * self.timed_velocity_scale
            vy = float(msg.data[offset + 4]) * self.timed_velocity_scale
            vz = float(msg.data[offset + 5]) * self.timed_velocity_scale

            if not all(math.isfinite(value) for value in (x, y, z, vx, vy, vz)):
                self.get_logger().error(
                    f"轨迹点 {index + 1} 包含非有限位置/速度值，忽略整条轨迹"
                )
                return None

            servo_bits = self.parse_servo_bits(
                msg.data,
                offset + 6,
                SERVO_COMMAND_COUNT,
                point_index=index,
            )
            dt_s = float(msg.data[offset + 11])
            if dt_s < 0.0:
                self.get_logger().warn(f"轨迹点 {index + 1} dt={dt_s} 为负，置为 0")
                dt_s = 0.0

            samples.append(
                TimedMotionSample(
                    x_mm=x,
                    y_mm=y,
                    z_mm=z,
                    vx_mm_s=vx,
                    vy_mm_s=vy,
                    vz_mm_s=vz,
                    servo_bits=servo_bits,
                    dt_s=dt_s,
                )
            )

        return TIMED_TRAJECTORY_MODE, n_points, n_dims, samples

    def parse_servo_bits(
        self,
        data: List[float] | Tuple[float, ...],
        start_index: int,
        servo_dim_count: int,
        point_index: int,
        ) -> ServoBits:
        servo_bits: List[int] = []
        for i in range(servo_dim_count):
            raw_val = float(data[start_index + i])

            if i == 0:
                # 第1位为夹爪，支持 0/1/2/3/4 五个档位
                val = int(round(raw_val))
                if val not in (0, 1, 2, 3, 4):
                    self.get_logger().warn(
                        f"轨迹点 {point_index + 1} 的夹爪档位 {raw_val} 不是 0/1/2/3/4，"
                        f"钳位为 {max(0, min(val, 4))}"
                    )
                    val = max(0, min(val, 4))
                servo_bits.append(val)
            else:
                # 其余位为普通开关，仅支持 0/1
                if abs(raw_val - 0.0) > 1e-6 and abs(raw_val - 1.0) > 1e-6:
                    self.get_logger().warn(
                        f"轨迹点 {point_index + 1} 的 servo 位 {i + 1} 不是 0/1 (值={raw_val})，强制取整"
                    )
                servo_bits.append(1 if abs(raw_val - 1.0) < 0.5 else 0)

        while len(servo_bits) < SERVO_COMMAND_COUNT:
            servo_bits.append(0)
        return tuple(servo_bits)

    def is_recent_duplicate(self, signature: Tuple[int, int, Tuple[float, ...]]) -> bool:
        if self.last_signature != signature or self.last_signature_time is None:
            return False

        elapsed = (self.get_clock().now() - self.last_signature_time).nanoseconds / 1e9
        return elapsed < self.duplicate_holdoff_sec

    def feedback_callback(self, axis: str, msg: Float64) -> None:
        self.latest_feedback[axis] = float(msg.data)

    def reset_active_state(self) -> None:
        self.active_target = None
        self.active_servo_bits = None
        self.active_servo_required_dwells = None
        self.target_sent_time = None
        self.servo_sent_time = None
        self.next_sample_time_s = None
        self.last_lag_warning_time_s = None

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def legacy_waypoint_loop(self) -> None:
        if self.trajectory_mode != LEGACY_TRAJECTORY_MODE or not self.legacy_waypoints:
            return

        if self.active_target is None:
            if self.current_index < len(self.legacy_waypoints):
                if self.initial_feedback_required and not self.has_all_feedback():
                    return
                self.publish_next_waypoint()
            return

        if self.has_active_target_arrived():
            arrived_index = self.current_index
            servo_info = ""
            if self.active_servo_bits:
                servo_info = f", servo={self.active_servo_bits}"
            self.get_logger().info(
                f"点 {arrived_index}/{len(self.legacy_waypoints)} 三轴+servo 已到位{servo_info}"
            )
            self.active_target = None
            self.active_servo_bits = None
            self.active_servo_required_dwells = None
            self.target_sent_time = None
            self.servo_sent_time = None
            self.publish_next_waypoint()
            return

        if self.has_active_target_timed_out():
            feedback_text = self.format_feedback()
            servo_info = ""
            if self.active_servo_bits:
                servo_info = f", servo={self.active_servo_bits}"
            self.get_logger().warn(
                f"点 {self.current_index}/{len(self.legacy_waypoints)} 等待到位超时，"
                f"继续发布下一个点。target={self.format_point(self.active_target)} "
                f"feedback={feedback_text}{servo_info}"
            )
            self.active_target = None
            self.active_servo_bits = None
            self.active_servo_required_dwells = None
            self.target_sent_time = None
            self.servo_sent_time = None
            self.publish_next_waypoint()

    # ==================== 修改开始：timed_motion_loop ====================
    def timed_motion_loop(self) -> None:
        """motion_ctrl 模式：dt_s + 三轴到位 触发下一点，忽略舵机切换时间。"""
        if self.trajectory_mode != TIMED_TRAJECTORY_MODE or not self.timed_samples:
            return

        # 当前没有活跃目标，发送下一个点（或第一个点）
        if self.active_target is None:
            if self.current_index < len(self.timed_samples):
                self.publish_timed_sample(
                    self.timed_samples[self.current_index],
                    force_servo=(self.current_index == 0),
                )
                self.current_index += 1
            else:
                self.get_logger().info(
                    f"Timed motion 轨迹执行完成，共 {len(self.timed_samples)} 个采样点"
                )
                self.timed_samples = []
                self.current_index = 0
                self.trajectory_mode = None
            return

        # 有活跃目标，检查是否满足进入下一点的条件：dt_s 满足 + 三轴到位
        if self.has_active_target_arrived():
            arrived_index = self.current_index
            servo_info = ""
            if self.active_servo_bits:
                servo_info = f", servo={self.active_servo_bits}"
            self.get_logger().info(
                f"点 {arrived_index}/{len(self.timed_samples)} 三轴+servo 已到位{servo_info}"
            )
            self.active_target = None
            self.active_servo_bits = None
            self.active_servo_required_dwells = None
            self.target_sent_time = None
            self.servo_sent_time = None
            return

        # 超时保护
        if self.has_active_target_timed_out():
            feedback_text = self.format_feedback()
            servo_info = ""
            if self.active_servo_bits:
                servo_info = f", servo={self.active_servo_bits}"
            self.get_logger().warn(
                f"点 {self.current_index}/{len(self.timed_samples)} 等待到位超时，"
                f"继续发布下一个点。target={self.format_point(self.active_target)} "
                f"feedback={feedback_text}{servo_info}"
            )
            self.active_target = None
            self.active_servo_bits = None
            self.active_servo_required_dwells = None
            self.target_sent_time = None
            self.servo_sent_time = None
    # ==================== 修改结束：timed_motion_loop ====================

    def publish_due_timed_samples(self) -> None:
        """按轨迹时间连续发送 [目标位置, 目标速度]，不逐点等待反馈。"""
        if self.trajectory_mode != TIMED_TRAJECTORY_MODE or not self.timed_samples:
            return

        if self.next_sample_time_s is None:
            self.next_sample_time_s = self.now_s()

        now_s = self.now_s()
        lag_s = now_s - self.next_sample_time_s
        if lag_s > self.stream_lag_warn_sec and self.should_log_lag_warning(now_s):
            self.get_logger().warn(
                f"Timed motion 下发滞后 {lag_s * 1000.0:.1f} ms，正在追赶发布进度"
            )
            self.last_lag_warning_time_s = now_s

        published_count = 0
        while (
            self.current_index < len(self.timed_samples)
            and now_s + 1e-9 >= self.next_sample_time_s
        ):
            sample = self.timed_samples[self.current_index]
            self.publish_timed_sample(sample, force_servo=(self.current_index == 0))
            published_count += 1
            self.current_index += 1

            if self.current_index >= len(self.timed_samples):
                self.get_logger().info(
                    f"Timed motion 轨迹执行完成，共 {len(self.timed_samples)} 个采样点"
                )
                self.timed_samples = []
                self.current_index = 0
                self.trajectory_mode = None
                self.next_sample_time_s = None
                return

            self.next_sample_time_s += sample.dt_s
            now_s = self.now_s()

        if published_count > 1:
            self.get_logger().debug(f"本轮追赶发布 {published_count} 个 timed motion 采样点")

    def should_log_lag_warning(self, now_s: float) -> bool:
        if self.last_lag_warning_time_s is None:
            return True
        return (now_s - self.last_lag_warning_time_s) >= 1.0

    def publish_next_waypoint(self) -> None:
        """legacy_ctrl 模式：max(舵机切换时间, sleep_time) + 三轴到位 触发下一点。"""
        if self.current_index >= len(self.legacy_waypoints):
            if self.legacy_waypoints:
                self.get_logger().info("Legacy waypoint 轨迹执行完成")
            self.legacy_waypoints = []
            self.current_index = 0
            self.trajectory_mode = None
            return

        waypoint = self.legacy_waypoints[self.current_index]
        if self.initial_feedback_required and not self.has_all_feedback():
            self.get_logger().warn("尚未收到 x/y/z 全部反馈，暂不发布第一个点")
            return

        previous_servo_bits = self.last_servo_bits
        servo_required_dwells = self.compute_servo_required_dwells(
            previous_servo_bits,
            waypoint.servo_bits,
        )
        max_servo_dwell = max(servo_required_dwells, default=0.0)
        final_wait_time = max(max_servo_dwell, waypoint.sleep_time_s)

        self.publish_axis_targets(waypoint.x_mm, waypoint.y_mm, waypoint.z_mm)
        self.publish_servo_targets(waypoint.servo_bits, force=True)

        sent_time = self.get_clock().now()
        self.active_target = (waypoint.x_mm, waypoint.y_mm, waypoint.z_mm)
        self.active_servo_bits = waypoint.servo_bits
        self.active_servo_required_dwells = final_wait_time
        self.target_sent_time = sent_time
        self.servo_sent_time = sent_time
        self.last_servo_bits = waypoint.servo_bits
        self.current_index += 1

        servo_str = f", servo={waypoint.servo_bits}" if any(waypoint.servo_bits) else ""
        transition_str = self.format_servo_transitions(
            previous_servo_bits,
            waypoint.servo_bits,
            servo_required_dwells,
        )
        sleep_info = f", sleep_time={waypoint.sleep_time_s:.2f}s" if waypoint.sleep_time_s > 0 else ""
        wait_info = f", final_wait={final_wait_time:.2f}s" if final_wait_time > 0 else ""
        self.get_logger().info(
            f"发布点 {self.current_index}/{len(self.legacy_waypoints)}: "
            f"{self.format_point((waypoint.x_mm, waypoint.y_mm, waypoint.z_mm))}"
            f"{servo_str}{sleep_info}, {transition_str}{wait_info}"
        )

    # ==================== 修改开始：publish_timed_sample ====================
    def publish_timed_sample(self, sample: TimedMotionSample, force_servo: bool = False) -> None:
        """motion_ctrl 模式：舵机指令照常发布，但进入下一点的等待时间只认 dt_s，忽略舵机切换时间。"""
        self.publish_axis_motion_targets(
            sample.x_mm,
            sample.y_mm,
            sample.z_mm,
            sample.vx_mm_s,
            sample.vy_mm_s,
            sample.vz_mm_s,
        )
        self.publish_servo_targets(sample.servo_bits, force=force_servo)

        sent_time = self.get_clock().now()
        self.active_target = (sample.x_mm, sample.y_mm, sample.z_mm)
        self.active_servo_bits = sample.servo_bits
        # motion_ctrl 核心：等待时间 = dt_s，忽略舵机切换时间
        self.active_servo_required_dwells = sample.dt_s
        self.target_sent_time = sent_time
        self.servo_sent_time = sent_time
        self.last_servo_bits = sample.servo_bits

        should_log = (
            self.current_index == 0
            or self.current_index == len(self.timed_samples) - 1
            or (self.timed_log_stride > 0 and self.current_index % self.timed_log_stride == 0)
        )
        if should_log:
            self.get_logger().debug(
                f"Timed sample {self.current_index + 1}/{len(self.timed_samples)}: "
                f"{self.format_point((sample.x_mm, sample.y_mm, sample.z_mm))} "
                f"v=({sample.vx_mm_s:.3f}, {sample.vy_mm_s:.3f}, {sample.vz_mm_s:.3f}) mm/s "
                f"dt={sample.dt_s:.4f}s servo={sample.servo_bits} "
                f"(motion_ctrl: 等待时间=dt_s, 忽略舵机切换时间)"
            )
    # ==================== 修改结束：publish_timed_sample ====================

    def has_all_feedback(self) -> bool:
        return all(self.latest_feedback[axis] is not None for axis in AXIS_NAMES)

    def has_active_target_arrived(self) -> bool:
        if self.active_target is None:
            return False

        target_by_axis = dict(zip(AXIS_NAMES, self.active_target))
        for axis in AXIS_NAMES:
            feedback = self.latest_feedback[axis]
            if feedback is None:
                return False
            if abs(feedback - target_by_axis[axis]) > self.position_tolerance:
                self.get_logger().info(
                    f"等待到位: {axis} 轴未到位，target={target_by_axis[axis]:.3f}mm, "
                    f"feedback={feedback:.3f}mm"
                )
                return False

        if not self.has_servo_completed():
            self.get_logger().info("等待舵机/时间到位")
            return False
        return True

    def has_servo_completed(self) -> bool:
        if self.servo_sent_time is None or self.active_servo_required_dwells is None:
            return True

        now = self.get_clock().now()
        elapsed = (now - self.servo_sent_time).nanoseconds / 1e9
        return elapsed >= self.active_servo_required_dwells

    def has_active_target_timed_out(self) -> bool:
        if self.target_sent_time is None:
            return False

        now = self.get_clock().now()
        elapsed = (now - self.target_sent_time).nanoseconds / 1e9
        min_timeout = self.feedback_timeout
        if self.active_servo_required_dwells:
            min_timeout = max(min_timeout, self.active_servo_required_dwells + 0.5)
        return elapsed >= min_timeout

    @staticmethod
    def compute_servo_required_dwells(
        previous_servo_bits: ServoBits,
        current_servo_bits: ServoBits,
    ) -> Tuple[float, ...]:
        required_dwells = []
        for i, (prev_bit, current_bit) in enumerate(zip(previous_servo_bits, current_servo_bits)):
            if i == 0:
                # 第1位为夹爪：0/4 视为张开/释放，1/2/3 视为闭合/抓握
                if prev_bit in GRIPPER_OPEN_STATES and current_bit in GRIPPER_CLOSE_STATES:
                    # 0/4 -> 1/2/3（夹爪闭合/档位切换），使用 UP 等待时间
                    required_dwells.append(SERVO_DWEEL_TIMES_UP[i])
                elif prev_bit in GRIPPER_CLOSE_STATES and current_bit in GRIPPER_OPEN_STATES:
                    # 1/2/3 -> 0/4（夹爪张开/释放），使用 DOWN 等待时间
                    required_dwells.append(SERVO_DWEEL_TIMES_DOWN[i])
                else:
                    # 无变化，或张开状态之间切换（0<->4），或闭合档位之间切换（1<->2<->3），不等待
                    required_dwells.append(0.0)
            else:
                # 其余位保持原有 0/1 逻辑
                if prev_bit == 0 and current_bit != 0:
                    required_dwells.append(SERVO_DWEEL_TIMES_UP[i])
                elif prev_bit != 0 and current_bit == 0:
                    required_dwells.append(SERVO_DWEEL_TIMES_DOWN[i])
                else:
                    required_dwells.append(0.0)
        return tuple(required_dwells)

    @staticmethod
    def format_servo_transitions(
        previous_servo_bits: ServoBits,
        current_servo_bits: ServoBits,
        required_dwells: Tuple[float, ...],
    ) -> str:
        transitions = []
        for i, (prev_bit, current_bit) in enumerate(zip(previous_servo_bits, current_servo_bits)):
            if prev_bit == current_bit:
                continue
            if i == 0:
                # 夹爪位：0/4 为 open，1/2/3 为 close
                if prev_bit in GRIPPER_OPEN_STATES and current_bit in GRIPPER_CLOSE_STATES:
                    direction = "up"
                elif prev_bit in GRIPPER_CLOSE_STATES and current_bit in GRIPPER_OPEN_STATES:
                    direction = "down"
                else:
                    direction = "chg"  # 0<->4 或 1<->2<->3，无等待
            else:
                if prev_bit == 0 and current_bit != 0:
                    direction = "up"
                elif prev_bit != 0 and current_bit == 0:
                    direction = "down"
                else:
                    direction = "chg"
            transitions.append(
                f"servo{i + 1}:{prev_bit}->{current_bit}({direction},{required_dwells[i]:.1f}s)"
            )

        if not transitions:
            return "servo_transitions=none"
        return "servo_transitions=" + ", ".join(transitions)

    def publish_axis_targets(self, x: float, y: float, z: float) -> None:
        x_msg = Float64()
        y_msg = Float64()
        z_msg = Float64()
        x_msg.data = x
        y_msg.data = y
        z_msg.data = z
        self.x_pub.publish(x_msg)
        self.y_pub.publish(y_msg)
        self.z_pub.publish(z_msg)

    def publish_axis_motion_targets(
        self,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        vz: float,
    ) -> None:
        self.x_motion_pub.publish(self.make_axis_motion_msg(x, vx))
        self.y_motion_pub.publish(self.make_axis_motion_msg(y, vy))
        self.z_motion_pub.publish(self.make_axis_motion_msg(z, vz))

    def make_axis_motion_msg(self, position_mm: float, velocity_mm_s: float) -> Float64MultiArray:
        msg = Float64MultiArray()
        msg.layout = MultiArrayLayout()
        msg.layout.dim = [
            MultiArrayDimension(
                label=AXIS_MOTION_PROTOCOL_LABEL,
                size=AXIS_MOTION_COMMAND_DIMS,
                stride=AXIS_MOTION_COMMAND_DIMS,
            )
        ]
        msg.layout.data_offset = 0
        msg.data = [float(position_mm), float(velocity_mm_s)]
        return msg

    def publish_servo_targets(self, servo_bits: ServoBits, force: bool = False) -> None:
        if not force and servo_bits == self.last_servo_bits:
            return

        msg = Float64MultiArray()
        msg.data = [float(bit) for bit in servo_bits]
        self.servo_pub.publish(msg)

    @staticmethod
    def format_point(point: Optional[XYZPoint]) -> str:
        if point is None:
            return "x=None y=None z=None"
        return f"x={point[0]:.3f}mm y={point[1]:.3f}mm z={point[2]:.3f}mm"

    def format_feedback(self) -> str:
        parts = []
        for axis in AXIS_NAMES:
            value = self.latest_feedback[axis]
            if value is None:
                parts.append(f"{axis}=None")
            else:
                parts.append(f"{axis}={value:.3f}mm")
        return " ".join(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bridge fixed trajectory waypoints to the three axis motor command topics.",
    )
    parser.add_argument("--log-level", default="warning")
    return parser


def configure_logging(log_level: str) -> rclpy.logging.LoggingSeverity:
    key = log_level.lower()
    if key not in LOG_LEVELS:
        valid_levels = ", ".join(sorted(LOG_LEVELS))
        raise ValueError(f'Unsupported log level "{log_level}". Choose from: {valid_levels}')

    python_level, ros_level = LOG_LEVELS[key]
    logging.basicConfig(
        level=python_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return ros_level


def main(args=None) -> None:
    argv = sys.argv if args is None else [sys.argv[0], *args]
    parser = build_arg_parser()
    cli_args = parser.parse_args(remove_ros_args(argv)[1:])
    try:
        ros_log_level = configure_logging(cli_args.log_level)
    except ValueError as exc:
        parser.error(str(exc))

    rclpy.init(args=argv)
    node = FixedTrajectoryAxisBridge()
    node.get_logger().set_level(ros_log_level)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
