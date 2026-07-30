#!/usr/bin/env python3
"""Phased fixed trajectory: acquire bean/digit data only when needed."""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Int32MultiArray
from std_srvs.srv import Trigger

from traj.fixed_traj_smooth import FixedTrajSmoothPublisher
from traj.servo_traj_planner import servo_traj_planner
from traj.smooth_planner import DeviceType, ctrl_tool_world
from traj.smooth_traj import box_h, height_p, pick_p, safe_h


class FixedTrajStreamingPublisher(FixedTrajSmoothPublisher):
    """Execute fixed workflow in data-dependent phases.

    The bridge has no trajectory-done topic, so segment completion is detected
    from XYZ feedback after the segment's planned duration has elapsed.
    """

    # Keep streaming's classify direction aligned with fixed_traj_smooth.
    CLASSIFY_TOWARDS_LOWER_SLOT = 1
    CLASSIFY_TOWARDS_HIGHER_SLOT = 0

    def __init__(self) -> None:
        super().__init__(bean_list_arg=None, digit_list_arg=None)
        self.destroy_subscription(self.bean_sub)
        self.destroy_subscription(self.digit_sub)
        self.bean_sub = self.create_subscription(
            Int32MultiArray, "bean_list", self.bean_callback, 10
        )
        self.digit_sub = self.create_subscription(
            Int32MultiArray, "digit_list", self.digit_callback, 10
        )
        self.running = False
        self.phase = 0
        self.bean_snapshot = None
        self.digit_snapshot = None
        self.segment_started_at: Optional[float] = None
        self.segment_deadline = 0.0
        self.segment_target = None
        self.segment_points = 0
        self.feedback = {"x": None, "y": None, "z": None}
        self.create_subscription(Float64, "/x_position_back", self._x_feedback, 10)
        self.create_subscription(Float64, "/y_position_back", self._y_feedback, 10)
        self.create_subscription(Float64, "/z_position_back", self._z_feedback, 10)
        self.phase_timer = self.create_timer(0.05, self._phase_loop)
        self.get_logger().info(
            "Streaming fixed trajectory ready; bean/digit data are acquired per phase"
        )

    def bean_callback(self, msg: Int32MultiArray) -> None:
        values = np.asarray(msg.data, dtype=int).flatten()
        if len(values) == 3:
            self.bean_list = values

    def digit_callback(self, msg: Int32MultiArray) -> None:
        values = np.asarray(msg.data, dtype=int).flatten()
        if len(values) == 5:
            self.digit_list = values

    def _x_feedback(self, msg: Float64) -> None:
        self.feedback["x"] = float(msg.data)

    def _y_feedback(self, msg: Float64) -> None:
        self.feedback["y"] = float(msg.data)

    def _z_feedback(self, msg: Float64) -> None:
        self.feedback["z"] = float(msg.data)

    def start_callback(self, _request: Trigger.Request, response: Trigger.Response):
        if self.running or self.published:
            response.success = False
            response.message = "A streaming trajectory is already running or completed"
            return response
        self.running = True
        self.phase = 0
        self.bean_snapshot = None
        self.digit_snapshot = None
        self.segment_started_at = None
        response.success = True
        response.message = "Streaming trajectory started; waiting for data at each phase"
        return response

    @staticmethod
    def _valid_beans(values) -> bool:
        return values is not None and sorted(values.tolist()) == [1, 2, 3]

    @staticmethod
    def _valid_digits(values) -> bool:
        return values is not None and sorted(values.tolist()) == [1, 2, 3, 4, 5]

    def _start_segment(self):
        start = tuple([0.0, 0.0, 0.0])
        goal = tuple(pick_p[0] + height_p[0] + box_h)
        path = ctrl_tool_world(
            start_world=start,
            start_tool=DeviceType.WORLD,
            goal_world=goal,
            goal_tool=DeviceType.GRIPPER,
            waypoint_list=[tuple([0.0, 0.0, 50.0])],
            waypoint_tool_list=[DeviceType.WORLD],
        )
        return servo_traj_planner(
            path,
            servo_start_state=np.array([1, 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[0, 0, 0, 0, 0]]),
        )

    def _build_phase(self):
        if self.phase == 0:
            return self._start_segment()
        if self.bean_snapshot is None and self._valid_beans(self.bean_list):
            self.bean_snapshot = self.bean_list.copy()
            self.get_logger().info(
                f"Latched bean_list={self.bean_snapshot.tolist()}"
            )
        if self.bean_snapshot is None:
            return None
        beans = self.bean_snapshot.tolist()
        if self.phase == 1:
            return self.grasp_pick(1, beans)
        if self.phase == 2:
            return self.move_next_store(1, 2, beans, release_id=1)
        if self.phase == 3:
            return self.grasp_pick(2, beans)
        if self.phase == 4:
            return self.move_next_store(2, 3, beans, release_id=2)
        if self.phase == 5:
            return self.grasp_pick(3, beans)
        if self.phase == 6:
            if self.digit_snapshot is None and self._valid_digits(self.digit_list):
                self.digit_snapshot = self.digit_list.copy()
                self.get_logger().info(
                    f"Latched digit_list={self.digit_snapshot.tolist()}"
                )
            if self.digit_snapshot is None:
                return None
            return self.bypass_fiexed_release_all(
                beans, self.digit_snapshot.tolist()
            )
        return None

    def _publish_segment(self, trajectory) -> None:
        if not trajectory:
            raise RuntimeError(f"Phase {self.phase} generated no samples")
        # Each planner segment starts its clock at zero; normalize before the
        # timed-motion publisher so dt is positive across every segment.
        trajectory = [
            replace(sample, time_s=index / 40.0)
            for index, sample in enumerate(trajectory)
        ]
        self.publish_timed_motion(trajectory)
        last = trajectory[-1]
        self.segment_target = (last.x_mm, last.y_mm, -last.z_mm)
        self.segment_points = len(trajectory)
        self.segment_started_at = time.monotonic()
        self.segment_deadline = max(0.1, float(trajectory[-1].time_s) + 0.5)
        self.get_logger().info(
            f"Phase {self.phase}/6 published ({self.segment_points} samples); "
            f"waiting for target {self.segment_target}"
        )

    def _segment_done(self) -> bool:
        if self.segment_started_at is None:
            return False
        elapsed = time.monotonic() - self.segment_started_at
        if elapsed < self.segment_deadline:
            return False
        if any(value is None for value in self.feedback.values()):
            return elapsed >= self.segment_deadline + 5.0
        error = max(
            abs(self.feedback[axis] - target)
            for axis, target in zip(("x", "y", "z"), self.segment_target)
        )
        return error <= 25.0 or elapsed >= self.segment_deadline + 10.0

    def _phase_loop(self) -> None:
        if not self.running:
            return
        if self.segment_started_at is not None:
            if not self._segment_done():
                return
            self.get_logger().info(f"Phase {self.phase} completed")
            self.segment_started_at = None
            self.phase += 1
            if self.phase > 6:
                self.running = False
                self.published = True
                self.get_logger().info("Streaming fixed trajectory completed")
                return

        try:
            trajectory = self._build_phase()
            if trajectory is not None:
                self._publish_segment(trajectory)
            elif self.phase in (1, 2, 3, 4, 5):
                self.get_logger().info(
                    f"Phase {self.phase} waiting for valid bean_list (1,2,3)"
                )
            elif self.phase == 6:
                self.get_logger().info(
                    "Phase 6 waiting for valid digit_list (1,2,3,4,5)"
                )
        except Exception as exc:
            self.running = False
            self.get_logger().error(f"Phase {self.phase} failed: {exc}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FixedTrajStreamingPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
