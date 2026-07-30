#!/usr/bin/env python3
"""Fixed pick/release workflow with non-stopping obstacle waypoints."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from typing import Optional, Sequence

import numpy as np
import rclpy
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Int32MultiArray
from std_srvs.srv import Trigger

from traj.smooth_planner import (
    DeviceType,
    change_robot02tool,
    ctrl_tool_world,
    field0_p_robot0,
    world_to_robot0,
)
from traj.smooth_traj import TrajectoryPublisher, box_h, height_p, pick_p, release_p, safe_h


class FixedTrajSmoothPublisher(TrajectoryPublisher):
    """Generate the fixed workflow as a dense timed-motion trajectory.

    Unlike ``fixed_traj``, obstacle waypoints are path constraints rather than
    stop targets. ``smooth_traj.TrajectoryPublisher.total_traj`` performs one
    velocity plan across that obstacle segment, so its intermediate waypoints
    retain non-zero velocity.
    """

    obstacle_waypoints = np.array(
        [
            [-1000.0, 500.0, 0.0],
            [1000.0, -500.0, 0.0],
        ]
    )

    # Physical side names use the operator's view: standing at the origin and
    # looking along +X. In this view +Y is left and -Y is right.
    RIGHT_SLOT = 0
    MIDDLE_SLOTS = (1, 2, 3)
    LEFT_SLOT = 4
    CLASSIFY_TOWARDS_LOWER_SLOT = 1
    CLASSIFY_TOWARDS_HIGHER_SLOT = 0
    EARLY_GUIDE_TO_GRIPPER_DELAY_S = 2.0
    RELEASE_MOUTH_Y_OFFSETS = {
        DeviceType.RELEASE1: -25.0,
        DeviceType.RELEASE2: 25.0,
    }
    RELEASE_MOUTH_X_CORRECTIONS = {
        # Existing release1 X calibration produces 1603.28 mm at a middle
        # box. This correction represents the mouth calibration, not a box
        # position change.
        DeviceType.RELEASE1: -3.28,
        DeviceType.RELEASE2: 0.0,
    }

    @staticmethod
    def _tool_for_cargo(cargo: int) -> DeviceType:
        return (DeviceType.RELEASE1, DeviceType.RELEASE2, DeviceType.RELEASE2)[cargo]

    def _tool_for_release(self, cargo, slot, order) -> DeviceType:
        if cargo != 2 or slot not in self.MIDDLE_SLOTS:
            return self._tool_for_cargo(cargo)

        # For a middle r3, open the gripper over the chute that was released
        # first: r1 first -> release1 chute, r2 first -> release2 chute.
        first_stored_cargo = next(item for item in order if item in (0, 1))
        return (
            DeviceType.RELEASE1
            if first_stored_cargo == 0
            else DeviceType.RELEASE2
        )

    @classmethod
    def _target_point(cls, slot: int, tool: DeviceType):
        point = np.asarray(release_p[slot] + safe_h, dtype=float).copy()
        # release_p Y is already expressed in the release-axis coordinate.
        # Cancel the generic world-to-robot Y translation, then account for
        # the physical mouth offset so a +/-875 mm box is reached at an axis
        # position of +/-850 mm without changing release_p or joint limits.
        point[0] += cls.RELEASE_MOUTH_X_CORRECTIONS.get(tool, 0.0)
        point[1] += field0_p_robot0[1]
        # Keep the outer-mouth correction tied to the coordinate-side slot,
        # independently of the operator-facing LEFT/RIGHT naming above.
        if slot == 0:
            mouth_y_offset = -25.0
        elif slot == 4:
            mouth_y_offset = 25.0
        else:
            mouth_y_offset = cls.RELEASE_MOUTH_Y_OFFSETS.get(tool, 0.0)
        point[1] -= mouth_y_offset
        return tuple(point)

    @classmethod
    def _classify_towards(cls, source_slot: int, target_slot: int) -> int:
        """Return the classify state for motion toward the target slot."""
        if target_slot > source_slot:
            return cls.CLASSIFY_TOWARDS_HIGHER_SLOT
        return cls.CLASSIFY_TOWARDS_LOWER_SLOT

    def _nearest_from_bypass(self, cargos, target_slots):
        bypass_exit = self.obstacle_waypoints[-1] + safe_h
        return min(
            cargos,
            key=lambda cargo: float(
                np.linalg.norm(release_p[target_slots[cargo]] + safe_h - bypass_exit)
            ),
        )

    def select_release_case(self, target_slots):
        """Return the exhaustive release case and cargo visit order."""
        r1, r2, r3 = target_slots
        r12_middle = [slot in self.MIDDLE_SLOTS for slot in (r1, r2)]
        if r3 in self.MIDDLE_SLOTS:
            if all(r12_middle):
                first = self._nearest_from_bypass((0, 1), target_slots)
                return "all_middle", [first, 1 - first, 2]
            if any(r12_middle):
                middle_cargo = 0 if r12_middle[0] else 1
                outer_cargo = 1 - middle_cargo
                return "one_middle", [outer_cargo, middle_cargo, 2]

            right_cargo = 0 if r1 == self.RIGHT_SLOT else 1
            left_cargo = 1 - right_cargo
            return "outer_pair", [right_cargo, 2, left_cargo]

        first = self._nearest_from_bypass((0, 1), target_slots)
        return "r3_outer", [first, 1 - first, 2]

    @staticmethod
    def _motion_with_state(
        start_point,
        start_tool,
        goal_point,
        goal_tool,
        servo_state,
        waypoint_list=(),
        waypoint_tool_list=(),
    ):
        samples = ctrl_tool_world(
            start_world=start_point,
            start_tool=start_tool,
            goal_world=goal_point,
            goal_tool=goal_tool,
            waypoint_list=waypoint_list,
            waypoint_tool_list=waypoint_tool_list,
        )
        state = tuple(int(v) for v in servo_state)
        return [replace(sample, servo_bits=state) for sample in samples]

    @staticmethod
    def _stationary_transition(
        point, tool, state, target_state, minimum_duration_s=0.0
    ):
        samples = ctrl_tool_world(
            start_world=point,
            start_tool=tool,
            goal_world=point,
            goal_tool=tool,
            waypoint_list=[],
            waypoint_tool_list=[],
        )
        current = np.asarray(state, dtype=int)
        target = np.asarray(target_state, dtype=int)
        dwell_times = []
        for index, (old, new) in enumerate(zip(current, target)):
            if old == new:
                continue
            if index == 0:
                old_open = old in (0, 4)
                new_open = new in (0, 4)
                if old_open != new_open:
                    dwell_times.append(2.0 if new_open else 0.9)
            elif old == 0 and new != 0:
                dwell_times.append((1.0, 1.0, 2.0, 2.0)[index - 1])
            elif old != 0 and new == 0:
                dwell_times.append((1.0, 1.0, 2.0, 2.0)[index - 1])

        duration = max(max(dwell_times, default=0.025), minimum_duration_s)
        count = max(1, math.ceil(duration * 40.0))
        base = samples[-1]
        target_tuple = tuple(int(v) for v in target)
        return [
            replace(
                base,
                time_s=i / 40.0,
                speed_mm_s=0.0,
                acceleration_mm_s2=0.0,
                vx_mm_s=0.0,
                vy_mm_s=0.0,
                vz_mm_s=0.0,
                ax_mm_s2=0.0,
                ay_mm_s2=0.0,
                az_mm_s2=0.0,
                servo_bits=target_tuple,
            )
            for i in range(count + 1)
        ]

    @staticmethod
    def _set_state_after_world_point(samples, point, tool, target_state):
        """Change servo state at the sample nearest a pass-through world point."""
        point_robot0 = world_to_robot0(change_robot02tool(point, tool))
        event_index = min(
            range(len(samples)),
            key=lambda i: (
                (samples[i].x_mm - point_robot0[0]) ** 2
                + (samples[i].y_mm - point_robot0[1]) ** 2
                + (samples[i].z_mm - point_robot0[2]) ** 2
            ),
        )
        state = tuple(int(v) for v in target_state)
        return [
            replace(sample, servo_bits=state) if i >= event_index else sample
            for i, sample in enumerate(samples)
        ]

    @staticmethod
    def _released_state(state, cargo, outlet_tool=None):
        target = np.asarray(state, dtype=int).copy()
        if cargo == 0:
            target[3], target[4] = 1, 0
        elif cargo == 1:
            target[3], target[4] = 0, 1
        else:
            target[0] = 4
            if outlet_tool == DeviceType.RELEASE1:
                target[3], target[4] = 1, 0
            elif outlet_tool == DeviceType.RELEASE2:
                target[3], target[4] = 0, 1
        return target

    def bypass_fiexed_release_all(self, bean_list, digit_list):
        """Traverse release slots using the four exhaustive placement cases."""
        target_slots = [digit_list.index(bean) for bean in bean_list]
        case_name, order = self.select_release_case(target_slots)
        self.get_logger().info(
            f"Release strategy={case_name}, slots={target_slots}, cargo_order={order}"
        )

        current_point = tuple(pick_p[2] + height_p[2] + box_h)
        current_tool = DeviceType.GRIPPER
        state = np.array([bean_list[2], 0, 0, 0, 0], dtype=int)
        trajectory = []

        for step, cargo in enumerate(order):
            slot = target_slots[cargo]
            goal_tool = self._tool_for_release(cargo, slot, order)
            goal_point = self._target_point(slot, goal_tool)
            self.get_logger().info(
                f"Release step={step + 1}, cargo=r{cargo + 1}, "
                f"slot={slot}, tool={goal_tool.value}, target={goal_point}"
            )
            waypoints = []
            waypoint_tools = []

            if step == 0:
                waypoints = [tuple(point + safe_h) for point in self.obstacle_waypoints]
                waypoint_tools = [DeviceType.GRIPPER] * len(waypoints)

            moving_state = state.copy()
            # Case 3: close guide and send classify toward the left while the
            # mechanism leaves r3; motion starts immediately without a dwell.
            if case_name == "outer_pair" and step == 2:
                moving_state[1] = self.CLASSIFY_TOWARDS_LOWER_SLOT
                moving_state[2] = 0

            motion = self._motion_with_state(
                current_point,
                current_tool,
                goal_point,
                goal_tool,
                moving_state,
                waypoint_list=waypoints,
                waypoint_tool_list=waypoint_tools,
            )

            # Case 3: open guide and select the right-side channel while passing
            # the rightmost middle slot (-Y from the operator's +X view). The
            # trajectory remains one motion.
            if case_name == "outer_pair" and cargo == 2:
                event_state = moving_state.copy()
                event_state[1] = self.CLASSIFY_TOWARDS_HIGHER_SLOT
                event_state[2] = 1
                motion = self._set_state_after_world_point(
                    motion,
                    self._target_point(self.MIDDLE_SLOTS[0], goal_tool),
                    goal_tool,
                    event_state,
                )
                state = event_state
            else:
                state = moving_state

            trajectory.extend(motion)
            current_point, current_tool = goal_point, goal_tool

            released = self._released_state(state, cargo, goal_tool)

            # Cases 1/2: while releasing the middle r1/r2 cargo, prepare guide
            # and classify for r3 so gripper opening at r3 needs no guide wait.
            if (
                case_name in ("one_middle", "all_middle")
                and step == 1
                and cargo in (0, 1)
            ):
                released[1] = self._classify_towards(slot, target_slots[2])
                released[2] = 1

            # Case 4 follows the fixed trajectory convention: guide is raised
            # before the final gripper release at outer r3.
            if case_name == "r3_outer" and cargo == 2:
                guide_ready = state.copy()
                guide_ready[2] = 1
                trajectory.extend(
                    self._stationary_transition(
                        current_point,
                        current_tool,
                        state,
                        guide_ready,
                        minimum_duration_s=self.EARLY_GUIDE_TO_GRIPPER_DELAY_S,
                    )
                )
                state = guide_ready
                released = self._released_state(state, cargo, goal_tool)

            trajectory.extend(
                self._stationary_transition(
                    current_point, current_tool, state, released
                )
            )
            state = released

        return trajectory

    def __init__(
        self,
        bean_list_arg: Optional[Sequence[int]] = None,
        digit_list_arg: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.bean_list = self._as_int_array(bean_list_arg)
        self.digit_list = self._as_int_array(digit_list_arg)
        self.published = False

        self.bean_sub = self.create_subscription(
            Int32MultiArray, "/bean_list", self.bean_callback, 10
        )
        self.digit_sub = self.create_subscription(
            Int32MultiArray, "/digit_list", self.digit_callback, 10
        )
        self.start_service = self.create_service(
            Trigger, "/start_traj", self.start_callback
        )
        self.get_logger().info(
            "Smooth fixed trajectory ready; waiting for bean/digit data and /start_traj"
        )

    @staticmethod
    def _as_int_array(values: Optional[Sequence[int]]) -> Optional[np.ndarray]:
        if values is None:
            return None
        return np.asarray(values, dtype=int).flatten()

    def bean_callback(self, msg: Int32MultiArray) -> None:
        if self.bean_list is None:
            self.bean_list = np.asarray(msg.data, dtype=int).flatten()

    def digit_callback(self, msg: Int32MultiArray) -> None:
        if self.digit_list is None:
            self.digit_list = np.asarray(msg.data, dtype=int).flatten()

    def _validate_inputs(self) -> Optional[str]:
        if self.bean_list is None or self.digit_list is None:
            return "Waiting for /bean_list and /digit_list"
        if sorted(self.bean_list.tolist()) != [1, 2, 3]:
            return f"bean_list must be a permutation of [1, 2, 3], got {self.bean_list.tolist()}"
        if sorted(self.digit_list.tolist()) != [1, 2, 3, 4, 5]:
            return f"digit_list must be a permutation of [1, 2, 3, 4, 5], got {self.digit_list.tolist()}"
        return None

    def start_callback(self, _request: Trigger.Request, response: Trigger.Response):
        if self.published:
            response.success = False
            response.message = "Trajectory has already been published; restart the node to resend"
            return response

        error = self._validate_inputs()
        if error is not None:
            response.success = False
            response.message = error
            return response

        bean_list = self.bean_list.tolist()
        digit_list = self.digit_list.tolist()
        try:
            trajectory = self.total_traj(bean_list=bean_list, digit_list=digit_list)
        except Exception as exc:
            self.get_logger().error(f"Smooth trajectory generation failed: {exc}")
            response.success = False
            response.message = str(exc)
            return response

        trajectory = [
            replace(sample, time_s=index / 40.0)
            for index, sample in enumerate(trajectory)
        ]
        # Publishes [x, y, z, vx, vy, vz, servo1..servo5, dt]. The obstacle
        # waypoints belong to one continuous motion segment and are not stops.
        self.publish_timed_motion(trajectory)
        self.published = True
        response.success = True
        response.message = (
            f"Published smooth timed-motion trajectory with {len(trajectory)} samples"
        )
        return response


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish the fixed workflow with non-stopping obstacle waypoints."
    )
    parser.add_argument("--bean-list", nargs=3, type=int, default=None)
    parser.add_argument("--digit-list", nargs=5, type=int, default=None)
    return parser


def main(args=None) -> None:
    argv = sys.argv if args is None else [sys.argv[0], *args]
    cli_args = build_arg_parser().parse_args(remove_ros_args(argv)[1:])
    rclpy.init(args=argv)
    node = FixedTrajSmoothPublisher(cli_args.bean_list, cli_args.digit_list)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
