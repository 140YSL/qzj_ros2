#!/usr/bin/env python3
"""Run the fixed smooth XYZ trajectory with all five servo states held at zero."""

from __future__ import annotations

import sys
from dataclasses import replace

import rclpy
from rclpy.utilities import remove_ros_args

from traj.fixed_traj_smooth import FixedTrajSmoothPublisher, build_arg_parser


SERVO_HOLD_STATE = (0, 0, 0, 0, 0)


class FixedTrajSmoothNoServoPublisher(FixedTrajSmoothPublisher):
    """Reuse the smooth fixed workflow while suppressing every servo transition."""

    def total_traj(self, bean_list, digit_list):
        trajectory = super().total_traj(bean_list=bean_list, digit_list=digit_list)
        return [
            replace(sample, servo_bits=SERVO_HOLD_STATE)
            for sample in trajectory
        ]


def main(args=None) -> None:
    argv = sys.argv if args is None else [sys.argv[0], *args]
    cli_args = build_arg_parser().parse_args(remove_ros_args(argv)[1:])
    rclpy.init(args=argv)
    node = FixedTrajSmoothNoServoPublisher(
        cli_args.bean_list,
        cli_args.digit_list,
    )
    node.get_logger().info("No-servo mode enabled: all five servo states are fixed at zero")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
