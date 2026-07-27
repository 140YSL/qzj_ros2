#!/usr/bin/env python3
from __future__ import annotations

import time
from typing import List, Sequence

import numpy as np

import rclpy
from rclpy.node import Node

# ROS2 message types
from std_msgs.msg import Float64MultiArray, MultiArrayDimension, MultiArrayLayout

# Trajectory planning imports
from traj.smooth_planner import TrajectorySample3D, DeviceType, Point3D
from traj.smooth_planner import ctrl_tool_world
from traj.servo_traj_planner import servo_traj_planner, trajectory_to_timed_motion_array


TIMED_MOTION_PROTOCOL_LABEL = "timed_motion"
TIMED_MOTION_TRAJECTORY_DIMS = 12

DT_DEFAULT = 1.0 / 40.0  # 最后一个采样点的默认 dt

gripper_h = np.array([[0, 0, 0.115], [0, 0, 0.120], [0, 0, 0.115]])
safe_h = np.array([0, 0, 535])
pick_h = np.array([0, 0, 80])
box_h = np.array([0, 0, 150])

height_p = np.array([[0, 0, 50], [0, 0.0, 0], [0, 0, 0]])
pick_p = np.array([[-1855, -500, 0], [-1600, 0.0, 0], [-1855, 500, 0]])
release_p = np.array([[1640, -875, 0.0], [1875, -400, 0.0], [1875, 0, 0.0], [1875, 400, 0.0],[1640, 875, 0.0]])

class TrajectoryPublisher(Node):
    """
    轨迹发布节点：负责生成测试轨迹、格式转换、以及 ROS 话题发布。
    """

    def __init__(self):
        super().__init__('trajectory_publisher')
        self.publisher = self.create_publisher(
            Float64MultiArray,
            '/fixed_trajectory',
            10,
        )
        self.get_logger().info('TrajectoryPublisher node started, publishing to /fixed_trajectory')

    # ------------------------------------------------------------------ #
    # 1. 轨迹生成（原 gen_smooth_traj，现改名为 test）
    # ------------------------------------------------------------------ #

    # 移动到下一点并且储存
    def move_next_store(self, pick_now_id: int, pick_next_id: int, bean_list: List[int], release_id: int)-> List[TrajectorySample3D]:
        """
        pick_now_id,pick_next_id,bean_id 为1-3
        """
        start_p = tuple(pick_p[pick_now_id - 1]  + height_p[pick_now_id - 1] + box_h)
        end_p = tuple(pick_p[pick_next_id-1]  + height_p[pick_next_id-1]+ box_h)
        waypointlist = [tuple(pick_p[pick_next_id-1] + safe_h)]
        waytoollist = [DeviceType.GRIPPER]

        # 1. 生成空间轨迹
        traj = ctrl_tool_world(
            start_world=start_p,
            start_tool=DeviceType.GRIPPER,
            goal_world=end_p,
            goal_tool=DeviceType.GRIPPER,
            waypoint_list=waypointlist,
            waypoint_tool_list=waytoollist,
        )

        # 2. 规划舵机动作
        if release_id == 1:
            servo_start = np.array([bean_list[pick_now_id - 1], 0, 0, 0, 0])
            servo_wps = np.array([
                [bean_list[pick_now_id - 1], 1, 1, 0, 0],   # 引导板关闭
                [0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0]
            ])
        else:
            servo_start = np.array([bean_list[pick_now_id - 1], 1, 0, 0, 0])
            servo_wps = np.array([
                [bean_list[pick_now_id - 1], 0, 1, 0, 0],   # 引导板关闭
                [0, 1, 1, 0, 0],
                [0, 1, 0, 0, 0]
            ])

        traj_with_servo = servo_traj_planner(
            traj,
            servo_start_state=servo_start,
            servo_waypoint_list=servo_wps,
        )

        return traj_with_servo

    # 抓取
    def grasp_pick(self, pick_id: int, bean_list: List[int]):
        """
        pick_now_id,pick_next_id,bean_id 为1-3
        """
        start_p = tuple(pick_p[pick_id - 1] + height_p[pick_id - 1] + box_h)
        end_p_1 = tuple(pick_p[pick_id-1] + gripper_h[bean_list[pick_id-1]-1] + height_p[pick_id-1])
        end_p_2 = tuple(pick_p[pick_id-1] + gripper_h[bean_list[pick_id-1]-1] + height_p[pick_id-1] + pick_h)
        waypointlist = []
        waytoollist = []

        traj = []
        # 1. 生成空间轨迹
        traj_down = ctrl_tool_world(
            start_world=start_p,
            start_tool=DeviceType.GRIPPER,
            goal_world=end_p_1,
            goal_tool=DeviceType.GRIPPER,
            waypoint_list=waypointlist,
            waypoint_tool_list=waytoollist,
        )

        # 2. 规划舵机动作
        servo_start = np.array([0, 0, 0, 0, 0])
        servo_wps = np.array([
            [0, 0, 0, 0, 0]
        ])

        traj_down_with_servo = servo_traj_planner(
            traj_down,
            servo_start_state=servo_start,
            servo_waypoint_list=servo_wps,
        )

        # 1. 生成空间轨迹
        traj_pick = ctrl_tool_world(
            start_world=end_p_1,
            start_tool=DeviceType.GRIPPER,
            goal_world=end_p_2,
            goal_tool=DeviceType.GRIPPER,
            waypoint_list=waypointlist,
            waypoint_tool_list=waytoollist,
            max_velocity=60
        )
        traj_pick_with_servo = servo_traj_planner(
            traj_pick,
            servo_start_state= np.array([0, 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[1, 0, 0, 0, 0] ]),
        )

        # 1. 生成空间轨迹
        traj_pick_fast = ctrl_tool_world(
            start_world=end_p_2,
            start_tool=DeviceType.GRIPPER,
            goal_world=start_p,
            goal_tool=DeviceType.GRIPPER,
            waypoint_list=waypointlist,
            waypoint_tool_list=waytoollist,
        )
        traj_pick_with_servo_fast = servo_traj_planner(
            traj_pick_fast,
            servo_start_state= np.array([1, 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[1, 0, 0, 0, 0] ]),
        )
        traj.extend(traj_down_with_servo)
        traj.extend(traj_pick_with_servo)
        traj.extend(traj_pick_with_servo_fast)

        return traj

    def bypass_release_all(self, bean_list: List[int], digit_list: List[int]):
        last_pick = tuple(pick_p[2]  + height_p[2] + box_h)
        pass
    
    def test(self) -> List[TrajectorySample3D]:
        """
        生成一条测试轨迹（robot0 坐标系，mm）。
        """
        start_p = tuple([0, 0, 200])
        end_p = tuple([1000, -500, 200])
        waypointlist = [tuple([1000, -500, 530])]
        waytoollist = [DeviceType.GRIPPER]

        # 1. 生成空间轨迹
        traj = ctrl_tool_world(
            start_world=start_p,
            start_tool=DeviceType.GRIPPER,
            goal_world=end_p,
            goal_tool=DeviceType.GRIPPER,
            waypoint_list=waypointlist,
            waypoint_tool_list=waytoollist,
        )

        # 2. 规划舵机动作
        servo_start = np.array([1, 0, 0, 0, 0])
        servo_wps = np.array([
            [1, 0, 1, 0, 0],   # 引导板关闭
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0]
        ])

        traj_with_servo = servo_traj_planner(
            traj,
            servo_start_state=servo_start,
            servo_waypoint_list=servo_wps,
        )

        return traj_with_servo
    # ------------------------------------------------------------------ #
    # 2. 内部工具：构建 12 维 timed motion 消息并发布
    # ------------------------------------------------------------------ #
    def _build_timed_motion_msg(self, rows: List[List[float]]) -> Float64MultiArray:
        """
        将每点 12 维的行列表打包为 Float64MultiArray。

        每行格式（单位 mm / mm/s / s）：
          [x, y, z, vx, vy, vz, s1, s2, s3, s4, s5, dt]
        layout.dim[1].label 必须为 TIMED_MOTION_PROTOCOL_LABEL，
        bridge 端靠它识别为 timed_motion（motion_ctrl）模式。
        """
        n_points = len(rows)
        n_dims = TIMED_MOTION_TRAJECTORY_DIMS

        msg = Float64MultiArray()
        msg.layout = MultiArrayLayout()
        msg.layout.dim = [
            MultiArrayDimension(
                label="points",
                size=n_points,
                stride=n_points * n_dims,
            ),
            MultiArrayDimension(
                label=TIMED_MOTION_PROTOCOL_LABEL,  # 关键：协议识别标签
                size=n_dims,
                stride=n_dims,
            ),
        ]
        msg.layout.data_offset = 0

        flat_data: List[float] = []
        for row in rows:
            flat_data.extend(float(v) for v in row)
        msg.data = flat_data
        return msg

    def _publish_msg(self, msg: Float64MultiArray, repeat: int = 10, interval: float = 0.1) -> None:
        for i in range(repeat):
            self.publisher.publish(msg)
            self.get_logger().info(f'Published trajectory msg ({i + 1}/{repeat})')
            time.sleep(interval)

    # ------------------------------------------------------------------ #
    # 3. 轨迹列表 -> 12 维 timed motion 并发布（带/不带 servo_bits 通用）
    # ------------------------------------------------------------------ #
    def publish_timed_motion(
        self,
        trajectory: Sequence[TrajectorySample3D],
        repeat: int = 10,
        interval: float = 0.1,
    ) -> None:
        """
        将轨迹转换为 motion_ctrl 对应的 12 维 timed motion 消息并发布。

        每点 12 维（单位 mm / mm/s / s）：
          [x, y, z, vx, vy, vz, s1, s2, s3, s4, s5, dt]
        servo_bits 直接取采样点上的值；若轨迹未融合舵机动作，
        dataclass 默认值保证其为 (0, 0, 0, 0, 0)。
        """
        rows: List[List[float]] = []
        for i, s in enumerate(trajectory):
            dt = (trajectory[i + 1].time_s - s.time_s) if i < len(trajectory) - 1 else DT_DEFAULT
            servo = list(s.servo_bits) + [0] * (5 - len(s.servo_bits))
            rows.append([
                s.x_mm, s.y_mm, -s.z_mm,
                s.vx_mm_s, s.vy_mm_s, s.vz_mm_s,
                float(servo[0]), float(servo[1]), float(servo[2]),
                float(servo[3]), float(servo[4]),
                dt,
            ])

        msg = self._build_timed_motion_msg(rows)
        servo_active = any(any(row[6:11]) for row in rows)
        self.get_logger().info(
            f'publish_timed_motion: {len(rows)} points x 12 dims, '
            f'servo={"已融合" if servo_active else "全 0"}'
        )
        self._publish_msg(msg, repeat=repeat, interval=interval)

def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryPublisher()
    try:
        # 1. 生成带舵机动作的测试轨迹
        trajectory = node.move_next_store(1, 2, [1, 2, 3], 1)
        # trajectory = node.grasp_pick(1, [1, 2, 3])
        node.get_logger().info(f'Trajectory generated: {len(trajectory)} points')

        # 打印 servo_bits 变化点，验证舵机动作已融合
        last_bits = None
        for i, s in enumerate(trajectory):
            if s.servo_bits != last_bits:
                node.get_logger().info(
                    f'  servo change @ idx={i}, t={s.time_s:.3f}s, '
                    f'z={s.z_mm:.1f}mm, bits={s.servo_bits}'
                )
                last_bits = s.servo_bits

        # 2. 带 servo_bits 发布（motion_ctrl 12 维）
        node.publish_timed_motion(trajectory)

        # 如需发送不带舵机的轨迹，改用：
        # node.publish_timed_motion_without_servo(trajectory)

        node.get_logger().info('Trajectory published, shutting down.')
    except Exception as e:
        node.get_logger().error(f'Failed: {e}')
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()