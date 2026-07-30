#!/usr/bin/env python3
from __future__ import annotations

import time
from typing import List, Sequence, Optional, Tuple
from itertools import permutations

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
safe_h = np.array([0, 0, 545])
pick_h = np.array([0, 0, 80])
box_h = np.array([0, 0, 250])

height_p = np.array([[0, 0, 50], [0, 0.0, 150], [0, 0, 100]])
pick_p = np.array([[-1855, -500, 0], [-1600, 0.0, 0], [-1855, 500, 0]])
release_p = np.array([[1640, -875, 0.0], [1875, -400, 0.0], [1875, 0, 0.0], [1875, 400, 0.0],[1640, 875, 0.0]])
obstacle_waypoint = np.array([[-1000, 500, 0.0], [0, 0, 0.0], [1000, -500, 0.0]])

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
                [bean_list[pick_now_id - 1], 0, 1, 0, 0],   # 引导板关闭
                [0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0]
            ])
        else:
            servo_start = np.array([bean_list[pick_now_id - 1], 1, 0, 0, 0])
            servo_wps = np.array([
                [bean_list[pick_now_id - 1], 1, 1, 0, 0],   # 引导板关闭
                [0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0]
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

    # 放置
    def bypass_fiexed_release_all(self, bean_list: List[int], digit_list: List[int]):
        last_pick = tuple(pick_p[2]  + height_p[2] + box_h)
        waypointlist = [tuple(obstacle_waypoint[0] + safe_h), tuple(obstacle_waypoint[1] + safe_h), tuple(obstacle_waypoint[2] + safe_h)]
        waytoollist = [DeviceType.GRIPPER, DeviceType.GRIPPER, DeviceType.GRIPPER]
        traget_for_p_idx = [
            digit_list.index(bean)
            for bean in bean_list
        ]
        traget_for_p = release_p[traget_for_p_idx] + safe_h


        traj_obstacle = ctrl_tool_world(
            start_world=last_pick,
            start_tool=DeviceType.GRIPPER,
            goal_world=traget_for_p[0],
            goal_tool=DeviceType.RELEASE1,
            waypoint_list=waypointlist,
            waypoint_tool_list=waytoollist,
        )
        traj_obstacle_with_servo = servo_traj_planner(
            traj_obstacle,
            servo_start_state= np.array([bean_list[2], 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[bean_list[2], 0, 0, 0, 0] ]),
        )

        traj_release1 = ctrl_tool_world(
            start_world=traget_for_p[0],
            start_tool=DeviceType.RELEASE1,
            goal_world=traget_for_p[0],
            goal_tool=DeviceType.RELEASE1,
            waypoint_list=[],
            waypoint_tool_list=[],
        )
        traj_release1_with_servo = servo_traj_planner(
            traj_release1,
            servo_start_state= np.array([bean_list[2], 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[bean_list[2], 0, 0, 1, 0], [bean_list[2], 0, 0, 0, 0] ]),

        )

        traj_move1 = ctrl_tool_world(
            start_world=traget_for_p[0],
            start_tool=DeviceType.RELEASE1,
            goal_world=traget_for_p[1],
            goal_tool=DeviceType.RELEASE2,
            waypoint_list=[],
            waypoint_tool_list=[],
        )
        traj_move1_with_servo = servo_traj_planner(
            traj_move1,
            servo_start_state= np.array([bean_list[2], 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[bean_list[2], 0, 0, 0, 0] ]),
        )

        traj_release2 = ctrl_tool_world(
            start_world=traget_for_p[1],
            start_tool=DeviceType.RELEASE2,
            goal_world=traget_for_p[1],
            goal_tool=DeviceType.RELEASE2,
            waypoint_list=[],
            waypoint_tool_list=[],
        )
        traj_release2_with_servo = servo_traj_planner(
            traj_release2,
            servo_start_state= np.array([bean_list[2], 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[bean_list[2], 0, 0, 0, 1], [bean_list[2], 0, 0, 0, 0] ]),
        )

        traj_move2 = ctrl_tool_world(
            start_world=traget_for_p[1],
            start_tool=DeviceType.RELEASE2,
            goal_world=traget_for_p[2],
            goal_tool=DeviceType.RELEASE2,
            waypoint_list=[],
            waypoint_tool_list=[],
        )
        traj_move2_with_servo = servo_traj_planner(
            traj_move2,
            servo_start_state= np.array([bean_list[2], 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[bean_list[2], 0, 0, 0, 0] ]),
        )

        traj_release3 = ctrl_tool_world(
            start_world=traget_for_p[2],
            start_tool=DeviceType.RELEASE2,
            goal_world=traget_for_p[2],
            goal_tool=DeviceType.RELEASE2,
            waypoint_list=[],
            waypoint_tool_list=[],
        )
        traj_release3_with_servo = servo_traj_planner(
            traj_release3,
            servo_start_state= np.array([bean_list[2], 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[bean_list[2], 1, 1, 0, 0] ,[0, 1, 1, 0, 0]]),
        )
        traj = []
        traj.extend(traj_obstacle_with_servo)
        traj.extend(traj_release1_with_servo)
        traj.extend(traj_move1_with_servo)
        traj.extend(traj_release2_with_servo)
        traj.extend(traj_move2_with_servo)
        traj.extend(traj_release3_with_servo)
        return traj

    # 总轨迹
    def total_traj(self, bean_list: List[int], digit_list: List[int]):
        start_p = tuple([0, 0, 0])
        end_p = tuple(pick_p[0]  + height_p[0]+ box_h)
        waypointlist = [tuple([0, 0, 50])]
        waytoollist = [DeviceType.WORLD]

        # 1. 生成空间轨迹
        traj_start = ctrl_tool_world(
            start_world=start_p,
            start_tool=DeviceType.WORLD,
            goal_world=end_p,
            goal_tool=DeviceType.GRIPPER,
            waypoint_list=waypointlist,
            waypoint_tool_list=waytoollist,
        )

        traj_start_with_servo = servo_traj_planner(
            traj_start,
            servo_start_state= np.array([1, 0, 0, 0, 0]),
            servo_waypoint_list=np.array([[0, 0, 0, 0, 0] ]),
        )
        print("1")
        traj = []
        traj.extend(traj_start_with_servo)
        traj.extend(self.grasp_pick(1, bean_list=bean_list))
        print("2")
        traj.extend(self.move_next_store(1, 2, bean_list=bean_list, release_id=1))
        print("3")
        traj.extend(self.grasp_pick(2, bean_list=bean_list))
        print("4")
        traj.extend(self.move_next_store(2, 3, bean_list=bean_list, release_id=2))
        print("5")
        traj.extend(self.grasp_pick(3, bean_list=bean_list))
        print("6")
        traj.extend(self.bypass_fiexed_release_all(bean_list, digit_list))
        print("7")
        return traj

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


    def get_fastest_release(
        self,
        bean_list: List[int],
        digit_list: List[int],
    ) -> Tuple[List[int], List[int], bool, float]:
        """
        枚举 bean_list 对应目标位置的经过顺序，以及 guide_pre 的初始状态，
        寻找总时间最短的方案。

        start 固定为三个区域中第 2 区的位置 1：
            区域 0: digit_list 索引 0
            区域 1: digit_list 索引 1、2、3
            区域 2: digit_list 索引 4

        第 2 区的位置 1 对应 digit_list 的全局索引 2。

        参数：
            bean_list:
                由 1、2、3 组成的列表，例如 [1, 2, 3]。

            digit_list:
                由 1、2、3、4、5 组成的列表，例如 [2, 3, 1, 4, 5]。

        返回：
            release_list:
                最优方案依次经过的目标位置索引。
                其中的元素是 digit_list 中的索引。

            store_list:
                release_list 中每个目标位置在 traget_for_p 中的位置。

            guide_pre:
                最优方案对应的 guide_up 初始状态。

            min_time:
                最优方案的总时间。
        """

        # 检查输入是否合法
        if sorted(bean_list) != [1, 2, 3]:
            raise ValueError(
                f"bean_list 必须由 1、2、3 组成，当前为: {bean_list}"
            )

        if sorted(digit_list) != [1, 2, 3, 4, 5]:
            raise ValueError(
                f"digit_list 必须由 1、2、3、4、5 组成，当前为: {digit_list}"
            )

        # bean_list 中每个豆子在 digit_list 中的索引
        #
        # 例如：
        # bean_list  = [1, 2, 3]
        # digit_list = [2, 3, 1, 4, 5]
        #
        # traget_for_p = [2, 0, 1]
        traget_for_p = [
            digit_list.index(bean)
            for bean in bean_list
        ]

        # 固定起点：
        #
        # 三个区域为：
        #   区域 0: digit_list 索引 0
        #   区域 1: digit_list 索引 1、2、3
        #   区域 2: digit_list 索引 4
        #
        # “第 2 区的位置 1”按照全局索引表示为 2
        start_index = 2

        # 时间参数
        move_time_per_index = 0.5
        guide_switch_time = 1.0
        forbidden_time = 1000.0

        # traget_for_p 的第三个位置，即 bean_list[2] 对应的 digit_list 索引
        special_target = traget_for_p[2]

        def get_zone(position: int) -> int:
            """
            将 0、1、2、3、4 分成三个区域：

                digit_list 索引 0       -> 区域 0
                digit_list 索引 1、2、3 -> 区域 1
                digit_list 索引 4       -> 区域 2
            """
            if position == 0:
                return 0
            elif position in (1, 2, 3):
                return 1
            elif position == 4:
                return 2
            else:
                raise ValueError(f"非法位置索引: {position}")

        def crossed_zone_boundary(
            current_position: int,
            next_position: int,
        ) -> bool:
            """
            判断从一个位置移动到另一个位置时是否跨越了区域边界。

            实际边界为：
                0 和 1 之间
                3 和 4 之间

            如果从 0 直接移动到 4，虽然跨过了两个边界，
            但 guide_up 在第一次跨越边界后就会被置为 False，
            所以只计算一次 guide 操作时间。
            """
            return get_zone(current_position) != get_zone(next_position)

        def calculate_sequence_time(
            order: Tuple[int, int, int],
            guide_pre: bool,
        ) -> float:
            """
            计算一种目标位置经过顺序在指定 guide_pre 初始状态下的总时间。

            order:
                traget_for_p 中三个元素的排列。

                例如 order=(0, 2, 1) 表示依次经过：

                    traget_for_p[0]
                    traget_for_p[2]
                    traget_for_p[1]
            """

            # 如果第一个点就是 traget_for_p 的第三位，则该方案直接排除
            #
            # 对于当前测试数据：
            #   traget_for_p = [2, 0, 1]
            #   special_target = 1
            #
            # 所以第一个点为 1 的方案会被排除，
            # 第一个点为 2 的方案不会触发首点惩罚。
            if order[0] == 2:
                return forbidden_time

            total_time = 0.0
            guide_up = guide_pre
            current_position = start_index

            for step, target_index in enumerate(order):
                next_position = traget_for_p[target_index]

                # 从当前位置移动到下一个目标位置
                total_time += (
                    abs(next_position - current_position)
                    * move_time_per_index
                )

                # 第一段：从固定的 start 移动到第 1 区或第 3 区
                #
                # 三个区域按照 1、2、3 编号时：
                #   第 1 区 = digit_list 索引 0
                #   第 2 区 = digit_list 索引 1、2、3
                #   第 3 区 = digit_list 索引 4
                #
                # 因此“第 1、3 区”对应内部区域编号 0 和 2。
                #
                # 规则：
                #   1. 时间增加 1
                #   2. guide_up 置为 False
                if step == 0:
                    if guide_up and get_zone(next_position) in (0, 2):
                        total_time += guide_switch_time
                        guide_up = False

                # 后续移动：
                # 当 guide_up=True 时，跨越相邻区域边界：
                #   1. 时间增加 1
                #   2. guide_up 置为 False
                elif guide_up and crossed_zone_boundary(
                    current_position,
                    next_position,
                ):
                    total_time += guide_switch_time
                    guide_up = False

                # 到达 traget_for_p 的第三位之前：
                # 如果 guide_up=False，则：
                #   1. 时间增加 1
                #   2. guide_up 置为 True
                #
                # 这一步放在区域跨越之后，可以保证真正到达特殊目标时
                # guide_up 已经恢复为 True。
                if next_position == special_target and not guide_up:
                    total_time += guide_switch_time
                    guide_up = True

                current_position = next_position

            return total_time

        best_time = float("inf")
        best_order = None
        best_guide_pre = False

        # 枚举 guide_pre 的两种状态
        for guide_pre in (False, True):

            # 枚举 traget_for_p 三个位置的 6 种排列
            for order in permutations(range(3)):
                current_time = calculate_sequence_time(
                    order=order,
                    guide_pre=guide_pre,
                )

                # 使用 <，因此时间完全相同时保留先枚举到的方案
                if current_time < best_time:
                    best_time = current_time
                    best_order = order
                    best_guide_pre = guide_pre

        if best_order is None:
            raise RuntimeError("没有找到可行的释放顺序")

        # store_list 是依次经过的目标位置在 traget_for_p 中的下标
        store_list = list(best_order)

        # release_list 是实际依次经过的目标位置索引
        release_list = [
            traget_for_p[target_index]
            for target_index in best_order
        ]

        return (
            release_list,
            store_list,
            best_guide_pre,
            best_time,
        )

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
                s.vx_mm_s, s.vy_mm_s, -s.vz_mm_s,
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
        # trajectory = node.move_next_store(1, 2, [1, 2, 3], 1)

        # trajectory = node.grasp_pick(1, [1, 2, 3])
        trajectory = node.total_traj(bean_list=[1, 2, 3], digit_list=[1, 2, 3, 4, 5])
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
        print("release list:", node.get_fastest_release(bean_list=[1,2,3], digit_list=[4, 2, 1, 3, 5]))

        node.get_logger().info('Trajectory published, shutting down.')
    except Exception as e:
        node.get_logger().error(f'Failed: {e}')
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
