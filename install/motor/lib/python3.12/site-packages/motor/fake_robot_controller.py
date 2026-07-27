#!/usr/bin/env python3
"""
fake_robot_controller.py
订阅 /fixed_trajectory (Float64MultiArray)，同时控制：
1. x_axis / y_axis / z_axis 的直线插值运动
2. guide_joint / gripper / classify_joint / release_joint1 / release_joint2

Float64MultiArray 数据格式：
- layout.dim[0].size = 轨迹点数
- layout.dim[1].size = 每点维度 (8)
- data 扁平化存储，reshape 后为 [N, 8]
- 每点前 3 维: x, y, z
- 每点后 5 维: guide_joint, gripper, classify_joint, release_joint1, release_joint2 (0 或 1)
"""

from pathlib import Path
import os
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import Float64MultiArray
from rclpy.node import Node
from sensor_msgs.msg import JointState

from motor.traj_protocol import SERVO_JOINT_NAMES


MOTION_JOINT_NAMES = ['x_axis', 'y_axis', 'z_axis']


def resolve_default_urdf_path() -> str:
    try:
        share_dir = get_package_share_directory('qzj_description')
        share_urdf_path = os.path.join(share_dir, 'urdf', 'qzj_description.urdf')
        if os.path.exists(share_urdf_path):
            return share_urdf_path
    except Exception:
        pass

    source_urdf_path = (
        Path(__file__).resolve().parents[2]
        / 'qzj_description'
        / 'urdf'
        / 'qzj_description.urdf'
    )
    return str(source_urdf_path)


def load_joint_limits(urdf_path: str):
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    joint_limits = {}
    for joint in root.findall('joint'):
        joint_name = joint.attrib.get('name')
        if joint_name not in SERVO_JOINT_NAMES:
            continue

        limit = joint.find('limit')
        if limit is None:
            raise ValueError(f'关节 {joint_name} 在 URDF 中缺少 <limit> 标签')

        lower = float(limit.attrib['lower'])
        upper = float(limit.attrib['upper'])
        joint_limits[joint_name] = (lower, upper)

    missing_joints = [name for name in SERVO_JOINT_NAMES if name not in joint_limits]
    if missing_joints:
        raise ValueError(f'URDF 中缺少这些舵机关节: {missing_joints}')

    return joint_limits


class FakeRobotController(Node):
    def __init__(self):
        super().__init__('fake_robot_controller')

        self.declare_parameter('linear_speed', 0.5)        # xyz 运动速度 (m/s)
        self.declare_parameter('angular_speed', 1.0)       # 旋转关节速度 (rad/s)
        self.declare_parameter('publish_rate', 50.0)       # JointState 发布频率 (Hz)
        self.declare_parameter('wait_time', 0.5)           # xyz 到点等待时间 (s)
        self.declare_parameter('urdf_path', resolve_default_urdf_path())

        self.linear_speed = self.get_parameter('linear_speed').value
        self.angular_speed = self.get_parameter('angular_speed').value
        self.publish_rate = self.get_parameter('publish_rate').value
        self.wait_time = self.get_parameter('wait_time').value
        self.urdf_path = self.get_parameter('urdf_path').value

        self.joint_names = MOTION_JOINT_NAMES + SERVO_JOINT_NAMES

        self.joint_limits = load_joint_limits(self.urdf_path)
        self.servo_lower_limits = np.array([
            self.joint_limits[name][0] for name in SERVO_JOINT_NAMES
        ])
        self.servo_upper_limits = np.array([
            self.joint_limits[name][1] for name in SERVO_JOINT_NAMES
        ])

        self.current_joint_pos = np.zeros(len(self.joint_names))
        self.current_joint_pos[3:] = self.servo_lower_limits.copy()
        self.target_servo_pos = self.current_joint_pos[3:].copy()

        self.traj_points = []          # list of np.ndarray, shape (3,)
        self.traj_servo_targets = []   # list of np.ndarray, shape (5,)
        self.current_idx = 0
        self.target_xyz = None
        self.is_xyz_moving = False
        self.wait_start_time = None

        self.traj_sub = self.create_subscription(
            Float64MultiArray, '/fixed_trajectory', self.traj_callback, 10
        )
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)

        self.timer_period = 1.0 / self.publish_rate
        self.timer = self.create_timer(self.timer_period, self.control_loop)

        self.get_logger().info('Fake Robot Controller 启动')
        self.get_logger().info(
            f'linear_speed={self.linear_speed} m/s, '
            f'angular_speed={self.angular_speed} rad/s, '
            f'rate={self.publish_rate} Hz, wait={self.wait_time} s'
        )
        self.get_logger().info(f'urdf_path={self.urdf_path}')
        for joint_name in SERVO_JOINT_NAMES:
            lower, upper = self.joint_limits[joint_name]
            self.get_logger().info(f'{joint_name}: lower={lower:.3f}, upper={upper:.3f}')
        self.get_logger().info('等待 /fixed_trajectory ...')

    def traj_callback(self, msg: Float64MultiArray):
        self.get_logger().warn(f'!!! CALLBACK 触发，收到 {len(msg.data)} 个数据 !!!')

        # 解析维度
        if msg.layout.dim and len(msg.layout.dim) >= 2:
            n_points = msg.layout.dim[0].size
            n_dims = msg.layout.dim[1].size
        else:
            n_dims = 8
            n_points = len(msg.data) // n_dims
            if len(msg.data) % n_dims != 0:
                self.get_logger().error(f'数据长度 {len(msg.data)} 不是 8 的整数倍，无法解析')
                return

        if n_points == 0:
            self.get_logger().warn('收到空轨迹')
            return

        data = np.array(msg.data).reshape(n_points, n_dims)

        # 提取 xyz 轨迹
        self.traj_points = [data[i, :3].copy() for i in range(n_points)]

        # 提取 servo flags 并映射到关节限位 (0->lower, 1->upper)
        self.traj_servo_targets = []
        for i in range(n_points):
            if n_dims >= 8:
                flags = data[i, 3:8]
            else:
                flags = np.zeros(5)

            targets = np.array([
                upper if flag >= 0.5 else lower
                for flag, lower, upper in zip(
                    flags, self.servo_lower_limits, self.servo_upper_limits
                )
            ])
            self.traj_servo_targets.append(targets)

        # 重置到轨迹起点
        self.current_idx = 0
        self.current_joint_pos[:3] = self.traj_points[0].copy()
        self.target_xyz = self.traj_points[0].copy()
        self.is_xyz_moving = True
        self.wait_start_time = None
        self.target_servo_pos = self.traj_servo_targets[0].copy()

        self.get_logger().info(f'收到轨迹 {n_points} 个点，每点{n_dims}维')
        for i, point in enumerate(self.traj_points):
            servo_txt = ' '.join(
                f'{SERVO_JOINT_NAMES[j]}={self.traj_servo_targets[i][j]:.3f}'
                for j in range(5)
            )
            self.get_logger().info(
                f'  点{i+1}: x={point[0]:.3f} y={point[1]:.3f} z={point[2]:.3f} | {servo_txt}'
            )

    def control_loop(self):
        self.update_xyz_motion()
        self.update_servo_motion()
        self.publish_joint_state()

    def update_xyz_motion(self):
        if not self.traj_points or self.target_xyz is None:
            return

        # ========== 等待阶段：xyz 已到位，检查舵机是否也到位 ==========
        if not self.is_xyz_moving:
            # 如果 wait_start_time 为 None，说明正在等舵机到位
            if self.wait_start_time is None:
                servo_arrived = np.all(
                    np.abs(self.target_servo_pos - self.current_joint_pos[3:]) < 1e-6
                )
                if not servo_arrived:
                    # 舵机还没到位，继续等待，不开始计时
                    return

                # 舵机也到位了，开始 wait_time 倒计时
                self.wait_start_time = self.get_clock().now()
                self.get_logger().info(
                    f'到达点 {self.current_idx+1}，xyz 与舵机均到位，'
                    f'开始等待 {self.wait_time}s'
                )
                return

            # 正在计时等待中
            elapsed = (self.get_clock().now() - self.wait_start_time).nanoseconds / 1e9
            if elapsed < self.wait_time:
                return

            # 等待结束，切换到下一个航点
            self.current_idx += 1
            if self.current_idx >= len(self.traj_points):
                self.get_logger().info('轨迹执行完毕')
                self.target_xyz = None
                self.wait_start_time = None
                return

            self.target_xyz = self.traj_points[self.current_idx].copy()
            self.target_servo_pos = self.traj_servo_targets[self.current_idx].copy()
            self.is_xyz_moving = True
            self.wait_start_time = None
            self.get_logger().info(
                f'开始移动点 {self.current_idx+1}: '
                f'x={self.target_xyz[0]:.3f} '
                f'y={self.target_xyz[1]:.3f} '
                f'z={self.target_xyz[2]:.3f}'
            )
            return

        # ========== 移动阶段：xyz 直线插值 ==========
        current_xyz = self.current_joint_pos[:3]
        direction = self.target_xyz - current_xyz
        distance = np.linalg.norm(direction)

        if distance < 1e-6:
            self.current_joint_pos[:3] = self.target_xyz
            self.is_xyz_moving = False
            self.wait_start_time = None  # 先不开始计时，等下次循环检查舵机
            self.get_logger().info(
                f'到达点 {self.current_idx+1} xyz 位置，等待舵机到位...'
            )
            return

        step = self.linear_speed * self.timer_period
        if step >= distance:
            self.current_joint_pos[:3] = self.target_xyz
        else:
            self.current_joint_pos[:3] = current_xyz + (direction / distance) * step

    def update_servo_motion(self):
        current_servo = self.current_joint_pos[3:]
        delta = self.target_servo_pos - current_servo
        if np.all(np.abs(delta) < 1e-6):
            self.current_joint_pos[3:] = self.target_servo_pos.copy()
            return

        max_step = self.angular_speed * self.timer_period
        step = np.clip(delta, -max_step, max_step)
        self.current_joint_pos[3:] = current_servo + step

        if np.all(np.abs(self.target_servo_pos - self.current_joint_pos[3:]) < 1e-6):
            self.current_joint_pos[3:] = self.target_servo_pos.copy()

    def publish_joint_state(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = self.current_joint_pos.tolist()
        msg.velocity = [0.0] * len(self.joint_names)
        msg.effort = [0.0] * len(self.joint_names)
        self.joint_pub.publish(msg)

        if self.target_xyz is None:
            xyz_status = 'IDLE'
        elif self.is_xyz_moving:
            xyz_status = 'MOVING'
        else:
            xyz_status = 'WAITING'

        servo_status = 'MOVING' if np.any(np.abs(self.target_servo_pos - self.current_joint_pos[3:]) >= 1e-6) else 'HOLDING'
        xyz = self.current_joint_pos[:3]
        servo_text = ' '.join(
            f'{name}={position:.3f}'
            for name, position in zip(SERVO_JOINT_NAMES, self.current_joint_pos[3:])
        )
        traj_progress = f'{self.current_idx+1}/{len(self.traj_points)}' if self.traj_points else '0/0'
        print(
            f'\r[xyz:{xyz_status} servo:{servo_status}] '
            f'x={xyz[0]:.4f} y={xyz[1]:.4f} z={xyz[2]:.4f} | '
            f'{traj_progress} | {servo_text}',
            end='', flush=True
        )


def main(args=None):
    rclpy.init(args=args)
    node = FakeRobotController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()