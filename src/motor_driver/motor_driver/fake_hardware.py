#!/usr/bin/env python3
"""
fake_hardware.py
硬件仿真节点：整合 XYZ 轴独立位置控制（毫米级接口）与舵机关节角度控制，
发布 JointState 供 RViz / robot_state_publisher 使用。

功能概述：
1. XYZ 轴（毫米接口）：
   - 订阅 /x_position_ctrl、/y_position_ctrl、/z_position_ctrl（Float64，单位 mm）
     → 以宏定义的默认速度运动
   - 订阅 /x_motion_ctrl、/y_motion_ctrl、/z_motion_ctrl（Float64MultiArray，
     data[0]=目标位置 mm, data[1]=速度 mm/s）→ 以指定速度运动
   - 内部以米为单位做直线插值运动（与 URDF 保持一致）
   - 以 X_FEEDBACK_HZ / Y_FEEDBACK_HZ / Z_FEEDBACK_HZ 发布当前位置到
     /x_position_back、/y_position_back、/z_position_back（Float64，单位 mm）

2. 舵机关节：
   - 订阅 /servo_ctrl（Float64MultiArray，5 维）
   - 夹爪（位0）：0/1/2/3/4 → GRIPPER_ANGLES 映射，同时驱动 gripper1、gripper2
   - 储物分割板（位1）：0/1 → 宏定义或 URDF 限位
   - 引导板（位2）：0/1 → 宏定义或 URDF 限位
   - 电磁锁1（位3）：仅一次使用逻辑，见下方
   - 电磁锁2（位4）：仅一次使用逻辑，见下方
   - 以 angular_speed 做角插值运动

3. 电磁锁仅一次使用逻辑：
   - 提供 /start 服务（std_srvs/srv/Trigger），回调中将两个电磁锁的 use 标志重置为 0
   - 初始 use 标志为 0
   - 当 servo_ctrl 对应位出现 1 且 use == 0 时：执行角度变换，并将 use 置 1
   - 当 use == 1 时：完全忽略 servo_ctrl 对应位的任何指令，保持当前角度不变

4. 发布 /joint_states（JointState），包含所有关节实时角度/位置（XYZ 为米）。
"""

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray
from std_srvs.srv import Trigger

# ==================== 宏定义 ====================
X_FEEDBACK_HZ = 80.0
Y_FEEDBACK_HZ = 80.0
Z_FEEDBACK_HZ = 80.0

# XYZ 轴在收到 position_ctrl 时的默认运动速度 (m/s)
X_DEFAULT_SPEED = 0.5
Y_DEFAULT_SPEED = 0.8
Z_DEFAULT_SPEED = 0.300

# 夹爪 0/1/2/3/4 对应的角度 (rad)
# 0=张开(1.57), 1/2=闭合(0.0), 3=微张(0.1), 4=半开(0.785, 0与1的中间)
GRIPPER_ANGLES = [1.57, 0.0, 0.0, 0.1, 0.785]

# 0/1 型舵机角度映射 [0状态角度, 1状态角度]
# 设为 None 则自动从 URDF 的 <limit> 读取 lower/upper
CLASSIFY_ANGLES = None
GUIDE_ANGLES = None
RELEASE1_ANGLES = None
RELEASE2_ANGLES = None

# 关节名称（须与 URDF 中的 <joint name=""> 完全一致）
MOTION_JOINT_NAMES = ['x', 'y', 'z']
SERVO_JOINT_NAMES = ['gripper1', 'gripper2', 'classify', 'guide', 'release1', 'release2']

# servo_ctrl 输入索引映射
IDX_GRIPPER = 0
IDX_CLASSIFY = 1
IDX_GUIDE = 2
IDX_RELEASE1 = 3
IDX_RELEASE2 = 4

SERVO_INPUT_NAMES = ['夹爪', '储物分割板', '引导板', '电磁锁1', '电磁锁2']

ALL_JOINT_NAMES = MOTION_JOINT_NAMES + SERVO_JOINT_NAMES
N_MOTION = len(MOTION_JOINT_NAMES)
N_SERVO = len(SERVO_JOINT_NAMES)


def resolve_default_urdf_path() -> str:
    """尝试从 install 空间或源码空间定位 URDF。"""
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


class FakeHardware(Node):
    def __init__(self):
        super().__init__('fake_hardware')

        # ---------- 参数 ----------
        self.declare_parameter('angular_speed', 2.0)      # 舵机角速度 (rad/s)
        self.declare_parameter('control_rate', 100.0)     # 主控制循环频率 (Hz)
        self.declare_parameter('urdf_path', resolve_default_urdf_path())

        self.angular_speed = self.get_parameter('angular_speed').value
        self.control_rate = self.get_parameter('control_rate').value
        self.urdf_path = self.get_parameter('urdf_path').value
        self.control_dt = 1.0 / self.control_rate

        # ---------- 加载 URDF 限位 ----------
        self.joint_limits = self._load_joint_limits(self.urdf_path)
        self.servo_bin_angles = self._build_servo_bin_angles()

        # ---------- 状态初始化 ----------
        self.current_pos = np.zeros(len(ALL_JOINT_NAMES))
        self.target_pos = np.zeros(len(ALL_JOINT_NAMES))
        # 各轴当前运动速度 (m/s)，position_ctrl 默认使用宏定义值
        self.xyz_speed = [X_DEFAULT_SPEED, Y_DEFAULT_SPEED, Z_DEFAULT_SPEED]

        self.xyz_received = [False, False, False]
        self.last_servo_input = [0, 0, 0, 0, 0]

        # 电磁锁仅一次使用标志：0=可用，1=已使用（忽略后续指令）
        self.lock1_used = False
        self.lock2_used = False

        # 应用初始位置（gripper1/gripper2 初始为 0）
        self._reset_to_initial()

        # ---------- 订阅：position_ctrl (Float64, mm) ----------
        self.x_sub = self.create_subscription(
            Float64, '/x_position_ctrl', self._x_callback, 10)
        self.y_sub = self.create_subscription(
            Float64, '/y_position_ctrl', self._y_callback, 10)
        self.z_sub = self.create_subscription(
            Float64, '/z_position_ctrl', self._z_callback, 10)

        # ---------- 订阅：motion_ctrl (Float64MultiArray, [位置mm, 速度mm/s]) ----------
        self.x_motion_sub = self.create_subscription(
            Float64MultiArray, '/x_motion_ctrl', self._x_motion_callback, 10)
        self.y_motion_sub = self.create_subscription(
            Float64MultiArray, '/y_motion_ctrl', self._y_motion_callback, 10)
        self.z_motion_sub = self.create_subscription(
            Float64MultiArray, '/z_motion_ctrl', self._z_motion_callback, 10)

        # ---------- 订阅：servo ----------
        self.servo_sub = self.create_subscription(
            Float64MultiArray, '/servo_ctrl', self._servo_callback, 10)

        # ---------- 服务 ----------
        self.start_srv = self.create_service(
            Trigger, '/reset_release', self._start_callback)
        self.reset_srv = self.create_service(
            Trigger, '/reset_sim', self._reset_sim_callback)

        # ---------- 发布 ----------
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.x_back_pub = self.create_publisher(Float64, '/x_position_back', 10)
        self.y_back_pub = self.create_publisher(Float64, '/y_position_back', 10)
        self.z_back_pub = self.create_publisher(Float64, '/z_position_back', 10)

        # ---------- 定时器 ----------
        self.control_timer = self.create_timer(self.control_dt, self._control_loop)
        self.x_fb_timer = self.create_timer(1.0 / X_FEEDBACK_HZ, self._publish_x_feedback)
        self.y_fb_timer = self.create_timer(1.0 / Y_FEEDBACK_HZ, self._publish_y_feedback)
        self.z_fb_timer = self.create_timer(1.0 / Z_FEEDBACK_HZ, self._publish_z_feedback)

        # ---------- 启动日志 ----------
        self.get_logger().info('Fake Hardware 启动')
        self.get_logger().info(f'URDF: {self.urdf_path}')
        self.get_logger().info(f'控制频率: {self.control_rate} Hz, dt={self.control_dt*1000:.2f} ms')
        self.get_logger().info(f'angular_speed={self.angular_speed} rad/s')
        self.get_logger().info('XYZ 接口单位: 毫米 (mm)')
        self.get_logger().info(f'X 默认速度: {X_DEFAULT_SPEED} m/s, Y 默认速度: {Y_DEFAULT_SPEED} m/s, Z 默认速度: {Z_DEFAULT_SPEED} m/s')
        for name in SERVO_JOINT_NAMES:
            if name in self.servo_bin_angles:
                a0, a1 = self.servo_bin_angles[name]
                self.get_logger().info(f'  {name}: 0={a0:.4f} rad, 1={a1:.4f} rad')
        self.get_logger().info(f'夹爪档位映射: {GRIPPER_ANGLES}')
        self.get_logger().info('电磁锁逻辑: 仅一次使用，调用 /start 服务重置')
        self.get_logger().info('新增服务: /reset_sim — 重置所有关节到初始位置')

    # ------------------------------------------------------------------
    # URDF 与宏配置
    # ------------------------------------------------------------------
    def _load_joint_limits(self, urdf_path: str) -> dict:
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        limits = {}
        for joint in root.findall('joint'):
            name = joint.attrib.get('name')
            if name not in ALL_JOINT_NAMES:
                continue
            limit = joint.find('limit')
            if limit is None:
                raise ValueError(f'关节 {name} 在 URDF 中缺少 <limit> 标签')
            limits[name] = (float(limit.attrib['lower']), float(limit.attrib['upper']))
        missing = [n for n in ALL_JOINT_NAMES if n not in limits]
        if missing:
            raise ValueError(f'URDF 中缺少以下关节的 <limit>: {missing}')
        return limits

    def _build_servo_bin_angles(self) -> dict:
        """
        构建 0/1 型舵机的角度映射表。
        优先使用顶部宏定义，若为 None 则自动采用 URDF 中的 lower/upper。
        """
        macro_map = {
            'classify': CLASSIFY_ANGLES,
            'guide': GUIDE_ANGLES,
            'release1': RELEASE1_ANGLES,
            'release2': RELEASE2_ANGLES,
        }
        mapping = {}
        for name in SERVO_JOINT_NAMES:
            if name in ('gripper1', 'gripper2'):
                continue
            macro = macro_map.get(name)
            if macro is not None:
                mapping[name] = (float(macro[0]), float(macro[1]))
            else:
                mapping[name] = self.joint_limits[name]
        return mapping

    # ------------------------------------------------------------------
    # 重置到初始位置
    # ------------------------------------------------------------------
    def _reset_to_initial(self):
        """将所有关节重置到初始位置（gripper1/gripper2 为 0，其余为 0 状态角度，XYZ 归零）。"""
        # XYZ 轴归零
        for i in range(N_MOTION):
            self.current_pos[i] = 0.0
            self.target_pos[i] = 0.0
            self.xyz_speed[i] = [X_DEFAULT_SPEED, Y_DEFAULT_SPEED, Z_DEFAULT_SPEED][i]
            self.xyz_received[i] = False

        # Servo 初始状态
        for i, name in enumerate(SERVO_JOINT_NAMES):
            if name in ('gripper1', 'gripper2'):
                angle = 0.0  # 初始角度改为 0
            else:
                angle = self.servo_bin_angles[name][0]
            self.current_pos[N_MOTION + i] = angle
            self.target_pos[N_MOTION + i] = angle

        self.last_servo_input = [0, 0, 0, 0, 0]
        self.lock1_used = False
        self.lock2_used = False

    # ------------------------------------------------------------------
    # Start 服务回调：重置电磁锁使用标志
    # ------------------------------------------------------------------
    def _start_callback(self, request, response):
        self.lock1_used = False
        self.lock2_used = False
        self.get_logger().info('/start 服务被调用：电磁锁1、电磁锁2 使用标志已重置为 0（可用）')
        response.success = True
        response.message = '电磁锁已重置为可用状态'
        return response

    # ------------------------------------------------------------------
    # Reset Sim 服务回调：重置所有关节到初始位置
    # ------------------------------------------------------------------
    def _reset_sim_callback(self, request, response):
        self._reset_to_initial()
        self.get_logger().info('/reset_sim 服务被调用：所有关节已重置到初始位置')
        response.success = True
        response.message = '仿真已重置到初始状态'
        return response

    # ------------------------------------------------------------------
    # XYZ 辅助：毫米 → 米并钳位
    # ------------------------------------------------------------------
    def _clamp_xyz(self, idx: int, value_mm: float) -> float:
        """将毫米值转为米并钳位到 URDF 限位。"""
        value_m = value_mm / 1000.0
        name = MOTION_JOINT_NAMES[idx]
        lower, upper = self.joint_limits[name]
        return float(np.clip(value_m, lower, upper))

    # ------------------------------------------------------------------
    # position_ctrl 回调（毫米输入 → 内部米，速度重置为宏定义默认值）
    # ------------------------------------------------------------------
    def _x_callback(self, msg: Float64):
        self.target_pos[0] = self._clamp_xyz(0, msg.data)
        self.xyz_speed[0] = X_DEFAULT_SPEED
        self.xyz_received[0] = True
        self.get_logger().debug(f'X 目标更新: {msg.data:.2f} mm -> {self.target_pos[0]:.4f} m (速度重置为 {X_DEFAULT_SPEED} m/s)')

    def _y_callback(self, msg: Float64):
        self.target_pos[1] = self._clamp_xyz(1, msg.data)
        self.xyz_speed[1] = Y_DEFAULT_SPEED
        self.xyz_received[1] = True
        self.get_logger().debug(f'Y 目标更新: {msg.data:.2f} mm -> {self.target_pos[1]:.4f} m (速度重置为 {Y_DEFAULT_SPEED} m/s)')

    def _z_callback(self, msg: Float64):
        self.target_pos[2] = self._clamp_xyz(2, msg.data)
        self.xyz_speed[2] = Z_DEFAULT_SPEED
        self.xyz_received[2] = True
        self.get_logger().debug(f'Z 目标更新: {msg.data:.2f} mm -> {self.target_pos[2]:.4f} m (速度重置为 {Z_DEFAULT_SPEED} m/s)')

    # ------------------------------------------------------------------
    # motion_ctrl 回调（Float64MultiArray: [位置mm, 速度mm/s]）
    # ------------------------------------------------------------------
    def _x_motion_callback(self, msg: Float64MultiArray):
        if len(msg.data) < 2:
            self.get_logger().warning(f'x_motion_ctrl 需要至少 2 个数值，收到 {len(msg.data)} 个')
            return
        target_mm = float(msg.data[0])
        velocity_mm_s = float(msg.data[1])
        self.target_pos[0] = self._clamp_xyz(0, target_mm)
        if abs(velocity_mm_s) < 1e-6:
            self.get_logger().warning(f'x_motion_ctrl 速度过小 ({velocity_mm_s:.4f} mm/s)，将使用默认速度 {X_DEFAULT_SPEED} m/s')
            self.xyz_speed[0] = X_DEFAULT_SPEED
        else:
            self.xyz_speed[0] = abs(velocity_mm_s) / 1000.0  # mm/s → m/s
        self.xyz_received[0] = True
        self.get_logger().debug(
            f'X motion 目标: {target_mm:.2f} mm, 速度: {velocity_mm_s:.2f} mm/s '
            f'-> 内部 {self.target_pos[0]:.4f} m @ {self.xyz_speed[0]:.4f} m/s'
        )

    def _y_motion_callback(self, msg: Float64MultiArray):
        if len(msg.data) < 2:
            self.get_logger().warning(f'y_motion_ctrl 需要至少 2 个数值，收到 {len(msg.data)} 个')
            return
        target_mm = float(msg.data[0])
        velocity_mm_s = float(msg.data[1])
        self.target_pos[1] = self._clamp_xyz(1, target_mm)
        if abs(velocity_mm_s) < 1e-6:
            self.get_logger().warning(f'y_motion_ctrl 速度过小 ({velocity_mm_s:.4f} mm/s)，将使用默认速度 {Y_DEFAULT_SPEED} m/s')
            self.xyz_speed[1] = Y_DEFAULT_SPEED
        else:
            self.xyz_speed[1] = abs(velocity_mm_s) / 1000.0
        self.xyz_received[1] = True
        self.get_logger().debug(
            f'Y motion 目标: {target_mm:.2f} mm, 速度: {velocity_mm_s:.2f} mm/s '
            f'-> 内部 {self.target_pos[1]:.4f} m @ {self.xyz_speed[1]:.4f} m/s'
        )

    def _z_motion_callback(self, msg: Float64MultiArray):
        if len(msg.data) < 2:
            self.get_logger().warning(f'z_motion_ctrl 需要至少 2 个数值，收到 {len(msg.data)} 个')
            return
        target_mm = float(msg.data[0])
        velocity_mm_s = float(msg.data[1])
        self.target_pos[2] = self._clamp_xyz(2, target_mm)
        if abs(velocity_mm_s) < 1e-6:
            self.get_logger().warning(f'z_motion_ctrl 速度过小 ({velocity_mm_s:.4f} mm/s)，将使用默认速度 {Z_DEFAULT_SPEED} m/s')
            self.xyz_speed[2] = Z_DEFAULT_SPEED
        else:
            self.xyz_speed[2] = abs(velocity_mm_s) / 1000.0
        self.xyz_received[2] = True
        self.get_logger().debug(
            f'Z motion 目标: {target_mm:.2f} mm, 速度: {velocity_mm_s:.2f} mm/s '
            f'-> 内部 {self.target_pos[2]:.4f} m @ {self.xyz_speed[2]:.4f} m/s'
        )

    # ------------------------------------------------------------------
    # Servo 归一化辅助
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_gripper(value: float) -> int:
        # 支持 0/1/2/3/4 五个档位
        for level in range(len(GRIPPER_ANGLES)):
            if abs(value - level) <= 1e-6:
                return level
        level = int(np.clip(round(value), 0, len(GRIPPER_ANGLES) - 1))
        return level

    @staticmethod
    def _normalize_binary(index: int, value: float) -> int:
        if abs(value - 0.0) <= 1e-6:
            return 0
        if abs(value - 1.0) <= 1e-6:
            return 1
        return 1 if value >= 0.5 else 0

    # ------------------------------------------------------------------
    # Servo 回调
    # ------------------------------------------------------------------
    def _servo_callback(self, msg: Float64MultiArray):
        data = msg.data
        if len(data) < 5:
            self.get_logger().error(f'servo_ctrl 至少需要 5 个数值，收到 {len(data)} 个')
            return
        if len(data) > 5:
            self.get_logger().warn(f'servo_ctrl 收到 {len(data)} 个值，仅使用前 5 个')

        # 解析归一化
        g_lvl = self._normalize_gripper(data[IDX_GRIPPER])
        c_flag = self._normalize_binary(IDX_CLASSIFY, data[IDX_CLASSIFY])
        g_flag = self._normalize_binary(IDX_GUIDE, data[IDX_GUIDE])
        r1_flag = self._normalize_binary(IDX_RELEASE1, data[IDX_RELEASE1])
        r2_flag = self._normalize_binary(IDX_RELEASE2, data[IDX_RELEASE2])

        # 夹爪 → gripper1 + gripper2（同步）
        g_angle = GRIPPER_ANGLES[g_lvl]
        self.target_pos[N_MOTION + 0] = g_angle
        self.target_pos[N_MOTION + 1] = g_angle

        # 储物分割板
        self.target_pos[N_MOTION + 2] = self.servo_bin_angles['classify'][c_flag]
        # 引导板
        self.target_pos[N_MOTION + 3] = self.servo_bin_angles['guide'][g_flag]

        # 电磁锁1（仅一次使用逻辑）
        if not self.lock1_used:
            if r1_flag == 1:
                self.target_pos[N_MOTION + 4] = self.servo_bin_angles['release1'][1]
                self.lock1_used = True
                self.get_logger().debug('电磁锁1 首次触发（use 0→1），运动到 1 对应角度，后续指令将被忽略')
            else:
                self.target_pos[N_MOTION + 4] = self.servo_bin_angles['release1'][0]
        else:
            # use == 1，完全忽略 servo_ctrl 第3位，保持当前角度不变
            pass

        # 电磁锁2（仅一次使用逻辑）
        if not self.lock2_used:
            if r2_flag == 1:
                self.target_pos[N_MOTION + 5] = self.servo_bin_angles['release2'][1]
                self.lock2_used = True
                self.get_logger().debug('电磁锁2 首次触发（use 0→1），运动到 1 对应角度，后续指令将被忽略')
            else:
                self.target_pos[N_MOTION + 5] = self.servo_bin_angles['release2'][0]
        else:
            # use == 1，完全忽略 servo_ctrl 第4位，保持当前角度不变
            pass

        self.last_servo_input = [g_lvl, c_flag, g_flag, r1_flag, r2_flag]

        self.get_logger().debug(
            f'Servo 目标: 夹爪={g_lvl}({g_angle:.3f}rad) '
            f'分类={c_flag} 引导={g_flag} 锁1={r1_flag}(used={self.lock1_used}) 锁2={r2_flag}(used={self.lock2_used})'
        )

    # ------------------------------------------------------------------
    # 控制循环
    # ------------------------------------------------------------------
    def _control_loop(self):
        dt = self.control_dt

        # XYZ 轴线性插值（各轴独立速度）
        for i in range(N_MOTION):
            diff = self.target_pos[i] - self.current_pos[i]
            if abs(diff) < 1e-9:
                continue
            step = self.xyz_speed[i] * dt
            if abs(diff) <= step:
                self.current_pos[i] = self.target_pos[i]
            else:
                self.current_pos[i] += math.copysign(step, diff)

        # Servo 角插值
        for i in range(N_MOTION, len(ALL_JOINT_NAMES)):
            diff = self.target_pos[i] - self.current_pos[i]
            if abs(diff) < 1e-9:
                continue
            step = self.angular_speed * dt
            if abs(diff) <= step:
                self.current_pos[i] = self.target_pos[i]
            else:
                self.current_pos[i] += math.copysign(step, diff)

        # 发布 JointState
        self._publish_joint_state()

    def _publish_joint_state(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ALL_JOINT_NAMES
        msg.position = self.current_pos.tolist()
        msg.velocity = [0.0] * len(ALL_JOINT_NAMES)
        msg.effort = [0.0] * len(ALL_JOINT_NAMES)
        self.joint_pub.publish(msg)

    # ------------------------------------------------------------------
    # 位置反馈（内部米 → 毫米输出）
    # ------------------------------------------------------------------
    def _publish_x_feedback(self):
        msg = Float64()
        msg.data = float(self.current_pos[0] * 1000.0)
        self.x_back_pub.publish(msg)

    def _publish_y_feedback(self):
        msg = Float64()
        msg.data = float(self.current_pos[1] * 1000.0)
        self.y_back_pub.publish(msg)

    def _publish_z_feedback(self):
        msg = Float64()
        msg.data = float(self.current_pos[2] * 1000.0)
        self.z_back_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeHardware()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
