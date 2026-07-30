#!/usr/bin/env python3
import argparse
import logging
import sys
import time
import numpy as np
import rclpy
import rclpy.logging
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from std_msgs.msg import Float64MultiArray, Int32MultiArray, MultiArrayDimension, MultiArrayLayout
from std_srvs.srv import Trigger

# ========== 全局变量 ==========
# field0_p_robot0 = np.array([0.32672, -0.020, 0.062])
field0_p_robot0 = np.array([0.32672, -0.1148, 0.062])
h = np.array([[0, 0, 0.050], [0, 0,  0.100], [0, 0,  0.150]])
gripper_p_robot0 = np.array([-0.22875, 0.00225, 0.000])
release2_p_robot0 = np.array([0.068, 0, 0])
release1_p_robot0 = np.array([-0.020, 0, 0])
gripper_h = np.array([[0, 0, 0.015], [0, 0, 0.020], [0, 0, 0.015]])
safe_h = np.array([0, 0, 0.535])
pick_h = np.array([0, 0, 0.05])
pick_p = np.array([[-1.855, -0.5, 0.0], [-1.590, 0.0, 0.0], [-1.855, 0.5, 0.0]])
release_p = np.array([[1.640, -0.875, 0.0], [1.875, -0.4, 0.0], [1.875, 0, 0.0], [1.875, 0.4, 0.0],[1.640, 0.875, 0.0]])
safe_x = -1.45
LOG_LEVELS = {
    'unset': (logging.NOTSET, rclpy.logging.LoggingSeverity.UNSET),
    'debug': (logging.DEBUG, rclpy.logging.LoggingSeverity.DEBUG),
    'info': (logging.INFO, rclpy.logging.LoggingSeverity.INFO),
    'warn': (logging.WARNING, rclpy.logging.LoggingSeverity.WARN),
    'warning': (logging.WARNING, rclpy.logging.LoggingSeverity.WARN),
    'error': (logging.ERROR, rclpy.logging.LoggingSeverity.ERROR),
    'fatal': (logging.CRITICAL, rclpy.logging.LoggingSeverity.FATAL),
}


def append_servo_flags(traj: list, servo_flags):
    if len(servo_flags) != 5:
        raise ValueError('servo_flags 必须包含 5 个值，顺序为 guide_joint, gripper, classify_joint, release_joint1, release_joint2')
    extended_traj = list(traj)
    for flag in servo_flags:
        if flag not in (0, 1, 2, 3):
            raise ValueError('servo_flags 中的每个值都必须是 0 或 1')
        extended_traj.append(np.array([float(flag), 0.0, 0.0]))
    return extended_traj

def generate_grasp_test():
    traj = []
    traj.append(gripper_robot2robot0(np.array([0,-0.0,0.0]) + safe_h))
    traj.append(gripper_robot2robot0(np.array([0,-0.0,0.0]) + gripper_h[0], sleep_time=5.0))
    traj.append(gripper_robot2robot0(np.array([0,-0.0,0.0]) + gripper_h[0], np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_robot2robot0(np.array([0,-0.0,0.0]) + gripper_h[0] + pick_h, np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_robot2robot0(np.array([0,-0.0,0.1]) + gripper_h[0] + pick_h, np.array([1, 0, 0, 0, 0])))
    return traj

def generate_grasp_byposition_once(hight_for_p: np.ndarray, pick_pos_id: int, bean_id: int = 0, store_id: int=0):
    print("pick_pos_id, bean_id", pick_pos_id, bean_id)
    traj = []
    if pick_pos_id == 0 or pick_pos_id == 1:
        if bean_id != 2:
            pick1 = pick_p[pick_pos_id] + safe_h
            traj.append(gripper_world2robot0(pick1, np.array([0, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1], np.array([0, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1], np.array([bean_id, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1] + pick_h, np.array([bean_id, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick1, np.array([bean_id, store_id, 0, 0, 0])))
            pick1[0] = pick_p[1][0]
            traj.append(gripper_world2robot0(pick1, np.array([bean_id, store_id, 1, 0, 0])))
            traj.append(gripper_world2robot0(pick1, np.array([4, store_id, 1, 0, 0])))
            traj.append(gripper_world2robot0(pick1, np.array([0, store_id, 0, 0, 0])))
        else:
            pick1 = pick_p[pick_pos_id] + safe_h
            traj.append(gripper_world2robot0(pick1, np.array([0, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1], np.array([0, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1], np.array([bean_id, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1] + pick_h, np.array([bean_id, store_id, 0, 0, 0])))
            traj.append(gripper_world2robot0(pick1, np.array([bean_id, store_id, 0, 0, 0])))
            pick1[0] = pick_p[1][0]
            traj.append(gripper_world2robot0(pick1, np.array([bean_id, store_id, 1, 0, 0])))
            traj.append(gripper_world2robot0(pick1, np.array([4, store_id, 1, 0, 0]), 3))
            traj.append(gripper_world2robot0(pick1, np.array([0, store_id, 0, 0, 0])))
    elif pick_pos_id == 2:
        pick3 = pick_p[pick_pos_id] + safe_h
        pick3[0] = pick_p[1][0]
        traj.append(gripper_world2robot0(pick3, np.array([0, 1, 0, 0, 0])))
        traj.append(gripper_world2robot0(pick_p[pick_pos_id] + safe_h, np.array([0, 1, 0, 0, 0])))
        traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1], np.array([0, 1, 0, 0, 0])))
        traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1], np.array([bean_id, 0, 0, 0, 0])))
        traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id-1] + pick_h, np.array([bean_id, 0, 0, 0, 0])))
        traj.append(gripper_world2robot0(pick_p[pick_pos_id] + safe_h, np.array([bean_id, 0, 0, 0, 0])))

    return traj

def generate_grasp_byposition_twice(hight_for_p: np.ndarray, pick_pos_id: int, bean_id: int = 0):
    traj = []
    pick1 = pick_p[pick_pos_id] + safe_h
    traj.append(gripper_world2robot0(pick1))
    traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id]))
    traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id], np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id] + pick_h, np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([1, 0, 0, 0, 0])))
    pick1[0] = safe_x
    traj.append(gripper_world2robot0(pick1, np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([1, 0, 1, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([0, 0, 1, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([0, 0, 0, 0, 0])))
    pick1 = pick_p[pick_pos_id] + safe_h
    traj.append(gripper_world2robot0(pick1))
    traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id]))
    traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id], np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick_p[pick_pos_id] + h[hight_for_p[pick_pos_id]] + gripper_h[bean_id] + pick_h, np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([1, 0, 0, 0, 0])))
    pick1[0] = safe_x
    traj.append(gripper_world2robot0(pick1, np.array([1, 0, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([1, 0, 1, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([0, 0, 1, 0, 0])))
    traj.append(gripper_world2robot0(pick1, np.array([0, 0, 0, 0, 0])))
    return traj

def get_fixed_traj(hight_for_p: np.ndarray, target_for_bean: np.ndarray, bean_list: np.ndarray = np.array([0, 1, 2])) -> list:
    traj = []
    traj.extend(generate_grasp_byposition_once(hight_for_p, 0, bean_list[0], 0))
    traj.extend(generate_grasp_byposition_once(hight_for_p, 1, bean_list[1], 1))
    pick3 = pick_p[2] + safe_h
    pick3[0] = pick_p[1][0]
    traj.append(gripper_world2robot0(pick3, np.array([0, 1, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick_p[2] + safe_h, np.array([0, 1, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick_p[2] + h[hight_for_p[2]] + gripper_h[bean_list[2]-1], np.array([0, 1, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick_p[2] + h[hight_for_p[2]] + gripper_h[bean_list[2]-1], np.array([bean_list[2], 1, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick_p[2] + h[hight_for_p[2]] + gripper_h[bean_list[2]-1] + pick_h, np.array([bean_list[2], 1, 0, 0, 0])))
    traj.append(gripper_world2robot0(pick_p[2] + safe_h, np.array([bean_list[2], 1, 0, 0, 0])))
    traj.append(gripper_world2robot0(np.array([-1.0, 0.50, 0]) + safe_h, np.array([bean_list[2], 0, 0, 0, 0])))
    traj.append(gripper_world2robot0(np.array([1.0, -0.50, 0]) + safe_h, np.array([bean_list[2], 1, 0, 0, 0])))
    traj.append(release1_world2robot0(release_p[target_for_bean[0]] + safe_h, np.array([bean_list[2], 1, 0, 0, 0])))
    traj.append(release1_world2robot0(release_p[target_for_bean[0]] + safe_h, np.array([bean_list[2], 1, 0, 1, 0])))
    traj.append(release2_world2robot0(release_p[target_for_bean[1]] + safe_h, np.array([bean_list[2], 1, 0, 1, 0])))
    traj.append(release2_world2robot0(release_p[target_for_bean[1]] + safe_h, np.array([bean_list[2], 1, 0, 0, 1])))
    traj.append(release2_world2robot0(release_p[target_for_bean[2]] + safe_h, np.array([bean_list[2], 1, 0, 0, 1])))
    traj.append(release2_world2robot0(release_p[target_for_bean[2]] + safe_h, np.array([bean_list[2], 1, 1, 0, 1])))
    traj.append(release2_world2robot0(release_p[target_for_bean[2]] + safe_h, np.array([4, 1, 1, 0, 1])))
    return traj

def gripper_world2robot0(p_gripper: np.ndarray, servo_flag: np.ndarray = np.array([0, 0, 0, 0, 0]), sleep_time: float = 0.0) -> np.ndarray:
    return np.concatenate([p_gripper - field0_p_robot0 - gripper_p_robot0, servo_flag, np.array([sleep_time])])

def gripper_robot2robot0(p_gripper: np.ndarray, servo_flag: np.ndarray = np.array([0, 0, 0, 0, 0]), sleep_time: float = 0.0) -> np.ndarray:
    temp = p_gripper - field0_p_robot0 - gripper_p_robot0
    temp[0] = 0
    temp[1] = 0
    return np.concatenate([temp, servo_flag, np.array([sleep_time])])

def release1_world2robot0(p_release: np.ndarray, servo_flag: np.ndarray = np.array([0, 0, 0, 0, 0]), sleep_time: float = 0.0) -> np.ndarray:
    return np.concatenate([p_release - field0_p_robot0 - release1_p_robot0, servo_flag, np.array([sleep_time])])

def release2_world2robot0(p_release: np.ndarray, servo_flag: np.ndarray = np.array([0, 0, 0, 0, 0]), sleep_time: float = 0.0) -> np.ndarray:
    return np.concatenate([p_release - field0_p_robot0 - release2_p_robot0, servo_flag, np.array([sleep_time])])


# ========== ROS2 节点 ==========
class FixedTrajPublisher(Node):
    def __init__(self, bean_list_arg=None, digit_list_arg=None):
        super().__init__('fixed_traj_publisher')
        
        # ========== 外部参数优先 ==========
        self.bean_list_ext = None
        self.digit_list_ext = None

        # 关键修复1：安全处理 None，避免 np.array(None, dtype=int) 崩溃
        # 同时处理 argparse 把 "None" 字符串传进来的情况
        if bean_list_arg is not None:
            # 如果传的是字符串 "None" 或 ['None']，视为未指定
            if isinstance(bean_list_arg, list) and len(bean_list_arg) == 1 and str(bean_list_arg[0]).strip().lower() == "none":
                self.get_logger().info("bean_list 收到字符串 'None'，视为自动识别模式")
            else:
                self.bean_list_ext = np.array(bean_list_arg, dtype=int).flatten()
                self.get_logger().info(f"外部参数 --bean-list 已指定: {self.bean_list_ext.tolist()}，将忽略 /bean_list 话题消息")
        
        if digit_list_arg is not None:
            if isinstance(digit_list_arg, list) and len(digit_list_arg) == 1 and str(digit_list_arg[0]).strip().lower() == "none":
                self.get_logger().info("digit_list 收到字符串 'None'，视为自动识别模式")
            else:
                self.digit_list_ext = np.array(digit_list_arg, dtype=int).flatten()
                self.get_logger().info(f"外部参数 --digit-list 已指定: {self.digit_list_ext.tolist()}，将忽略 /digit_list 话题消息")
        
        # 内部状态：若外部未传入，则从话题读取
        self.bean_list = self.bean_list_ext
        self.digit_list = self.digit_list_ext
        self.published = False

        # 订阅话题（即使外部传入也保留订阅，但回调中会过滤）
        self.bean_sub = self.create_subscription(
            Int32MultiArray, '/bean_list', self.bean_callback, 10)
        self.digit_sub = self.create_subscription(
            Int32MultiArray, '/digit_list', self.digit_callback, 10)
        
        self.publisher = self.create_publisher(
            Float64MultiArray, '/fixed_trajectory', 10)
        
        self.srv = self.create_service(Trigger, 'start_traj', self.start_callback)
        
        self.timer = self.create_timer(1.0, self.check_data_ready)
        
        if self._data_ready():
            self.get_logger().info("节点已启动，数据已通过外部参数传入，可通过服务 /start_traj 手动触发轨迹发送...")
        else:
            self.get_logger().info("节点已启动，等待 /bean_list 和 /digit_list 消息，可通过服务 /start_traj 手动触发轨迹发送...")

    def _data_ready(self) -> bool:
        """判断数据是否已就绪（外部传入或话题已接收）"""
        return (self.bean_list is not None) and (self.digit_list is not None)

    def bean_callback(self, msg: Int32MultiArray):
        if self.bean_list_ext is not None:
            self.get_logger().debug("外部参数已指定 bean_list，忽略 /bean_list 话题消息")
            return
        self.bean_list = np.array(msg.data, dtype=int).flatten()
        self.get_logger().debug(f"收到 /bean_list: {self.bean_list.tolist()}")

    def digit_callback(self, msg: Int32MultiArray):
        if self.digit_list_ext is not None:
            self.get_logger().debug("外部参数已指定 digit_list，忽略 /digit_list 话题消息")
            return
        self.digit_list = np.array(msg.data, dtype=int).flatten()

    def check_data_ready(self):
        if self.published:
            return
        if not self._data_ready():
            missing = []
            if self.bean_list is None:
                missing.append("/bean_list")
            if self.digit_list is None:
                missing.append("/digit_list")
            self.get_logger().info(f"等待 {', '.join(missing)} 消息...")
        else:
            self.get_logger().info("数据已就绪，等待服务 /start_traj 触发轨迹发送...")

    def start_callback(self, request, response):
        if self.published:
            response.success = False
            response.message = "轨迹已经发送过了，如需重新发送请重启节点"
            return response

        if not self._data_ready():
            response.success = False
            response.message = "尚未收到 /bean_list 和 /digit_list 消息，无法生成轨迹"
            return response

        # 校验长度
        if len(self.bean_list) != 3:
            response.success = False
            response.message = f"bean_list 长度应为 3，实际为 {len(self.bean_list)}"
            return response
        if len(self.digit_list) != 5:
            response.success = False
            response.message = f"digit_list 长度应为 5，实际为 {len(self.digit_list)}"
            return response

        # 计算 target_for_bean
        target_for_bean = []
        for i, bean in enumerate(self.bean_list):
            indices = np.where(self.digit_list == bean)[0]
            if len(indices) == 0:
                response.success = False
                response.message = f"豆子编号 {bean} 未在 digit_list 中找到！"
                return response
            target_for_bean.append(int(indices[0]))
        target_for_bean = np.array(target_for_bean)

        self.get_logger().info(f"===== target_for_bean: {target_for_bean.tolist()} =====")
        for i, target in enumerate(target_for_bean):
            self.get_logger().info(f"第{i+1}个位置豆子要到目标{target+1}")

        hight_for_p = np.array([0, 2, 1])
        traj = get_fixed_traj(hight_for_p, target_for_bean, bean_list=self.bean_list)
        self.get_logger().info(f"生成轨迹完成，共 {len(traj)} 个控制点")

        msg = Float64MultiArray()
        msg.layout = MultiArrayLayout()
        msg.layout.dim = [
            MultiArrayDimension(label="points", size=len(traj), stride=len(traj)*9),
            MultiArrayDimension(label="dims", size=9, stride=9)
        ]
        msg.layout.data_offset = 0

        flat_data = []
        for point in traj:
            point = np.asarray(point).flatten()
            if len(point) != 9:
                if len(point) < 9:
                    point = np.pad(point, (0, 9 - len(point)), mode='constant')
                else:
                    point = point[:9]
            flat_data.extend([float(x) for x in point])
        msg.data = flat_data

        self.get_logger().info("开始连续发布轨迹...")
        for i in range(10):
            self.publisher.publish(msg)
            self.get_logger().info(f"发布第 {i+1}/10 次")
            time.sleep(0.1)

        self.get_logger().info("轨迹发布完成！")
        self.published = True
        self.timer.cancel()

        response.success = True
        response.message = f"轨迹已成功发布，共 {len(traj)} 个控制点，连续发布 10 次"
        return response


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Publish the precomputed fixed trajectory.')
    parser.add_argument('--log-level', default='info')
    parser.add_argument(
        '--bean-list', nargs='+', type=str, default=None,
        help='外部指定 bean_list 整数列表（如 --bean-list 0 1 2），或传 None 表示自动识别'
    )
    parser.add_argument(
        '--digit-list', nargs='+', type=str, default=None,
        help='外部指定 digit_list 整数列表（如 --digit-list 1 2 3 4 5），或传 None 表示自动识别'
    )
    return parser


def configure_logging(log_level: str) -> rclpy.logging.LoggingSeverity:
    key = log_level.lower()
    if key not in LOG_LEVELS:
        valid_levels = ', '.join(sorted(LOG_LEVELS))
        raise ValueError(f'Unsupported log level "{log_level}". Choose from: {valid_levels}')
    python_level, ros_level = LOG_LEVELS[key]
    logging.basicConfig(
        level=python_level,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )
    return ros_level


def main(args=None):
    argv = sys.argv if args is None else [sys.argv[0], *args]
    parser = build_arg_parser()
    cli_args = parser.parse_args(remove_ros_args(argv)[1:])
    try:
        ros_log_level = configure_logging(cli_args.log_level)
    except ValueError as exc:
        parser.error(str(exc))

    rclpy.init(args=argv)
    
    # 关键修复2：在传入节点前，把 argparse 解析出的 ['None'] 还原为 Python None
    bean_arg = cli_args.bean_list
    if bean_arg is not None and len(bean_arg) == 1 and bean_arg[0].strip().lower() == "none":
        bean_arg = None
    
    digit_arg = cli_args.digit_list
    if digit_arg is not None and len(digit_arg) == 1 and digit_arg[0].strip().lower() == "none":
        digit_arg = None

    node = FixedTrajPublisher(
        bean_list_arg=bean_arg,
        digit_list_arg=digit_arg
    )
    node.get_logger().set_level(ros_log_level)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()