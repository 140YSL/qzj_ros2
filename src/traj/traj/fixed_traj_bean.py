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
field0_p_robot0 = np.array([0.29172, -0.020, 0.155])
h = np.array([[0, 0, 0.050], [0, 0, 0.100], [0, 0, 0.150]])
gripper_p_robot0 = np.array([-0.22875, 0.00225, 0])
release2_p_robot0 = np.array([0.068, 0, 0])
release1_p_robot0 = np.array([-0.020, 0, 0])
gripper_h = np.array([0, 0, 0.215])
safe_h = np.array([0, 0, 0.51774])
pick_p = np.array([[-1.855, -0.5, 0.0], [-1.6, 0.0, 0.0], [-1.855, 0.5, 0.0]])
release_p = np.array([[1.640, -0.875, 0.0], [1.875, -0.4, 0.0], [1.875, 0, 0.0], [1.875, 0.4, 0.0], [1.640, 0.875, 0.0]])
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
        raise ValueError('servo_flags 必须包含 5 个值')
    extended_traj = list(traj)
    for flag in servo_flags:
        if flag not in (0, 1):
            raise ValueError('servo_flags 中的每个值都必须是 0 或 1')
        extended_traj.append(np.array([float(flag), 0.0, 0.0]))
    return extended_traj


# ========== 坐标转换函数 ==========
def gripper_world2robot0(p_gripper: np.ndarray, servo_flag: np.ndarray = np.array([0, 0, 0, 0, 0])) -> np.ndarray:
    return np.concatenate([p_gripper - field0_p_robot0 - gripper_p_robot0, servo_flag])


def release1_world2robot0(p_release: np.ndarray, servo_flag: np.ndarray = np.array([0, 0, 0, 0, 0])) -> np.ndarray:
    return np.concatenate([p_release - field0_p_robot0 - release1_p_robot0, servo_flag])


def release2_world2robot0(p_release: np.ndarray, servo_flag: np.ndarray = np.array([0, 0, 0, 0, 0])) -> np.ndarray:
    return np.concatenate([p_release - field0_p_robot0 - release2_p_robot0, servo_flag])


def get_fixed_traj(hight_for_p: np.ndarray, target_for_bean: np.ndarray, bean_list: np.ndarray) -> list:
    """
    按豆子种类映射到对应 pick 和 release 位置：
    - pick[0]  -> bean_list 中编号为 2 的对应索引位置
    - pick[1]  -> bean_list 中编号为 1 的对应索引位置
    - pick[2]  -> 保持不变（第三个位置）
    - release_p[target_for_bean[0]] -> target_for_bean 中值为 2 的对应索引位置
    - release_p[target_for_bean[1]] -> target_for_bean 中值为 1 的对应索引位置
    - release_p[target_for_bean[2]] -> target_for_bean 中值为 3 的对应索引位置
    """
    traj = []

    # ========== 查找映射关系 ==========
    # pick_idx_map: 编号 -> pick_p 的索引
    # 例如 bean_list=[1,2,1]，编号2在索引1，编号1在索引0和2
    # pick[0] 用编号2的位置，pick[1] 用编号1的位置
    pick_idx_for_2 = None
    pick_idx_for_1 = None
    for i, bean in enumerate(bean_list):
        if bean == 2 and pick_idx_for_2 is None:
            pick_idx_for_2 = i
        elif bean == 1 and pick_idx_for_1 is None:
            pick_idx_for_1 = i

    if pick_idx_for_2 is None:
        raise ValueError("bean_list 中未找到编号为 2 的豆子")
    if pick_idx_for_1 is None:
        raise ValueError("bean_list 中未找到编号为 1 的豆子")

    # release_idx_map: target_for_bean 的值 -> release_p 的索引
    # target_for_bean 中值为 2 的对应索引 -> 用于 release[0]
    # target_for_bean 中值为 1 的对应索引 -> 用于 release[1]
    # target_for_bean 中值为 3 的对应索引 -> 用于 release[2]
    release_idx_for_2 = None
    release_idx_for_1 = None
    release_idx_for_3 = None
    for i, target in enumerate(target_for_bean):
        if target == 2 and release_idx_for_2 is None:
            release_idx_for_2 = i
        elif target == 1 and release_idx_for_1 is None:
            release_idx_for_1 = i
        elif target == 3 and release_idx_for_3 is None:
            release_idx_for_3 = i

    # 注意：target_for_bean 存的是 digit_list 中的索引（0~4），不是豆子编号
    # 用户说"target_for_bean中值为2的对应索引位置"，这里理解为 target_for_bean 数组中值等于2的元素所在的位置索引
    # 如果 target_for_bean 的值范围是 0~4（digit_list索引），那不可能有值为2的情况
    # 重新理解：用户可能是指 bean_list 的值？不对，用户明确说 target_for_bean
    # 再看上下文：target_for_bean 是 digit_list 中的索引位置，值为 0~4
    # 但用户说"值为2""值为1""值为3"，这更可能是指 digit_list 中对应位置的值？
    # 或者用户的意思是：在 target_for_bean 中找对应 bean_list 值为2/1/3的位置？

    # 重新理解：
    # "target_for_bean中值为2的对应索引位置" -> 在 target_for_bean 数组中，找到值等于2的元素，返回它在数组中的索引
    # 但 target_for_bean 的值是 digit_list 的索引（0~4），如果 digit_list 中有数字2，target_for_bean 的值就是该数字在digit_list中的位置
    # 例如 digit_list=[3,1,2,4,5], bean_list=[2,1,3]
    # target_for_bean = [2,1,0] （豆子2在digit_list索引2，豆子1在索引1，豆子3在索引0）
    # "target_for_bean中值为2" -> target_for_bean[0]=2，索引是0
    # "target_for_bean中值为1" -> target_for_bean[1]=1，索引是1
    # "target_for_bean中值为3" -> 没有值为3的... 如果 digit_list=[3,1,2,4,5], bean_list=[2,1,3], target_for_bean=[2,1,0]，没有3

    # 更可能的理解：用户指的是 bean_list 中的值对应到 target_for_bean 的位置
    # 即：在 bean_list 中值为2的豆子，它对应的 target_for_bean 值是什么？用这个值作为 release 的索引
    # 例如 bean_list=[2,1,3], target_for_bean=[2,1,0]
    # bean_list[0]=2 -> target_for_bean[0]=2 -> release_p[2]
    # bean_list[1]=1 -> target_for_bean[1]=1 -> release_p[1]
    # bean_list[2]=3 -> target_for_bean[2]=0 -> release_p[0]

    # 但用户说"target_for_bean中值为2的对应索引位置"，这语法是在 target_for_bean 数组中查找值为2的元素的索引位置
    # 即：np.where(target_for_bean == 2)[0][0]

    # 按字面意思实现：在 target_for_bean 数组中查找值为 2/1/3 的元素，返回其索引
    # 如果找不到，报错或回退

    # 查找 target_for_bean 中值为 2 的索引
    indices_2 = np.where(target_for_bean == 2)[0]
    indices_1 = np.where(target_for_bean == 1)[0]
    indices_3 = np.where(target_for_bean == 3)[0]

    if len(indices_2) == 0:
        raise ValueError(f"target_for_bean {target_for_bean.tolist()} 中未找到值为 2 的元素")
    if len(indices_1) == 0:
        raise ValueError(f"target_for_bean {target_for_bean.tolist()} 中未找到值为 1 的元素")
    if len(indices_3) == 0:
        raise ValueError(f"target_for_bean {target_for_bean.tolist()} 中未找到值为 3 的元素")

    release_idx_for_2 = int(indices_2[0])  # target_for_bean 中值为2的元素索引 -> 用于 release[0]
    release_idx_for_1 = int(indices_1[0])  # target_for_bean 中值为1的元素索引 -> 用于 release[1]
    release_idx_for_3 = int(indices_3[0])  # target_for_bean 中值为3的元素索引 -> 用于 release[2]

    # 打印映射关系供调试
    print(f"[映射] pick[0] -> pick_p[{pick_idx_for_2}] (编号2)")
    print(f"[映射] pick[1] -> pick_p[{pick_idx_for_1}] (编号1)")
    print(f"[映射] pick[2] -> pick_p[2] (固定)")
    print(f"[映射] release[0] -> release_p[{release_idx_for_2}] (target_for_bean 值=2)")
    print(f"[映射] release[1] -> release_p[{release_idx_for_1}] (target_for_bean 值=1)")
    print(f"[映射] release[2] -> release_p[{release_idx_for_3}] (target_for_bean 值=3)")

    # ========== 绕障 ==========
    traj.append(gripper_world2robot0(np.array([0, -0.50, 0.0]) + safe_h))

    # ========== 第一次抓取：编号2的豆子（使用 pick_idx_for_2） ==========
    p_idx_2 = pick_idx_for_2
    h_idx_2 = hight_for_p[0]  # 保持用 hight_for_p[0]
    pick1 = pick_p[p_idx_2] + safe_h
    traj.append(gripper_world2robot0(pick1))  # 夹取位置顶端
    traj.append(gripper_world2robot0(pick_p[p_idx_2] + h[h_idx_2] + gripper_h))  # 夹取位置
    traj.append(gripper_world2robot0(pick_p[p_idx_2] + h[h_idx_2] + gripper_h, np.array([1, 0, 0, 0, 0])))  # 夹取
    traj.append(gripper_world2robot0(pick1, np.array([1, 0, 0, 0, 0])))  # 提起
    pick1_safe = pick1.copy()
    pick1_safe[0] = safe_x
    traj.append(gripper_world2robot0(pick1_safe, np.array([1, 0, 0, 0, 0])))  # 后退
    traj.append(gripper_world2robot0(pick1_safe, np.array([1, 0, 1, 0, 0])))  # 提起引导板
    traj.append(gripper_world2robot0(pick1_safe, np.array([0, 0, 1, 0, 0])))  # 释放豆子
    traj.append(gripper_world2robot0(pick1_safe, np.array([0, 0, 0, 0, 0])))  # 放下引导板

    # ========== 第二次抓取：编号1的豆子（使用 pick_idx_for_1） ==========
    p_idx_1 = pick_idx_for_1
    h_idx_1 = hight_for_p[1]  # 保持用 hight_for_p[1]
    pick2 = pick_p[p_idx_1] + safe_h
    traj.append(gripper_world2robot0(pick2))  # 抓取位置顶端
    traj.append(gripper_world2robot0(pick_p[p_idx_1] + h[h_idx_1] + gripper_h))  # 抓取位置
    traj.append(gripper_world2robot0(pick_p[p_idx_1] + h[h_idx_1] + gripper_h, np.array([1, 0, 0, 0, 0])))  # 抓取
    traj.append(gripper_world2robot0(pick2, np.array([1, 1, 0, 0, 0])))  # 提起并控制到分流2
    pick2_safe = pick2.copy()
    pick2_safe[0] = safe_x
    traj.append(gripper_world2robot0(pick2_safe, np.array([1, 1, 0, 0, 0])))  # 后退
    traj.append(gripper_world2robot0(pick2_safe, np.array([1, 1, 1, 0, 0])))  # 提起引导板
    traj.append(gripper_world2robot0(pick2_safe, np.array([0, 1, 1, 0, 0])))  # 释放豆子
    traj.append(gripper_world2robot0(pick2_safe, np.array([0, 1, 0, 0, 0])))  # 放下引导板

    # ========== 第三次抓取：固定 pick_p[2]（保持不变） ==========
    h_idx_3 = hight_for_p[2]
    pick3 = pick_p[2] + safe_h
    pick3_safe = pick3.copy()
    pick3_safe[0] = safe_x
    traj.append(gripper_world2robot0(pick3_safe, np.array([0, 1, 0, 0, 0])))  # 平移防撞
    pick3 = pick_p[2] + safe_h
    traj.append(gripper_world2robot0(pick3, np.array([0, 1, 0, 0, 0])))  # 抓取位置3顶端
    traj.append(gripper_world2robot0(pick_p[2] + h[h_idx_3] + gripper_h, np.array([0, 1, 0, 0, 0])))  # 抓取位置3
    traj.append(gripper_world2robot0(pick_p[2] + h[h_idx_3] + gripper_h, np.array([1, 0, 0, 0, 0])))  # 抓取
    traj.append(gripper_world2robot0(pick3, np.array([1, 1, 0, 0, 0])))  # 提起并控制到分流2
    pick3_safe2 = pick3.copy()
    pick3_safe2[0] = safe_x
    traj.append(gripper_world2robot0(pick3_safe2, np.array([1, 1, 0, 0, 0])))  # 后退

    # ========== 绕障到释放区 ==========
    traj.append(gripper_world2robot0(np.array([0, 0.50, 0]) + safe_h, np.array([1, 1, 0, 0, 0])))  # 绕障碍
    traj.append(gripper_world2robot0(np.array([0, -0.50, 0]) + safe_h, np.array([1, 1, 0, 0, 0])))  # 绕障碍
    traj.append(gripper_world2robot0(np.array([1.340, -0.50, 0]) + safe_h, np.array([1, 1, 0, 0, 0])))  # 绕障碍

    # ========== 释放：使用 target_for_bean 值映射 ==========
    # release[0] -> target_for_bean 中值为 2 的索引位置
    # release[1] -> target_for_bean 中值为 1 的索引位置
    # release[2] -> target_for_bean 中值为 3 的索引位置
    r_idx_2 = release_idx_for_2
    r_idx_1 = release_idx_for_1
    r_idx_3 = release_idx_for_3

    traj.append(release1_world2robot0(release_p[r_idx_2] + safe_h, np.array([1, 1, 0, 0, 0])))  # 释放位置1
    traj.append(release1_world2robot0(release_p[r_idx_2] + safe_h, np.array([1, 1, 0, 1, 0])))  # 释放货舱1
    traj.append(release2_world2robot0(release_p[r_idx_1] + safe_h, np.array([1, 1, 0, 1, 0])))  # 释放位置2
    traj.append(release2_world2robot0(release_p[r_idx_1] + safe_h, np.array([1, 1, 0, 1, 1])))  # 释放货舱2
    traj.append(release2_world2robot0(release_p[r_idx_3] + safe_h, np.array([1, 1, 0, 1, 1])))  # 释放位置3
    traj.append(release2_world2robot0(release_p[r_idx_3] + safe_h, np.array([1, 1, 1, 1, 1])))  # 释放位置3,提起引导板
    traj.append(release2_world2robot0(release_p[r_idx_3] + safe_h, np.array([0, 1, 1, 1, 1])))  # 释放夹爪

    return traj


# ========== ROS2 节点 ==========
class FixedTrajPublisher(Node):
    def __init__(self):
        super().__init__('fixed_traj_publisher')
        self.bean_list = None
        self.digit_list = None
        self.published = False

        self.bean_sub = self.create_subscription(
            Int32MultiArray, '/bean_list', self.bean_callback, 10)
        self.digit_sub = self.create_subscription(
            Int32MultiArray, '/digit_list', self.digit_callback, 10)

        self.publisher = self.create_publisher(
            Float64MultiArray, '/fixed_trajectory', 10)

        self.srv = self.create_service(Trigger, 'start_traj', self.start_callback)

        self.timer = self.create_timer(1.0, self.check_data_ready)
        self.get_logger().info("节点已启动，等待 /bean_list 和 /digit_list，可通过 /start_traj 触发...")

    def bean_callback(self, msg: Int32MultiArray):
        self.bean_list = np.array(msg.data, dtype=int).flatten()
        self.get_logger().debug(f"收到 /bean_list: {self.bean_list.tolist()}")

    def digit_callback(self, msg: Int32MultiArray):
        self.digit_list = np.array(msg.data, dtype=int).flatten()

    def check_data_ready(self):
        if self.published:
            return
        if self.bean_list is None or self.digit_list is None:
            self.get_logger().info("等待 /bean_list 和 /digit_list 消息...")
        else:
            self.get_logger().info("数据已就绪，等待服务 /start_traj 触发轨迹发送...")

    def start_callback(self, request, response):
        if self.published:
            response.success = False
            response.message = "轨迹已经发送过了，如需重新发送请重启节点"
            return response

        if self.bean_list is None or self.digit_list is None:
            response.success = False
            response.message = "尚未收到 /bean_list 和 /digit_list"
            return response

        if len(self.bean_list) != 3:
            response.success = False
            response.message = f"/bean_list 长度应为 3，实际为 {len(self.bean_list)}"
            return response
        if len(self.digit_list) != 5:
            response.success = False
            response.message = f"/digit_list 长度应为 5，实际为 {len(self.digit_list)}"
            return response

        # 计算 target_for_bean
        target_for_bean = []
        for i, bean in enumerate(self.bean_list):
            indices = np.where(self.digit_list == bean)[0]
            if len(indices) == 0:
                response.success = False
                response.message = f"豆子编号 {bean} 未在 /digit_list 中找到！"
                return response
            target_for_bean.append(int(indices[0]))
        target_for_bean = np.array(target_for_bean)

        self.get_logger().info(f"===== bean_list: {self.bean_list.tolist()} =====")
        self.get_logger().info(f"===== digit_list: {self.digit_list.tolist()} =====")
        self.get_logger().info(f"===== target_for_bean: {target_for_bean.tolist()} =====")
        for i, target in enumerate(target_for_bean):
            self.get_logger().info(f"第{i+1}个位置豆子(编号{self.bean_list[i]}) -> 目标{target+1}")

        # 生成固定轨迹
        hight_for_p = np.array([0, 2, 1])
        try:
            traj = get_fixed_traj(hight_for_p, target_for_bean, self.bean_list)
        except ValueError as e:
            response.success = False
            response.message = str(e)
            return response

        self.get_logger().info(f"生成轨迹完成，共 {len(traj)} 个控制点")

        # 构建 Float64MultiArray 消息
        msg = Float64MultiArray()
        msg.layout = MultiArrayLayout()
        msg.layout.dim = [
            MultiArrayDimension(label="points", size=len(traj), stride=len(traj)*8),
            MultiArrayDimension(label="dims", size=8, stride=8)
        ]
        msg.layout.data_offset = 0

        flat_data = []
        for point in traj:
            point = np.asarray(point).flatten()
            if len(point) != 8:
                if len(point) < 8:
                    point = np.pad(point, (0, 8 - len(point)), mode='constant')
                else:
                    point = point[:8]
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
        response.message = f"轨迹已成功发布，共 {len(traj)} 个控制点"
        return response


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Publish the precomputed fixed trajectory.')
    parser.add_argument('--log-level', default='info')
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
    node = FixedTrajPublisher()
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
