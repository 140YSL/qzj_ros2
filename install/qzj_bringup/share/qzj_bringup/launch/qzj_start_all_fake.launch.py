import os
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    TimerAction,
    DeclareLaunchArgument,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import LaunchConfiguration


def launch_setup(context, *args, **kwargs):
    # 在运行时获取参数的实际字符串值（与真机 launch 逻辑一致）
    bean_list_str = LaunchConfiguration("bean_list").perform(context)
    digit_list_str = LaunchConfiguration("digit_list").perform(context)

    # ============================================================
    # 阶段1: 仿真硬件 —— display_fake_hardware
    # ============================================================
    fake_hardware_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("qzj_description"),
                "launch",
                "display_fake_hardware.launch.py",
            )
        )
    )

    # ============================================================
    # 阶段2: fixed_traj —— 动态构建参数列表（与真机 launch 逻辑一致）
    # ============================================================
    fixed_traj_args = []

    # 只有当不是 "None" 时才传参，且把字符串拆成独立参数
    if bean_list_str != "None":
        fixed_traj_args.extend(["--bean-list"] + bean_list_str.split())
    # 如果为 "None"，不传 --bean-list，fixed_traj.py 中 cli_args.bean_list 保持为 None

    if digit_list_str != "None":
        fixed_traj_args.extend(["--digit-list"] + digit_list_str.split())
    # 同理，digit_list 为 "None" 时不传参

    fixed_traj_node = Node(
        package="traj",
        executable="fixed_traj",
        name="fixed_traj",
        output="log",
        arguments=fixed_traj_args,
    )

    # 延时启动，等仿真硬件（fake_hardware 节点、robot_state_publisher 等）起来
    start_traj_delayed = TimerAction(
        period=5.0,
        actions=[fixed_traj_node],
    )

    return [
        fake_hardware_launch,
        start_traj_delayed,
    ]


def generate_launch_description():
    declare_bean_list = DeclareLaunchArgument(
        "bean_list",
        default_value="None",
        description="手动指定 bean_list，如 '0 1 2'；默认 None 则使用摄像头识别",
    )
    declare_digit_list = DeclareLaunchArgument(
        "digit_list",
        default_value="None",
        description="手动指定 digit_list，如 '1 2 3 4 5'；默认 None 则使用摄像头识别",
    )

    return LaunchDescription([
        declare_bean_list,
        declare_digit_list,
        OpaqueFunction(function=launch_setup),
    ])