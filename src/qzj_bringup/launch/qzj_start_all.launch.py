import os
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    RegisterEventHandler,
    TimerAction,
    DeclareLaunchArgument,
    OpaqueFunction,
)
from launch.event_handlers import OnProcessStart, OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.actions import ExecuteProcess
from launch.substitutions import LaunchConfiguration


def launch_setup(context, *args, **kwargs):
    # 在运行时获取参数的实际字符串值
    bean_list_str = LaunchConfiguration("bean_list").perform(context)
    digit_list_str = LaunchConfiguration("digit_list").perform(context)

    paddle_env_path = os.path.expanduser("~/paddle_env")
    paddle_pythonpath = os.path.join(paddle_env_path, "lib", "python3.12", "site-packages")

    # ============================================================
    # CAN 配置：设置缓冲区长度 txqueuelen=1000 后启动 can0
    # ============================================================
    can_setup = ExecuteProcess(
        cmd=[
            "bash", "-c",
            "sudo ip link set can0 txqueuelen 1000 && "
            "sudo ip link set can0 up type can bitrate 1000000"
        ],
        output="log",
    )

    # 阶段1: pos_controller
    pos_controller_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("qzj_bringup"),
                "launch",
                "pos_controller.launch.py",
            )
        )
    )

    start_pos_after_can = RegisterEventHandler(
        OnProcessExit(
            target_action=can_setup,
            on_exit=[pos_controller_launch],
        )
    )

    # dual_camera
    dual_camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("camera_driver"),
                "launch",
                "dual_camera_test.launch.py",
            )
        ),
        launch_arguments={
            "camera_output": "own_log",
        }.items(),
    )

    # ============================================================
    # 阶段2: fixed_traj —— 动态构建参数列表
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

    start_traj_delayed = TimerAction(
        period=5.0,
        actions=[fixed_traj_node],
    )

    # 阶段3: recognizer 节点
    bean_recognizer_node = Node(
        package="camera_driver",
        executable="bean_recognizer_node",
        name="bean_recognizer_node",
        output="log",
    )

    digit_env = os.environ.copy()
    digit_env["PATH"] = (
        os.path.join(paddle_env_path, "bin")
        + ":"
        + digit_env.get("PATH", "")
    )
    digit_env["PYTHONPATH"] = (
        paddle_pythonpath
        + ":"
        + digit_env.get("PYTHONPATH", "")
    )
    digit_env["LD_LIBRARY_PATH"] = (
        "/opt/ros/jazzy/lib:"
        + digit_env.get("LD_LIBRARY_PATH", "")
    )

    digit_recognizer_node = Node(
        package="camera_driver",
        executable="digit_recognizer_node",
        name="digit_recognizer_node",
        output="screen",
        env=digit_env,
    )

    start_bean_after_traj = RegisterEventHandler(
        OnProcessStart(
            target_action=fixed_traj_node,
            on_start=[bean_recognizer_node],
        )
    )

    start_digit_after_traj = RegisterEventHandler(
        OnProcessStart(
            target_action=fixed_traj_node,
            on_start=[digit_recognizer_node],
        )
    )

    return [
        can_setup,
        start_pos_after_can,
        dual_camera_launch,
        start_traj_delayed,
        start_bean_after_traj,
        start_digit_after_traj,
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