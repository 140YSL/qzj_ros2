import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 获取包路径
    pkg_share = get_package_share_directory('qzj_description')

    # URDF 文件路径
    urdf_path = os.path.join(pkg_share, 'urdf', 'qzj_description.urdf')

    # 读取 URDF 内容
    with open(urdf_path, 'r') as f:
        robot_description = f.read()

    # RViz 配置文件路径
    rviz_config = os.path.join(pkg_share, 'urdf.rviz')

    return LaunchDescription([
        # 声明 model 参数（兼容 ROS1 的 arg，可选）
        DeclareLaunchArgument(
            'model',
            default_value=urdf_path,
            description='Path to robot URDF file'
        ),

        # robot_state_publisher：订阅 /joint_states，发布 TF 树
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': robot_description
            }]
        ),

        # fake_hardware：仿真硬件节点，发布 /joint_states
        Node(
            package='motor_driver',
            executable='fake_hardware',
            name='fake_hardware',
            output='screen',
            parameters=[{
                'urdf_path': urdf_path,
                'linear_speed': 0.5,
                'angular_speed': 2.0,
                'control_rate': 100.0,
            }]
        ),

        Node(
            package='motor_driver',
            executable='traj_controller',
            name='traj_controller',
            output='screen',
            parameters=[{
            }]
        ),

        # RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config]
        ),
    ])