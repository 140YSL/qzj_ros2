from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='motor_driver',
            executable='xmotor_controller',
            name='xmotor_controller',
            output='log',  # stdout/stderr 写入日志文件，不打印到终端
        ),
        Node(
            package='motor_driver',
            executable='ymotor_controller',
            name='ymotor_controller',
            output='log',
        ),
        Node(
            package='motor_driver',
            executable='zmotor_controller',
            name='zmotor_controller',
            output='log',
        ),
        # Node(
        #     package='motor_driver',
        #     executable='servo_controller',
        #     name='servo_controller',
        #     output='log',
        # ),
        Node(
            package='motor_driver',
            executable='traj_controller',
            name='traj_controller',
            output='log',
        ),
    ])