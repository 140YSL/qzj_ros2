import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    camera_output = LaunchConfiguration('camera_output')

    back_device = os.path.realpath(
        '/dev/v4l/by-path/pci-0000:04:00.3-usb-0:1.3:1.0-video-index0'
    )
    # 修正：控制器从 04:00.3 改为 04:00.4
    front_device = os.path.realpath(
        '/dev/v4l/by-path/pci-0000:04:00.4-usb-0:2:1.0-video-index0'
    )

    back_node = Node(
        package='usb_cam',
        executable='usb_cam_node_exe',
        name='usb_cam_back',
        namespace='camera_back',
        parameters=[{
            'video_device': back_device,
            'camera_name': 'back_cam',
            'image_width': 1280,
            'image_height': 720,
            'pixel_format': 'yuyv2rgb',
            'framerate': 5.0,
            'brightness': -1,
            'contrast': -1,
            'saturation': -1,
            'sharpness': -1,
            'gain': -1,
            'white_balance_temperature': -1,
            'exposure': -1,
            'focus': -1,
        }
        ],
        output=camera_output,
    )

    front_node = Node(
        package='usb_cam',
        executable='usb_cam_node_exe',
        name='usb_cam_front',
        namespace='camera_front',
        parameters=[{
            'video_device': front_device,
            'camera_name': 'front_cam',
            'image_width': 1280,
            'image_height': 720,
            'pixel_format': 'yuyv2rgb',
            'framerate': 5.0,
            'brightness': -1,
            'contrast': -1,
            'saturation': -1,
            'sharpness': -1,
            'gain': -1,
            'white_balance_temperature': -1,
            'exposure': -1,
            'focus': -1,
        }],
        output=camera_output,
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_output',
            default_value='own_log',
            description='Camera node output mode: screen, log, both, or own_log.',
        ),
        back_node,
        TimerAction(
            period=2.0,
            actions=[front_node]
        ),
    ])
