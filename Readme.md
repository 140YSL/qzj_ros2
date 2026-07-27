# traj 轨迹生成
fixed_traj.py 发送人工构建的固定轨迹到/fixed_trajectory

# motor 电机以及下位机驱动
fake_robot_controller.py 订阅/fixed_trajectory在rviz中可视化执行这条轨迹
servo_controllers 订阅/servo_ctrl并以串口协议发给下位机
##以下三个文件在小电脑上
x_controllers 订阅/x_position_ctrl并以can控制x轴电机，内置同步pid，以20HZ发送/x_position_back
y_controllers 订阅/y_position_ctrl并以can控制x轴电机，内置同步pid，以20HZ发送/y_position_back
z_controllers 订阅/z_position_ctrl并以can控制x轴电机，内置同步pid，以20HZ发送/z_position_back

# qzj_description 机器人描述文件
display.launch.py 滑条可视化机器人
display_traj.launch.py 可视化机器人运动轨迹，运行结果在traj中