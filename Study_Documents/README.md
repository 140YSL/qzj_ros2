# 功能包介绍及分终端启动
常改的参数都写了注释

## camera_driver
启动摄像头相关节点

### dual_camera_test.launch.py 
```bash
# 使用USB固定端口读取摄像头图像信息并发送到话题/camera_front,/camera_back
# 其中front指的是靠近豆子的摄像头
source install/setup.zsh   
source /opt/ros/jazzy/setup.zsh
# 以上两环境已经在.zshrc中设置了，一般不用更改
ros2 launch camera_driver dual_camera_test.launch.py 
```

### baen_recognizer_node.py
```bash
# 读取话题/camera_front/iamge_raw中图像并作ROI，HSV识别，最后把识别结果发送到话题/bean_list中
# 其中黄豆为1,绿豆为2,白芸豆为3,按顺序为从机器人正向左到右
# 运行结果存到result中，可看结果观察失败原因
source install/setup.zsh   
# 以上环境已经在.zshrc中设置了，一般不用更改
ros2 run camera_driver bean_recognizer_node

# 手动编辑ROI框的工具，对角线两点确定ROI，R刷新，N切换下一个
cd src/camera_driver/tool
python3 bean_roi_editor.py ../result/bean_frame.png ../config/bean_roi_config.json 

# 滑条拖动编辑hsv范围的工具，鼠标拖动两点选中识别范围，红点为满足区域
cd src/camera_driver/tool
python3 hsv_tuner.py ../result/bean_frame.png bean_roi_config.json
```

### digit_recognizer_node.py
```bash
# 读取话题/camera_back/iamge_raw中图像并作预处理，最后把识别结果发送到话题/digit_list中
# 按顺序为从机器人正向左到右
# 结果在result中
source install/setup.zsh   
# 以上环境已经在.zshrc中设置了，一般不用更改,数字识别必须在以下python环境中并指定解释器
source ~/paddle_env/bin/activate
export PYTHONPATH=/home/ubuntu/paddle_env/lib/python3.12/site-packages:$PYTHONPATH
ros2 run camera_driver digit_recognizer_node

# 手动编辑ROI框的工具，对角线两点确定ROI，R刷新，N切换下一个，M修改模式，支持对角线两点确定矩形框，顺时针三点确定平行四边形
cd src/camera_driver/tool
python3 digit_roi_editor.py ../result/digit_frame.png ../config/digit_roi_config.json
```

## motor_driver
启动三轴电机控制以及下位机控制
x，y,z正负见车身，世界系正负见地面标签
在qzj_bringup中有总控制
启动前确保机器人上电，钥匙A开B关

### Xmotor_Controller.py
```bash
# 启动X轴控制器，接收/x_position_ctrl控制消息，以20Hz反馈到/x_position_back
ros2 run motor_driver xmotor_controller

# 手动发控制消息
ros2 topic pub /x_position_ctrl std_msgs/msg/Float64 "{data: 0}" --once
```

### Ymotor_Controller.py
```bash
# 启动Y轴控制器，接收/y_position_ctrl控制消息，以20Hz反馈到/y_position_back
ros2 run motor_driver ymotor_controller

# 手动发控制消息
ros2 topic pub /y_position_ctrl std_msgs/msg/Float64 "{data: 0}" --once
```

### Zmotor_Controller.py
```bash
# 启动Z轴控制器，接收/z_position_ctrl控制消息，以20Hz反馈到/z_position_back
ros2 run motor_driver zmotor_controller

# 手动发控制消息
ros2 topic pub /z_position_ctrl std_msgs/msg/Float64 "{data: 0}" --once
```

### servo_controller.py
```bash
# 启动下位机控制器，接收控制消息/servo_ctrl
ros2 run motor_driver servo_controller    

# 手动发下位机控制指令
# 第1位0爪子开，1爪子闭
# 第2位0分隔板对应release1,1对应release2
# 第3位0引导板下，1引导板下
# 第4位1货仓release1开
# 第5位1货仓release2开
ros2 topic pub -1 /servo_ctrl std_msgs/msg/Float64MultiArray "{data: [1.0, 0.0, 0.0, 0.0, 0.0]}"
```

### tarj_controller.py
```bash
# 接收轨迹消息/fixed_trajectory,并分步执行
```

### 工具
```bash
# 设置y，z轴电机参数，设置4电机，kp 1000 ,y轴电机为4,z轴电机为3
python3 57AIM30_set_pid.py 4 position_kp 1000
# 此为临时保存，永久生效发送以下指令，60x对于电机id，发送后断电重启生效
cansend can0 604#2B14260001000000

# 读取y,z轴电机参数
python3 57AIM30_read_pid.py 
```

## traj
接收摄像头识别信息，轨迹生成

### fixed_traj
```bash
# 人工设计固定轨迹，读取/bean_list,/digit_list,生成固定轨迹,并由人发送服务触发移动
ros2 run traj fixed_traj   

# 生成完成后发送服务指令开始移动
ros2 service call /start_traj std_srvs/srv/Trigger {}
```

## qzj_description
模型文件
```bash
# 查看轨迹仿真，仿真中位置可能有错
ros2 launch qzj_description display_traj.launch.py 2>&1 | grep -v "fake_robot_controller"

# 查看模型文件
ros2 launch qzj_description display.launch.py
```

## qzj_bringup
便捷使用接口，在全流程调时使用

### pos_controller.launch.py
```bash
# 三轴电机控制器单独使用时需要开启can口，在qzj_start_all中自动开启，仅需一次
sudo ip link set can0 up type can bitrate 1000000

# 包含x,y,z,servo,traj_controller，可手动发指令或发轨迹控制移动
ros2 launch qzj_bringup pos_controller.launch.py 
```

### qzj_start_all.launch.py
```bash
# 全流程运行，包括摄像头识别，发送轨迹，轨迹运行。人工发送start服务开始跑
ros2 launch qzj_bringup qzj_start_all.launch.py    

# 识别完成后发送服务指令开始移动
ros2 service call /start_traj std_srvs/srv/Trigger {}
```

## 工具

### plotjuppler
```bash
# 可视化曲线
ros2 run plotjuggler plotjuggler  
```