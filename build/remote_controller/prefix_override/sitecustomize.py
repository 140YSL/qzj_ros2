import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/ysl/Desktop/qzj_ros2_2/qzj_ros2/install/remote_controller'
