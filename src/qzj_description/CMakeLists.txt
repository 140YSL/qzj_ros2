cmake_minimum_required(VERSION 3.8)
project(qzj_description)

# 查找 ROS2 构建依赖
find_package(ament_cmake REQUIRED)

# 如果有其他依赖，在这里添加，例如：
find_package(urdf REQUIRED)
find_package(xacro REQUIRED)

# 安装目录
install(
  DIRECTORY
    urdf
    meshes
    launch
    config
  DESTINATION
    share/${PROJECT_NAME}/
)

# 如果有 launch 文件，确保它们可执行（可选）
install(PROGRAMS
  launch/display.launch.py
  DESTINATION share/${PROJECT_NAME}/launch
)

ament_package()