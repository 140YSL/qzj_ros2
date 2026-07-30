#!/usr/bin/env python3
"""
smooth_traj.py
3D collision-aware trajectory planner for robot0.

All inputs (start, goal, obstacle centers) are in the world frame.
Internal planning is performed in the robot0 frame.
Output trajectory is in the robot0 frame.

Obstacles:
  - 3 axis-aligned boxes centered at A, B, C with different heights HA, HB, HC
  - 2 cylindrical pillars at Z1, Z2 with constant height HZ

ROS2 Publish:
  - Publishes to /fixed_trajectory (Float64MultiArray)
  - Format compatible with fixed_traj_publisher.py
    [x_m, y_m, z_m, s1, s2, s3, s4, s5, sleep_time]
"""

from __future__ import annotations

import argparse
import math
import heapq
import time
from bisect import bisect_left
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from enum import Enum


# ========== ROS2 imports ==========
import rclpy
from std_msgs.msg import Float64MultiArray, MultiArrayDimension, MultiArrayLayout

# ==============================================================================
# 坐标转换
# ==============================================================================

# 末端类型
class DeviceType(Enum):
    ROBOT = "robot"
    GRIPPER = "gripper"
    RELEASE1 = "release1"
    RELEASE2 = "release2"
    WORLD = "world"

# robot0 在 world 中的位置 (mm)
field0_p_robot0 = np.array([291.72, -20.0, 62.0])
gripper_p_robot0 = np.array([-228.75, 2.25, 0])
release2_p_robot0 = np.array([68, 0, 0])
release1_p_robot0 = np.array([-20, 0, 0])


def world_to_robot0(p_world: Sequence[float]) -> np.ndarray:
    """World frame -> robot0 frame."""
    return np.asarray(p_world, dtype=float) - field0_p_robot0


def robot0_to_world(p_robot0: Sequence[float]) -> np.ndarray:
    """robot0 frame -> World frame."""
    return np.asarray(p_robot0, dtype=float) + field0_p_robot0


def change_robot02tool(p_world: Point3D, device: DeviceType) -> Point3D:
    """robot0 frame -> tool frame."""
    if device == DeviceType.ROBOT:
        return tuple(p_world)
    elif device == DeviceType.WORLD:
        return tuple(p_world + field0_p_robot0)
    elif device == DeviceType.GRIPPER:
        return tuple(p_world - gripper_p_robot0)
    elif device == DeviceType.RELEASE1:
        return tuple(p_world - release1_p_robot0)
    elif device == DeviceType.RELEASE2:
        return tuple(p_world - release2_p_robot0)
    else:
        raise ValueError(f"Unknown device type: {device}")
# ==============================================================================
# 3D 几何
# ==============================================================================
Point3D = Tuple[float, float, float]


def distance_3d(a: Point3D, b: Point3D) -> float:
    return math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)


def interpolate_3d(a: Point3D, b: Point3D, ratio: float) -> Point3D:
    return (
        a[0] + (b[0] - a[0]) * ratio,
        a[1] + (b[1] - a[1]) * ratio,
        a[2] + (b[2] - a[2]) * ratio,
    )


# ==============================================================================
# Robot0 尺寸 & 规划参数
# ==============================================================================
ROBOT_SIZE_X = 200.0
ROBOT_SIZE_Y = 200.0
ROBOT_SIZE_Z = 500.0   # 根据实际机构修改
ROBOT_HALF_X = ROBOT_SIZE_X / 2.0
ROBOT_HALF_Y = ROBOT_SIZE_Y / 2.0
ROBOT_HALF_Z = ROBOT_SIZE_Z / 2.0

SAFETY_MARGIN = 10.0
GRID_RESOLUTION = 25.0
COLLISION_SAMPLE_STEP = 5.0
SMOOTHING_TANGENT_FACTORS = (0.55, 0.40, 0.25, 0.10, 0.0)

MAX_VELOCITY = 2000.0
MAX_ACCELERATION =3000.0
MAX_TANGENTIAL_ACCELERATION = 0.8 * MAX_ACCELERATION
MAX_NORMAL_ACCELERATION = 0.6 * MAX_ACCELERATION
CONTROL_FREQUENCY_HZ = 40.0
TRAJECTORY_DT = 1.0 / CONTROL_FREQUENCY_HZ

# robot0 坐标系下的规划边界 (mm)
MAP_BOUNDS_ROBOT0 = {
    'x': (-2000.0, 1600.0),
    'y': (-890.0, 890.0),
    'z': (-62.0, 490.0),
}

# ==============================================================================
# 默认障碍物配置（世界坐标系 -> 会在 smooth_traj 中自动转换）
# ==============================================================================
# A, B, C 长方体中心（示例：使用原文件路点，Z 取工作平面高度 200 mm）
DEFAULT_BOX_CENTERS_WORLD: List[Point3D] = [
    (-1855.0, -500.0, 25.0),
    (-1600.0,   0.0,  75.0),
    (-1855.0,  500.0, 50.0),
]

# 长方体半尺寸 (x/2, y/2, height/2) —— 请根据实际障碍物尺寸修改
HA, HB, HC = 50.0, 150.0, 100.0
DEFAULT_BOX_HALF_SIZES: List[Point3D] = [
    (100.0, 150.0, HA / 2.0),
    (100.0, 150.0, HB / 2.0),
    (100.0, 150.0, HC / 2.0),
]

# Z1, Z2 柱子中心（示例：使用原文件管道位置）
DEFAULT_PILLAR_CENTERS_WORLD: List[Point3D] = [
    (-1000.0, 0.0, 200.0),
    ( 1000.0, 0.0, 200.0),
]

DEFAULT_PILLAR_RADIUS = 51.0       # mm
HZ = 200.0
DEFAULT_PILLAR_HALF_HEIGHT = HZ / 2.0


# ==============================================================================
# 碰撞检测
# ==============================================================================
def point_in_collision(
    p: Point3D,
    box_centers: Sequence[Point3D],
    box_half_sizes: Sequence[Point3D],
    pillar_centers: Sequence[Point3D],
    pillar_radius: float,
    pillar_half_height: float,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    margin: float = SAFETY_MARGIN,
) -> bool:
    """检测 robot0 参考点是否位于膨胀后的碰撞区域内。"""
    rx, ry, rz = robot_half_size
    # p_collision_world = 

    # 1) 边界检查
    if MAP_BOUNDS_ROBOT0 is not None:
        if not (MAP_BOUNDS_ROBOT0['x'][0] <= p[0] <= MAP_BOUNDS_ROBOT0['x'][1] and
                MAP_BOUNDS_ROBOT0['y'][0] <= p[1] <= MAP_BOUNDS_ROBOT0['y'][1] and
                MAP_BOUNDS_ROBOT0['z'][0] <= p[2] <= MAP_BOUNDS_ROBOT0['z'][1]):
            print(f"boundry colision False, boundry {MAP_BOUNDS_ROBOT0}, p {p}")
            return True

    # 2) 长方体碰撞（AABB 膨胀）
    for c, h in zip(box_centers, box_half_sizes):
        if (abs(p[0] - c[0]) <= h[0] + rx + margin and
            abs(p[1] - c[1]) <= h[1] + ry + margin and
            abs(p[2] - c[2]) <= h[2] + rz + margin):
            print(f"AABB colision False, box_conter {box_centers}, box_half_center {box_half_sizes}, c {c}, h {h}")
            return True

    # 3) 圆柱碰撞（保守圆膨胀）
    r_eff = pillar_radius + math.hypot(rx, ry) + margin
    h_eff = pillar_half_height + rz + margin
    for c in pillar_centers:
        dx = p[0] - c[0]
        dy = p[1] - c[1]
        dz = p[2] - c[2]
        if dx * dx + dy * dy <= r_eff * r_eff and abs(dz) <= h_eff:
            print(f"pillar colision False")
            return True

    return False


def segment_is_clear(
    a: Point3D,
    b: Point3D,
    box_centers: Sequence[Point3D],
    box_half_sizes: Sequence[Point3D],
    pillar_centers: Sequence[Point3D],
    pillar_radius: float,
    pillar_half_height: float,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    margin: float = SAFETY_MARGIN,
) -> bool:
    """3D 线段采样碰撞检测。"""
    dist = distance_3d(a, b)
    count = max(1, math.ceil(dist / COLLISION_SAMPLE_STEP))
    for i in range(count + 1):
        p = interpolate_3d(a, b, i / count)
        if point_in_collision(p, box_centers, box_half_sizes,
                               pillar_centers, pillar_radius, pillar_half_height,
                               robot_half_size, margin):
            return False
    return True


def path_is_clear(
    points: Sequence[Point3D],
    box_centers: Sequence[Point3D],
    box_half_sizes: Sequence[Point3D],
    pillar_centers: Sequence[Point3D],
    pillar_radius: float,
    pillar_half_height: float,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    margin: float = SAFETY_MARGIN,
) -> bool:
    """检查整条折线路径是否无碰撞。"""
    return all(
        segment_is_clear(a, b, box_centers, box_half_sizes,
                         pillar_centers, pillar_radius, pillar_half_height,
                         robot_half_size, margin)
        for a, b in zip(points, points[1:])
    )


# ==============================================================================
# 3D A* 路径规划
# ==============================================================================
def to_grid(p: Point3D) -> Tuple[int, int, int]:
    return (
        round((p[0] - MAP_BOUNDS_ROBOT0['x'][0]) / GRID_RESOLUTION),
        round((p[1] - MAP_BOUNDS_ROBOT0['y'][0]) / GRID_RESOLUTION),
        round((p[2] - MAP_BOUNDS_ROBOT0['z'][0]) / GRID_RESOLUTION),
    )


def from_grid(idx: Tuple[int, int, int]) -> Point3D:
    return (
        MAP_BOUNDS_ROBOT0['x'][0] + idx[0] * GRID_RESOLUTION,
        MAP_BOUNDS_ROBOT0['y'][0] + idx[1] * GRID_RESOLUTION,
        MAP_BOUNDS_ROBOT0['z'][0] + idx[2] * GRID_RESOLUTION,
    )


GRID_WIDTH = round((MAP_BOUNDS_ROBOT0['x'][1] - MAP_BOUNDS_ROBOT0['x'][0]) / GRID_RESOLUTION) + 1
GRID_HEIGHT = round((MAP_BOUNDS_ROBOT0['y'][1] - MAP_BOUNDS_ROBOT0['y'][0]) / GRID_RESOLUTION) + 1
GRID_DEPTH = round((MAP_BOUNDS_ROBOT0['z'][1] - MAP_BOUNDS_ROBOT0['z'][0]) / GRID_RESOLUTION) + 1

MOVES_3D = [
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
]


def grid_index_is_valid(idx: Tuple[int, int, int]) -> bool:
    return 0 <= idx[0] < GRID_WIDTH and 0 <= idx[1] < GRID_HEIGHT and 0 <= idx[2] < GRID_DEPTH


def reconstruct_path(
    came_from: dict,
    current: Tuple[int, int, int],
) -> List[Tuple[int, int, int]]:
    result = [current]
    while current in came_from:
        current = came_from[current]
        result.append(current)
    result.reverse()
    return result


def simplify_path(
    points: Sequence[Point3D],
    box_centers: Sequence[Point3D],
    box_half_sizes: Sequence[Point3D],
    pillar_centers: Sequence[Point3D],
    pillar_radius: float,
    pillar_half_height: float,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    margin: float = SAFETY_MARGIN,
) -> List[Point3D]:
    """删除冗余中间点，保持无碰撞。"""
    if len(points) <= 2:
        return list(points)
    result = [points[0]]
    anchor = 0
    while anchor < len(points) - 1:
        candidate = len(points) - 1
        while candidate > anchor + 1 and not segment_is_clear(
            points[anchor], points[candidate],
            box_centers, box_half_sizes, pillar_centers, pillar_radius, pillar_half_height,
            robot_half_size, margin,
        ):
            candidate -= 1
        result.append(points[candidate])
        anchor = candidate
    return result


def astar_3d(
    start: Point3D,
    goal: Point3D,
    box_centers: Sequence[Point3D],
    box_half_sizes: Sequence[Point3D],
    pillar_centers: Sequence[Point3D],
    pillar_radius: float,
    pillar_half_height: float,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    margin: float = SAFETY_MARGIN,
) -> Tuple[Point3D, ...]:
    """3D A* 路径规划（26邻域）。"""
    if point_in_collision(start, box_centers, box_half_sizes, pillar_centers,
                          pillar_radius, pillar_half_height, robot_half_size, margin):
        raise ValueError(f"Start point {start} is in collision")
    if point_in_collision(goal, box_centers, box_half_sizes, pillar_centers,
                          pillar_radius, pillar_half_height, robot_half_size, margin):
        raise ValueError(f"Goal point {goal} is in collision, bos_centers {box_centers}, box_half_sizes {box_half_sizes}")

    start_grid = to_grid(start)
    goal_grid = to_grid(goal)
    start_snap = from_grid(start_grid)
    goal_snap = from_grid(goal_grid)

    # 检查 snap 点是否碰撞
    if point_in_collision(start_snap, box_centers, box_half_sizes, pillar_centers,
                            pillar_radius, pillar_half_height, robot_half_size, margin):
        raise ValueError("Start snap point is in collision; reduce GRID_RESOLUTION")
    if point_in_collision(goal_snap, box_centers, box_half_sizes, pillar_centers,
                          pillar_radius, pillar_half_height, robot_half_size, margin):
        raise ValueError("Goal snap point is in collision; reduce GRID_RESOLUTION")

    open_heap: List[Tuple[float, int, Tuple[int, int, int]]] = []
    sequence = 0
    heapq.heappush(open_heap, (distance_3d(start_snap, goal_snap), sequence, start_grid))
    came_from: dict = {}
    g_score = {start_grid: 0.0}
    closed: set = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal_grid:
            indices = reconstruct_path(came_from, current)
            points = [from_grid(idx) for idx in indices]
            points[0] = start
            points[-1] = goal
            simple = simplify_path(points, box_centers, box_half_sizes, pillar_centers,
                                   pillar_radius, pillar_half_height, robot_half_size, margin)
            if not path_is_clear(simple, box_centers, box_half_sizes, pillar_centers,
                                  pillar_radius, pillar_half_height, robot_half_size, margin):
                raise RuntimeError("Simplified path failed collision validation")
            return tuple(simple)

        closed.add(current)
        current_point = from_grid(current)
        for dx, dy, dz in MOVES_3D:
            neighbour = (current[0] + dx, current[1] + dy, current[2] + dz)
            if neighbour in closed or not grid_index_is_valid(neighbour):
                continue
            neighbour_point = from_grid(neighbour)
            if not segment_is_clear(current_point, neighbour_point,
                                    box_centers, box_half_sizes, pillar_centers,
                                    pillar_radius, pillar_half_height, robot_half_size, margin):
                continue

            move_dist = distance_3d(current_point, neighbour_point)
            tentative = g_score[current] + move_dist
            if tentative >= g_score.get(neighbour, math.inf):
                continue
            came_from[neighbour] = current
            g_score[neighbour] = tentative
            sequence += 1
            f_score = tentative + distance_3d(neighbour_point, goal_snap)
            heapq.heappush(open_heap, (f_score, sequence, neighbour))

    raise RuntimeError(f"No collision-free path found from {start} to {goal}")


# ==============================================================================
# 3D Hermite 平滑
# ==============================================================================
def smoothing_tangents_3d(
    points: Sequence[Point3D],
    factor: float,
) -> List[Point3D]:
    tangents: List[Point3D] = [(0.0, 0.0, 0.0)]
    for prev, curr, nxt in zip(points, points[1:], points[2:]):
        incoming_len = distance_3d(prev, curr)
        outgoing_len = distance_3d(curr, nxt)
        if incoming_len == 0.0 or outgoing_len == 0.0:
            tangents.append((0.0, 0.0, 0.0))
            continue
        incoming = (
            (curr[0] - prev[0]) / incoming_len,
            (curr[1] - prev[1]) / incoming_len,
            (curr[2] - prev[2]) / incoming_len,
        )
        outgoing = (
            (nxt[0] - curr[0]) / outgoing_len,
            (nxt[1] - curr[1]) / outgoing_len,
            (nxt[2] - curr[2]) / outgoing_len,
        )
        direction = (
            incoming[0] + outgoing[0],
            incoming[1] + outgoing[1],
            incoming[2] + outgoing[2],
        )
        dir_len = math.sqrt(direction[0]**2 + direction[1]**2 + direction[2]**2)
        if dir_len < 1e-9:
            tangents.append((0.0, 0.0, 0.0))
            continue
        magnitude = factor * min(incoming_len, outgoing_len)
        tangents.append((
            direction[0] * magnitude / dir_len,
            direction[1] * magnitude / dir_len,
            direction[2] * magnitude / dir_len,
        ))
    tangents.append((0.0, 0.0, 0.0))
    return tangents


def hermite_smooth_3d(
    points: Sequence[Point3D],
    factor: float,
) -> Tuple[Point3D, ...]:
    if len(points) < 2:
        return tuple(points)
    tangents = smoothing_tangents_3d(points, factor)
    result: List[Point3D] = []
    for idx, (start, end) in enumerate(zip(points, points[1:])):
        t_start = tangents[idx]
        t_end = tangents[idx + 1]
        sample_count = max(2, math.ceil(distance_3d(start, end) / COLLISION_SAMPLE_STEP))
        first_sample = 0 if idx == 0 else 1
        for sample in range(first_sample, sample_count + 1):
            u = sample / sample_count
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            result.append((
                h00 * start[0] + h10 * t_start[0] + h01 * end[0] + h11 * t_end[0],
                h00 * start[1] + h10 * t_start[1] + h01 * end[1] + h11 * t_end[1],
                h00 * start[2] + h10 * t_start[2] + h01 * end[2] + h11 * t_end[2],
            ))
    return tuple(result)


# ==============================================================================
# 3D 速度规划 & 轨迹生成
# ==============================================================================
@dataclass(frozen=True)
class TrajectorySample3D:
    time_s: float
    x_mm: float
    y_mm: float
    z_mm: float
    speed_mm_s: float
    acceleration_mm_s2: float
    vx_mm_s: float
    vy_mm_s: float
    vz_mm_s: float
    ax_mm_s2: float
    ay_mm_s2: float
    az_mm_s2: float
    servo_bits: Tuple[int, ...] = (0, 0, 0, 0, 0)  # 未指定时默认全 0


def polyline_lengths_3d(points: Sequence[Point3D]) -> Tuple[List[float], float]:
    cumulative = [0.0]
    for a, b in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + distance_3d(a, b))
    return cumulative, cumulative[-1]


def point_at_distance_3d(
    points: Sequence[Point3D],
    cumulative: Sequence[float],
    target: float,
) -> Point3D:
    if target <= 0.0:
        return points[0]
    if target >= cumulative[-1]:
        return points[-1]
    index = max(1, bisect_left(cumulative, target))
    seg_len = cumulative[index] - cumulative[index - 1]
    ratio = (target - cumulative[index - 1]) / seg_len
    return interpolate_3d(points[index - 1], points[index], ratio)


def unit_tangent_at_distance_3d(
    points: Sequence[Point3D],
    cumulative: Sequence[float],
    target: float,
    window: float = 10.0,
) -> Point3D:
    total = cumulative[-1]
    before = max(0.0, target - window / 2.0)
    after = min(total, target + window / 2.0)
    span = after - before
    if span < 1e-9:
        return (0.0, 0.0, 0.0)
    p_before = point_at_distance_3d(points, cumulative, before)
    p_after = point_at_distance_3d(points, cumulative, after)
    dx = p_after[0] - p_before[0]
    dy = p_after[1] - p_before[1]
    dz = p_after[2] - p_before[2]
    t_len = math.sqrt(dx*dx + dy*dy + dz*dz)
    if t_len < 1e-9:
        return (0.0, 0.0, 0.0)
    return (dx / t_len, dy / t_len, dz / t_len)


def path_geometry_at_distance_3d(
    points: Sequence[Point3D],
    cumulative: Sequence[float],
    target: float,
) -> Tuple[Point3D, Point3D]:
    """返回 (unit_tangent, curvature_vector)。"""
    tangent = unit_tangent_at_distance_3d(points, cumulative, target)
    total = cumulative[-1]
    window = 10.0
    before = max(0.0, target - window / 2.0)
    after = min(total, target + window / 2.0)
    span = after - before
    if span < 1e-9:
        return tangent, (0.0, 0.0, 0.0)
    t_before = unit_tangent_at_distance_3d(points, cumulative, before)
    t_after = unit_tangent_at_distance_3d(points, cumulative, after)
    curvature = (
        (t_after[0] - t_before[0]) / span,
        (t_after[1] - t_before[1]) / span,
        (t_after[2] - t_before[2]) / span,
    )
    # 去除切向分量，保留法向曲率
    tangential = curvature[0]*tangent[0] + curvature[1]*tangent[1] + curvature[2]*tangent[2]
    return (
        tangent,
        (
            curvature[0] - tangential * tangent[0],
            curvature[1] - tangential * tangent[1],
            curvature[2] - tangential * tangent[2],
        ),
    )


def curvature_aware_velocity_profile_3d(
    points: Sequence[Point3D],
    cumulative: Sequence[float],
    max_velocity: float = MAX_VELOCITY,
    max_acceleration: float = MAX_ACCELERATION,
) -> Tuple[List[float], List[float], List[float]]:
    """前向+后向扫描生成速度上限、到达时间、段加速度。"""
    max_tan_a = MAX_TANGENTIAL_ACCELERATION
    max_norm_a = MAX_NORMAL_ACCELERATION

    speed_limits = []
    for travelled in cumulative:
        _, curvature = path_geometry_at_distance_3d(points, cumulative, travelled)
        curvature_mag = math.sqrt(curvature[0]**2 + curvature[1]**2 + curvature[2]**2)
        curvature_speed = (
            math.sqrt(max_norm_a / curvature_mag)
            if curvature_mag > 1e-12
            else max_velocity
        )
        speed_limits.append(min(max_velocity, curvature_speed))
    speed_limits[0] = 0.0
    speed_limits[-1] = 0.0

    speeds = [0.0] * len(points)
    for i in range(1, len(points)):
        seg_len = cumulative[i] - cumulative[i - 1]
        reachable = math.sqrt(speeds[i - 1]**2 + 2.0 * max_tan_a * seg_len)
        speeds[i] = min(speed_limits[i], reachable)

    speeds[-1] = 0.0
    for i in range(len(points) - 2, -1, -1):
        seg_len = cumulative[i + 1] - cumulative[i]
        reachable = math.sqrt(speeds[i + 1]**2 + 2.0 * max_tan_a * seg_len)
        speeds[i] = min(speeds[i], speed_limits[i], reachable)

    vertex_times = [0.0]
    segment_accelerations = []
    for i in range(len(points) - 1):
        seg_len = cumulative[i + 1] - cumulative[i]
        start_v = speeds[i]
        end_v = speeds[i + 1]
        acceleration = (end_v**2 - start_v**2) / (2.0 * seg_len) if seg_len > 1e-9 else 0.0
        duration = 2.0 * seg_len / (start_v + end_v) if (start_v + end_v) > 1e-9 else 0.0
        segment_accelerations.append(acceleration)
        vertex_times.append(vertex_times[-1] + duration)

    return speeds, vertex_times, segment_accelerations


def generate_trajectory_3d(
    points: Sequence[Point3D],
    max_velocity: float = MAX_VELOCITY,
    max_acceleration: float = MAX_ACCELERATION,
    control_hz: float = CONTROL_FREQUENCY_HZ,
) -> List[TrajectorySample3D]:
    """将空间路径转换为时间参数化轨迹。"""
    cumulative, length = polyline_lengths_3d(points)
    if length <= 0.0:
        p = points[-1]
        return [TrajectorySample3D(0.0, p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]

    speeds, vertex_times, segment_accelerations = curvature_aware_velocity_profile_3d(
        points, cumulative, max_velocity, max_acceleration
    )
    total_time = vertex_times[-1]
    dt = 1.0 / control_hz
    sample_count = max(1, math.ceil(total_time / dt))
    samples: List[TrajectorySample3D] = []

    for i in range(sample_count + 1):
        local_time = min(i * dt, total_time)
        seg_idx = min(max(0, bisect_left(vertex_times, local_time) - 1), len(segment_accelerations) - 1)
        elapsed = local_time - vertex_times[seg_idx]
        acceleration = segment_accelerations[seg_idx]
        speed = speeds[seg_idx] + acceleration * elapsed
        travelled = (
            cumulative[seg_idx]
            + speeds[seg_idx] * elapsed
            + 0.5 * acceleration * elapsed**2
        )
        travelled = min(max(travelled, 0.0), length)
        x, y, z = point_at_distance_3d(points, cumulative, travelled)
        tangent, curvature = path_geometry_at_distance_3d(points, cumulative, travelled)
        vx = speed * tangent[0]
        vy = speed * tangent[1]
        vz = speed * tangent[2]
        ax = acceleration * tangent[0] + speed**2 * curvature[0]
        ay = acceleration * tangent[1] + speed**2 * curvature[1]
        az = acceleration * tangent[2] + speed**2 * curvature[2]
        samples.append(TrajectorySample3D(
            local_time, x, y, z, speed, acceleration,
            vx, vy, vz, ax, ay, az,
        ))

    # 强制终点零速
    p_end = points[-1]
    samples[-1] = TrajectorySample3D(
        total_time, p_end[0], p_end[1], p_end[2],
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    return samples


# =============================================================================
# 可视化
# =============================================================================
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose, Vector3, Quaternion
from std_msgs.msg import ColorRGBA, Header


def publish_collision_markers_rviz(
    publisher,
    box_centers_world: Sequence[Point3D] = (),
    box_half_sizes: Sequence[Point3D] = (),
    pillar_centers_world: Sequence[Point3D] = (),
    pillar_radius: float = 0.0,
    pillar_half_height: float = 0.0,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    safety_margin: float = SAFETY_MARGIN,
    frame_id: str = "world",
) -> None:
    """
    在 RViz 中发布 world 坐标系下的碰撞场景 MarkerArray。

    显示内容：
      - 黄色半透明框：robot0 本体（位于 field0_p_robot0）
      - 红色半透明框：膨胀后的长方体碰撞区
      - 蓝色半透明圆柱：膨胀后的圆柱碰撞区
    """
    marker_array = MarkerArray()
    stamp = rclpy.clock.Clock().now().to_msg()
    rx, ry, rz = robot_half_size
    m = safety_margin

    # ---- 0) robot0 本体（黄色）----
    robot_marker = Marker()
    robot_marker.header.frame_id = frame_id
    robot_marker.header.stamp = stamp
    robot_marker.ns = "robot0_body"
    robot_marker.id = 0
    robot_marker.type = Marker.CUBE
    robot_marker.action = Marker.ADD
    robot_marker.pose.position.x = field0_p_robot0[0] / 1000.0  # mm -> m
    robot_marker.pose.position.y = field0_p_robot0[1] / 1000.0
    robot_marker.pose.position.z = field0_p_robot0[2] / 1000.0
    robot_marker.pose.orientation.w = 1.0
    robot_marker.scale.x = 2.0 * rx / 1000.0
    robot_marker.scale.y = 2.0 * ry / 1000.0
    robot_marker.scale.z = 2.0 * rz / 1000.0
    robot_marker.color = ColorRGBA(r=1.0, g=0.8, b=0.0, a=0.35)  # 金黄半透明
    marker_array.markers.append(robot_marker)

    # ---- 1) 长方体障碍物碰撞箱（红色，已膨胀）----
    for idx, (c, h) in enumerate(zip(box_centers_world, box_half_sizes)):
        cx, cy, cz = c
        # 膨胀后的全尺寸 (mm -> m)
        sx = 2.0 * (h[0] + m) / 1000.0
        sy = 2.0 * (h[1] + m) / 1000.0
        sz = 2.0 * (h[2] + m) / 1000.0

        mk = Marker()
        mk.header.frame_id = frame_id
        mk.header.stamp = stamp
        mk.ns = "collision_boxes"
        mk.id = idx
        mk.type = Marker.CUBE
        mk.action = Marker.ADD
        mk.pose.position.x = cx / 1000.0
        mk.pose.position.y = cy / 1000.0
        mk.pose.position.z = cz / 1000.0
        mk.pose.orientation.w = 1.0
        mk.scale.x = sx
        mk.scale.y = sy
        mk.scale.z = sz
        mk.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.25)  # 红半透明
        marker_array.markers.append(mk)

    # ---- 2) 圆柱体障碍物碰撞箱（蓝色，已膨胀）----
    if pillar_radius > 0 and pillar_half_height > 0:
        r_eff = pillar_radius + m
        h_eff = pillar_half_height + rz + m
        for idx, c in enumerate(pillar_centers_world):
            cx, cy, cz = c
            mk = Marker()
            mk.header.frame_id = frame_id
            mk.header.stamp = stamp
            mk.ns = "collision_pillars"
            mk.id = idx
            mk.type = Marker.CYLINDER
            mk.action = Marker.ADD
            mk.pose.position.x = cx / 1000.0
            mk.pose.position.y = cy / 1000.0
            mk.pose.position.z = cz / 1000.0
            mk.pose.orientation.w = 1.0
            # RViz CYLINDER: scale.x = diameter, scale.y = diameter, scale.z = height
            mk.scale.x = 2.0 * r_eff / 1000.0
            mk.scale.y = 2.0 * r_eff / 1000.0
            mk.scale.z = 2.0 * h_eff / 1000.0
            mk.color = ColorRGBA(r=0.0, g=0.4, b=1.0, a=0.25)  # 蓝半透明
            marker_array.markers.append(mk)

    # ---- 3) 规划边界框（灰色线框）----
    if MAP_BOUNDS_ROBOT0 is not None:
        # 注意：MAP_BOUNDS_ROBOT0 是 robot0 坐标系，需要转回 world
        bx = MAP_BOUNDS_ROBOT0['x']
        by = MAP_BOUNDS_ROBOT0['y']
        bz = MAP_BOUNDS_ROBOT0['z']
        # 中心点（robot0 -> world）
        cx_w = field0_p_robot0[0] + (bx[0] + bx[1]) / 2.0
        cy_w = field0_p_robot0[1] + (by[0] + by[1]) / 2.0
        cz_w = field0_p_robot0[2] + (bz[0] + bz[1]) / 2.0
        sx = (bx[1] - bx[0]) / 1000.0
        sy = (by[1] - by[0]) / 1000.0
        sz = (bz[1] - bz[0]) / 1000.0

        mk = Marker()
        mk.header.frame_id = frame_id
        mk.header.stamp = stamp
        mk.ns = "planning_bounds"
        mk.id = 0
        mk.type = Marker.CUBE
        mk.action = Marker.ADD
        mk.pose.position.x = cx_w / 1000.0
        mk.pose.position.y = cy_w / 1000.0
        mk.pose.position.z = cz_w / 1000.0
        mk.pose.orientation.w = 1.0
        mk.scale.x = sx
        mk.scale.y = sy
        mk.scale.z = sz
        mk.color = ColorRGBA(r=0.5, g=0.5, b=0.5, a=0.08)  # 极淡灰
        # 线框模式：RViz 不支持线框 CUBE，用半透明面代替
        marker_array.markers.append(mk)

    publisher.publish(marker_array)
    print(f"[RViz] Published {len(marker_array.markers)} markers to /visualization_marker")

# ==============================================================================
# 主接口
# ==============================================================================
def smooth_traj(
    start_world: Point3D,
    goal_world: Point3D,
    box_centers_world: Sequence[Point3D] = (),
    box_half_sizes: Sequence[Point3D] = (),
    pillar_centers_world: Sequence[Point3D] = (),
    pillar_radius: float = 0.0,
    pillar_half_height: float = 0.0,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    safety_margin: float = SAFETY_MARGIN,
    max_velocity: float = MAX_VELOCITY,
    max_acceleration: float = MAX_ACCELERATION,
    control_hz: float = CONTROL_FREQUENCY_HZ,
) -> List[TrajectorySample3D]:
    """
    从 start_world 到 goal_world 生成无碰撞、平滑的3D轨迹。

    Parameters
    ----------
    start_world, goal_world : (x, y, z) in world frame (mm)
    box_centers_world : list of (x, y, z) for box obstacles (world frame)
    box_half_sizes : list of (hx, hy, hz) half-sizes for each box
    pillar_centers_world : list of (x, y, z) for cylindrical pillars (world frame)
    pillar_radius : radius of pillars (mm)
    pillar_half_height : half-height of pillars (mm)
    robot_half_size : (rx, ry, rz) half-dimensions of robot0 (mm)
    ...

    Returns
    -------
    List[TrajectorySample3D] : time-parameterized trajectory in robot0 frame
    """
    # 1) 转换到 robot0 坐标系
    start_r0 = tuple(float(v) for v in world_to_robot0(start_world))
    goal_r0 = tuple(float(v) for v in world_to_robot0(goal_world))
    box_centers_r0 = [tuple(float(v) for v in world_to_robot0(c)) for c in box_centers_world]
    pillar_centers_r0 = [tuple(float(v) for v in world_to_robot0(c)) for c in pillar_centers_world]

    # 2) A* 搜索
    raw_path = astar_3d(
        start_r0, goal_r0,
        box_centers_r0, box_half_sizes,
        pillar_centers_r0, pillar_radius, pillar_half_height,
        robot_half_size, safety_margin,
    )

    # 3) Hermite 平滑
    smooth_points = None
    for factor in SMOOTHING_TANGENT_FACTORS:
        candidate = hermite_smooth_3d(raw_path, factor)
        if path_is_clear(candidate, box_centers_r0, box_half_sizes,
                         pillar_centers_r0, pillar_radius, pillar_half_height,
                         robot_half_size, safety_margin):
            smooth_points = candidate
            break
    if smooth_points is None:
        raise RuntimeError("No safe Hermite smoothing factor found")

    # 4) 速度规划 & 轨迹生成
    trajectory = generate_trajectory_3d(smooth_points, max_velocity, max_acceleration, control_hz)
    return trajectory

def _snap_waypoint_to_free(
    wp: Point3D,
    box_centers_r0: Sequence[Point3D],
    box_half_sizes: Sequence[Point3D],
    pillar_centers_r0: Sequence[Point3D],
    pillar_radius: float,
    pillar_half_height: float,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    safety_margin: float = SAFETY_MARGIN,
    step: float = 25.0,
) -> Point3D:
    """
    如果路点位于碰撞区域内，尝试保持 x,y 不变，在 z 方向搜索最近的无碰撞位置。
    若找不到，返回原路点（由后续 A* 抛出更明确的错误）。
    """
    if not point_in_collision(wp, box_centers_r0, box_half_sizes,
                              pillar_centers_r0, pillar_radius, pillar_half_height,
                              robot_half_size, safety_margin):
        return wp

    x, y, z = wp
    z_min, z_max = MAP_BOUNDS_ROBOT0['z']

    # 优先向上搜索（通常障碍物在下方）
    z_up = z + step
    while z_up <= z_max:
        p = (x, y, z_up)
        if not point_in_collision(p, box_centers_r0, box_half_sizes,
                                  pillar_centers_r0, pillar_radius, pillar_half_height,
                                  robot_half_size, safety_margin):
            return p
        z_up += step

    # 再向下搜索
    z_down = z - step
    while z_down >= z_min:
        p = (x, y, z_down)
        if not point_in_collision(p, box_centers_r0, box_half_sizes,
                                  pillar_centers_r0, pillar_radius, pillar_half_height,
                                  robot_half_size, safety_margin):
            return p
        z_down -= step

    # 未找到安全位置，返回原坐标，让后续报错信息更明确
    return wp

def _plan_single_segment(
    start_r0: Point3D,
    goal_r0: Point3D,
    box_centers_r0: Sequence[Point3D],
    box_half_sizes: Sequence[Point3D],
    pillar_centers_r0: Sequence[Point3D],
    pillar_radius: float,
    pillar_half_height: float,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    safety_margin: float = SAFETY_MARGIN,
) -> List[Point3D]:
    """
    对单段路径执行 A* + Hermite 平滑，返回空间路径点列表（robot0 坐标系）。
    """
    raw_path = astar_3d(
        start_r0, goal_r0,
        box_centers_r0, box_half_sizes,
        pillar_centers_r0, pillar_radius, pillar_half_height,
        robot_half_size, safety_margin,
    )
    smooth_points = None
    for factor in SMOOTHING_TANGENT_FACTORS:
        candidate = hermite_smooth_3d(raw_path, factor)
        if path_is_clear(candidate, box_centers_r0, box_half_sizes,
                         pillar_centers_r0, pillar_radius, pillar_half_height,
                         robot_half_size, safety_margin):
            smooth_points = candidate
            break
    if smooth_points is None:
        raise RuntimeError(
            f"No safe Hermite smoothing factor found for segment "
            f"{start_r0} -> {goal_r0}"
        )
    return list(smooth_points)

def smooth_traj_waypoint(
    start_world: Point3D,
    goal_world: Point3D,
    waypoint_list: Sequence[Point3D],
    box_centers_world: Sequence[Point3D] = (),
    box_half_sizes: Sequence[Point3D] = (),
    pillar_centers_world: Sequence[Point3D] = (),
    pillar_radius: float = 0.0,
    pillar_half_height: float = 0.0,
    robot_half_size: Point3D = (ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z),
    safety_margin: float = SAFETY_MARGIN,
    max_velocity: float = MAX_VELOCITY,
    max_acceleration: float = MAX_ACCELERATION,
    control_hz: float = CONTROL_FREQUENCY_HZ,
) -> List[TrajectorySample3D]:
    """
    从 start_world 经过 waypoint_list 中的中间点到达 goal_world，
    生成无碰撞、平滑的 3D 轨迹。
    ...
    """
    # 1) 坐标转换到 robot0 坐标系
    start_r0 = tuple(float(v) for v in world_to_robot0(start_world))
    goal_r0 = tuple(float(v) for v in world_to_robot0(goal_world))
    wps_r0 = [tuple(float(v) for v in world_to_robot0(wp)) for wp in waypoint_list]
    box_centers_r0 = [tuple(float(v) for v in world_to_robot0(c)) for c in box_centers_world]
    pillar_centers_r0 = [tuple(float(v) for v in world_to_robot0(c)) for c in pillar_centers_world]

    # 2) 路点碰撞修正：若路点在障碍物内，尝试在 z 方向找安全高度
    wps_r0_safe: List[Point3D] = []
    for wp in wps_r0:
        safe_wp = _snap_waypoint_to_free(
            wp, box_centers_r0, box_half_sizes,
            pillar_centers_r0, pillar_radius, pillar_half_height,
            robot_half_size, safety_margin,
        )
        if safe_wp != wp:
            # 转回世界坐标打印提示
            wp_world = robot0_to_world(wp)
            safe_world = robot0_to_world(safe_wp)
            print(
                f"[WARN] Waypoint {tuple(round(v,1) for v in wp_world)} 在碰撞区，"
                f"自动修正高度为 {tuple(round(v,1) for v in safe_world)}"
            )
        wps_r0_safe.append(safe_wp)
    wps_r0 = wps_r0_safe

    # 3) 构建完整路点序列
    all_waypoints = [start_r0] + wps_r0 + [goal_r0]

    # 4) 逐段规划空间路径并合并
    merged_points: List[Point3D] = []
    for i in range(len(all_waypoints) - 1):
        seg_start = all_waypoints[i]
        seg_goal = all_waypoints[i + 1]
        seg_points = _plan_single_segment(
            seg_start, seg_goal,
            box_centers_r0, box_half_sizes,
            pillar_centers_r0, pillar_radius, pillar_half_height,
            robot_half_size, safety_margin,
        )
        if i == 0:
            merged_points.extend(seg_points)
        else:
            merged_points.extend(seg_points[1:])

    # 5) 验证合并后的完整路径无碰撞
    if not path_is_clear(merged_points, box_centers_r0, box_half_sizes,
                         pillar_centers_r0, pillar_radius, pillar_half_height,
                         robot_half_size, safety_margin):
        raise RuntimeError("Merged path failed collision validation")

    # 6) 统一速度规划（中间点不强制减速）
    trajectory = generate_trajectory_3d(
        merged_points, max_velocity, max_acceleration, control_hz
    )
    return trajectory


def ctrl_tool_world(    
    start_world: Point3D,
    goal_world: Point3D,
    start_tool: DeviceType = DeviceType.ROBOT,
    goal_tool: DeviceType = DeviceType.ROBOT,
    waypoint_list: Sequence[Point3D] = (),
    waypoint_tool_list: Sequence[DeviceType] = (),
    **kwargs,
) -> List[TrajectorySample3D]: 
    robot_half_size = tuple([ROBOT_HALF_X, ROBOT_HALF_Y, ROBOT_HALF_Z])
    start_point_robot0 = change_robot02tool(start_world, start_tool)
    goal_point_robot0 = change_robot02tool(goal_world, goal_tool)
    print(f"Planning from {start_point_robot0} to {goal_point_robot0} (robot0 frame, mm)")
    waypoint_list_robot0 = []
    for wp, wp_tool in zip(waypoint_list, waypoint_tool_list):
        wp_robot0 = change_robot02tool(wp, wp_tool)
        waypoint_list_robot0.append(wp_robot0)
    traj = smooth_traj_waypoint(
        start_world=start_point_robot0,
        goal_world=goal_point_robot0,
        waypoint_list=waypoint_list_robot0,
        box_centers_world=DEFAULT_BOX_CENTERS_WORLD,
        box_half_sizes=DEFAULT_BOX_HALF_SIZES,
        pillar_centers_world=DEFAULT_PILLAR_CENTERS_WORLD,
        pillar_radius=DEFAULT_PILLAR_RADIUS,
        pillar_half_height=DEFAULT_PILLAR_HALF_HEIGHT,
        robot_half_size=robot_half_size,
        **kwargs,
    )
    return traj

def main():
    try:
        # ========== RViz 可视化碰撞场景 ==========
        rclpy.init()
        node = rclpy.create_node("collision_visualizer")
        
        # 创建 MarkerArray 发布者
        marker_pub = node.create_publisher(MarkerArray, "/visualization_marker", 10)
        
        # 等待 RViz 连接（可选）
        time.sleep(0.5)
        
        publish_collision_markers_rviz(
            publisher=marker_pub,
            box_centers_world=DEFAULT_BOX_CENTERS_WORLD,
            box_half_sizes=DEFAULT_BOX_HALF_SIZES,
            pillar_centers_world=DEFAULT_PILLAR_CENTERS_WORLD,
            pillar_radius=DEFAULT_PILLAR_RADIUS,
            pillar_half_height=DEFAULT_PILLAR_HALF_HEIGHT,
            frame_id="world",  # 确保你的 RViz 中有 world 坐标系
        )
        
        # 保持节点运行几秒，让 RViz 收到消息
        print("Markers published. Keeping node alive for 3 seconds...")
        time.sleep(300.0)
    except Exception as e:
        print(f"Planning failed: {e}")
        raise
if __name__ == "__main__":
    main()