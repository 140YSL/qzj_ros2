r"""2-D path planning and simulation for the gantry described in the example.

The planner treats the encoder coordinate as the center of an axis-aligned
430 mm x 300 mm rectangle.  The map bounds limit that reference point; they
are not treated as physical walls.  Pipes are expanded by the gantry shape
and a configurable safety margin before A* searches the map.

Run on Windows:
    E:\python\python.exe gantry_path_sim.py
    E:\python\python.exe gantry_path_sim.py --d-target 2 --no-gui

Modified: Added ROS2 publisher to /fixed_trajectory topic and world-to-robot0 coordinate transformation.
           Added post-D placement waypoints with multi-center support (release1/release2/gripper).
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import time
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# ========== ROS2 imports ==========
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Int32MultiArray, MultiArrayDimension, MultiArrayLayout

# ========== 坐标转换全局变量（从文件一迁移） ==========
# 注意：文件一中的单位是米(m)，文件二中的单位是毫米(mm)
# 需要进行单位统一。这里统一使用毫米(mm)，将文件一中的米转换为毫米
field0_p_robot0 = np.array([291.72, -20.0, 5.0])  # 机器人0在世界坐标系下的位置 (mm)
gripper_p_robot0 = np.array([-228.75, 2.25, 0.0])    # 爪子到机器人0的偏移 (mm)
release2_p_robot0 = np.array([68.0, 0.0, 0.0])      # 货仓2到机器人0的偏移 (mm)
release1_p_robot0 = np.array([-20.0, 0.0, 0.0])      # 货仓1到机器人0的偏移 (mm)

# 默认的servo_flag（5个值：guide_joint, gripper, classify_joint, release_joint1, release_joint2）
DEFAULT_SERVO_FLAG = np.array([0, 0, 0, 0, 0])

# ========== 中心点类型定义（新增） ==========
CENTER_GRIPPER = "gripper"
CENTER_RELEASE1 = "release1"
CENTER_RELEASE2 = "release2"

# 世界坐标系中轨迹的Z高度（龙门架工作平面高度）
Z_WORLD_HEIGHT = 200.0  # mm


# ========== 坐标转换函数（从文件一迁移，适配毫米单位） ==========
def world2robot0(p_world: np.ndarray, servo_flag: np.ndarray = DEFAULT_SERVO_FLAG, sleep_time: float = 0.0) -> np.ndarray:
    """将世界坐标系下的点转换为机器人0坐标系下的点（gripper中心）。"""
    return np.concatenate([p_world - field0_p_robot0 - gripper_p_robot0, servo_flag, np.array([sleep_time])])


def world2robot0_2d(point: Point, servo_flag: np.ndarray = DEFAULT_SERVO_FLAG, sleep_time: float = 0.0) -> np.ndarray:
    """将2D世界坐标(x, y)转换为机器人0坐标系下的点，z=0。

    Args:
        point: 2D世界坐标 (x_mm, y_mm)
        servo_flag: 5维伺服标志
        sleep_time: 等待时间

    Returns:
        9维数组 [x_robot, y_robot, z_robot, s1, s2, s3, s4, s5, sleep_time]
    """
    x, y = point
    p_world = np.array([x, y, Z_WORLD_HEIGHT])
    return world2robot0(p_world, servo_flag, sleep_time)


def get_center_type_for_sample(leg_name: str) -> str:
    """根据路点/leg名称判断中心点类型。

    R1: release1中心（黄豆）
    R2: release2中心（绿豆）
    R3: release2中心（白芸豆）
    其他: gripper中心
    """
    if "R1" in leg_name:
        return CENTER_RELEASE1
    elif "R2" in leg_name:
        return CENTER_RELEASE2
    elif "R3" in leg_name:
        return CENTER_RELEASE2
    return CENTER_GRIPPER


# ========== 轨迹边界约束（新增） ==========
TRAJ_BOUNDS = {
    'x': (-2000.0, 1600.0),   # mm
    'y': (-850.0, 890.0),   # mm
    'z': (-540.0, 0.0),     # mm
}

# ========== Z轴高度分析说明 ==========
"""
【Z轴高度分析】
本代码规划的轨迹是2D龙门架路径（XY平面运动），Z轴由机械安装决定：

- field0_p_robot0[2] = 143.0 mm  → 机器人0基座在世界坐标系中的Z高度
- gripper_p_robot0[2] = 0.0 mm   → 爪子相对于机器人0基座的Z偏移

因此：
- 世界坐标系中所有点的 z_world = Z_WORLD_HEIGHT = 150.0 mm（龙门架工作平面高度）
- 机器人0坐标系中所有点的 z_robot0 = 150.0 - 143.0 - 0.0 = 7.0 mm

结论：轨迹中Z轴为固定值 7.0 mm，位于边界 [-400, 160] 范围内。
"""


# All dimensions and coordinates are in millimetres.
X_MIN, X_MAX = -2000.0, 2000.0
Y_MIN, Y_MAX = -890.0, 890.0

PIPE_DIAMETER = 102.0
PIPE_RADIUS = PIPE_DIAMETER / 2.0
PIPE_CENTRES = ((-1000.0, 0.0), (1000.0, 0.0))

GANTRY_SIZE_X = 430.0
GANTRY_SIZE_Y = 300.0
GANTRY_HALF_X = GANTRY_SIZE_X / 2.0
GANTRY_HALF_Y = GANTRY_SIZE_Y / 2.0

SAFETY_MARGIN = 50.0
SMOOTHING_BUFFER = 25.0
PLANNING_MARGIN = SAFETY_MARGIN + SMOOTHING_BUFFER
GRID_RESOLUTION = 25.0
COLLISION_SAMPLE_STEP = 5.0
SMOOTHING_TANGENT_FACTORS = (0.55, 0.40, 0.25, 0.10, 0.0)

# ========== 修改：前置路点改为 S-A-E-B-E-C-M ==========
# 只有 A, B, C 是停车点；E 和 M 是平滑通过的中间点
FIXED_WAYPOINTS = (
    ("S", (0.0, 0.0)),
    ("A", (-1855.0, -500.0)),
    ("E", (-1450.0, 0.0)),
    ("B", (-1600.0, 0.0)),
    ("E", (-1450.0, 0.0)),
    ("C", (-1875.0, 500.0)),
    ("M", (0.0, 0.0)),
)

D_TARGETS = {
    "1": (1640, -875.0),
    "2": (1875, -400.0),
    "3": (1875, 0.0),
    "4": (1875.0, 400.0),
    "5": (1640.0, 875.0),
}

# Simulation limits only. Replace them with measured hardware limits before
# connecting this trajectory to the motor controller.
MAX_VELOCITY = 800.0       # mm/s
MAX_ACCELERATION = 300.0  # maximum resultant acceleration, mm/s^2
MAX_TANGENTIAL_ACCELERATION = 0.8 * MAX_ACCELERATION
MAX_NORMAL_ACCELERATION = 0.6 * MAX_ACCELERATION
PROCESS_DWELL_SECONDS = 1.0
DWELL_AT_WAYPOINTS = {"A", "B", "C"}
CONTROL_FREQUENCY_HZ = 80.0
TRAJECTORY_DT = 1.0 / CONTROL_FREQUENCY_HZ
GUI_FPS = 30.0
GUI_FRAME_SECONDS = 1.0 / GUI_FPS

Point = tuple[float, float]
TIMED_MOTION_TRAJECTORY_DIMS = 12
TIMED_MOTION_PROTOCOL_LABEL = "timed_motion_v1"


@dataclass(frozen=True)
class PlannedLeg:
    start_name: str
    end_name: str
    points: tuple[Point, ...]


@dataclass(frozen=True)
class TrajectorySample:
    time_s: float
    x_mm: float
    y_mm: float
    leg: str
    speed_mm_s: float
    acceleration_mm_s2: float
    vx_mm_s: float
    vy_mm_s: float
    ax_mm_s2: float
    ay_mm_s2: float


@dataclass(frozen=True)
class Scenario:
    target_key: str
    waypoints: tuple[tuple[str, Point], ...]
    legs: tuple[PlannedLeg, ...]
    trajectory: tuple[TrajectorySample, ...]
    route_length: float
    minimum_clearance: float


def waypoints_for_target(target_key: str) -> tuple[tuple[str, Point], ...]:
    """根据 D 点编号生成本次任务完整的 S-A-E-B-E-C-M-D 点序列。

    注意：D点固定为D1，D点后的放置路点在 build_scenario 中单独处理。
    """
    # D点固定为D1，忽略传入的target_key
    return FIXED_WAYPOINTS + (("D", (1000,-500)),)


def target_label(target_key: str) -> str:
    """把 D 点编号和坐标格式化为 GUI 与控制台使用的名称。"""
    x, y = D_TARGETS[target_key]
    return f"D{target_key} ({x:.0f}, {y:.0f})"


def point_in_bounds(point: Point) -> bool:
    """判断机构参考点是否位于 4000 x 2000 mm 的地图坐标范围内。"""
    x, y = point
    return X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX


def body_inside_map(point: Point) -> bool:
    """判断以 point 为中心时，整个 430 x 300 mm 机构是否都在地图内。"""
    x, y = point
    return (
        X_MIN + GANTRY_HALF_X <= x <= X_MAX - GANTRY_HALF_X
        and Y_MIN + GANTRY_HALF_Y <= y <= Y_MAX - GANTRY_HALF_Y
    )


def clearance_to_pipe(point: Point, pipe: Point) -> float:
    """计算机构矩形外边缘到指定圆管外壁的最短物理间隙。"""
    x, y = point
    ox, oy = pipe
    dx = max(abs(x - ox) - GANTRY_HALF_X, 0.0)
    dy = max(abs(y - oy) - GANTRY_HALF_Y, 0.0)
    return math.hypot(dx, dy) - PIPE_RADIUS


def point_in_collision(point: Point, margin: float = PLANNING_MARGIN) -> bool:
    """判断参考点是否越界，或机构与任一圆管的间隙小于 margin。"""
    if not point_in_bounds(point):
        return True
    return any(clearance_to_pipe(point, pipe) < margin for pipe in PIPE_CENTRES)


def distance(a: Point, b: Point) -> float:
    """返回二维点 a 和 b 之间的欧氏距离，单位为 mm。"""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def interpolate(a: Point, b: Point, ratio: float) -> Point:
    """按 ratio 在 a、b 之间做线性插值，0 对应 a，1 对应 b。"""
    return (a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio)


def segment_is_clear(a: Point, b: Point, margin: float = PLANNING_MARGIN) -> bool:
    """沿线段按固定间距采样，检查整段运动是否满足安全间隙。"""
    count = max(1, math.ceil(distance(a, b) / COLLISION_SAMPLE_STEP))
    return all(not point_in_collision(interpolate(a, b, i / count), margin) for i in range(count + 1))


def to_grid(point: Point) -> tuple[int, int]:
    """把毫米坐标转换为 A* 搜索使用的整数栅格索引。"""
    return (
        round((point[0] - X_MIN) / GRID_RESOLUTION),
        round((point[1] - Y_MIN) / GRID_RESOLUTION),
    )


def from_grid(index: tuple[int, int]) -> Point:
    """把 A* 栅格索引转换回以毫米表示的地图坐标。"""
    return (
        X_MIN + index[0] * GRID_RESOLUTION,
        Y_MIN + index[1] * GRID_RESOLUTION,
    )


GRID_WIDTH = round((X_MAX - X_MIN) / GRID_RESOLUTION) + 1
GRID_HEIGHT = round((Y_MAX - Y_MIN) / GRID_RESOLUTION) + 1


def grid_index_is_valid(index: tuple[int, int]) -> bool:
    """判断一个栅格索引是否位于搜索网格内部。"""
    return 0 <= index[0] < GRID_WIDTH and 0 <= index[1] < GRID_HEIGHT


def reconstruct_path(
    came_from: dict[tuple[int, int], tuple[int, int]],
    current: tuple[int, int],
) -> list[tuple[int, int]]:
    """从 A* 的父节点字典反向追溯，恢复起点到终点的栅格路径。"""
    result = [current]
    while current in came_from:
        current = came_from[current]
        result.append(current)
    result.reverse()
    return result


def simplify_path(points: Sequence[Point]) -> list[Point]:
    """在不碰撞的前提下删除多余栅格折点，使 A* 路径更接近直线。"""
    if len(points) <= 2:
        return list(points)

    result = [points[0]]
    anchor = 0
    while anchor < len(points) - 1:
        candidate = len(points) - 1
        while candidate > anchor + 1 and not segment_is_clear(points[anchor], points[candidate]):
            candidate -= 1
        result.append(points[candidate])
        anchor = candidate
    return result


def astar(start: Point, goal: Point) -> tuple[Point, ...]:
    """使用八邻域 A* 搜索 start 到 goal 的最短无碰撞折线路径。"""
    # 处理起点和终点相同的情况（用于D1处切换中心点）
    if start == goal:
        return (start,)

    if point_in_collision(start):
        raise ValueError(f"Start point {start} is in collision or outside the map")
    if point_in_collision(goal):
        raise ValueError(f"Goal point {goal} is in collision or outside the map")

    start_grid = to_grid(start)
    goal_grid = to_grid(goal)
    start_snap = from_grid(start_grid)
    goal_snap = from_grid(goal_grid)
    if point_in_collision(start_snap) or point_in_collision(goal_snap):
        raise ValueError("A waypoint snaps into an occupied grid cell; reduce GRID_RESOLUTION")

    moves = (
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    )
    open_heap: list[tuple[float, int, tuple[int, int]]] = []
    sequence = 0
    heapq.heappush(open_heap, (distance(start_snap, goal_snap), sequence, start_grid))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score = {start_grid: 0.0}
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal_grid:
            indices = reconstruct_path(came_from, current)
            points = [from_grid(index) for index in indices]
            # Preserve the exact requested coordinates, including D = 1895.
            points[0] = start
            points[-1] = goal
            result = simplify_path(points)
            if not all(segment_is_clear(a, b) for a, b in zip(result, result[1:])):
                raise RuntimeError("Internal error: simplified path failed collision validation")
            return tuple(result)

        closed.add(current)
        current_point = from_grid(current)
        for dx, dy in moves:
            neighbour = (current[0] + dx, current[1] + dy)
            if neighbour in closed or not grid_index_is_valid(neighbour):
                continue
            neighbour_point = from_grid(neighbour)
            if not segment_is_clear(current_point, neighbour_point):
                continue

            tentative = g_score[current] + distance(current_point, neighbour_point)
            if tentative >= g_score.get(neighbour, math.inf):
                continue
            came_from[neighbour] = current
            g_score[neighbour] = tentative
            sequence += 1
            score = tentative + distance(neighbour_point, goal_snap)
            heapq.heappush(open_heap, (score, sequence, neighbour))

    raise RuntimeError(f"No collision-free path found from {start} to {goal}")


def plan_route(waypoints: Sequence[tuple[str, Point]]) -> tuple[PlannedLeg, ...]:
    """对相邻强制点逐段运行 A*，得到尚未平滑的完整任务路径。"""
    legs = []
    for (start_name, start), (end_name, goal) in zip(waypoints, waypoints[1:]):
        legs.append(PlannedLeg(start_name, end_name, astar(start, goal)))
    return tuple(legs)


def merge_leg_points(legs: Sequence[PlannedLeg]) -> tuple[Point, ...]:
    """拼接多个路径段，并删除相邻路径段连接处重复的端点。"""
    points: list[Point] = []
    for leg in legs:
        points.extend(leg.points if not points else leg.points[1:])
    return tuple(points)


def smoothing_tangents(points: Sequence[Point], factor: float) -> list[Point]:
    """为 Hermite 曲线计算共享切向量，并让运动块首尾切向量为零。"""
    tangents: list[Point] = [(0.0, 0.0)]
    for previous, current, following in zip(points, points[1:], points[2:]):
        incoming_length = distance(previous, current)
        outgoing_length = distance(current, following)
        if incoming_length == 0.0 or outgoing_length == 0.0:
            tangents.append((0.0, 0.0))
            continue
        incoming = (
            (current[0] - previous[0]) / incoming_length,
            (current[1] - previous[1]) / incoming_length,
        )
        outgoing = (
            (following[0] - current[0]) / outgoing_length,
            (following[1] - current[1]) / outgoing_length,
        )
        direction = (incoming[0] + outgoing[0], incoming[1] + outgoing[1])
        direction_length = math.hypot(*direction)
        if direction_length < 1e-9:
            tangents.append((0.0, 0.0))
            continue
        magnitude = factor * min(incoming_length, outgoing_length)
        tangents.append(
            (
                direction[0] * magnitude / direction_length,
                direction[1] * magnitude / direction_length,
            )
        )
    tangents.append((0.0, 0.0))
    return tangents


def hermite_smooth(points: Sequence[Point], factor: float) -> tuple[Point, ...]:
    """用三次 Hermite 曲线穿过所有控制点，生成一阶连续的平滑路径。"""
    if len(points) < 2:
        return tuple(points)
    tangents = smoothing_tangents(points, factor)
    result: list[Point] = []
    for index, (start, end) in enumerate(zip(points, points[1:])):
        tangent_start = tangents[index]
        tangent_end = tangents[index + 1]
        sample_count = max(2, math.ceil(distance(start, end) / COLLISION_SAMPLE_STEP))
        first_sample = 0 if index == 0 else 1
        for sample in range(first_sample, sample_count + 1):
            u = sample / sample_count
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            result.append(
                (
                    h00 * start[0] + h10 * tangent_start[0] + h01 * end[0] + h11 * tangent_end[0],
                    h00 * start[1] + h10 * tangent_start[1] + h01 * end[1] + h11 * tangent_end[1],
                )
            )
    return tuple(result)


def path_is_clear(points: Sequence[Point], margin: float) -> bool:
    """检查一条由多段线组成的路径是否全部满足指定安全间隙。"""
    return all(segment_is_clear(a, b, margin) for a, b in zip(points, points[1:]))


def build_smooth_route(raw_legs: Sequence[PlannedLeg]) -> tuple[PlannedLeg, ...]:
    """按停车点划分运动块，并为每个运动块选择安全的平滑曲线。

    修改后路径: S-A-E-B-E-C-M-D
    停车点: A, B, C（在 DWELL_AT_WAYPOINTS 中）
    E 和 M 是平滑通过的中间点，不降到零速。

    运动块划分:
    - S->A: 单独成块，A 处停
    - A->E->B: E 平滑通过，B 处停
    - B->E->C: E 平滑通过，C 处停
    - C->M->D: M 平滑通过，D 处经过（不停，除非数字1在D1由后置路径处理）
    """
    leg_groups = ((0,), (1, 2), (3, 4), (5, 6))
    blocks = []
    for group in leg_groups:
        selected = [raw_legs[index] for index in group]
        control_points = merge_leg_points(selected)
        smooth_points = None
        for factor in SMOOTHING_TANGENT_FACTORS:
            candidate = hermite_smooth(control_points, factor)
            if path_is_clear(candidate, SAFETY_MARGIN):
                smooth_points = candidate
                break
        if smooth_points is None:
            raise RuntimeError(
                f"No safe smoothing factor found for {selected[0].start_name}->{selected[-1].end_name}"
            )
        blocks.append(
            PlannedLeg(selected[0].start_name, selected[-1].end_name, smooth_points)
        )
    return tuple(blocks)


# ========== 新增：D点后路点规划函数 ==========
def plan_post_d_route(start_point: Point, digit_positions: list[int]) -> tuple[PlannedLeg, ...]:
    """规划D点之后的路点路径。

    digit_positions: [数字1位置, 数字2位置, 数字3位置]，每个为1-5的整数

    路点顺序：数字1位置(R1,release1中心,黄豆) → 数字2位置(R2,release2中心,绿豆) → 数字3位置(R3,release2中心,白芸豆)

    如果数字1在D1，则R1->D1为零长度leg（用于在D1切换中心点并停留）。
    """
    legs = []
    current = start_point

    for i, pos in enumerate(digit_positions):
        target_name = f"D{pos}"
        target_coord = D_TARGETS[str(pos)]
        path = astar(current, target_coord)
        # leg名称包含R1/R2/R3，用于后续中心点类型判断
        leg_name = f"R{i+1}->{target_name}"
        legs.append(PlannedLeg(leg_name, target_name, path))
        current = target_coord

    return tuple(legs)


def build_post_d_smooth_route(raw_legs: Sequence[PlannedLeg]) -> tuple[PlannedLeg, ...]:
    """对D点后的路点进行平滑处理。每个路点作为一个独立的运动块。"""
    blocks = []
    for leg in raw_legs:
        control_points = leg.points
        smooth_points = None
        for factor in SMOOTHING_TANGENT_FACTORS:
            candidate = hermite_smooth(control_points, factor)
            if path_is_clear(candidate, SAFETY_MARGIN):
                smooth_points = candidate
                break
        if smooth_points is None:
            raise RuntimeError(
                f"No safe smoothing factor found for {leg.start_name}->{leg.end_name}"
            )
        blocks.append(
            PlannedLeg(leg.start_name, leg.end_name, smooth_points)
        )
    return tuple(blocks)


def generate_post_d_trajectory(legs: Sequence[PlannedLeg], start_time: float) -> list[TrajectorySample]:
    """生成D点后的时间轨迹，每个路点停留 PROCESS_DWELL_SECONDS。

    注意：零长度leg（如R1->D1当数字1在D1时）也会停留，确保D1处放黄豆。
    """
    result: list[TrajectorySample] = []
    current_time = start_time

    for leg in legs:
        samples = trajectory_for_leg(leg, current_time)
        if result and len(samples) > 1:
            samples = samples[1:]
        result.extend(samples)
        current_time = result[-1].time_s

        # 每个后置路点都停留（包括零长度leg，确保数字1在D1时能停留）
        if PROCESS_DWELL_SECONDS > 0.0:
            dwell_count = max(1, math.ceil(PROCESS_DWELL_SECONDS / TRAJECTORY_DT))
            end_x, end_y = leg.points[-1]
            for index in range(1, dwell_count + 1):
                dwell_time = min(index * TRAJECTORY_DT, PROCESS_DWELL_SECONDS)
                result.append(
                    TrajectorySample(
                        current_time + dwell_time,
                        end_x,
                        end_y,
                        f"Dwell at {leg.end_name}",
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    )
                )
            current_time = result[-1].time_s

    return result


def polyline_lengths(points: Sequence[Point]) -> tuple[list[float], float]:
    """计算每个路径点的累计弧长，并返回累计数组和路径总长度。"""
    cumulative = [0.0]
    for a, b in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + distance(a, b))
    return cumulative, cumulative[-1]


def point_at_distance(points: Sequence[Point], cumulative: Sequence[float], target: float) -> Point:
    """根据目标弧长 target 在线性路径采样点之间插值得到二维位置。"""
    if target <= 0.0:
        return points[0]
    if target >= cumulative[-1]:
        return points[-1]
    index = max(1, bisect_left(cumulative, target))
    segment_length = cumulative[index] - cumulative[index - 1]
    ratio = (target - cumulative[index - 1]) / segment_length
    return interpolate(points[index - 1], points[index], ratio)


def unit_tangent_at_distance(
    points: Sequence[Point],
    cumulative: Sequence[float],
    target: float,
    window: float = 10.0,
) -> Point:
    """用 target 前后两个位置估算该弧长处的单位切线方向。"""
    total_length = cumulative[-1]
    before = max(0.0, target - window / 2.0)
    after = min(total_length, target + window / 2.0)
    if after - before < 1e-9:
        return (0.0, 0.0)
    point_before = point_at_distance(points, cumulative, before)
    point_after = point_at_distance(points, cumulative, after)
    dx = point_after[0] - point_before[0]
    dy = point_after[1] - point_before[1]
    tangent_length = math.hypot(dx, dy)
    if tangent_length < 1e-9:
        return (0.0, 0.0)
    return (dx / tangent_length, dy / tangent_length)


def path_geometry_at_distance(
    points: Sequence[Point],
    cumulative: Sequence[float],
    target: float,
) -> tuple[Point, Point]:
    """返回指定弧长处的单位切线 T，以及曲率向量 dT/ds。"""
    tangent = unit_tangent_at_distance(points, cumulative, target)
    total_length = cumulative[-1]
    curvature_window = 10.0
    before = max(0.0, target - curvature_window / 2.0)
    after = min(total_length, target + curvature_window / 2.0)
    span = after - before
    if span < 1e-9:
        return tangent, (0.0, 0.0)
    tangent_before = unit_tangent_at_distance(points, cumulative, before)
    tangent_after = unit_tangent_at_distance(points, cumulative, after)
    curvature = (
        (tangent_after[0] - tangent_before[0]) / span,
        (tangent_after[1] - tangent_before[1]) / span,
    )
    # 理论上曲率向量垂直于切线；这里去掉数值微分产生的切向误差。
    tangential_component = curvature[0] * tangent[0] + curvature[1] * tangent[1]
    return (
        tangent,
        (
            curvature[0] - tangential_component * tangent[0],
            curvature[1] - tangential_component * tangent[1],
        ),
    )


def curvature_aware_velocity_profile(
    points: Sequence[Point],
    cumulative: Sequence[float],
) -> tuple[list[float], list[float], list[float]]:
    """根据曲率、加速距离和制动距离生成每个路径点的速度上限。

    返回值依次是各点速度、到达各点的时间，以及每段的切向加速度。
    前向扫描限制加速能力，反向扫描保证后续弯道和终点能够及时减速。
    """
    speed_limits = []
    for travelled in cumulative:
        _, curvature = path_geometry_at_distance(points, cumulative, travelled)
        curvature_magnitude = math.hypot(*curvature)
        curvature_speed = (
            math.sqrt(MAX_NORMAL_ACCELERATION / curvature_magnitude)
            if curvature_magnitude > 1e-12
            else MAX_VELOCITY
        )
        speed_limits.append(min(MAX_VELOCITY, curvature_speed))
    speed_limits[0] = 0.0
    speed_limits[-1] = 0.0

    speeds = [0.0] * len(points)
    for index in range(1, len(points)):
        segment_length = cumulative[index] - cumulative[index - 1]
        reachable = math.sqrt(
            speeds[index - 1] ** 2 + 2.0 * MAX_TANGENTIAL_ACCELERATION * segment_length
        )
        speeds[index] = min(speed_limits[index], reachable)

    speeds[-1] = 0.0
    for index in range(len(points) - 2, -1, -1):
        segment_length = cumulative[index + 1] - cumulative[index]
        reachable = math.sqrt(
            speeds[index + 1] ** 2 + 2.0 * MAX_TANGENTIAL_ACCELERATION * segment_length
        )
        speeds[index] = min(speeds[index], speed_limits[index], reachable)

    vertex_times = [0.0]
    segment_accelerations = []
    for index, segment_length in enumerate(
        cumulative[next_index] - cumulative[next_index - 1]
        for next_index in range(1, len(cumulative))
    ):
        start_speed = speeds[index]
        end_speed = speeds[index + 1]
        acceleration = (end_speed**2 - start_speed**2) / (2.0 * segment_length)
        duration = 2.0 * segment_length / (start_speed + end_speed)
        segment_accelerations.append(acceleration)
        vertex_times.append(vertex_times[-1] + duration)
    return speeds, vertex_times, segment_accelerations


def trajectory_for_leg(leg: PlannedLeg, start_time: float) -> list[TrajectorySample]:
    """把一个空间路径块转换为 500 Hz 的位置、分轴速度和加速度轨迹。"""
    cumulative, length = polyline_lengths(leg.points)
    leg_name = f"{leg.start_name}->{leg.end_name}"
    if length <= 0.0:
        return [TrajectorySample(start_time, *leg.points[-1], leg_name, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]

    speeds, vertex_times, segment_accelerations = curvature_aware_velocity_profile(
        leg.points, cumulative
    )
    total_time = vertex_times[-1]
    sample_count = max(1, math.ceil(total_time / TRAJECTORY_DT))
    samples = []
    for i in range(sample_count + 1):
        local_time = min(i * TRAJECTORY_DT, total_time)
        segment_index = min(
            max(0, bisect_left(vertex_times, local_time) - 1),
            len(segment_accelerations) - 1,
        )
        elapsed = local_time - vertex_times[segment_index]
        acceleration = segment_accelerations[segment_index]
        speed = speeds[segment_index] + acceleration * elapsed
        travelled = (
            cumulative[segment_index]
            + speeds[segment_index] * elapsed
            + 0.5 * acceleration * elapsed**2
        )
        travelled = min(max(travelled, 0.0), length)
        x, y = point_at_distance(leg.points, cumulative, travelled)
        tangent, curvature = path_geometry_at_distance(leg.points, cumulative, travelled)
        vx = speed * tangent[0]
        vy = speed * tangent[1]
        ax = acceleration * tangent[0] + speed**2 * curvature[0]
        ay = acceleration * tangent[1] + speed**2 * curvature[1]
        samples.append(
            TrajectorySample(
                start_time + local_time,
                x,
                y,
                leg_name,
                speed,
                acceleration,
                vx,
                vy,
                ax,
                ay,
            )
        )
    end_x, end_y = leg.points[-1]
    samples[-1] = TrajectorySample(
        start_time + total_time,
        end_x,
        end_y,
        leg_name,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    return samples


def generate_trajectory(legs: Sequence[PlannedLeg]) -> tuple[TrajectorySample, ...]:
    """连接所有运动块，并在 A、B、C 后插入指定时长的零速等待采样。"""
    result: list[TrajectorySample] = []
    current_time = 0.0
    for leg in legs:
        samples = trajectory_for_leg(leg, current_time)
        if result:
            samples = samples[1:]
        result.extend(samples)
        current_time = result[-1].time_s
        if leg.end_name in DWELL_AT_WAYPOINTS and PROCESS_DWELL_SECONDS > 0.0:
            dwell_count = max(1, math.ceil(PROCESS_DWELL_SECONDS / TRAJECTORY_DT))
            end_x, end_y = leg.points[-1]
            for index in range(1, dwell_count + 1):
                dwell_time = min(index * TRAJECTORY_DT, PROCESS_DWELL_SECONDS)
                result.append(
                    TrajectorySample(
                        current_time + dwell_time,
                        end_x,
                        end_y,
                        f"Dwell at {leg.end_name}",
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    )
                )
            current_time = result[-1].time_s
    return tuple(result)


def iter_dense_path(legs: Sequence[PlannedLeg]) -> Iterable[Point]:
    """沿整条路径按碰撞检测步长逐点生成高密度检查坐标。"""
    for leg in legs:
        for a, b in zip(leg.points, leg.points[1:]):
            count = max(1, math.ceil(distance(a, b) / COLLISION_SAMPLE_STEP))
            for i in range(count + 1):
                yield interpolate(a, b, i / count)


def validate_route(legs: Sequence[PlannedLeg]) -> tuple[float, float]:
    """复核整条路径无碰撞，并返回总路程和全程最小物理间隙。"""
    route_length = sum(polyline_lengths(leg.points)[1] for leg in legs)
    minimum_clearance = math.inf
    collision_points = []
    for point in iter_dense_path(legs):
        clearance = min(clearance_to_pipe(point, pipe) for pipe in PIPE_CENTRES)
        minimum_clearance = min(minimum_clearance, clearance)
        if clearance + 1e-9 < SAFETY_MARGIN:
            collision_points.append(point)
    if collision_points:
        raise RuntimeError(f"Route validation failed at {collision_points[0]}")
    return route_length, minimum_clearance


def build_scenario(target_key: str, digit_positions: list[int] = None) -> Scenario:
    """为一个 D 点完成 A*、平滑、碰撞验证和时间轨迹生成。

    注意：D点固定为D1，并在D点后加入三个放置路点。

    Args:
        target_key: 固定为"1"（D1）
        digit_positions: [数字1位置, 数字2位置, 数字3位置]，每个为1-5的整数
    """
    if digit_positions is None:
        digit_positions = [1, 2, 3]

    # 验证输入
    if len(digit_positions) != 3:
        raise ValueError(f"digit_positions 必须包含3个值，实际为{len(digit_positions)}")
    for pos in digit_positions:
        if not (1 <= pos <= 5):
            raise ValueError(f"位置必须在1-5之间，得到{pos}")

    # 前置路径到D1
    d_target = "1"
    waypoints = waypoints_for_target(d_target)
    raw_legs = plan_route(waypoints)
    smooth_legs = build_smooth_route(raw_legs)
    route_length, minimum_clearance = validate_route(smooth_legs)
    trajectory = generate_trajectory(smooth_legs)

    # 后置路径：从D1出发，依次去数字1/2/3位置
    d_final_point = smooth_legs[-1].points[-1]
    post_d_raw_legs = plan_post_d_route(d_final_point, digit_positions)
    post_d_smooth_legs = build_post_d_smooth_route(post_d_raw_legs)
    post_d_route_length, post_d_min_clearance = validate_route(post_d_smooth_legs)
    post_d_trajectory = generate_post_d_trajectory(post_d_smooth_legs, trajectory[-1].time_s)

    # 合并
    full_legs = tuple(list(smooth_legs) + list(post_d_smooth_legs))
    full_trajectory = tuple(list(trajectory) + post_d_trajectory)

    # waypoints包含后置路点
    post_waypoints = [(f"D{pos}", D_TARGETS[str(pos)]) for pos in digit_positions]
    full_waypoints = tuple(list(waypoints) + post_waypoints)

    return Scenario(
        target_key=d_target,
        waypoints=full_waypoints,
        legs=full_legs,
        trajectory=full_trajectory,
        route_length=route_length + post_d_route_length,
        minimum_clearance=min(minimum_clearance, post_d_min_clearance),
    )


def export_trajectory(path: Path, samples: Sequence[TrajectorySample]) -> None:
    """将位置、分轴速度/加速度和路径状态写入 UTF-8 CSV 文件。"""
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "time_s",
                "x_mm",
                "y_mm",
                "vx_mm_s",
                "vy_mm_s",
                "ax_mm_s2",
                "ay_mm_s2",
                "path_speed_mm_s",
                "path_acceleration_mm_s2",
                "leg",
            )
        )
        for sample in samples:
            writer.writerow(
                (
                    f"{sample.time_s:.4f}",
                    f"{sample.x_mm:.3f}",
                    f"{sample.y_mm:.3f}",
                    f"{sample.vx_mm_s:.3f}",
                    f"{sample.vy_mm_s:.3f}",
                    f"{sample.ax_mm_s2:.3f}",
                    f"{sample.ay_mm_s2:.3f}",
                    f"{sample.speed_mm_s:.3f}",
                    f"{sample.acceleration_mm_s2:.3f}",
                    sample.leg,
                )
            )


# ========== 新增：轨迹边界与角度检测（新增） ==========
def check_traj_bounds(traj_robot0: list[np.ndarray]) -> dict:
    """检测轨迹点是否在允许的xyz边界范围内。

    边界：x∈[-2000, 2000], y∈[-1000, 1000], z∈[-400, 160] (单位mm)

    Returns:
        检测结果字典，包含是否通过、各轴范围、越界点列表
    """
    result = {
        'passed': True,
        'x_range': (float('inf'), float('-inf')),
        'y_range': (float('inf'), float('-inf')),
        'z_range': (float('inf'), float('-inf')),
        'out_of_bounds': [],
        'total_points': len(traj_robot0),
    }

    for i, point in enumerate(traj_robot0):
        x, y, z = float(point[0]), float(point[1]), float(point[2])

        # 更新范围
        result['x_range'] = (min(result['x_range'][0], x), max(result['x_range'][1], x))
        result['y_range'] = (min(result['y_range'][0], y), max(result['y_range'][1], y))
        result['z_range'] = (min(result['z_range'][0], z), max(result['z_range'][1], z))

        # 检测越界
        violations = []
        if not (TRAJ_BOUNDS['x'][0] <= x <= TRAJ_BOUNDS['x'][1]):
            violations.append(f"x={x:.2f} out of [{TRAJ_BOUNDS['x'][0]}, {TRAJ_BOUNDS['x'][1]}]")
        if not (TRAJ_BOUNDS['y'][0] <= y <= TRAJ_BOUNDS['y'][1]):
            violations.append(f"y={y:.2f} out of [{TRAJ_BOUNDS['y'][0]}, {TRAJ_BOUNDS['y'][1]}]")
        if not (TRAJ_BOUNDS['z'][0] <= z <= TRAJ_BOUNDS['z'][1]):
            violations.append(f"z={z:.2f} out of [{TRAJ_BOUNDS['z'][0]}, {TRAJ_BOUNDS['z'][1]}]")

        if violations:
            result['passed'] = False
            result['out_of_bounds'].append({
                'index': i,
                'point': (x, y, z),
                'violations': violations,
            })

    return result


def check_traj_angles(traj_robot0: list[np.ndarray], max_angle_deg: float = 45.0) -> dict:
    """检测相邻轨迹点之间的角度突变。

    计算相邻点之间的方向向量夹角，检测是否存在大于阈值的角度突变。
    用于发现轨迹中的尖锐转折或不连续点。

    Args:
        traj_robot0: 机器人0坐标系下的轨迹点列表
        max_angle_deg: 最大允许角度（度），默认45°

    Returns:
        检测结果字典
    """
    result = {
        'passed': True,
        'max_angle_deg': 0.0,
        'angle_violations': [],
        'total_segments': max(0, len(traj_robot0) - 1),
    }

    if len(traj_robot0) < 3:
        return result

    max_angle_rad = math.radians(max_angle_deg)

    for i in range(len(traj_robot0) - 2):
        p0 = traj_robot0[i][:3].astype(float)
        p1 = traj_robot0[i + 1][:3].astype(float)
        p2 = traj_robot0[i + 2][:3].astype(float)

        # 计算两个方向向量
        v1 = p1 - p0
        v2 = p2 - p1

        # 跳过零长度段
        len_v1 = np.linalg.norm(v1)
        len_v2 = np.linalg.norm(v2)
        if len_v1 < 1e-9 or len_v2 < 1e-9:
            continue

        # 计算夹角
        cos_angle = np.dot(v1, v2) / (len_v1 * len_v2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = math.acos(cos_angle)
        angle_deg = math.degrees(angle_rad)

        result['max_angle_deg'] = max(result['max_angle_deg'], angle_deg)

        if angle_deg > max_angle_deg:
            result['passed'] = False
            result['angle_violations'].append({
                'index': i,
                'angle_deg': angle_deg,
                'p0': tuple(p0),
                'p1': tuple(p1),
                'p2': tuple(p2),
            })

    return result


def print_traj_validation(bounds_result: dict, angle_result: dict) -> None:
    """打印轨迹验证结果。"""
    print("\n" + "=" * 60)
    print("Trajectory Boundary and Angle Check Results")
    print("=" * 60)

    # Z轴高度分析
    print("\n[Z-Axis Height Analysis]")
    print(f"  This trajectory is a 2D gantry path (XY plane motion).")
    print(f"  Z-axis is determined by mechanical installation:")
    print(f"  field0_p_robot0[2] = {field0_p_robot0[2]:.2f} mm")
    print(f"  gripper_p_robot0[2] = {gripper_p_robot0[2]:.2f} mm")
    print(f"  robot0 Z = world Z - {field0_p_robot0[2] + gripper_p_robot0[2]:.2f} mm")
    z_fixed = Z_WORLD_HEIGHT - field0_p_robot0[2] - gripper_p_robot0[2]
    print(f"  All trajectory points Z = {z_fixed:.2f} mm (fixed value)")
    print(f"  Z boundary required: [{TRAJ_BOUNDS['z'][0]}, {TRAJ_BOUNDS['z'][1]}] mm")
    z_in_bounds = TRAJ_BOUNDS['z'][0] <= z_fixed <= TRAJ_BOUNDS['z'][1]
    print(f"  Z in bounds: {'PASS' if z_in_bounds else 'FAIL'}")

    # 边界检测
    print("\n[XYZ Boundary Check]")
    print(f"  Total points: {bounds_result['total_points']}")
    print(f"  X range: [{bounds_result['x_range'][0]:.2f}, {bounds_result['x_range'][1]:.2f}] mm")
    print(f"  Y range: [{bounds_result['y_range'][0]:.2f}, {bounds_result['y_range'][1]:.2f}] mm")
    print(f"  Z range: [{bounds_result['z_range'][0]:.2f}, {bounds_result['z_range'][1]:.2f}] mm")
    print(f"  Required: X{TRAJ_BOUNDS['x']}, Y{TRAJ_BOUNDS['y']}, Z{TRAJ_BOUNDS['z']}")

    if bounds_result['passed']:
        print(f"  Result: PASS - All points within bounds")
    else:
        print(f"  Result: FAIL - {len(bounds_result['out_of_bounds'])} out-of-bound points found")
        for v in bounds_result['out_of_bounds'][:5]:
            print(f"    Point[{v['index']}]: {v['point']}")
            for vio in v['violations']:
                print(f"      - {vio}")
        if len(bounds_result['out_of_bounds']) > 5:
            print(f"    ... and {len(bounds_result['out_of_bounds']) - 5} more")

    # 角度检测
    print("\n[Angle Mutation Check]")
    print(f"  Total segments: {angle_result['total_segments']}")
    print(f"  Max angle: {angle_result['max_angle_deg']:.2f} deg")
    print(f"  Threshold: 45.0 deg")

    if angle_result['passed']:
        print(f"  Result: PASS - No angle mutation exceeds threshold")
    else:
        print(f"  Result: FAIL - {len(angle_result['angle_violations'])} angle mutations found")
        for v in angle_result['angle_violations'][:5]:
            print(f"    Segment[{v['index']}]: {v['angle_deg']:.2f} deg")
            print(f"      p0={v['p0']}, p1={v['p1']}, p2={v['p2']}")
        if len(angle_result['angle_violations']) > 5:
            print(f"    ... and {len(angle_result['angle_violations']) - 5} more")

    print("\n" + "=" * 60)


# ========== 新增：三维可视化（新增） ==========
def visualize_trajectory_3d(samples: Sequence[TrajectorySample], target_key: str, save_path: Path | None = None) -> None:
    """在三维空间中可视化轨迹（世界坐标系和机器人坐标系）。

    Args:
        samples: 轨迹采样点列表
        target_key: D点编号，用于标题
        save_path: 可选，保存图片的路径
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    # 提取世界坐标
    x_world = [s.x_mm for s in samples]
    y_world = [s.y_mm for s in samples]
    z_world = [Z_WORLD_HEIGHT] * len(samples)  # 世界坐标系中z=Z_WORLD_HEIGHT
    t_world = [s.time_s for s in samples]

    # 转换为机器人坐标（根据路点中心点类型）
    x_robot = []
    y_robot = []
    z_robot = []
    for s in samples:
        center_type = get_center_type_for_sample(s.leg)
        if center_type == CENTER_RELEASE1:
            offset = release1_p_robot0
        elif center_type == CENTER_RELEASE2:
            offset = release2_p_robot0
        else:
            offset = gripper_p_robot0

        p_robot = (
            s.x_mm - field0_p_robot0[0] - offset[0],
            s.y_mm - field0_p_robot0[1] - offset[1],
        )
        x_robot.append(float(p_robot[0]))
        y_robot.append(float(p_robot[1]))
        z_robot.append(float(Z_WORLD_HEIGHT - field0_p_robot0[2] - offset[2]))

    fig = plt.figure(figsize=(18, 12))

    # ========== 子图1: 世界坐标系 3D轨迹 ==========
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    scatter = ax1.scatter(x_world, y_world, z_world, c=t_world, cmap='viridis', s=2)
    ax1.plot(x_world, y_world, z_world, 'b-', alpha=0.3, linewidth=0.5)
    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.set_title(f'World Frame 3D Trajectory (D{target_key})')
    ax1.set_xlim([-2000, 2000])
    ax1.set_ylim([-1000, 1000])
    ax1.set_zlim([-400, 160])
    plt.colorbar(scatter, ax=ax1, label='Time (s)')
    ax1.scatter([x_world[0]], [y_world[0]], [z_world[0]], c='green', s=100, marker='o', label='Start')
    ax1.scatter([x_world[-1]], [y_world[-1]], [z_world[-1]], c='red', s=100, marker='s', label='End')
    ax1.legend()

    # ========== 子图2: 机器人坐标系 3D轨迹 ==========
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    scatter2 = ax2.scatter(x_robot, y_robot, z_robot, c=t_world, cmap='plasma', s=2)
    ax2.plot(x_robot, y_robot, z_robot, 'r-', alpha=0.3, linewidth=0.5)
    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Y (mm)')
    ax2.set_zlabel('Z (mm)')
    ax2.set_title(f'Robot0 Frame 3D Trajectory (D{target_key})')
    ax2.set_xlim([-2000, 2000])
    ax2.set_ylim([-1000, 1000])
    ax2.set_zlim([-400, 160])
    plt.colorbar(scatter2, ax=ax2, label='Time (s)')
    ax2.scatter([x_robot[0]], [y_robot[0]], [z_robot[0]], c='green', s=100, marker='o', label='Start')
    ax2.scatter([x_robot[-1]], [y_robot[-1]], [z_robot[-1]], c='red', s=100, marker='s', label='End')
    ax2.legend()

    # ========== 子图3: 世界坐标系 XY平面 ==========
    ax3 = fig.add_subplot(2, 3, 3)
    scatter3 = ax3.scatter(x_world, y_world, c=t_world, cmap='viridis', s=2)
    ax3.plot(x_world, y_world, 'b-', alpha=0.3, linewidth=0.5)
    for pipe in PIPE_CENTRES:
        circle = plt.Circle(pipe, PIPE_RADIUS, color='red', fill=False, linewidth=2)
        ax3.add_patch(circle)
    ax3.set_xlabel('X (mm)')
    ax3.set_ylabel('Y (mm)')
    ax3.set_title(f'World Frame XY Plane (D{target_key})')
    ax3.set_xlim([-2000, 2000])
    ax3.set_ylim([-1000, 1000])
    ax3.set_aspect('equal')
    ax3.grid(True)
    plt.colorbar(scatter3, ax=ax3, label='Time (s)')

    # ========== 子图4: 机器人坐标系 XY平面 ==========
    ax4 = fig.add_subplot(2, 3, 4)
    scatter4 = ax4.scatter(x_robot, y_robot, c=t_world, cmap='plasma', s=2)
    ax4.plot(x_robot, y_robot, 'r-', alpha=0.3, linewidth=0.5)
    ax4.set_xlabel('X (mm)')
    ax4.set_ylabel('Y (mm)')
    ax4.set_title(f'Robot0 Frame XY Plane (D{target_key})')
    ax4.set_xlim([-2000, 2000])
    ax4.set_ylim([-1000, 1000])
    ax4.set_aspect('equal')
    ax4.grid(True)
    plt.colorbar(scatter4, ax=ax4, label='Time (s)')

    # ========== 子图5: Z轴高度随时间变化 ==========
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(t_world, z_world, 'b-', label='World Z', linewidth=1)
    ax5.plot(t_world, z_robot, 'r-', label='Robot0 Z', linewidth=1)
    ax5.axhline(y=TRAJ_BOUNDS['z'][0], color='k', linestyle='--', alpha=0.5, label='Z lower bound')
    ax5.axhline(y=TRAJ_BOUNDS['z'][1], color='k', linestyle='--', alpha=0.5, label='Z upper bound')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Z (mm)')
    ax5.set_title('Z Height vs Time')
    ax5.legend()
    ax5.grid(True)

    # ========== 子图6: 速度曲线 ==========
    ax6 = fig.add_subplot(2, 3, 6)
    speeds = [s.speed_mm_s for s in samples]
    ax6.plot(t_world, speeds, 'g-', linewidth=1)
    ax6.set_xlabel('Time (s)')
    ax6.set_ylabel('Speed (mm/s)')
    ax6.set_title('Trajectory Speed Profile')
    ax6.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"3D visualization saved to: {save_path}")

    plt.show()


# ========== 新增：ROS2轨迹发布功能 ==========
def publish_trajectory_to_ros(samples: Sequence[TrajectorySample], publisher, node_logger=None) -> list[np.ndarray]:
    """将轨迹转换为机器人0坐标系并发布到 /fixed_trajectory 话题。

    根据路点名称自动判断中心点类型：
    - R1: release1 中心（黄豆）
    - R2: release2 中心（绿豆）
    - R3: release2 中心（白芸豆）
    - 其他: gripper 中心

    每个轨迹点编码为 12 维 timed motion 协议：
    [x_robot, y_robot, z_robot, vx_robot, vy_robot, vz_robot, s1, s2, s3, s4, s5, dt_s]

    Returns:
        转换后的机器人0坐标系轨迹点列表，用于后续检测
    """
    traj_robot0 = []

    for i, sample in enumerate(samples):
        # 计算当前采样点到下一采样点的时间间隔。
        if i < len(samples) - 1:
            dt_s = samples[i + 1].time_s - sample.time_s
        else:
            dt_s = 0.0

        # 根据路点名称判断中心点类型
        center_type = get_center_type_for_sample(sample.leg)

        # 使用对应的坐标转换
        p_world = np.array([sample.x_mm, sample.y_mm, Z_WORLD_HEIGHT])

        if center_type == CENTER_RELEASE1:
            offset = release1_p_robot0
        elif center_type == CENTER_RELEASE2:
            offset = release2_p_robot0
        else:
            offset = gripper_p_robot0

        point_robot0 = np.concatenate([
            p_world - field0_p_robot0 - offset,
            DEFAULT_SERVO_FLAG,
            np.array([0.0]),
        ])
        point_robot0[2] = -point_robot0[2]  # 机器人坐标系中Z轴方向与世界坐标系相反

        timed_point_robot0 = np.concatenate([
            point_robot0[:3],
            np.array([sample.vx_mm_s, sample.vy_mm_s, 0.0]),
            DEFAULT_SERVO_FLAG.astype(float),
            np.array([dt_s]),
        ])
        traj_robot0.append(timed_point_robot0)

    # 构建 Float64MultiArray 消息
    msg = Float64MultiArray()
    msg.layout = MultiArrayLayout()
    msg.layout.dim = [
        MultiArrayDimension(
            label="points",
            size=len(traj_robot0),
            stride=len(traj_robot0) * TIMED_MOTION_TRAJECTORY_DIMS,
        ),
        MultiArrayDimension(
            label=TIMED_MOTION_PROTOCOL_LABEL,
            size=TIMED_MOTION_TRAJECTORY_DIMS,
            stride=TIMED_MOTION_TRAJECTORY_DIMS,
        ),
    ]
    msg.layout.data_offset = 0

    flat_data = []
    for point in traj_robot0:
        point = np.asarray(point).flatten()
        if len(point) != TIMED_MOTION_TRAJECTORY_DIMS:
            if len(point) < TIMED_MOTION_TRAJECTORY_DIMS:
                point = np.pad(
                    point,
                    (0, TIMED_MOTION_TRAJECTORY_DIMS - len(point)),
                    mode='constant',
                )
            else:
                point = point[:TIMED_MOTION_TRAJECTORY_DIMS]
        flat_data.extend([float(x) for x in point])
    msg.data = flat_data

    # 连续发布 10 次，确保订阅者收到
    if node_logger:
        node_logger.info(f"Publishing trajectory to /fixed_trajectory, {len(traj_robot0)} control points...")
    for i in range(10):
        publisher.publish(msg)
        if node_logger:
            node_logger.info(f"Published {i+1}/10")
        time.sleep(0.1)

    if node_logger:
        node_logger.info("Trajectory publication complete!")

    return traj_robot0


class GantrySimulation:
    """负责绘制地图、播放轨迹、切换 D 点以及导出当前轨迹。"""

    CANVAS_WIDTH = 1040
    CANVAS_HEIGHT = 560
    PADDING = 20
    FRAME_MS = round(GUI_FRAME_SECONDS * 1000)

    def __init__(self, scenarios: dict[str, Scenario], selected_key: str) -> None:
        """创建仿真窗口，并载入五种 D 点场景和初始选中场景。"""
        import tkinter as tk
        from tkinter import filedialog, ttk

        self.tk = tk
        self.filedialog = filedialog
        self.root = tk.Tk()
        self.root.title("Gantry path planning simulation (all dimensions in mm)")
        self.root.resizable(False, False)
        self.scenarios = scenarios
        self.scenario = scenarios[selected_key]
        self.legs = self.scenario.legs
        self.trajectory = self.scenario.trajectory
        self.trajectory_times = [sample.time_s for sample in self.trajectory]
        self.index = 0
        self.play_time = 0.0
        self.running = False
        self.speed = tk.DoubleVar(value=1.0)
        self.target_labels = {target_label(key): key for key in D_TARGETS}
        self.target = tk.StringVar(value=target_label(selected_key))

        self.canvas = tk.Canvas(
            self.root,
            width=self.CANVAS_WIDTH,
            height=self.CANVAS_HEIGHT,
            background="#f7f8fa",
            highlightthickness=0,
        )
        self.canvas.pack()

        controls = ttk.Frame(self.root, padding=(10, 8))
        controls.pack(fill="x")
        self.start_button = ttk.Button(controls, text="Start", command=self.toggle)
        self.start_button.pack(side="left")
        ttk.Button(controls, text="Reset", command=self.reset).pack(side="left", padx=(8, 0))
        ttk.Button(controls, text="Export CSV", command=self.export_dialog).pack(side="left", padx=(8, 0))
        ttk.Label(controls, text="Target:").pack(side="left", padx=(16, 4))
        target_box = ttk.Combobox(
            controls,
            textvariable=self.target,
            values=tuple(self.target_labels),
            width=18,
            state="readonly",
        )
        target_box.pack(side="left")
        target_box.bind("<<ComboboxSelected>>", self.change_target)
        ttk.Label(controls, text="Speed:").pack(side="left", padx=(12, 4))
        ttk.Combobox(
            controls,
            textvariable=self.speed,
            values=(0.5, 1.0, 2.0, 5.0, 10.0),
            width=5,
            state="readonly",
        ).pack(side="left")
        self.status = ttk.Label(controls, text=f"Ready: {target_label(selected_key)}")
        self.status.pack(side="right")

        self.draw_static_scene()
        first = self.trajectory[0]
        self.robot_id = self.draw_robot((first.x_mm, first.y_mm))
        self.root.bind("<space>", lambda _event: self.toggle())

    @property
    def scale(self) -> float:
        """计算毫米坐标到画布像素坐标的等比例缩放系数。"""
        return min(
            (self.CANVAS_WIDTH - 2 * self.PADDING) / (X_MAX - X_MIN),
            (self.CANVAS_HEIGHT - 2 * self.PADDING) / (Y_MAX - Y_MIN),
        )

    def screen(self, point: Point) -> Point:
        """把 Y 轴向上的地图坐标转换为 Y 轴向下的 Tkinter 画布坐标。"""
        x, y = point
        return (
            self.PADDING + (x - X_MIN) * self.scale,
            self.CANVAS_HEIGHT - self.PADDING - (y - Y_MIN) * self.scale,
        )

    def rounded_forbidden_polygon(self, centre: Point) -> list[float]:
        """生成圆管经机构尺寸和安全距离膨胀后的圆角禁入区多边形。"""
        result = []
        radius = PIPE_RADIUS + SAFETY_MARGIN
        ox, oy = centre
        for cx, cy, start_angle in (
            (GANTRY_HALF_X, GANTRY_HALF_Y, 0),
            (-GANTRY_HALF_X, GANTRY_HALF_Y, 90),
            (-GANTRY_HALF_X, -GANTRY_HALF_Y, 180),
            (GANTRY_HALF_X, -GANTRY_HALF_Y, 270),
        ):
            for angle in range(start_angle, start_angle + 91, 10):
                radians = math.radians(angle)
                point = (ox + cx + radius * math.cos(radians), oy + cy + radius * math.sin(radians))
                result.extend(self.screen(point))
        return result

    def draw_static_scene(self) -> None:
        """绘制地图边界、坐标网格、圆管、禁入区、路径和任务点。"""
        left, top = self.screen((X_MIN, Y_MAX))
        right, bottom = self.screen((X_MAX, Y_MIN))
        self.canvas.create_rectangle(left, top, right, bottom, outline="#454b54", width=2)

        for x in range(-1500, 2000, 500):
            sx, _ = self.screen((float(x), 0.0))
            self.canvas.create_line(sx, top, sx, bottom, fill="#dde1e6")
        for y in range(-500, 1000, 500):
            _, sy = self.screen((0.0, float(y)))
            self.canvas.create_line(left, sy, right, sy, fill="#dde1e6")
        x0, y0 = self.screen((0.0, 0.0))
        self.canvas.create_line(left, y0, right, y0, fill="#9098a3", width=2)
        self.canvas.create_line(x0, top, x0, bottom, fill="#9098a3", width=2)

        for pipe in PIPE_CENTRES:
            self.canvas.create_polygon(
                self.rounded_forbidden_polygon(pipe),
                fill="#f7c8c5",
                outline="#c4433b",
                stipple="gray25",
            )
            px, py = self.screen(pipe)
            radius = PIPE_RADIUS * self.scale
            self.canvas.create_oval(
                px - radius,
                py - radius,
                px + radius,
                py + radius,
                fill="#b52d27",
                outline="#7f1d1d",
                width=2,
            )
            self.canvas.create_text(px, py - 18, text=f"Pipe\n({pipe[0]:.0f}, {pipe[1]:.0f})", fill="#7f1d1d")

        colours = ("#1976d2", "#00897b", "#6d4c41", "#8e24aa", "#ef6c00", "#3949ab", "#d32f2f", "#388e3c", "#f57c00")
        for leg, colour in zip(self.legs, colours):
            coords = []
            for point in leg.points:
                coords.extend(self.screen(point))
            self.canvas.create_line(*coords, fill=colour, width=3)

        combined_names: dict[Point, list[str]] = {}
        for name, point in self.scenario.waypoints:
            combined_names.setdefault(point, []).append(name)
        for point, names in combined_names.items():
            x, y = self.screen(point)
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#111827", outline="")
            self.canvas.create_text(x + 8, y - 10, text="/".join(names), anchor="w", fill="#111827", font=("Segoe UI", 10, "bold"))

        self.canvas.create_text(
            left + 8,
            top + 8,
            text=(
                f"Gantry: {GANTRY_SIZE_X:.0f} x {GANTRY_SIZE_Y:.0f} | "
                f"Safety: {SAFETY_MARGIN:.0f} | vmax: {MAX_VELOCITY:.0f} mm/s | "
                f"A/B/C dwell: {PROCESS_DWELL_SECONDS:.1f} s"
            ),
            anchor="nw",
            fill="#374151",
        )

    def robot_bbox(self, point: Point) -> tuple[float, float, float, float]:
        """计算机构矩形位于 point 时在画布中的外接框坐标。"""
        cx, cy = self.screen(point)
        half_x = GANTRY_HALF_X * self.scale
        half_y = GANTRY_HALF_Y * self.scale
        return (cx - half_x, cy - half_y, cx + half_x, cy + half_y)

    def draw_robot(self, point: Point) -> int:
        """在画布上创建表示龙门架机构外形的半透明矩形。"""
        return self.canvas.create_rectangle(
            *self.robot_bbox(point),
            fill="#85b8ef",
            outline="#0b5394",
            width=2,
            stipple="gray25",
        )

    def toggle(self) -> None:
        """在播放与暂停状态之间切换，并同步更新按钮文字。"""
        self.running = not self.running
        self.start_button.configure(text="Pause" if self.running else "Start")
        if self.running:
            self.animate()

    def reset(self) -> None:
        """停止播放，将时间和机构位置恢复到当前场景起点。"""
        self.running = False
        self.index = 0
        self.play_time = 0.0
        self.start_button.configure(text="Start")
        sample = self.trajectory[0]
        self.canvas.coords(self.robot_id, *self.robot_bbox((sample.x_mm, sample.y_mm)))
        self.status.configure(text=f"Ready: {target_label(self.scenario.target_key)}")

    def change_target(self, _event: object | None = None) -> None:
        """响应 D 点下拉框变化，加载对应的预计算轨迹并重绘画布。"""
        target_key = self.target_labels[self.target.get()]
        self.running = False
        self.start_button.configure(text="Start")
        self.scenario = self.scenarios[target_key]
        self.legs = self.scenario.legs
        self.trajectory = self.scenario.trajectory
        self.trajectory_times = [sample.time_s for sample in self.trajectory]
        self.index = 0
        self.play_time = 0.0
        self.canvas.delete("all")
        self.draw_static_scene()
        first = self.trajectory[0]
        self.robot_id = self.draw_robot((first.x_mm, first.y_mm))
        self.status.configure(
            text=(
                f"{target_label(target_key)} | {self.scenario.route_length:.0f} mm | "
                f"{self.trajectory[-1].time_s:.2f} s | gap {self.scenario.minimum_clearance:.1f} mm"
            )
        )

    def animate(self) -> None:
        """按 GUI 帧率推进仿真时间，并显示当前分轴速度与安全间隙。"""
        if not self.running:
            return
        self.play_time = min(
            self.play_time + GUI_FRAME_SECONDS * float(self.speed.get()),
            self.trajectory[-1].time_s,
        )
        self.index = min(
            bisect_left(self.trajectory_times, self.play_time),
            len(self.trajectory) - 1,
        )
        sample = self.trajectory[self.index]
        self.canvas.coords(self.robot_id, *self.robot_bbox((sample.x_mm, sample.y_mm)))
        self.canvas.tag_raise(self.robot_id)
        clearance = min(clearance_to_pipe((sample.x_mm, sample.y_mm), pipe) for pipe in PIPE_CENTRES)
        self.status.configure(
            text=(
                f"t={sample.time_s:5.2f}s {sample.leg} "
                f"vx={sample.vx_mm_s:6.1f} vy={sample.vy_mm_s:6.1f} gap={clearance:5.1f}"
            )
        )
        if self.index >= len(self.trajectory) - 1:
            self.running = False
            self.start_button.configure(text="Start")
            self.status.configure(text=self.status.cget("text") + "  Finished")
            return
        self.root.after(self.FRAME_MS, self.animate)

    def export_dialog(self) -> None:
        """弹出保存对话框，将当前所选 D 点的轨迹导出为 CSV。"""
        name = self.filedialog.asksaveasfilename(
            title="Export trajectory",
            defaultextension=".csv",
            initialfile=f"gantry_trajectory_D{self.scenario.target_key}.csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
        )
        if name:
            export_trajectory(Path(name), self.trajectory)
            self.status.configure(text=f"Exported: {name}")

    def run(self) -> None:
        """进入 Tkinter 消息循环，让窗口持续响应用户操作。"""
        self.root.mainloop()


def print_report(scenario: Scenario, digit_positions: list[int] = None) -> None:
    """在控制台打印所选场景的约束、路程、间隙和运动参数。"""
    if digit_positions is None:
        digit_positions = [1, 2, 3]

    waypoint_map = dict(scenario.waypoints)
    b_to_e_dx = waypoint_map["E"][0] - waypoint_map["B"][0]
    b_to_e_direction = "+X" if b_to_e_dx >= 0.0 else "-X"
    print(f"Selected target:         D1 (fixed)")
    print(f"Digit positions:         数字1=D{digit_positions[0]}, 数字2=D{digit_positions[1]}, 数字3=D{digit_positions[2]}")
    print("Planning constraints:")
    print(f"  B -> E: {abs(b_to_e_dx):.0f} mm along {b_to_e_direction} before travelling to C")
    print("  C -> M -> D: M=(0, 0) forces travel between both pipes")
    print(f"  Process stops: A, B and C, each with a {PROCESS_DWELL_SECONDS:.1f} s dwell")
    print("  E is a zero-speed direction change; M is a smooth pass-through point")

    main_legs = [leg for leg in scenario.legs if not leg.start_name.startswith("R")]
    post_d_legs = [leg for leg in scenario.legs if leg.start_name.startswith("R")]

    print("\nSmoothed motion blocks (main path):")
    for leg in main_legs:
        _, length = polyline_lengths(leg.points)
        print(f"  {leg.start_name}->{leg.end_name}: {length:8.1f} mm | {len(leg.points)} curve samples")

    if post_d_legs:
        print("\nPost-D placement waypoints:")
        center_labels = {CENTER_RELEASE1: "Release1(黄豆)", CENTER_RELEASE2: "Release2(绿豆/白芸豆)", CENTER_GRIPPER: "Gripper"}
        for i, leg in enumerate(post_d_legs):
            center = get_center_type_for_sample(leg.start_name)
            print(f"  R{i+1}: {leg.end_name}, center={center_labels[center]}")
        print("\nSmoothed motion blocks (post-D):")
        for leg in post_d_legs:
            _, length = polyline_lengths(leg.points)
            print(f"  {leg.start_name}->{leg.end_name}: {length:8.1f} mm | {len(leg.points)} curve samples")

    print(f"\nTotal path length:       {scenario.route_length:.1f} mm")
    print(f"Minimum physical gap:    {scenario.minimum_clearance:.1f} mm")
    print(f"Required safety margin:  {SAFETY_MARGIN:.1f} mm")
    print(
        f"Motion limits:           v={MAX_VELOCITY:.0f} mm/s, "
        f"resultant a={MAX_ACCELERATION:.0f} mm/s^2"
    )
    print(
        f"Acceleration allocation: tangent={MAX_TANGENTIAL_ACCELERATION:.0f}, "
        f"normal={MAX_NORMAL_ACCELERATION:.0f} mm/s^2"
    )
    print(f"Trajectory output rate:  {CONTROL_FREQUENCY_HZ:.0f} Hz with per-axis v/a references")
    print("Collision validation:    PASS")

    outside = [(name, point) for name, point in scenario.waypoints if not body_inside_map(point)]
    if outside:
        names = ", ".join(name for name, _ in outside)
        print(
            f"\nBoundary warning: the full gantry body extends beyond the 4000 x 2000 map at {names}.\n"
            "This simulation treats the map as the allowed range of the encoder reference point.\n"
            "If the map edge is a physical wall, these waypoints are not reachable with this body size."
        )


def parse_args() -> argparse.Namespace:
    """解析 D 点编号、无界面模式、CSV 导出路径和ROS2发布等命令行参数。"""
    parser = argparse.ArgumentParser(description="Plan and simulate the specified gantry route")
    parser.add_argument(
        "--digit-positions", nargs=3, type=int, default=[1, 2, 3],
        metavar=("POS1", "POS2", "POS3"),
        help="3个数字位置，分别对应数字1/2/3的放置位置（1-5），如 --digit-positions 1 3 5"
    )
    parser.add_argument(
        "--d-target",
        choices=tuple(D_TARGETS),
        default="1",
        help=(
            "1=(1895,0), 2=(1665,-895), 3=(1665,895), "
            "4=(1895,400), 5=(1895,-400); default: 1"
        ),
    )
    parser.add_argument("--no-gui", action="store_true", help="validate without opening the animation window")
    parser.add_argument("--export", type=Path, help="export the time-parameterised trajectory to CSV")
    parser.add_argument("--ros-publish", action="store_true", help="publish trajectory to /fixed_trajectory topic via ROS2")
    parser.add_argument("--ros-daemon", action="store_true", help="keep ROS2 node spinning after publishing (for service-based re-trigger)")
    parser.add_argument("--visualize", action="store_true", help="show 3D trajectory visualization")
    parser.add_argument("--save-viz", type=Path, help="save 3D visualization to file")
    parser.add_argument("--check-bounds", action="store_true", help="perform xyz boundary and angle check")
    return parser.parse_args()


def main() -> None:
    """程序入口：构建场景、打印报告，并按参数导出 CSV、启动 GUI 或发布 ROS2 话题。"""
    args = parse_args()

    # 验证 digit-positions
    for pos in args.digit_positions:
        if not (1 <= pos <= 5):
            raise ValueError(f"--digit-positions 中的位置必须在1-5之间，得到 {pos}")

    # D点固定为D1
    args.d_target = "1"
    scenario = build_scenario(args.d_target, list(args.digit_positions))
    print_report(scenario, list(args.digit_positions))
    print(f"Total trajectory duration: {scenario.trajectory[-1].time_s:.2f} s")

    if args.export:
        export_trajectory(args.export, scenario.trajectory)
        print(f"Trajectory exported:     {args.export.resolve()}")

    # ========== 新增：三维可视化 ==========
    if args.visualize or args.save_viz:
        visualize_trajectory_3d(scenario.trajectory, args.d_target, args.save_viz)

    # ========== 新增：ROS2发布功能 ==========
    traj_robot0 = None
    if args.ros_publish or args.ros_daemon:
        rclpy.init()
        node = rclpy.create_node('gantry_traj_publisher')
        publisher = node.create_publisher(Float64MultiArray, '/fixed_trajectory', 10)

        # 等待订阅者连接
        node.get_logger().info("Waiting for /fixed_trajectory subscribers...")
        timeout = 5.0
        start_wait = time.time()
        while publisher.get_subscription_count() == 0 and (time.time() - start_wait) < timeout:
            time.sleep(0.1)

        if publisher.get_subscription_count() > 0:
            node.get_logger().info(f"Detected {publisher.get_subscription_count()} subscriber(s)")
        else:
            node.get_logger().warn("No subscribers detected, publishing anyway...")

        # 发布轨迹并获取机器人坐标系轨迹
        traj_robot0 = publish_trajectory_to_ros(scenario.trajectory, publisher, node.get_logger())

        if args.ros_daemon:
            # 保持节点运行，可以通过服务重新触发
            node.get_logger().info("ROS2 node running, press Ctrl+C to exit...")
            try:
                rclpy.spin(node)
            except KeyboardInterrupt:
                pass

        node.destroy_node()
        rclpy.shutdown()

    # ========== 新增：边界与角度检测 ==========
    if args.check_bounds:
        # 如果没有通过ROS发布，需要手动转换坐标
        if traj_robot0 is None:
            traj_robot0 = []
            for i, sample in enumerate(scenario.trajectory):
                if i < len(scenario.trajectory) - 1:
                    sleep_time = scenario.trajectory[i + 1].time_s - sample.time_s
                else:
                    sleep_time = 0.0

                center_type = get_center_type_for_sample(sample.leg)
                if center_type == CENTER_RELEASE1:
                    offset = release1_p_robot0
                elif center_type == CENTER_RELEASE2:
                    offset = release2_p_robot0
                else:
                    offset = gripper_p_robot0

                p_world = np.array([sample.x_mm, sample.y_mm, Z_WORLD_HEIGHT])
                point_robot0 = np.concatenate([
                    p_world - field0_p_robot0 - offset,
                    DEFAULT_SERVO_FLAG,
                    np.array([sleep_time]),
                ])
                traj_robot0.append(point_robot0)

        bounds_result = check_traj_bounds(traj_robot0)
        angle_result = check_traj_angles(traj_robot0)
        print_traj_validation(bounds_result, angle_result)

    if not args.no_gui:
        scenarios = {
            key: build_scenario(key, list(args.digit_positions))
            for key in D_TARGETS
        }
        GantrySimulation(scenarios, args.d_target).run()


if __name__ == "__main__":
    main()
