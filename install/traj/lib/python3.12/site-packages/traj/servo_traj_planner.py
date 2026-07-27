#!/usr/bin/env python3
"""
servo_traj_planner.py
将离散舵机动作规划嵌入到密集 3D 轨迹中。

整体思路（两条 list 按段拼接的最短合并）：
- 位置 list：输入的密集轨迹，按 z 阈值拆成「z >= 阈值」与「z < 阈值」
  交替的多段（每元素一个 dt）；
- 舵机 list：由初始状态 + 中间 waypoint + 冷却时间表构建的多段序列，
  每个过渡段的最小长度 = DWEEL 对应 time / (1/hz) = dwell * hz 个样本。

碰撞规则（引导板 = servo bit 第 3 位，索引 GUIDE_PLATE_IDX）：
1. z < z_threshold 时，引导板不允许为 1，也不允许处于 1->0 过渡段；
2. 等价地：引导板为 1 或处于 1->0 过渡段时，z 不允许降到 z_threshold 以下。

合并规则：
- 若引导板 0->1 跳变时刻对应点 z 在阈值以下：舵机 list 向后等待，
  直到某个 z > 阈值的位置点才允许跳变（位置 list 继续推进）；
- 若推进位置 list 时遇到 z < 阈值，而引导板为 1 或处于 1->0 过渡段：
  位置 list 在最后一个 z >= 阈值的点静止等待（位置冻结、速度为 0），
  舵机 list 继续推进，直到引导板归 0 且过渡段结束后位置 list 才继续；
- 若上述两种冲突都不出现，两条 list 简单叠加：延长较短的一条
  （位置 list 短则末尾静止保持，舵机 list 短则保持最终状态）到同长度，
  即得最小时间序列。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

# ==============================================================================
# 常量
# ==============================================================================
SERVO_DWEEL_TIMES_UP = np.array([0.9, 1.0, 1.0, 2.0, 2.0])
SERVO_DWEEL_TIMES_DOWN = np.array([2.0, 1.0, 1.0, 2.0, 2.0])
CONTROL_HZ = 40.0
DT = 1.0 / CONTROL_HZ

GUIDE_PLATE_IDX = 2
DEFAULT_Z_THRESHOLD = 525.0  # mm，引导板碰撞规则的高度阈值

_EPS = 1e-9


# ==============================================================================
# 数据结构
# ==============================================================================
@dataclass(frozen=True)
class TrajectorySample3D:
    """
    兼容 smooth_traj.py 的 TrajectorySample3D，增加 servo_bits 字段。
    在 timed motion 模式下由 fixed_trajectory_axis_bridge 直接消费。
    """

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
    servo_bits: Tuple[int, ...] = (0, 0, 0, 0, 0)


# ==============================================================================
# 内部工具函数
# ==============================================================================
def _compute_dwell_time(current: np.ndarray, target: np.ndarray) -> float:
    """计算从 current 变化到 target 所需的最小等待时间（秒）。"""
    dwells = []
    for i in range(5):
        if current[i] == 0 and target[i] == 1:
            dwells.append(SERVO_DWEEL_TIMES_UP[i])
        elif current[i] == 1 and target[i] == 0:
            dwells.append(SERVO_DWEEL_TIMES_DOWN[i])
    return max(dwells) if dwells else 0.0


def _build_servo_timeline(
    servo_start_state: np.ndarray,
    servo_waypoint_list: np.ndarray,
) -> List[Tuple[float, np.ndarray]]:
    """
    根据冷却时间表和初始/中间状态构建舵机 list（多段序列）。

    Returns
    -------
    List[Tuple[float, np.ndarray]]
        每个元素为 (dwell_before, target_state)：切换到 target_state 之前
        必须满足的最小驻留时间（即上一个过渡段的最小长度 = dwell * hz 个
        样本），以及切换后的 5 路舵机状态。无变化的 waypoint 被跳过，
        因此得到的是长度最小的舵机序列。
    """
    timeline: List[Tuple[float, np.ndarray]] = []
    current = np.array(servo_start_state, dtype=int).clip(0, 1)
    for wp in servo_waypoint_list:
        target = np.array(wp, dtype=int).clip(0, 1)
        if np.array_equal(current, target):
            continue
        dwell = _compute_dwell_time(current, target)
        timeline.append((dwell, target))
        current = target
    return timeline


def _split_segments_by_z(
    samples: Sequence[TrajectorySample3D],
    z_threshold: float,
) -> List[Tuple[bool, int, int]]:
    """
    按 z 阈值把位置 list 拆成高/低交替的多段。

    Returns
    -------
    List[Tuple[bool, int, int]]
        每段为 (is_high, start_idx, end_idx)（闭区间）：
        is_high=True 表示该段所有点 z >= z_threshold。
    """
    segments: List[Tuple[bool, int, int]] = []
    if not samples:
        return segments

    cur_high = samples[0].z_mm >= z_threshold
    start = 0
    for i in range(1, len(samples)):
        high = samples[i].z_mm >= z_threshold
        if high != cur_high:
            segments.append((cur_high, start, i - 1))
            cur_high, start = high, i
    segments.append((cur_high, start, len(samples) - 1))
    return segments


def _restamp_sample(
    s: TrajectorySample3D,
    t: float,
    servo_state: Tuple[int, ...],
) -> TrajectorySample3D:
    """保留原位置/速度/加速度，重写时间戳与 servo_bits。"""
    return TrajectorySample3D(
        time_s=t,
        x_mm=s.x_mm,
        y_mm=s.y_mm,
        z_mm=s.z_mm,
        speed_mm_s=s.speed_mm_s,
        acceleration_mm_s2=s.acceleration_mm_s2,
        vx_mm_s=s.vx_mm_s,
        vy_mm_s=s.vy_mm_s,
        vz_mm_s=s.vz_mm_s,
        ax_mm_s2=s.ax_mm_s2,
        ay_mm_s2=s.ay_mm_s2,
        az_mm_s2=s.az_mm_s2,
        servo_bits=servo_state,
    )


def _frozen_sample(
    base: TrajectorySample3D,
    t: float,
    servo_state: Tuple[int, ...],
) -> TrajectorySample3D:
    """以 base 的点位生成静止等待样本（速度/加速度为 0，时间戳为 t）。"""
    return TrajectorySample3D(
        time_s=t,
        x_mm=base.x_mm,
        y_mm=base.y_mm,
        z_mm=base.z_mm,
        speed_mm_s=0.0,
        acceleration_mm_s2=0.0,
        vx_mm_s=0.0,
        vy_mm_s=0.0,
        vz_mm_s=0.0,
        ax_mm_s2=0.0,
        ay_mm_s2=0.0,
        az_mm_s2=0.0,
        servo_bits=servo_state,
    )


# ==============================================================================
# 主接口
# ==============================================================================
def servo_traj_planner(
    traj_in: Sequence[TrajectorySample3D],
    servo_start_state: np.ndarray,
    servo_waypoint_list: np.ndarray,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    ensure_final_dwell: bool = True,
    verbose: bool = False,
) -> List[TrajectorySample3D]:
    """
    将舵机动作嵌入到密集轨迹中，返回带 servo_bits 的最小时间序列。

    规划目标：位置 list（按 z 阈值拆成高/低多段）与舵机 list（由冷却
    时间表 + 初始/中间状态构建的多段序列）在满足碰撞规则下拼接为最短的
    单一序列：
    - 引导板 0->1 跳变只允许发生在 z > z_threshold 的位置点，否则舵机
      list 向后等待；
    - z < z_threshold 的段内不允许引导板为 1 或处于 1->0 过渡段，否则
      位置 list 在最后一个 z >= 阈值的点冻结等待，直到引导板归 0 且
      过渡段结束；
    - 无冲突时两条 list 简单叠加，较短的一条（位置末尾静止保持 / 舵机
      保持最终状态）延长到同长度。

    Parameters
    ----------
    traj_in : Sequence[TrajectorySample3D]
        输入轨迹（通常为 40Hz，时间戳与 servo_bits 会被重写）。
    servo_start_state : np.ndarray, shape (5,)
        轨迹起点处 5 路舵机的初始状态（0/1）。
    servo_waypoint_list : np.ndarray, shape (n, 5)
        舵机目标状态序列，依次执行。
    z_threshold : float
        引导板碰撞规则的高度阈值（mm）。z < 该值时引导板必须为 0 且
        不处于 1->0 过渡段；引导板 0->1 跳变必须发生在 z > 该值的点。
    ensure_final_dwell : bool
        若为 True，最后一次舵机动作执行完后，若位置 list 已结束则延长
        末尾静止点，保证最后一次过渡段完整。
    verbose : bool
        打印 z 分段信息与关键事件，便于调试。

    Returns
    -------
    List[TrajectorySample3D]
        嵌入舵机状态后的新轨迹，可直接转为 Float64MultiArray 发给
        fixed_trajectory_axis_bridge。
    """
    if len(traj_in) == 0:
        return []

    pos = list(traj_in)
    n_pos = len(pos)
    dt = pos[1].time_s - pos[0].time_s if n_pos > 1 else DT

    start = np.array(servo_start_state, dtype=int).clip(0, 1)
    current = start.copy()
    pending: List[Tuple[float, np.ndarray]] = _build_servo_timeline(
        start, servo_waypoint_list
    )

    # 按 z 阈值拆分位置 list（高/低交替多段）
    segments = _split_segments_by_z(pos, z_threshold)
    if verbose:
        seg_desc = [
            f"{'HIGH' if h else 'low '}[{a}:{b}] z∈[{pos[a].z_mm:.0f},{pos[b].z_mm:.0f}]"
            for h, a, b in segments
        ]
        print(f"[servo_traj_planner] z 分段（阈值 {z_threshold}mm）: " + " | ".join(seg_desc))
        print(
            f"[servo_traj_planner] 舵机 list: "
            + " -> ".join(
                f"(dwell={d:.2f}s, {tg.tolist()})" for d, tg in pending
            )
        )

    out: List[TrajectorySample3D] = []
    pi = 0                          # 位置 list 指针
    t = pos[0].time_s               # 输出序列时钟
    since_change = float("inf")     # 距上次舵机状态切换的时间（首个事件立即可用）
    last_dwell = 0.0                # 最后一次切换的过渡段时长
    close_trans_left = 0.0          # 引导板 1->0 过渡段剩余时间
    last_safe_idx = -1              # 位置 list 中最近一个 z >= 阈值的点

    # 迭代上界（防御性）：位置点数 + 全部驻留时间对应的步数 + 裕量
    total_dwell = sum(d for d, _ in pending) + 2.0
    max_steps = n_pos + int(total_dwell / dt) + int(10.0 / dt) + 100

    for _step in range(max_steps):
        p = pos[pi] if pi < n_pos else None
        z_now = p.z_mm if p is not None else pos[-1].z_mm

        # ---- 冲突判定：z 低于阈值且引导板为 1 / 处于 1->0 过渡段 ----
        plate_open_or_closing = (
            current[GUIDE_PLATE_IDX] == 1 or close_trans_left > _EPS
        )
        need_freeze = (z_now < z_threshold) and plate_open_or_closing

        if need_freeze:
            if last_safe_idx < 0:
                raise RuntimeError(
                    "[servo_traj_planner] 轨迹起点 z 已低于阈值，但引导板初始为 1 "
                    "或处于关闭过渡段，空间约束不可满足。"
                )
            # 若后续事件序列无法让引导板归 0，补一个紧急关闭事件
            if current[GUIDE_PLATE_IDX] == 1 and not any(
                tg[GUIDE_PLATE_IDX] == 0 for _, tg in pending
            ):
                tgt = current.copy()
                tgt[GUIDE_PLATE_IDX] = 0
                pending.insert(
                    0, (float(SERVO_DWEEL_TIMES_DOWN[GUIDE_PLATE_IDX]), tgt)
                )
                if verbose:
                    print("[servo_traj_planner] 补充紧急关闭事件以保证引导板归 0")

        # ---- 尝试应用下一个舵机事件（过渡段长度满足时）----
        if pending:
            dwell, target = pending[0]
            if since_change >= dwell - _EPS:
                is_open_jump = (
                    current[GUIDE_PLATE_IDX] == 0 and target[GUIDE_PLATE_IDX] == 1
                )
                if is_open_jump and not (z_now > z_threshold):
                    # 引导板 0->1 跳变必须发生在 z > 阈值的点：舵机 list 等待，
                    # 位置 list 继续推进寻找 z > 阈值的点
                    if pi >= n_pos:
                        raise RuntimeError(
                            f"[servo_traj_planner] 引导板需要打开，但轨迹末端 "
                            f"z={pos[-1].z_mm:.2f}mm 不超过阈值 {z_threshold:.2f}mm，"
                            f"延长末尾也无法满足空间约束，请调整轨迹。"
                        )
                else:
                    if (
                        current[GUIDE_PLATE_IDX] == 1
                        and target[GUIDE_PLATE_IDX] == 0
                    ):
                        close_trans_left = float(
                            SERVO_DWEEL_TIMES_DOWN[GUIDE_PLATE_IDX]
                        )
                    current = target
                    pending.pop(0)
                    since_change = 0.0
                    last_dwell = dwell
                    if verbose:
                        print(
                            f"[servo_traj_planner] t={t:.3f}s 舵机切换 -> "
                            f"{current.tolist()} (z={z_now:.1f}mm)"
                        )

        # ---- 生成输出样本：冻结 / 推进位置 / 末尾延长 ----
        if need_freeze:
            # 位置 list 在最后一个 z >= 阈值的点静止等待，舵机 list 继续推进
            out.append(_frozen_sample(pos[last_safe_idx], t, tuple(current)))
        elif pi < n_pos:
            s = pos[pi]
            out.append(_restamp_sample(s, t, tuple(current)))
            if s.z_mm >= z_threshold:
                last_safe_idx = pi
            pi += 1
        else:
            # 简单叠加：位置 list 较短，末尾静止保持，等舵机 list 完成
            out.append(_frozen_sample(pos[-1], t, tuple(current)))

        # ---- 推进时钟 ----
        t += dt
        if math.isfinite(since_change):
            since_change += dt
        if close_trans_left > 0.0:
            close_trans_left = max(0.0, close_trans_left - dt)

        # ---- 终止：位置消费完、舵机事件清空、关闭过渡段结束、末次驻留满足 ----
        if pi >= n_pos and not pending and close_trans_left <= _EPS:
            if not ensure_final_dwell or since_change >= last_dwell - _EPS:
                break
    else:
        raise RuntimeError(
            "[servo_traj_planner] 合并迭代超过上限，请检查舵机 waypoint 序列。"
        )

    if verbose:
        print(
            f"[servo_traj_planner] 合并完成：输入 {n_pos} 点 -> 输出 {len(out)} 点 "
            f"({len(out) * dt:.2f}s)"
        )
    return out


# ==============================================================================
# 辅助：转换为 ROS2 Float64MultiArray（timed motion 格式）
# ==============================================================================
def trajectory_to_timed_motion_array(
    trajectory: Sequence[TrajectorySample3D],
) -> Tuple[List[float], int, int]:
    """
    将 TrajectorySample3D 列表展平为 timed motion 协议所需的 data 列表。

    Returns
    -------
    data : List[float]
        展平后的数据，每点 12 维：
        [x, y, z, vx, vy, vz, s1, s2, s3, s4, s5, dt]
    n_points : int
    n_dims : int (=12)
    """
    data: List[float] = []
    n_dims = 12

    for i, s in enumerate(trajectory):
        # dt 取相邻点时间差；最后一点用剩余时间或默认值
        if i < len(trajectory) - 1:
            dt = trajectory[i + 1].time_s - s.time_s
        else:
            dt = DT

        servo = list(s.servo_bits) + [0] * (5 - len(s.servo_bits))
        data.extend(
            [
                s.x_mm,
                s.y_mm,
                s.z_mm,
                s.vx_mm_s,
                s.vy_mm_s,
                s.vz_mm_s,
                float(servo[0]),
                float(servo[1]),
                float(servo[2]),
                float(servo[3]),
                float(servo[4]),
                dt,
            ]
        )

    return data, len(trajectory), n_dims
