#!/usr/bin/env python3
"""
roi_editor_v4.py
混合模式 ROI 编辑器 —— 支持 2点矩形 和 3点平行四边形 切换
用法: python3 roi_editor_v4.py <图像路径> [现有配置文件路径]

操作:
  鼠标左键: 根据当前模式点击 2点(矩形) 或 3点(平行四边形，顺时针)
  M: 切换 2点/3点 模式
  N: 下一个 ROI
  P: 上一个 ROI
  R: 重置当前 ROI
  S: 保存配置
  Q: 退出
"""
import sys
import json
import os
import cv2
import numpy as np


COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255),
    (0, 255, 255), (255, 0, 255),
]
ROI_NAMES = ["1", "2", "3", "4", "5"]


def load_config(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rois = data.get("rois", [])
    if len(rois) < 5:
        return None
    return rois


def save_config(path, rois):
    data = {
        "name": "Digit",
        "camera_index": 1,
        "format": "quad",
        "rois": rois
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n配置已保存: {path}")


def points_to_rect(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    left, right = min(x1, x2), max(x1, x2)
    top, bottom = min(y1, y2), max(y1, y2)
    if right - left < 4: right = left + 4
    if bottom - top < 4: bottom = top + 4
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def order_quad(points):
    """将 4 个点排序为顺时针顺序，从左上角开始"""
    if len(points) != 4:
        return None
    pts = np.array(points, dtype=np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    tl = np.argmin(ordered.sum(axis=1))
    ordered = np.roll(ordered, -tl, axis=0)
    return [[int(x), int(y)] for x, y in ordered]


def points_to_parallelogram(p1, p2, p3):
    """
    由顺时针三点 p1, p2, p3 计算平行四边形第四点 p4。
    向量关系: p4 = p1 + p3 - p2 （对角线互相平分，AB = DC）
    返回经过 order_quad 排序后的四边形顶点列表。
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4 = x1 + x3 - x2
    y4 = y1 + y3 - y2
    raw = [[int(x1), int(y1)], [int(x2), int(y2)],
           [int(x3), int(y3)], [int(x4), int(y4)]]
    return order_quad(raw)


def draw_ui(img, rois, current_idx, current_points, mode_3point, saved_path=None):
    vis = img.copy()
    h, w = vis.shape[:2]

    for i, roi in enumerate(rois):
        if roi is None:
            continue
        color = COLORS[i % len(COLORS)]
        pts = np.array(roi, dtype=np.int32)
        cv2.polylines(vis, [pts], True, color, 2)
        overlay = vis.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.15, vis, 0.85, 0, vis)
        for j, (x, y) in enumerate(roi):
            cv2.circle(vis, (x, y), 4, (255, 255, 255), -1)
            cv2.circle(vis, (x, y), 2, color, -1)
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        label = ROI_NAMES[i]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(vis, (cx - tw//2 - 4, cy - th//2 - 4),
                      (cx + tw//2 + 4, cy + th//2 + 4), (0, 0, 0), -1)
        cv2.putText(vis, label, (cx - tw//2, cy + th//2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # 绘制当前点击的点
    if current_points:
        target_count = 3 if mode_3point else 2
        for j, (x, y) in enumerate(current_points):
            cv2.circle(vis, (x, y), 6, (0, 255, 255), -1)
            cv2.putText(vis, str(j+1), (x+8, y-8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if len(current_points) < target_count:
            p_last = current_points[-1]
            cv2.line(vis, (p_last[0], 0), (p_last[0], h), (0, 255, 255), 1)
            cv2.line(vis, (0, p_last[1]), (w, p_last[1]), (0, 255, 255), 1)

    # 状态栏
    bar_h = 50
    cv2.rectangle(vis, (0, h - bar_h), (w, h), (30, 30, 30), -1)
    done = sum(1 for r in rois if r is not None)
    mode_str = "3点平行四边形" if mode_3point else "2点矩形"
    status = f"ROI {ROI_NAMES[current_idx]} | 模式: {mode_str} | 已完成: {done}/5"
    if saved_path:
        status += f" | 已保存: {saved_path}"
    cv2.putText(vis, status, (10, h - 28),
               cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    hints = "M:切换模式  N:下一个  P:上一个  R:重置  S:保存  Q:退出"
    cv2.putText(vis, hints, (10, h - 8),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    return vis


def main():
    if len(sys.argv) < 2:
        print("用法: python3 roi_editor_v4.py <图像路径> [现有配置文件路径]")
        sys.exit(1)

    img_path = sys.argv[1]
    config_path = sys.argv[2] if len(sys.argv) > 2 else "digit_roi_config.json"

    img = cv2.imread(img_path)
    if img is None:
        print(f"无法读取图像: {img_path}")
        sys.exit(1)

    existing = load_config(config_path if len(sys.argv) > 2 else None)
    rois = existing if existing else [None] * 5

    current_idx = 0
    current_points = []
    mode_3point = False  # 默认 2点矩形
    saved_notice = None

    cv2.namedWindow("ROI Editor v4", cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        nonlocal current_points, rois, current_idx
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if rois[current_idx] is not None:
            print(f"  ROI {ROI_NAMES[current_idx]} 已完成，按 R 重置")
            return

        current_points.append((x, y))
        target = 3 if mode_3point else 2
        print(f"  点 {len(current_points)}/{target}: ({x}, {y})")

        if len(current_points) == target:
            if mode_3point:
                ordered = points_to_parallelogram(
                    current_points[0], current_points[1], current_points[2])
                if ordered:
                    rois[current_idx] = ordered
                    print(f"  ROI {ROI_NAMES[current_idx]} 平行四边形完成!")
                    print(f"    顶点: {ordered}")
                else:
                    print("  点序无效，重新点击")
            else:
                rois[current_idx] = points_to_rect(current_points[0], current_points[1])
                print(f"  ROI {ROI_NAMES[current_idx]} 矩形完成!")
            current_points = []
            # 自动跳到下一个未完成的 ROI
            for i in range(current_idx + 1, 5):
                if rois[i] is None:
                    current_idx = i
                    break

    cv2.setMouseCallback("ROI Editor v4", on_mouse)

    print("\n===== ROI 混合模式编辑器 v4 =====")
    print(f"图像: {img_path} ({img.shape[1]}x{img.shape[0]})")
    print("默认 2点矩形模式，按 M 切换到 3点平行四边形模式")
    print("3点模式: 顺时针点击三个相邻顶点，第四点自动计算")
    print("================================\n")

    while True:
        vis = draw_ui(img, rois, current_idx, current_points, mode_3point, saved_notice)
        cv2.imshow("ROI Editor v4", vis)
        key = cv2.waitKey(50) & 0xFF

        if key == ord('m') or key == ord('M'):
            mode_3point = not mode_3point
            current_points = []
            print(f"切换到 {'3点平行四边形' if mode_3point else '2点矩形'} 模式")

        elif key == ord('n') or key == ord('N'):
            current_idx = (current_idx + 1) % 5
            current_points = []
            print(f"切换到 ROI {ROI_NAMES[current_idx]}")

        elif key == ord('p') or key == ord('P'):
            current_idx = (current_idx - 1) % 5
            current_points = []
            print(f"切换到 ROI {ROI_NAMES[current_idx]}")

        elif key == ord('r') or key == ord('R'):
            rois[current_idx] = None
            current_points = []
            print(f"重置 ROI {ROI_NAMES[current_idx]}")

        elif key == ord('s') or key == ord('S'):
            valid = [r for r in rois if r is not None]
            if len(valid) < 5:
                print(f"警告: 只有 {len(valid)}/5，按 Y 确认保存")
                if (cv2.waitKey(0) & 0xFF) not in (ord('y'), ord('Y')):
                    continue
            save_config(config_path, rois)
            saved_notice = config_path

        elif key == ord('q') or key == ord('Q'):
            break

    cv2.destroyAllWindows()
    print("退出")


if __name__ == "__main__":
    main()