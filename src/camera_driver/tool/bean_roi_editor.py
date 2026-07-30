#!/usr/bin/env python3
"""
bean_roi_editor.py
人工标定 3 个矩形 ROI 的编辑器。
参考 roi_editor_v3.py 设计，仅支持 2 点矩形模式。

用法:
    python3 bean_roi_editor.py <图像路径> [输出json路径]

操作:
    鼠标左键: 点击 2 个点确定一个矩形 ROI（对角线）
    N: 下一个 ROI
    P: 上一个 ROI
    R: 重置当前 ROI
    S: 保存配置到 JSON
    Q: 退出

保存格式:
    {
      "name": "BeanROI",
      "format": "quad",
      "rois": [
        [[x1,y1], [x2,y2], [x3,y3], [x4,y4]],  // ROI A
        [[x1,y1], [x2,y2], [x3,y3], [x4,y4]],  // ROI B
        [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]   // ROI C
      ]
    }
"""

import sys
import json
import os
import cv2
import numpy as np


COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255)]
ROI_NAMES = ["A", "B", "C"]  # 3 个豆子 ROI


def points_to_rect(p1, p2):
    """将两个对角点转换为四边形坐标（顺时针: 左上, 右上, 右下, 左下）"""
    x1, y1 = p1
    x2, y2 = p2
    left, right = min(x1, x2), max(x1, x2)
    top, bottom = min(y1, y2), max(y1, y2)
    # 保证最小尺寸
    if right - left < 4:
        right = left + 4
    if bottom - top < 4:
        bottom = top + 4
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def save_config(path, rois):
    """保存 ROI 为 JSON，与 bean_recognizer.py 兼容"""
    data = {
        "name": "BeanROI",
        "format": "quad",
        "rois": rois
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n配置已保存: {path}")
    print(f"  共 {sum(1 for r in rois if r is not None)}/3 个 ROI")


def draw_ui(img, rois, current_idx, current_points, saved_path=None):
    """绘制 UI 界面"""
    vis = img.copy()
    h, w = vis.shape[:2]

    # 绘制已完成的 ROI
    for i, roi in enumerate(rois):
        if roi is None:
            continue
        color = COLORS[i % len(COLORS)]
        pts = np.array(roi, dtype=np.int32)
        cv2.polylines(vis, [pts], True, color, 2)
        # 半透明填充
        overlay = vis.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.15, vis, 0.85, 0, vis)
        # 角点
        for j, (x, y) in enumerate(roi):
            cv2.circle(vis, (x, y), 4, (255, 255, 255), -1)
            cv2.circle(vis, (x, y), 2, color, -1)
        # 中心标签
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
        for j, (x, y) in enumerate(current_points):
            cv2.circle(vis, (x, y), 6, (0, 255, 255), -1)
            cv2.putText(vis, str(j+1), (x+8, y-8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        # 绘制十字辅助线
        if len(current_points) < 2:
            p_last = current_points[-1]
            cv2.line(vis, (p_last[0], 0), (p_last[0], h), (0, 255, 255), 1)
            cv2.line(vis, (0, p_last[1]), (w, p_last[1]), (0, 255, 255), 1)
        # 实时预览矩形
        if len(current_points) == 2:
            preview = points_to_rect(current_points[0], current_points[1])
            ppts = np.array(preview, dtype=np.int32)
            cv2.polylines(vis, [ppts], True, (0, 255, 255), 1)

    # 状态栏
    bar_h = 50
    cv2.rectangle(vis, (0, h - bar_h), (w, h), (30, 30, 30), -1)
    done = sum(1 for r in rois if r is not None)
    status = f"当前: ROI {ROI_NAMES[current_idx]} | 2点矩形模式 | 已完成: {done}/3"
    if saved_path:
        status += f" | 已保存: {os.path.basename(saved_path)}"
    cv2.putText(vis, status, (10, h - 28),
               cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    hints = "左键:点2点框矩形  N:下一个  P:上一个  R:重置  S:保存  Q:退出"
    cv2.putText(vis, hints, (10, h - 8),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    return vis


def main():
    if len(sys.argv) < 2:
        print("用法: python3 bean_roi_editor.py <图像路径> [输出json路径]")
        print("示例: python3 bean_roi_editor.py beans.jpg bean_rois.json")
        sys.exit(1)

    img_path = sys.argv[1]
    config_path = sys.argv[2] if len(sys.argv) > 2 else "bean_rois.json"

    img = cv2.imread(img_path)
    if img is None:
        print(f"无法读取图像: {img_path}")
        sys.exit(1)

    # 尝试加载已有配置
    rois = [None] * 3
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            existing = data.get("rois", [])
            for i in range(min(3, len(existing))):
                rois[i] = existing[i]
            print(f"已加载现有配置: {config_path}")
        except Exception as e:
            print(f"加载配置失败: {e}")

    current_idx = 0
    current_points = []
    saved_notice = None

    cv2.namedWindow("Bean ROI Editor", cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        nonlocal current_points, rois, current_idx
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if rois[current_idx] is not None:
            print(f"  ROI {ROI_NAMES[current_idx]} 已完成，按 R 重置后重新标定")
            return

        current_points.append((x, y))
        print(f"  点 {len(current_points)}/2: ({x}, {y})")

        if len(current_points) == 2:
            rois[current_idx] = points_to_rect(current_points[0], current_points[1])
            print(f"  ROI {ROI_NAMES[current_idx]} 矩形完成!")
            current_points = []
            # 自动跳到下一个未完成的 ROI
            for i in range(current_idx + 1, 3):
                if rois[i] is None:
                    current_idx = i
                    break

    cv2.setMouseCallback("Bean ROI Editor", on_mouse)

    print("\n===== 豆子 ROI 矩形标定工具 =====")
    print(f"图像: {img_path} ({img.shape[1]}x{img.shape[0]})")
    print("操作说明:")
    print("  鼠标左键: 依次点击矩形的两个对角点（如：左上 -> 右下）")
    print("  N: 切换到下一个 ROI")
    print("  P: 切换到上一个 ROI")
    print("  R: 重置当前 ROI")
    print("  S: 保存配置到 JSON")
    print("  Q: 退出")
    print("================================\n")

    while True:
        vis = draw_ui(img, rois, current_idx, current_points, saved_notice)
        cv2.imshow("Bean ROI Editor", vis)
        key = cv2.waitKey(50) & 0xFF

        if key == ord('n') or key == ord('N'):
            current_idx = (current_idx + 1) % 3
            current_points = []
            print(f"切换到 ROI {ROI_NAMES[current_idx]}")

        elif key == ord('p') or key == ord('P'):
            current_idx = (current_idx - 1) % 3
            current_points = []
            print(f"切换到 ROI {ROI_NAMES[current_idx]}")

        elif key == ord('r') or key == ord('R'):
            rois[current_idx] = None
            current_points = []
            print(f"重置 ROI {ROI_NAMES[current_idx]}")

        elif key == ord('s') or key == ord('S'):
            valid = [r for r in rois if r is not None]
            if len(valid) < 3:
                print(f"警告: 只有 {len(valid)}/3 个 ROI，按 Y 确认保存")
                if (cv2.waitKey(0) & 0xFF) not in (ord('y'), ord('Y')):
                    print("取消保存")
                    continue
            save_config(config_path, rois)
            saved_notice = config_path

        elif key == ord('q') or key == ord('Q'):
            break

    cv2.destroyAllWindows()
    print("退出编辑器")


if __name__ == "__main__":
    main()
