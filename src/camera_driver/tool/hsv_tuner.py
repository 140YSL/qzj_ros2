#!/usr/bin/env python3
"""
hsv_tuner.py
HSV 颜色阈值交互式标定工具。

用法:
    python3 hsv_tuner.py <图像路径> [roi_json路径]

功能:
    1. 加载图像，可选加载 ROI JSON 自动提取区域
    2. 6 个 Trackbar 实时调节 H/S/V 上下界
    3. 实时显示掩码、叠加图、像素统计
    4. 支持鼠标框选自定义区域进行调试
    5. 保存当前阈值到 JSON

操作:
    鼠标拖动: 框选调试区域（松开自动应用）
    R: 重置框选区域（恢复全图）
    1/2/3: 切换预设模式（绿豆/黄豆/白豆-HSV）
    S: 保存当前阈值到 JSON
    Q: 退出
"""

import sys
import json
import os
import cv2
import numpy as np


# 预设阈值（来自原始代码）
# green_mask = cv2.inRange(
#         hsv, np.array([25, 30, 34]), np.array([61, 130, 208])
#     )
#     # green_mask = cv2.inRange(
#     #     hsv, np.array([31, 23, 70]), np.array([41, 229, 192])
#     # )
#     yellow_mask = cv2.inRange(
#         hsv, np.array([13, 69, 114]), np.array([31, 130, 235])
#     )
PRESETS = {
    "green": {"name": "绿豆(MungBean)", "h_min": 29, "h_max": 61, "s_min": 30, "s_max": 130, "v_min": 34, "v_max": 208},
    "yellow": {"name": "黄豆(SoyBean)", "h_min": 13, "h_max": 31, "s_min": 30, "s_max": 137, "v_min": 114, "v_max": 206},
    "white_hsv": {"name": "白豆-HSV(实验)", "h_min": 0, "h_max": 179, "s_min": 0, "s_max": 40, "v_min": 180, "v_max": 255},
}

WINDOW_NAME = "HSV Tuner"
TRACKBAR_NAMES = ["H_min", "H_max", "S_min", "S_max", "V_min", "V_max"]

# 全局状态
state = {
    "img": None,
    "roi": None,  # [x1, y1, x2, y2] 或 None
    "drawing": False,
    "start_point": None,
}


def load_rois(json_path):
    if not os.path.exists(json_path):
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rois = data.get("rois", [])
    parsed = []
    for roi in rois:
        if isinstance(roi, dict) and all(k in roi for k in ("x1", "y1", "x2", "y2")):
            parsed.append([roi["x1"], roi["y1"], roi["x2"], roi["y2"]])
        elif isinstance(roi, (list, tuple)) and len(roi) == 4:
            if isinstance(roi[0], (list, tuple)) and len(roi[0]) == 2:
                # 四边形转矩形
                xs = [p[0] for p in roi]
                ys = [p[1] for p in roi]
                parsed.append([min(xs), min(ys), max(xs), max(ys)])
            else:
                parsed.append(list(roi))
    return parsed


def get_trackbar_values():
    return [cv2.getTrackbarPos(name, WINDOW_NAME) for name in TRACKBAR_NAMES]


def set_trackbar_values(values):
    for name, val in zip(TRACKBAR_NAMES, values):
        cv2.setTrackbarPos(name, WINDOW_NAME, val)


def apply_preset(preset_key):
    if preset_key not in PRESETS:
        return
    p = PRESETS[preset_key]
    set_trackbar_values([p["h_min"], p["h_max"], p["s_min"], p["s_max"], p["v_min"], p["v_max"]])
    print(f"已加载预设: {p['name']}")


def get_roi_image():
    if state["roi"] is None:
        return state["img"]
    x1, y1, x2, y2 = state["roi"]
    h, w = state["img"].shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return state["img"]
    return state["img"][y1:y2, x1:x2]


def update_display():
    img = state["img"].copy()
    h, w = img.shape[:2]

    h_min, h_max, s_min, s_max, v_min, v_max = get_trackbar_values()

    # 获取 ROI 区域
    roi_img = get_roi_image()
    if roi_img is None or roi_img.size == 0:
        return

    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([h_min, s_min, v_min]), np.array([h_max, s_max, v_max]))

    # 形态学去噪（与原始代码一致）
    kernel = np.ones((5, 5), np.uint8)
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    pixel_count = cv2.countNonZero(mask)
    pixel_clean = cv2.countNonZero(mask_clean)

    # 创建可视化布局
    # 左侧：原图（带 ROI 框）
    vis_left = img.copy()
    if state["roi"] is not None:
        x1, y1, x2, y2 = state["roi"]
        cv2.rectangle(vis_left, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(vis_left, "ROI", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # 右侧上方：ROI 原图
    roi_display = cv2.resize(roi_img, (w // 2, h // 2))

    # 右侧中：掩码
    mask_display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_display = cv2.resize(mask_display, (w // 2, h // 2))

    # 右侧下：去噪后掩码
    mask_clean_display = cv2.cvtColor(mask_clean, cv2.COLOR_GRAY2BGR)
    mask_clean_display = cv2.resize(mask_clean_display, (w // 2, h // 2))

    # 叠加图：ROI + 掩码高亮
    overlay = roi_img.copy()
    overlay[mask > 0] = [0, 0, 255]  # 红色高亮
    overlay_display = cv2.resize(overlay, (w // 2, h // 2))

    # 组合布局
    top_right = np.hstack([roi_display, mask_display])
    bot_right = np.hstack([overlay_display, mask_clean_display])
    right_panel = np.vstack([top_right, bot_right])

    # 调整右侧面板高度匹配左侧
    target_h = h
    if right_panel.shape[0] != target_h:
        right_panel = cv2.resize(right_panel, (right_panel.shape[1], target_h))

    # 如果宽度不匹配，缩放左侧
    if vis_left.shape[1] != right_panel.shape[1]:
        vis_left = cv2.resize(vis_left, (right_panel.shape[1], target_h))

    full_vis = np.hstack([vis_left, right_panel])

    # 信息栏
    bar_h = 80
    info_bar = np.zeros((bar_h, full_vis.shape[1], 3), dtype=np.uint8)

    text1 = f"H:[{h_min:>3}-{h_max:>3}] S:[{s_min:>3}-{s_max:>3}] V:[{v_min:>3}-{v_max:>3}]"
    text2 = f"Mask pixels: {pixel_count:>6} | After open: {pixel_clean:>6} | Ratio: {pixel_clean/max(1,roi_img.size//3)*100:.2f}%"
    text3 = "1:绿豆 2:黄豆 3:白豆(HSV) | 鼠标拖动框选ROI | R:重置 | S:保存 | Q:退出"

    cv2.putText(info_bar, text1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(info_bar, text2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    cv2.putText(info_bar, text3, (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    full_vis = np.vstack([full_vis, info_bar])
    cv2.imshow(WINDOW_NAME, full_vis)


def on_trackbar(val):
    update_display()


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        state["drawing"] = True
        state["start_point"] = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
        pass  # 实时绘制在 update_display 中处理较复杂，这里简化
    elif event == cv2.EVENT_LBUTTONUP:
        state["drawing"] = False
        x1, y1 = state["start_point"]
        x2, y2 = x, y
        if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
            state["roi"] = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            print(f"ROI 已设置: {state['roi']}")
        update_display()


def save_threshold(path):
    h_min, h_max, s_min, s_max, v_min, v_max = get_trackbar_values()
    data = {
        "h_min": h_min, "h_max": h_max,
        "s_min": s_min, "s_max": s_max,
        "v_min": v_min, "v_max": v_max,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"阈值已保存: {path}")
    print(f"  H:[{h_min}-{h_max}] S:[{s_min}-{s_max}] V:[{v_min}-{v_max}]")


def main():
    if len(sys.argv) < 2:
        print("用法: python3 hsv_tuner.py <图像路径> [roi_json路径]")
        sys.exit(1)

    img_path = sys.argv[1]
    roi_json = sys.argv[2] if len(sys.argv) > 2 else None

    state["img"] = cv2.imread(img_path)
    if state["img"] is None:
        print(f"无法读取图像: {img_path}")
        sys.exit(1)

    # 加载 ROI（如果提供）
    if roi_json:
        rois = load_rois(roi_json)
        if rois:
            # 使用第一个 ROI 作为调试区域
            state["roi"] = rois[0]
            print(f"已加载 ROI: {state['roi']}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # 创建 Trackbar
    cv2.createTrackbar("H_min", WINDOW_NAME, 0, 179, on_trackbar)
    cv2.createTrackbar("H_max", WINDOW_NAME, 179, 179, on_trackbar)
    cv2.createTrackbar("S_min", WINDOW_NAME, 0, 255, on_trackbar)
    cv2.createTrackbar("S_max", WINDOW_NAME, 255, 255, on_trackbar)
    cv2.createTrackbar("V_min", WINDOW_NAME, 0, 255, on_trackbar)
    cv2.createTrackbar("V_max", WINDOW_NAME, 255, 255, on_trackbar)

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    # 默认加载绿豆预设
    apply_preset("green")
    update_display()

    print("\n===== HSV 阈值标定工具 =====")
    print(f"图像: {img_path} ({state['img'].shape[1]}x{state['img'].shape[0]})")
    print("操作说明:")
    print("  鼠标拖动: 在图像上框选调试区域")
    print("  1: 加载绿豆预设 | 2: 加载黄豆预设 | 3: 加载白豆(HSV)预设")
    print("  R: 重置 ROI 框选（恢复全图）")
    print("  S: 保存当前阈值到 JSON")
    print("  Q: 退出")
    print("\n标定技巧:")
    print("  - 先框选只包含目标豆子的区域")
    print("  - 调节 H 范围直到掩码覆盖豆子主体")
    print("  - 调节 S_min 排除背景灰色/白色干扰")
    print("  - 调节 V_min/V_max 排除阴影/高光")
    print("  - 观察 'After open' 像素数，应占 ROI 的 15%~60%")
    print("============================\n")

    while True:
        key = cv2.waitKey(50) & 0xFF

        if key == ord('1'):
            apply_preset("green")
            update_display()
        elif key == ord('2'):
            apply_preset("yellow")
            update_display()
        elif key == ord('3'):
            apply_preset("white_hsv")
            update_display()
        elif key == ord('r') or key == ord('R'):
            state["roi"] = None
            print("ROI 已重置为全图")
            update_display()
        elif key == ord('s') or key == ord('S'):
            save_path = input("保存文件名 (默认: hsv_threshold.json): ").strip()
            if not save_path:
                save_path = "hsv_threshold.json"
            save_threshold(save_path)
        elif key == ord('q') or key == ord('Q'):
            break

    cv2.destroyAllWindows()
    print("退出")


if __name__ == "__main__":
    main()
