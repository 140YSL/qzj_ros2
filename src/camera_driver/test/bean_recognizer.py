#!/usr/bin/env python3
"""
bean_recognizer_prob.py
概率法豆子识别器 —— 左右双 ROI + 中间推断。

识别逻辑：
  1. 对单个 ROI 计算 HSV 占比：
       x = 绿色像素 / 总像素
       y = 黄色像素 / 总像素
       z = 1 - x - y  (白色占比，剩余法)
  2. 概率 = 占比 / 阈值：
       P(绿) = x / 0.33
       P(黄) = y / 0.33
       P(白) = z / 1.00
  3. 取最大概率为初步判断；若左右相同，概率大者维持，小者改次大概率
  4. 中间 = 全集 - {左, 右}

用法:
    python3 bean_recognizer_prob.py <图像路径> <roi_json路径> [输出图像路径]
"""

import sys
import json
import os
import cv2
import numpy as np

ALL_BEAN_TYPES = {"MungBean", "SoyBean", "WhiteBean"}

COLORS = {
    "MungBean": (0, 255, 0),      # 绿
    "SoyBean": (0, 255, 255),     # 黄
    "WhiteBean": (255, 255, 255), # 白
    "Unknown": (128, 128, 128),   # 灰
}

# ========== 阈值配置（用户指定） ==========
X_THRESHOLD = 0.25   # 绿色阈值
Y_THRESHOLD = 0.25   # 黄色阈值
Z_THRESHOLD = 1.00   # 白色阈值


def crop_frame_roi(frame, roi):
    """根据四边形 ROI 裁剪并透视校正图像区域"""
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        return None

    height, width = frame.shape[:2]
    pts = np.array(roi, dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)

    top_w = np.linalg.norm(pts[1] - pts[0])
    bottom_w = np.linalg.norm(pts[2] - pts[3])
    left_h = np.linalg.norm(pts[3] - pts[0])
    right_h = np.linalg.norm(pts[2] - pts[1])

    target_w = int(round(max(top_w, bottom_w)))
    target_h = int(round(max(left_h, right_h)))

    if target_w < 24 or target_h < 24:
        return None

    dst = np.array([
        [0, 0],
        [target_w - 1, 0],
        [target_w - 1, target_h - 1],
        [0, target_h - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(frame, matrix, (target_w, target_h))


def classify_bean_probabilistic(roi_img, verbose=False):
    """
    概率法识别单个 ROI。
    返回: (primary_color, primary_prob, secondary_color, secondary_prob, probs_dict, ratios_dict)
    """
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    total_pixels = roi_img.shape[0] * roi_img.shape[1]
    if total_pixels == 0:
        return "Unknown", 0.0, "Unknown", 0.0, {}, {}

    # ========== 用户调好的 HSV 参数 ==========
    # 绿豆: H:31-43, S:30-130, V:70-185
    green_mask = cv2.inRange(hsv, np.array([27, 30, 70]), np.array([43, 130, 185]))
    # 黄豆: H:15-23, S:31-130, V:130-235
    yellow_mask = cv2.inRange(hsv, np.array([15, 31, 130]), np.array([23, 130, 235]))

    # 形态学去噪（与原始代码一致）
    kernel = np.ones((5, 5), np.uint8)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)

    green_pixels = cv2.countNonZero(green_mask)
    yellow_pixels = cv2.countNonZero(yellow_mask)

    # 占比计算
    x = green_pixels / total_pixels
    y = yellow_pixels / total_pixels
    z = max(0.0, 1.0 - x - y)  # 剩余法，防止浮点误差

    # 概率 = 占比 / 阈值
    p_green = x / X_THRESHOLD
    p_yellow = y / Y_THRESHOLD
    p_white = z / Z_THRESHOLD

    probs = {
        "MungBean": p_green,
        "SoyBean": p_yellow,
        "WhiteBean": p_white,
    }

    ratios = {
        "MungBean": x,
        "SoyBean": y,
        "WhiteBean": z,
    }

    # 按概率排序
    sorted_items = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    primary_color, primary_prob = sorted_items[0]
    secondary_color, secondary_prob = sorted_items[1]

    if verbose:
        print(f"    占比: 绿{x*100:.1f}% 黄{y*100:.1f}% 白{z*100:.1f}%")
        print(f"    概率: 绿{p_green:.2f} 黄{p_yellow:.2f} 白{p_white:.2f}")
        print(f"    初步: {primary_color}({primary_prob:.2f}), 次大: {secondary_color}({secondary_prob:.2f})")

    return primary_color, primary_prob, secondary_color, secondary_prob, probs, ratios


def resolve_conflict(left_result, right_result):
    """
    冲突解决：若左右初步判断相同，概率大者维持，小者改次大概率。
    返回: (left_final, right_final, conflict_info)
    """
    left_pri, left_pri_p, left_sec, left_sec_p, _, _ = left_result
    right_pri, right_pri_p, right_sec, right_sec_p, _, _ = right_result

    left_final = left_pri
    right_final = right_pri

    if left_pri == right_pri:
        if left_pri_p >= right_pri_p:
            right_final = right_sec
            info = (f"冲突: 同={left_pri}, 左胜({left_pri_p:.2f}>{right_pri_p:.2f}), "
                    f"右改{right_sec}({right_sec_p:.2f})")
        else:
            left_final = left_sec
            info = (f"冲突: 同={right_pri}, 右胜({right_pri_p:.2f}>{left_pri_p:.2f}), "
                    f"左改{left_sec}({left_sec_p:.2f})")
    else:
        info = f"无冲突: 左={left_pri}, 右={right_pri}"

    return left_final, right_final, info


def infer_middle(left_final, right_final):
    """中间豆子推断：全集 - {左, 右}"""
    identified = set()
    valid = []
    for r in [left_final, right_final]:
        if r in ALL_BEAN_TYPES:
            identified.add(r)
            valid.append(r)

    if len(identified) == 2:
        middle = (ALL_BEAN_TYPES - identified).pop()
        return middle, "inferred"
    else:
        return "Unknown", "failed"


def load_rois(json_path):
    """从 JSON 文件加载 ROI 配置"""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"ROI 配置文件不存在: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rois = data.get("rois", [])
    if not rois:
        raise ValueError("JSON 中未找到 'rois' 字段")

    parsed_rois = []
    for roi in rois:
        if isinstance(roi, dict) and all(k in roi for k in ("x1", "y1", "x2", "y2")):
            x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
            parsed_rois.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        elif isinstance(roi, (list, tuple)) and len(roi) == 4:
            parsed_rois.append([list(pt) if isinstance(pt, tuple) else pt for pt in roi])
        else:
            raise ValueError(f"不支持的 ROI 格式: {roi}")

    return parsed_rois


def sort_rois_by_x(rois):
    """根据 ROI 中心 x 坐标从左到右排序"""
    def center_x(roi):
        pts = np.array(roi, dtype=np.float32)
        return float(pts[:, 0].mean())
    return sorted(rois, key=center_x)


def recognize_beans(image_path, roi_path, verbose=True):
    """
    主识别函数。
    返回: ([左, 中, 右], 详细结果字典)
    """
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    rois = load_rois(roi_path)
    rois = sort_rois_by_x(rois)

    # 只取左右两个 ROI（≥3 个时取最左最右，2 个时直接用）
    if len(rois) >= 3:
        left_roi, right_roi = rois[0], rois[-1]
    elif len(rois) == 2:
        left_roi, right_roi = rois[0], rois[1]
    else:
        raise ValueError(f"需要至少 2 个 ROI，当前只有 {len(rois)} 个")

    if verbose:
        print(f"图像: {image_path} ({frame.shape[1]}x{frame.shape[0]})")
        print(f"ROI 配置: {roi_path} (使用最左+最右 ROI)")
        print("-" * 55)

    # ========== 左侧识别 ==========
    left_target = crop_frame_roi(frame, left_roi)
    if left_target is None or left_target.size == 0:
        raise RuntimeError("左侧 ROI 裁剪失败")

    if verbose:
        print("[左] 概率分析:")
    left_result = classify_bean_probabilistic(left_target, verbose=verbose)

    # ========== 右侧识别 ==========
    right_target = crop_frame_roi(frame, right_roi)
    if right_target is None or right_target.size == 0:
        raise RuntimeError("右侧 ROI 裁剪失败")

    if verbose:
        print("[右] 概率分析:")
    right_result = classify_bean_probabilistic(right_target, verbose=verbose)

    # ========== 冲突解决 & 中间推断 ==========
    left_final, right_final, conflict_info = resolve_conflict(left_result, right_result)
    middle_final, middle_status = infer_middle(left_final, right_final)

    if verbose:
        print("-" * 55)
        print(f"初步判断: 左={left_result[0]}, 右={right_result[0]}")
        print(f"冲突解决: {conflict_info}")
        print(f"最终结果: 左={left_final}, 中={middle_final}({middle_status}), 右={right_final}")
        print("-" * 55)

    details = {
        "left": {
            "roi": left_roi,
            "primary": left_result[0],
            "primary_prob": left_result[1],
            "secondary": left_result[2],
            "secondary_prob": left_result[3],
            "probs": left_result[4],
            "ratios": left_result[5],
            "final": left_final,
        },
        "right": {
            "roi": right_roi,
            "primary": right_result[0],
            "primary_prob": right_result[1],
            "secondary": right_result[2],
            "secondary_prob": right_result[3],
            "probs": right_result[4],
            "ratios": right_result[5],
            "final": right_final,
        },
        "middle": {
            "final": middle_final,
            "status": middle_status,
        },
        "conflict_info": conflict_info,
    }

    return [left_final, middle_final, right_final], details


def visualize_results(image_path, roi_path, output_path=None):
    """可视化：在 ROI 旁显示概率与最终判断"""
    frame = cv2.imread(image_path)
    results, details = recognize_beans(image_path, roi_path, verbose=False)

    left_roi = details["left"]["roi"]
    right_roi = details["right"]["roi"]

    # 绘制左右 ROI
    for position, roi_data in [("Left", details["left"]), ("Right", details["right"])]:
        roi = roi_data["roi"]
        final = roi_data["final"]
        probs = roi_data["probs"]
        ratios = roi_data["ratios"]
        pri = roi_data["primary"]
        pri_p = roi_data["primary_prob"]
        sec = roi_data["secondary"]
        sec_p = roi_data["secondary_prob"]

        color = COLORS.get(final, (128, 128, 128))
        pts = np.array(roi, dtype=np.int32)
        cv2.polylines(frame, [pts], True, color, 3)

        # 计算标签位置（ROI 上方居中）
        xs = [p[0] for p in roi]
        ys = [p[1] for p in roi]
        cx = int(sum(xs) / len(xs))
        top_y = int(min(ys))

        # 构建多行标签
        lines = [
            f"{position}: {final}",
            f"G:{ratios['MungBean']*100:.0f}% Y:{ratios['SoyBean']*100:.0f}% W:{ratios['WhiteBean']*100:.0f}%",
            f"P:{pri}={pri_p:.2f} {sec}={sec_p:.2f}",
        ]

        # 计算背景框大小
        max_w = 0
        total_h = 0
        for line in lines:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            max_w = max(max_w, tw)
            total_h += th + 6

        # 绘制黑色背景
        bg_x1, bg_y1 = cx - max_w // 2 - 6, top_y - total_h - 8
        bg_x2, bg_y2 = cx + max_w // 2 + 6, top_y
        cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)

        # 逐行绘制文字
        y_offset = top_y - total_h + 16
        for line in lines:
            cv2.putText(frame, line, (cx - max_w // 2, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_offset += th + 6

    # 绘制中间推断结果（在左右 ROI 中间位置）
    left_cx = int(np.array(left_roi, dtype=np.float32)[:, 0].mean())
    right_cx = int(np.array(right_roi, dtype=np.float32)[:, 0].mean())
    mid_x = (left_cx + right_cx) // 2
    mid_y = frame.shape[0] // 2

    mid_color = COLORS.get(details["middle"]["final"], (128, 128, 128))
    mid_text = f"Middle: {details['middle']['final']} ({details['middle']['status']})"
    (tw, th), _ = cv2.getTextSize(mid_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(frame, (mid_x - tw // 2 - 6, mid_y - th - 6),
                  (mid_x + tw // 2 + 6, mid_y + 6), (0, 0, 0), -1)
    cv2.putText(frame, mid_text, (mid_x - tw // 2, mid_y + 6),
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, mid_color, 2)

    # 遮挡提示
    cv2.line(frame, (mid_x, mid_y + 20), (mid_x, mid_y + 60), (0, 0, 255), 2)
    cv2.putText(frame, "occluded", (mid_x - 35, mid_y + 80),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 底部信息栏
    bar_h = 40
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - bar_h), (frame.shape[1], h), (30, 30, 30), -1)
    info = (f"Conflict: {details['conflict_info']}  |  "
            f"Result: [{results[0]}, {results[1]}, {results[2]}]")
    cv2.putText(frame, info, (10, h - 12),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if output_path:
        cv2.imwrite(output_path, frame)
        print(f"结果图像已保存: {output_path}")

    cv2.imshow("Bean Recognition (Probabilistic)", frame)
    print("按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python3 bean_recognizer_prob.py <图像路径> <roi_json路径> [输出图像路径]")
        print("示例: python3 bean_recognizer_prob.py beans.jpg bean_rois.json result.jpg")
        sys.exit(1)

    img_path = sys.argv[1]
    roi_path = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else None

    try:
        recognize_beans(img_path, roi_path, verbose=True)
        visualize_results(img_path, roi_path, out_path)
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)