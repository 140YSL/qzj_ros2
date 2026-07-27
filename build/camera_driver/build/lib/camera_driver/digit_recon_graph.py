#!/usr/bin/env python3
"""
digit_recognizer_qt.py
批量处理文件夹中的图像，使用几何模板匹配识别数字 1-5。
用法: python3 digit_recognizer_qt.py <图像文件夹路径> [--config path]
"""

import argparse
import glob
import itertools
import json
import os
import sys

import cv2
import numpy as np


# ==================== 默认路径配置 ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(SCRIPT_DIR, "digit_roi_config.json")


# ==================== 配置常量 ====================
DIGIT_CANVAS_SIZE = 64
DIGIT_MIN_SCORE = 0.16
UNIQUE_DIGIT_MIN_SCORE = 0.10
ROI_POINT_COUNT = 4
WARP_MIN_SIZE = 24


# ==================== 全局模板缓存 ====================
_digit_templates = None


# ==================== 文件名解析：获取正确答案 ====================
def parse_ground_truth(filename):
    """
    从文件名解析正确答案。
    例: image12345.png → 去掉 "image" 和 ".png" → "12345" → 反转 → "54321"
    """
    name, _ = os.path.splitext(filename)
    if name.lower().startswith("image"):
        digits_part = name[5:]  # 去掉 "image"
    else:
        digits_part = name
    # 反转得到正确答案（假设文件名中的数字是反向储存的）
    return digits_part[::-1]


# ==================== ROI 工具函数 ====================
def normalize_roi_box(box, is_xywh=False):
    if len(box) != 4:
        return None
    x1, y1, a, b = [int(v) for v in box]
    if is_xywh:
        x2 = x1 + max(1, a)
        y2 = y1 + max(1, b)
    else:
        x2 = a
        y2 = b
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)
    if right - left < 2 or bottom - top < 2:
        return None
    return (left, top, right, bottom)


def box_to_quad(box):
    x1, y1, x2, y2 = box
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def order_quad_points(points):
    if len(points) != ROI_POINT_COUNT:
        return None
    unique_points = []
    for point in points:
        fixed_point = (int(point[0]), int(point[1]))
        if fixed_point not in unique_points:
            unique_points.append(fixed_point)
    if len(unique_points) != ROI_POINT_COUNT:
        return None
    pts = np.array(unique_points, dtype=np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    if len(hull) != ROI_POINT_COUNT:
        return None
    center = hull.mean(axis=0)
    angles = np.arctan2(hull[:, 1] - center[1], hull[:, 0] - center[0])
    ordered = hull[np.argsort(angles)]
    top_left_index = np.argmin(ordered.sum(axis=1))
    ordered = np.roll(ordered, -top_left_index, axis=0)
    area = cv2.contourArea(ordered.astype(np.float32))
    if area < WARP_MIN_SIZE:
        return None
    if area < 0:
        ordered = ordered[::-1]
    return [(int(round(x)), int(round(y))) for x, y in ordered]


def normalize_roi_quad(roi, is_xywh=False):
    if not isinstance(roi, (list, tuple)):
        return None
    if len(roi) == ROI_POINT_COUNT and all(
        isinstance(point, (list, tuple)) and len(point) == 2 for point in roi
    ):
        points = [(int(point[0]), int(point[1])) for point in roi]
        return order_quad_points(points)
    box = normalize_roi_box(roi, is_xywh=is_xywh)
    if box is None:
        return None
    return box_to_quad(box)


def parse_roi_data(data):
    rois = []
    is_xywh = False
    is_quad = False
    if isinstance(data, dict):
        if "rois" in data:
            raw_boxes = data["rois"]
            roi_format = data.get("format", "")
            is_xywh = roi_format == "xywh"
            is_quad = roi_format == "quad"
        else:
            raw_boxes = [
                data[key] for key in sorted(data.keys())
                if key.lower().startswith("roi")
            ]
    elif isinstance(data, list):
        raw_boxes = data
        is_xywh = True
    else:
        return rois
    for raw_roi in raw_boxes:
        fixed_roi = normalize_roi_quad(raw_roi, is_xywh=is_xywh and not is_quad)
        if fixed_roi is not None:
            rois.append(fixed_roi)
    return rois


def load_rois_from_file(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"ROI 配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rois = parse_roi_data(data)
    if not rois:
        raise ValueError(f"配置文件中未解析到有效 ROI: {config_path}")
    return rois


# ==================== 图像裁剪 ====================
def crop_frame_roi(frame, roi):
    height, width = frame.shape[:2]
    quad = order_quad_points(roi)
    if quad is None:
        return None
    pts = np.array(quad, dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
    top_width = np.linalg.norm(pts[1] - pts[0])
    bottom_width = np.linalg.norm(pts[2] - pts[3])
    left_height = np.linalg.norm(pts[3] - pts[0])
    right_height = np.linalg.norm(pts[2] - pts[1])
    target_width = int(round(max(top_width, bottom_width)))
    target_height = int(round(max(left_height, right_height)))
    if target_width < WARP_MIN_SIZE or target_height < WARP_MIN_SIZE:
        return None
    dst = np.array(
        [[0, 0], [target_width - 1, 0],
         [target_width - 1, target_height - 1], [0, target_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(
        frame, matrix, (target_width, target_height), flags=cv2.INTER_LINEAR
    )


# ==================== 数字掩码提取 ====================
def largest_component(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    h, w = mask.shape[:2]
    min_area = max(15, int(h * w * 0.002))
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    component = np.zeros_like(mask)
    cv2.drawContours(component, [largest], -1, 255, cv2.FILLED)
    return cv2.bitwise_and(mask, component)


def component_quality(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return -1.0
    image_area = mask.shape[0] * mask.shape[1]
    fg_ratio = len(xs) / image_area
    x, y, w, h = cv2.boundingRect(mask)
    box_ratio = (w * h) / image_area
    aspect = w / max(1, h)
    score = 0.0
    if 0.003 <= fg_ratio <= 0.55:
        score += 1.0
    else:
        score -= 1.0
    if 0.02 <= box_ratio <= 0.95:
        score += 1.0
    if 0.08 <= aspect <= 1.4:
        score += 1.0
    return score + min(fg_ratio * 10.0, 1.0)


def extract_digit_mask(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    for threshold_type in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        _, mask = cv2.threshold(gray, 0, 255, threshold_type | cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        component = largest_component(mask)
        if component is not None:
            candidates.append((component_quality(component), component))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def normalize_digit_mask(mask):
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x, y, w, h = cv2.boundingRect(mask)
    crop = mask[y:y + h, x:x + w]
    target = DIGIT_CANVAS_SIZE - 14
    scale = min(target / max(1, w), target / max(1, h))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((DIGIT_CANVAS_SIZE, DIGIT_CANVAS_SIZE), dtype=np.uint8)
    x_offset = (DIGIT_CANVAS_SIZE - new_w) // 2
    y_offset = (DIGIT_CANVAS_SIZE - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas


# ==================== 模板构建 ====================
def make_template(digit, font, scale, thickness):
    canvas = np.zeros((120, 120), dtype=np.uint8)
    text = str(digit)
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = (canvas.shape[1] - text_w) // 2
    y = (canvas.shape[0] + text_h) // 2 - baseline
    cv2.putText(canvas, text, (x, y), font, scale, 255, thickness, cv2.LINE_AA)
    _, mask = cv2.threshold(canvas, 20, 255, cv2.THRESH_BINARY)
    return normalize_digit_mask(mask)


def affine_digit_variant(mask, shear=0.0, rotate=0.0, scale_x=1.0):
    center = (DIGIT_CANVAS_SIZE / 2.0, DIGIT_CANVAS_SIZE / 2.0)
    rotation = cv2.getRotationMatrix2D(center, rotate, 1.0)
    rotated = cv2.warpAffine(
        mask, rotation, (DIGIT_CANVAS_SIZE, DIGIT_CANVAS_SIZE),
        flags=cv2.INTER_NEAREST, borderValue=0,
    )
    matrix = np.array(
        [[scale_x, shear, (1.0 - scale_x) * center[0]], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        rotated, matrix, (DIGIT_CANVAS_SIZE, DIGIT_CANVAS_SIZE),
        flags=cv2.INTER_NEAREST, borderValue=0,
    )
    return normalize_digit_mask(warped)


def add_template_variant(templates, digit, mask):
    if mask is None:
        return
    signature = mask.tobytes()
    seen_key = f"{digit}_seen"
    if seen_key not in templates:
        templates[seen_key] = set()
    if signature in templates[seen_key]:
        return
    templates[seen_key].add(signature)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    contour = max(contours, key=cv2.contourArea)
    templates[str(digit)].append((mask, contour))


def build_digit_templates():
    global _digit_templates
    if _digit_templates is not None:
        return _digit_templates

    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    ]
    scales = [2.0, 2.4, 2.8]
    thicknesses = [2, 3, 4]
    variant_params = [
        (0.0, 0.0, 1.0),
        (-0.18, 0.0, 0.92),
        (0.18, 0.0, 0.92),
        (-0.30, 0.0, 0.82),
        (0.30, 0.0, 0.82),
        (-0.15, -6.0, 0.90),
        (0.15, 6.0, 0.90),
        (0.0, -8.0, 1.0),
        (0.0, 8.0, 1.0),
    ]

    templates = {}
    for digit in range(1, 6):
        templates[str(digit)] = []
        for font in fonts:
            for scale in scales:
                for thickness in thicknesses:
                    template = make_template(digit, font, scale, thickness)
                    for shear, rotate, scale_x in variant_params:
                        variant = affine_digit_variant(
                            template, shear=shear, rotate=rotate, scale_x=scale_x
                        )
                        add_template_variant(templates, digit, variant)

    for digit in range(1, 6):
        templates.pop(f"{digit}_seen", None)

    _digit_templates = templates
    return templates


# ==================== 评分与分类 ====================
def mask_iou(mask_a, mask_b):
    a = mask_a > 0
    b = mask_b > 0
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    intersection = np.logical_and(a, b).sum()
    return intersection / union


def shape_score(mask_a, contour_b):
    contours_a, _ = cv2.findContours(mask_a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_a:
        return 0.0
    contour_a = max(contours_a, key=cv2.contourArea)
    distance = cv2.matchShapes(contour_a, contour_b, cv2.CONTOURS_MATCH_I1, 0)
    return 1.0 / (1.0 + distance)


def score_digit_mask(digit_mask):
    templates = build_digit_templates()
    scores = {str(digit): 0.0 for digit in range(1, 6)}
    for digit, template_list in templates.items():
        best_score = 0.0
        for template, contour in template_list:
            iou = mask_iou(digit_mask, template)
            shape = shape_score(digit_mask, contour)
            score = 0.75 * iou + 0.25 * shape
            best_score = max(best_score, score)
        scores[digit] = best_score
    return scores


# ==================== 【修改】score_digit_candidates：加入 PaddleOCR 版预处理流程 ====================
def score_digit_candidates(roi):
    if roi is None or roi.size == 0:
        return {str(digit): 0.0 for digit in range(1, 6)}

    # 与 digit_recon_paddle_batch.py 相同的预处理流程
    h, w = roi.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    enlarged = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)

    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    dilated = cv2.dilate(binary, dilate_kernel, iterations=2)

    ys, xs = np.where(dilated > 0)
    if len(xs) > 10:
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        pad = 20
        H, W = dilated.shape
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(W, x2 + pad)
        y2 = min(H, y2 + pad)
        final_gray = dilated[y1:y2, x1:x2]
    else:
        final_gray = dilated

    inverted = cv2.bitwise_not(final_gray)
    processed = cv2.bitwise_not(inverted)

    h, w = processed.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    processed = cv2.resize(processed, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    digit_mask = normalize_digit_mask(processed)
    if digit_mask is None:
        return {str(digit): 0.0 for digit in range(1, 6)}

    return score_digit_mask(digit_mask)


def best_digit_from_scores(scores, min_score=DIGIT_MIN_SCORE):
    if not scores:
        return "?", 0.0
    best_digit = "?"
    best_score = 0.0
    for digit, score in scores.items():
        if score > best_score:
            best_score = score
            best_digit = digit
    if best_score < min_score:
        return "?", best_score
    return best_digit, best_score


def assign_unique_digits(score_rows, missing_index=None):
    digits = ["1", "2", "3", "4", "5"]
    n = len(score_rows)

    if n == 5 and missing_index is None:
        best_assignment = None
        best_total = -1.0
        for assignment in itertools.permutations(digits):
            total = sum(
                score_rows[i].get(digit, 0.0)
                for i, digit in enumerate(assignment)
            )
            if total > best_total:
                best_total = total
                best_assignment = assignment

        results = []
        for i, digit in enumerate(best_assignment):
            score = score_rows[i].get(digit, 0.0)
            if score < UNIQUE_DIGIT_MIN_SCORE:
                results.append(("?", score))
            else:
                results.append((digit, score))
        return results

    if n == 4 and missing_index is not None:
        best_total = -1.0
        best_assignment = None
        best_missing = None

        for missing in digits:
            remaining = [d for d in digits if d != missing]
            for assignment in itertools.permutations(remaining):
                total = sum(
                    score_rows[i].get(digit, 0.0)
                    for i, digit in enumerate(assignment)
                )
                if total > best_total:
                    best_total = total
                    best_assignment = assignment
                    best_missing = missing

        results = []
        for i in range(5):
            if i == missing_index:
                results.append((best_missing, 1.0))
            else:
                idx = i if i < missing_index else i - 1
                digit = best_assignment[idx]
                score = score_rows[idx].get(digit, 0.0)
                if score < UNIQUE_DIGIT_MIN_SCORE:
                    results.append(("?", score))
                else:
                    results.append((digit, score))
        return results

    return [best_digit_from_scores(scores) for scores in score_rows]


# ==================== 可视化 ====================
def draw_annotated_image(image, rois, results, missing_index=None):
    vis = image.copy()
    colors = [
        (0, 255, 0), (255, 0, 0), (128, 128, 128),
        (0, 255, 255), (255, 0, 255),
    ]
    for i, roi in enumerate(rois):
        if roi is None:
            continue
        pts = np.array(roi, dtype=np.int32)
        color = colors[i % len(colors)]
        cv2.polylines(vis, [pts], True, color, 2)
        digit, score = results[i]
        if i == missing_index:
            label = f"{digit} (推断)"
        else:
            label = f"{digit} ({score:.2f})"
        x = int(pts[:, 0].min())
        y = int(pts[:, 1].min()) - 10
        cv2.putText(vis, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return vis


# ==================== 单图识别入口 ====================
def recognize_digits(image, rois, missing_index=None, verbose=True):
    score_rows = []
    for roi in rois:
        target = crop_frame_roi(image, roi)
        if target is None or target.size == 0:
            score_rows.append({})
        else:
            score_rows.append(score_digit_candidates(target))

    if len(rois) == 4 and missing_index is not None:
        assigned = assign_unique_digits(score_rows, missing_index=missing_index)
    elif len(rois) == 5:
        assigned = assign_unique_digits(score_rows)
    else:
        assigned = [best_digit_from_scores(scores) for scores in score_rows]

    results = []
    for i, (digit, score) in enumerate(assigned):
        results.append((digit, score))
        if verbose:
            if i == missing_index:
                print(f"  位置 {i + 1} (中间-推断): Digit = {digit}")
            else:
                print(f"  位置 {i + 1}: Digit = {digit}, Score = {score:.3f}")
    return results


# ==================== 【新增】批量处理核心 ====================
def process_folder(folder_path, config_path, save_annotated=True):
    if not os.path.isdir(folder_path):
        print(f"错误：文件夹不存在: {folder_path}")
        sys.exit(1)

    try:
        rois = load_rois_from_file(config_path)
    except Exception as e:
        print(f"错误：{e}")
        sys.exit(1)
    print(f"已加载 {len(rois)} 个 ROI\n")

    exts = ('*.png', '*.jpg', '*.jpeg', '*.bmp')
    image_files = []
    for ext in exts:
        image_files.extend(glob.glob(os.path.join(folder_path, ext)))
    image_files.sort()

    if not image_files:
        print(f"警告：文件夹中未找到图像文件: {folder_path}")
        return

    print(f"发现 {len(image_files)} 个图像文件，开始批量处理...\n")

    total = len(image_files)
    correct_count = 0

    for img_path in image_files:
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)

        # 解析正确答案
        ground_truth = parse_ground_truth(filename)
        print(f"{'='*60}")
        print(f"处理: {filename}")
        print(f"  正确答案: {ground_truth}")

        image = cv2.imread(img_path)
        if image is None:
            print(f"  错误：无法读取图像，跳过")
            continue

        missing_index = 2
        rois_recognize = [r for i, r in enumerate(rois) if i != missing_index]

        results = recognize_digits(
            image, rois_recognize,
            missing_index=missing_index,
            verbose=True
        )

        digits = [d for d, _ in results]
        seq_str = ''.join(digits)
        print(f"\n  识别序列: {seq_str}")
        print(f"  正确答案: {ground_truth}")

        if seq_str == ground_truth:
            print(f"  ✓ 识别正确")
            correct_count += 1
        else:
            print(f"  ✗ 识别错误")

        if save_annotated:
            new_name = f"{name}_{seq_str}{ext}"
            save_path = os.path.join(folder_path, new_name)
            vis = draw_annotated_image(image, rois, results, missing_index)
            cv2.imwrite(save_path, vis)
            print(f"  标注图像已保存: {save_path}")
        print()

    print(f"{'='*60}")
    print("批量处理完成！")
    print(f"  总图像数: {total}")
    print(f"  正确识别: {correct_count}/{total}")
    if total > 0:
        print(f"  准确率: {correct_count/total*100:.1f}%")


# ==================== 命令行入口 ====================
def main():
    parser = argparse.ArgumentParser(description="批量识别文件夹中的数字 1-5（几何模板匹配版）")
    parser.add_argument("folder", nargs="?", help="输入图像文件夹路径（默认单图模式）")
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG, help=f"ROI 配置 (默认: {DEFAULT_CONFIG})")
    parser.add_argument("--image", "-i", help="单图模式：输入图像路径")
    parser.add_argument("--output", "-o", default=None, help="单图模式：保存标注图像路径")
    parser.add_argument("--no-save", action="store_true", help="批量模式：不保存标注图像")
    args = parser.parse_args()

    # 如果指定了文件夹，进入批量模式
    if args.folder:
        process_folder(args.folder, args.config, save_annotated=not args.no_save)
        return

    # 如果指定了单图，进入单图模式（兼容原有功能）
    if args.image:
        img_path = args.image
    else:
        img_path = os.path.join(SCRIPT_DIR, "..", "digit_image_test", "image12345.png")

    if not os.path.exists(img_path):
        print(f"错误：图像文件不存在: {img_path}")
        sys.exit(1)

    image = cv2.imread(img_path)
    if image is None:
        print(f"错误：无法读取图像: {img_path}")
        sys.exit(1)
    print(f"已加载图像: {img_path} ({image.shape[1]}x{image.shape[0]})")

    try:
        rois = load_rois_from_file(args.config)
    except Exception as e:
        print(f"错误：{e}")
        sys.exit(1)
    print(f"已加载 {len(rois)} 个 ROI")

    missing_index = None
    if len(rois) == 5:
        missing_index = 2
        rois_recognize = [r for i, r in enumerate(rois) if i != missing_index]
        print(f"检测到 5 个 ROI，自动跳过中间 ROI (索引 {missing_index})，仅识别左右 4 个框")
    else:
        rois_recognize = rois

    print("\n识别结果：")
    results = recognize_digits(
        image, rois_recognize, missing_index=missing_index, verbose=True
    )

    digits = [d for d, _ in results]
    print(f"\n最终识别序列: {' '.join(digits)}")

    if args.output:
        vis = draw_annotated_image(image, rois, results, missing_index)
        cv2.imwrite(args.output, vis)
        print(f"标注图像已保存: {args.output}")


if __name__ == "__main__":
    main()