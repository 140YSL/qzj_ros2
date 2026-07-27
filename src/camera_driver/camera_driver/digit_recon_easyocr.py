#!/usr/bin/env python3
"""
digit_recon_easyocr.py
从固定路径读取图像，加载 ROI 配置，执行数字 1-5 识别，
跳过中间被遮挡 ROI，识别结果用 Qt 窗口直接展示。
核心识别引擎：EasyOCR

当前版本在 ROI 裁剪后执行预处理，再送入 EasyOCR。
"""

import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np


# ==================== 默认路径配置 ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEBUG_DIR = os.path.join(SCRIPT_DIR)

DEFAULT_IMAGE = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "digit_image_test", "image13245.png"))
DEFAULT_CONFIG = os.path.join(SCRIPT_DIR, "digit_roi_config.json")


# ==================== 配置常量 ====================
DIGIT_MIN_SCORE = 0.16
UNIQUE_DIGIT_MIN_SCORE = 0.10
ROI_POINT_COUNT = 4
WARP_MIN_SIZE = 24


# ==================== EasyOCR 全局单例 ====================
_reader = None


def get_reader():
    """懒加载 EasyOCR Reader（首次初始化较慢）"""
    global _reader
    if _reader is None:
        import easyocr

        use_gpu = False
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except Exception:
            use_gpu = False

        print("  [EasyOCR] 首次初始化，加载模型中...")
        _reader = easyocr.Reader(['en'], gpu=use_gpu)
        print("  [EasyOCR] 初始化完成。")
    return _reader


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


def apply_roi_recognition_transform(roi_image, roi_index):
    """对特定 ROI 应用识别前的定制变换。"""
    return roi_image


# ==================== EasyOCR 数字识别核心 ====================
def score_digit_candidates(roi, roi_index=0):
    if roi is None or roi.size == 0:
        return {str(d): 0.0 for d in range(1, 6)}

    height, width = roi.shape[:2]
    scale = max(320 / max(height, 1), 320 / max(width, 1))
    enlarged = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    debug_path = os.path.join(DEBUG_DIR, f"roi_{roi_index}_enlarged.png")
    cv2.imwrite(debug_path, enlarged)

    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    debug_path = os.path.join(DEBUG_DIR, f"roi_{roi_index}_gray.png")
    cv2.imwrite(debug_path, gray)

    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)
    debug_path = os.path.join(DEBUG_DIR, f"roi_{roi_index}_blackhat.png")
    cv2.imwrite(debug_path, blackhat)

    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    debug_path = os.path.join(DEBUG_DIR, f"roi_{roi_index}_binary.png")
    cv2.imwrite(debug_path, binary)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    dilated = cv2.dilate(binary, dilate_kernel, iterations=2)
    debug_path = os.path.join(DEBUG_DIR, f"roi_{roi_index}_dilated.png")
    cv2.imwrite(debug_path, dilated)

    ys, xs = np.where(dilated > 0)
    if len(xs) > 10:
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        pad = 20
        img_h, img_w = dilated.shape
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(img_w, x2 + pad)
        y2 = min(img_h, y2 + pad)
        final_gray = dilated[y1:y2, x1:x2]
    else:
        final_gray = dilated

    debug_path = os.path.join(DEBUG_DIR, f"roi_{roi_index}_finalgray.png")
    cv2.imwrite(debug_path, final_gray)

    height, width = final_gray.shape[:2]
    scale = max(320 / max(height, 1), 320 / max(width, 1))
    final_gray = cv2.resize(final_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    processed = cv2.cvtColor(final_gray, cv2.COLOR_GRAY2BGR)
    processed = cv2.copyMakeBorder(
        processed,
        40,
        40,
        40,
        40,
        cv2.BORDER_CONSTANT,
        value=(128, 128, 128),
    )

    if roi_index == 3:
        processed = cv2.rotate(processed, cv2.ROTATE_90_CLOCKWISE)
        print(f"  [DEBUG] ROI {roi_index} 已向右旋转 90°")

    debug_path = os.path.join(DEBUG_DIR, f"roi_{roi_index}_processed.png")
    cv2.imwrite(debug_path, processed)
    print(
        f"  [DEBUG] ROI {roi_index} 处理后图像已保存: {debug_path} "
        f"({processed.shape[1]}x{processed.shape[0]})"
    )

    scores = {str(d): 0.0 for d in range(1, 6)}

    try:
        reader = get_reader()
        final_height, final_width = processed.shape[:2]
        processed_gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        result = reader.recognize(
            processed_gray,
            horizontal_list=[[0, final_width, 0, final_height]],
            free_list=[],
            allowlist="12345",
            detail=1,
            reformat=False,
        )

        for item in result:
            if len(item) < 3:
                continue
            _, text, conf = item
            text = str(text).strip().replace(" ", "")
            for char in text:
                if char in scores:
                    scores[char] = max(scores[char], float(conf))

    except Exception as e:
        print(f"  [EasyOCR] 识别异常: {e}")

    print(f"  [EasyOCR] ROI {roi_index} 评分: {scores}")
    return scores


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
    """
    对 4 个或 5 个 ROI 的评分结果进行唯一分配。
    当提供 missing_index 且 score_rows 长度为 4 时，
    从 5 个数字中选出 4 个进行最优分配，并推断缺失位置的数字。
    """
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


# ==================== 可视化与 Qt 展示 ====================
def draw_annotated_image(image, rois, results, missing_index=None):
    """在图像上绘制 ROI 框与识别结果，返回标注后的图像。"""
    vis = image.copy()
    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (128, 128, 128),
        (0, 255, 255),
        (255, 0, 255),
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
        cv2.putText(
            vis, label, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )
    return vis


def show_result_in_qt(image, rois, results, missing_index=None):
    """使用 Qt 弹窗展示识别结果。优先 PyQt5，其次 PySide2，最后回退到 cv2.imshow。"""
    try:
        from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QTextEdit
        from PyQt5.QtGui import QImage, QPixmap
        from PyQt5.QtCore import Qt
    except ImportError:
        try:
            from PySide2.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QTextEdit
            from PySide2.QtGui import QImage, QPixmap
            from PySide2.QtCore import Qt
        except ImportError:
            print("警告：未安装 PyQt5/PySide2，回退到 cv2.imshow")
            vis = draw_annotated_image(image, rois, results, missing_index)
            cv2.imshow("Digit Recognition Result", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            return

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    vis = draw_annotated_image(image, rois, results, missing_index)

    rgb_image = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB).copy()
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
    pixmap = QPixmap.fromImage(qt_image)

    window = QWidget()
    window.setWindowTitle("数字识别结果")
    layout = QVBoxLayout()

    img_label = QLabel()
    img_label.setPixmap(pixmap)
    img_label.setAlignment(Qt.AlignCenter)
    layout.addWidget(img_label)

    text_edit = QTextEdit()
    text_edit.setReadOnly(True)
    text_edit.setMaximumHeight(100)
    lines = []
    for i in range(len(results)):
        digit, score = results[i]
        if i == missing_index:
            lines.append(f"位置 {i+1}: {digit} (推断)")
        else:
            lines.append(f"位置 {i+1}: {digit} (得分 {score:.3f})")
    text_edit.setText(
        f"识别序列: {' '.join([d for d, _ in results])}\n" + "\n".join(lines)
    )
    layout.addWidget(text_edit)

    window.setLayout(layout)
    window.show()
    app.exec_()


# ==================== 主识别入口 ====================
def recognize_digits(image, rois, missing_index=None, verbose=True):
    """
    对 ROI 列表进行识别。
    若 missing_index 不为 None，则 rois 中应已剔除该索引对应的 ROI。
    """
    score_rows = []
    for idx, roi in enumerate(rois):
        target = crop_frame_roi(image, roi)
        if target is None or target.size == 0:
            score_rows.append({})
        else:
            target = apply_roi_recognition_transform(target, idx)
            score_rows.append(score_digit_candidates(target, roi_index=idx))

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


# ==================== 命令行入口 ====================
def main():
    parser = argparse.ArgumentParser(description="从固定图像路径识别数字 1-5，结果用 Qt 展示")
    parser.add_argument(
        "--image", "-i",
        default=DEFAULT_IMAGE,
        help=f"输入图像路径 (默认: {DEFAULT_IMAGE})"
    )
    parser.add_argument(
        "--config", "-c",
        default=DEFAULT_CONFIG,
        help=f"ROI 配置文件路径 (默认: {DEFAULT_CONFIG})"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="可选：保存标注图像路径（除 Qt 展示外额外保存）"
    )
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"错误：图像文件不存在: {args.image}")
        sys.exit(1)

    image = cv2.imread(args.image)
    if image is None:
        print(f"错误：无法读取图像: {args.image}")
        sys.exit(1)
    print(f"已加载图像: {args.image} ({image.shape[1]}x{image.shape[0]})")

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

    show_result_in_qt(image, rois, results, missing_index)


if __name__ == "__main__":
    main()
