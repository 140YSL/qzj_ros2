#!/usr/bin/env python3
"""
digit_recon_paddle_batch.py
批量处理文件夹中的图像，识别数字 1-5，保存标注图像。
"""

import os
os.environ['FLAGS_enable_pir_api'] = '0'

import argparse
import glob
import itertools
import json
import sys
import tempfile

import cv2
import numpy as np


# ==================== 默认路径配置 ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(SCRIPT_DIR, "digit_roi_config.json")

# ==================== 配置常量 ====================
DIGIT_MIN_SCORE = 0.16
UNIQUE_DIGIT_MIN_SCORE = 0.10
ROI_POINT_COUNT = 4
WARP_MIN_SIZE = 24

# ==================== PaddleOCR 全局单例 ====================
_ocr = None

DEBUG_DIR = "../paddle_ocr_debug"
os.makedirs(DEBUG_DIR, exist_ok=True)

def get_ocr():
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        print("  [PaddleOCR] 首次初始化，加载模型中...")
        _ocr = PaddleOCR(
            lang='en',
            enable_mkldnn=False,
            det_db_thresh=0.1,
            det_db_box_thresh=0.21,
        )
        print("  [PaddleOCR] 初始化完成。")
    return _ocr


# ==================== ROI 工具函数（保持不变）====================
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
            raw_boxes = [data[key] for key in sorted(data.keys()) if key.lower().startswith("roi")]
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


# ==================== 图像裁剪（保持不变）====================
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
    dst = np.array([[0, 0], [target_width - 1, 0],
                    [target_width - 1, target_height - 1], [0, target_height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(frame, matrix, (target_width, target_height), flags=cv2.INTER_LINEAR)


# ==================== 预处理与识别核心 ====================
def tight_crop_digit(roi):
    if roi is None or roi.size == 0:
        return roi
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return roi
    max_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_contour)
    if w < 5 or h < 10 or cv2.contourArea(max_contour) < 50:
        return roi
    pad_x = max(int(w * 0.15), 5)
    pad_y = max(int(h * 0.15), 5)
    H, W = roi.shape[:2]
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(W, x + w + pad_x)
    y2 = min(H, y + h + pad_y)
    return roi[y1:y2, x1:x2]


def score_digit_candidates(roi, roi_index=0, debug_dir=DEBUG_DIR):
    if roi is None or roi.size == 0:
        return {str(d): 0.0 for d in range(1, 6)}

    # ========== 1. 直接放大原始 ROI（不再做首轮紧裁剪） ==========
    h, w = roi.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    enlarged = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    debug_path = os.path.join(debug_dir, f"roi_{roi_index}_enlarged.png")
    cv2.imwrite(debug_path, enlarged)

    # ========== 2. 灰度化 ==========
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    debug_path = os.path.join(debug_dir, f"roi_{roi_index}_gray.png")
    cv2.imwrite(debug_path, gray)

    # ========== 3. 黑帽变换（Black Hat）提取暗细节 ==========
    # 黑帽 = 闭运算(原图) - 原图
    # 唯一可调参数是结构元素 kernel 的大小，它决定了"多大尺度的暗区域"会被提取
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)
    debug_path = os.path.join(debug_dir, f"roi_{roi_index}_blackhat.png")
    cv2.imwrite(debug_path, blackhat)

    # ========== 4. Otsu 阈值化 → 白字黑底 ==========
    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    debug_path = os.path.join(debug_dir, f"roi_{roi_index}_binary.png")
    cv2.imwrite(debug_path, binary)

    # ========== 5. 重度膨胀（让笔画变粗） ==========
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    dilated = cv2.dilate(binary, dilate_kernel, iterations=2)
    debug_path = os.path.join(debug_dir, f"roi_{roi_index}_dilated.png")
    cv2.imwrite(debug_path, dilated)

    # ========== 6. 紧裁剪（基于膨胀后的白字区域，去除多余黑边） ==========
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

    debug_path = os.path.join(debug_dir, f"roi_{roi_index}_finalgray.png")
    cv2.imwrite(debug_path, final_gray)

    # ========== 7. 最终放大到短边 320 ==========
    h, w = final_gray.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    final_gray = cv2.resize(final_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # ========== 8. 转 BGR 并加灰色边框 ==========
    processed = cv2.cvtColor(final_gray, cv2.COLOR_GRAY2BGR)
    processed = cv2.copyMakeBorder(processed, 40, 40, 40, 40,
                                   cv2.BORDER_CONSTANT, value=(128, 128, 128))

    if roi_index == 3:
        processed = cv2.rotate(processed, cv2.ROTATE_90_CLOCKWISE)
        print(f"  [DEBUG] ROI {roi_index} 已向右旋转 90°")

    debug_path = os.path.join(debug_dir, f"roi_{roi_index}_processed.png")
    cv2.imwrite(debug_path, processed)
    print(f"  [DEBUG] ROI {roi_index} 处理后图像已保存: {debug_path} ({processed.shape[1]}x{processed.shape[0]})")

    tmp_path = tempfile.mktemp(suffix=".png")
    cv2.imwrite(tmp_path, processed)

    scores = {"1": 0.2, "2": 0.1, "3": 0.1, "4": 0.3, "5": 0.1}

    try:
        ocr = get_ocr()
        result = ocr.predict(tmp_path)
        if result is not None:
            for res in result:
                data = res.json if hasattr(res, 'json') else (res if isinstance(res, dict) else {})
                if isinstance(data, dict) and 'res' in data:
                    data = data['res']
                texts = data.get('rec_texts', []) if isinstance(data, dict) else []
                confs = data.get('rec_scores', []) if isinstance(data, dict) else []
                for text, conf in zip(texts, confs):
                    text = str(text).strip().replace(" ", "")
                    for char in text:
                        if char in scores:
                            scores[char] = max(scores[char], float(conf))
    except Exception as e:
        print(f"  [PaddleOCR] 识别异常: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"  [PaddleOCR] ROI {roi_index} 评分: {scores}")
    return scores


def best_digit_from_scores(scores, min_score=DIGIT_MIN_SCORE):
    if not scores:
        return "?", 0.0
    best_digit, best_score = "?", 0.0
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
        best_assignment, best_total = None, -1.0
        for assignment in itertools.permutations(digits):
            total = sum(score_rows[i].get(digit, 0.0) for i, digit in enumerate(assignment))
            if total > best_total:
                best_total = total
                best_assignment = assignment
        results = []
        for i, digit in enumerate(best_assignment):
            score = score_rows[i].get(digit, 0.0)
            results.append(("?", score) if score < UNIQUE_DIGIT_MIN_SCORE else (digit, score))
        return results

    if n == 4 and missing_index is not None:
        best_total, best_assignment, best_missing = -1.0, None, None
        for missing in digits:
            remaining = [d for d in digits if d != missing]
            for assignment in itertools.permutations(remaining):
                total = sum(score_rows[i].get(digit, 0.0) for i, digit in enumerate(assignment))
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
                results.append(("?", score) if score < UNIQUE_DIGIT_MIN_SCORE else (digit, score))
        return results

    return [best_digit_from_scores(scores) for scores in score_rows]


# ==================== 可视化（保持不变）====================
def draw_annotated_image(image, rois, results, missing_index=None):
    vis = image.copy()
    colors = [(0, 255, 0), (255, 0, 0), (128, 128, 128), (0, 255, 255), (255, 0, 255)]
    for i, roi in enumerate(rois):
        if roi is None:
            continue
        pts = np.array(roi, dtype=np.int32)
        color = colors[i % len(colors)]
        cv2.polylines(vis, [pts], True, color, 2)
        digit, score = results[i]
        label = f"{digit} (推断)" if i == missing_index else f"{digit} ({score:.2f})"
        x = int(pts[:, 0].min())
        y = int(pts[:, 1].min()) - 10
        cv2.putText(vis, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return vis


# ===== 关键修改：增加 debug_dir 参数 =====
def recognize_digits(image, rois, missing_index=None, verbose=True, debug_dir=DEBUG_DIR):
    score_rows = []
    for idx, roi in enumerate(rois):
        target = crop_frame_roi(image, roi)
        if target is None or target.size == 0:
            score_rows.append({})
        else:
            score_rows.append(score_digit_candidates(target, roi_index=idx, debug_dir=debug_dir))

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
            tag = f" (中间-推断)" if i == missing_index else ""
            print(f"  位置 {i + 1}{tag}: Digit = {digit}, Score = {score:.3f}")
    return results


# ==================== 批量处理核心 ====================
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

    for img_path in image_files:
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)

        # 为每张图创建独立的 debug 子目录
        single_debug_dir = os.path.join(DEBUG_DIR, name)
        os.makedirs(single_debug_dir, exist_ok=True)
        print(f"{'='*60}")
        print(f"处理: {filename}")
        print(f"  调试目录: {single_debug_dir}")

        image = cv2.imread(img_path)
        if image is None:
            print(f"  错误：无法读取图像，跳过")
            continue

        missing_index = 2
        rois_recognize = [r for i, r in enumerate(rois) if i != missing_index]

        # ===== 传入当前图的 debug_dir =====
        results = recognize_digits(
            image, rois_recognize,
            missing_index=missing_index,
            verbose=True,
            debug_dir=single_debug_dir
        )

        digits = [d for d, _ in results]
        seq_str = ''.join(digits)
        print(f"\n  最终识别序列: {seq_str}")

        if save_annotated:
            new_name = f"{name}_{seq_str}{ext}"
            save_path = os.path.join(DEBUG_DIR, new_name)
            vis = draw_annotated_image(image, rois, results, missing_index)
            cv2.imwrite(save_path, vis)
            print(f"  标注图像已保存: {save_path}")
        print()
        # break  # 仅处理第一张图像，调试时使用。批量处理时可移除此行。

    print(f"{'='*60}")
    print("批量处理完成！")


# ==================== 命令行入口 ====================
def main():
    parser = argparse.ArgumentParser(description="批量识别文件夹中的数字 1-5")
    parser.add_argument("folder", help="输入图像文件夹路径")
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG, help=f"ROI 配置 (默认: {DEFAULT_CONFIG})")
    parser.add_argument("--no-save", action="store_true", help="仅打印结果，不保存标注图像")
    args = parser.parse_args()

    process_folder(args.folder, args.config, save_annotated=not args.no_save)


if __name__ == "__main__":
    main()