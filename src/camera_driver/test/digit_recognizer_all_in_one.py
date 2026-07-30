#!/usr/bin/env python3
"""
digit_recon_paddle_single.py
单张图像数字识别（4 个 ROI 合并后只做一次 PaddleOCR 识别）。
"""

import os
os.environ['FLAGS_enable_pir_api'] = '0'

import argparse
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


DEBUG_DIR = "../paddle_ocr_debug"
os.makedirs(DEBUG_DIR, exist_ok=True)


# ==================== TextRecognition 全局单例 ====================
_rec = None

def get_recognizer():
    global _rec
    if _rec is None:
        from paddleocr import TextRecognition
        print("  [TextRecognition] 首次初始化，加载模型中...")
        _rec = TextRecognition()
        print("  [TextRecognition] 初始化完成。")
    return _rec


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

# ==================== 预处理核心 ====================
def preprocess_roi(roi_img, roi_index=0):
    """对单个 ROI 进行完整的 PaddleOCR 预处理流程"""
    if roi_img is None or roi_img.size == 0:
        return None

    h, w = roi_img.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    enlarged = cv2.resize(roi_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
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

    h, w = final_gray.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    final_gray = cv2.resize(final_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    processed = cv2.cvtColor(final_gray, cv2.COLOR_GRAY2BGR)
    processed = cv2.copyMakeBorder(processed, 40, 40, 40, 40,
                                   cv2.BORDER_CONSTANT, value=(128, 128, 128))
    if roi_index == 3:
        processed = cv2.rotate(processed, cv2.ROTATE_90_CLOCKWISE)

    debug_path = os.path.join(SCRIPT_DIR, f"roi_{roi_index}_dilated.png")
    cv2.imwrite(debug_path, processed)
    return processed

def parse_batch_rec_result(results, valid_mask, n_rois):
    """batch 识别结果按顺序分配回各 ROI，只保留数字字符"""
    score_rows = [{"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0}
                  for _ in range(n_rois)]

    res_iter = iter(results if results else [])
    for roi_idx in range(n_rois):
        if not valid_mask[roi_idx]:
            continue
        res = next(res_iter, None)
        if res is None:
            continue
        data = res.json if hasattr(res, 'json') else (res if isinstance(res, dict) else {})
        if isinstance(data, dict) and 'res' in data:
            data = data['res']
        text = str(data.get('rec_text', '')).strip().replace(" ", "")
        conf = float(data.get('rec_score', 0.0))
        print(f"  [RAW] ROI {roi_idx}: text='{text}', score={conf:.3f}")
        for char in text:
            if char in score_rows[roi_idx]:
                score_rows[roi_idx][char] = max(score_rows[roi_idx][char], conf)
    return score_rows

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


# ==================== 可视化 ====================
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


def recognize_digits(image, rois, missing_index=None, verbose=True, debug_dir=DEBUG_DIR):
    """4 个 ROI 预处理后，跳过检测，直接 batch 识别"""
    processed_list = []
    for idx, roi in enumerate(rois):
        target = crop_frame_roi(image, roi)
        if target is None or target.size == 0:
            processed_list.append(None)
            if verbose:
                print(f"  [ROI {idx}] 裁剪失败")
            continue

        processed = preprocess_roi(target, roi_index=idx)
        processed_list.append(processed)

        debug_path = os.path.join(debug_dir, f"roi_{idx}_processed.png")
        cv2.imwrite(debug_path, processed)
        if verbose:
            print(f"  [DEBUG] ROI {idx} 预处理完成，保存至: {debug_path}")

    # ===== 以下为改动部分 =====
    valid_mask = [p is not None for p in processed_list]
    valid_imgs = [p for p in processed_list if p is not None]

    if not valid_imgs:
        score_rows = [{"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0}
                      for _ in range(len(rois))]
    else:
        try:
            rec = get_recognizer()
            result = rec.predict(valid_imgs)   # 直接传 numpy 数组列表，一次 batch
            if verbose:
                print(f"  [TextRecognition] batch 识别完成，共 {len(valid_imgs)} 张")
        except Exception as e:
            print(f"  [TextRecognition] 识别异常: {e}")
            result = None

        score_rows = parse_batch_rec_result(result, valid_mask, len(rois))
    # ===== 改动结束，后面的 assign_unique_digits 及输出逻辑完全不变 =====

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


def process_single_image(image_path, config_path, save_annotated=True):
    """处理单张图像并输出识别结果"""
    if not os.path.exists(image_path):
        print(f"[ERROR] 图像文件不存在: {image_path}")
        sys.exit(1)

    try:
        rois = load_rois_from_file(config_path)
    except Exception as e:
        print(f"[ERROR] 加载 ROI 配置失败: {e}")
        sys.exit(1)

    print(f"已加载 {len(rois)} 个 ROI")
    print(f"图像: {image_path}")
    print(f"配置: {config_path}")
    print("=" * 60)

    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] 无法读取图像: {image_path}")
        sys.exit(1)

    # 为当前图像创建 debug 子目录
    name = os.path.splitext(os.path.basename(image_path))[0]
    single_debug_dir = os.path.join(DEBUG_DIR, name)
    os.makedirs(single_debug_dir, exist_ok=True)
    print(f"调试目录: {single_debug_dir}\n")

    missing_index = 2
    rois_recognize = [r for i, r in enumerate(rois) if i != missing_index]

    results = recognize_digits(
        image, rois_recognize,
        missing_index=missing_index,
        verbose=True,
        debug_dir=single_debug_dir
    )

    digits = [d for d, _ in results]
    seq_str = ''.join(digits)
    print(f"\n最终识别序列: {seq_str}")

    if save_annotated:
        ext = os.path.splitext(image_path)[1]
        new_name = f"{name}_{seq_str}{ext}"
        save_path = os.path.join(DEBUG_DIR, new_name)
        vis = draw_annotated_image(image, rois, results, missing_index)
        cv2.imwrite(save_path, vis)
        print(f"标注图像已保存: {save_path}")

    return results


# ==================== 命令行入口 ====================
def main():
    parser = argparse.ArgumentParser(description="单张图像数字识别（4 ROI 合并一次 OCR）")
    parser.add_argument("image", help="输入图像文件路径（如 digit_frame.png）")
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG,
                        help=f"ROI 配置文件路径 (默认: {DEFAULT_CONFIG})")
    parser.add_argument("--no-save", action="store_true",
                        help="仅打印结果，不保存标注图像")
    args = parser.parse_args()

    process_single_image(args.image, args.config, save_annotated=not args.no_save)


if __name__ == "__main__":
    main()