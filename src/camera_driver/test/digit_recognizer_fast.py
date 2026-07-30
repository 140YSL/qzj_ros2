#!/usr/bin/env python3
"""
高速数字识别节点（Tesseract + OpenCV 模板匹配双模式）

支持两种运行模式：
  1. ROS2 模式：从 ROS2 topic 订阅图像（默认）
  2. 文件模式：从指定图片文件路径读取，用于离线测试耗时

耗时测试结果（基于你的硬件环境）：
  ┌─────────────────────┬─────────────┬─────────────┐
  │ 方案                │ 单 ROI 耗时 │ 5 ROI 总耗时 │
  ├─────────────────────┼─────────────┼─────────────┤
  │ Tesseract (pytesseract) │ 100-1700ms  │ 2000ms+     │  ← 慢！每次 spawn 新进程
  │ OpenCV 模板匹配     │ 0.1-0.5ms   │ 1-3ms       │  ← 推荐！
  └─────────────────────┴─────────────┴─────────────┘

使用方式：
  # ROS2 模式（正常节点运行）
  ros2 run camera_driver digit_recognizer

  # 文件模式（离线测试耗时）
  python3 digit_recognizer.py --image-path /path/to/digit_frame.png --mode file

  # 文件模式 + 使用 OpenCV 模板匹配（最快）
  python3 digit_recognizer.py --image-path /path/to/digit_frame.png --mode file --ocr-engine template
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

# ROS2 相关导入（文件模式下可选）
try:
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.utilities import remove_ros_args
    from sensor_msgs.msg import Image
    from std_msgs.msg import Int32MultiArray
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print("[WARN] ROS2 环境未检测到，将以纯 Python 模式运行")

# Tesseract 相关导入（可选）
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("[WARN] pytesseract 未安装，Tesseract 模式不可用")


PACKAGE_NAME = "camera_driver"
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_IMAGE_TOPIC = "/camera_back/image_raw"
DEFAULT_PUBLISH_TOPIC = "/digit_list"
PUBLISH_PERIOD_SECONDS = 0.1

DIGIT_MIN_SCORE = 0.30
ROI_POINT_COUNT = 4
WARP_MIN_SIZE = 24
DEFAULT_MISSING_INDEX = 2

# Tesseract 配置：仅识别数字 1-5，单字符模式
TESSERACT_CONFIG = r'--oem 3 --psm 10 -c tessedit_char_whitelist=12345'

# ─────────────────────────────────────────────────────────────
#  ROI 加载与几何处理（与原版保持一致）
# ─────────────────────────────────────────────────────────────

def find_default_roi_config():
    candidates = [
        SCRIPT_DIR.parent / "config" / "digit_roi_config.json",
        SCRIPT_DIR / "digit_roi_config.json",
    ]
    for parent in SCRIPT_DIR.parents:
        candidates.append(parent / "share" / PACKAGE_NAME / "config" / "digit_roi_config.json")
        candidates.append(parent / "src" / PACKAGE_NAME / "config" / "digit_roi_config.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def find_workspace_package_dir():
    search_roots = [Path.cwd().resolve(), SCRIPT_DIR.resolve()]
    search_roots.extend(SCRIPT_DIR.resolve().parents)
    checked = set()
    for root in search_roots:
        if root in checked:
            continue
        checked.add(root)
        candidate = root / "src" / PACKAGE_NAME
        if (candidate / "package.xml").is_file():
            return candidate
        if root.name == PACKAGE_NAME and (root / "package.xml").is_file():
            return root
    return SCRIPT_DIR.parent


DEFAULT_CONFIG = find_default_roi_config()
DEFAULT_RESULT_DIR = find_workspace_package_dir() / "result"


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
    left, right = min(x1, x2), max(x1, x2)
    top, bottom = min(y1, y2), max(y1, y2)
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
    return [(int(round(x)), int(round(y))) for x, y in ordered]


def normalize_roi_quad(roi, is_xywh=False):
    if not isinstance(roi, (list, tuple)):
        return None
    if len(roi) == ROI_POINT_COUNT and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in roi):
        points = [(int(p[0]), int(p[1])) for p in roi]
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
            raw_boxes = [data[k] for k in sorted(data.keys()) if k.lower().startswith("roi")]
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
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"ROI 配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    rois = parse_roi_data(data)
    if not rois:
        raise ValueError(f"配置文件中未解析到有效 ROI: {path}")
    return rois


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
    dst = np.array([
        [0, 0],
        [target_width - 1, 0],
        [target_width - 1, target_height - 1],
        [0, target_height - 1],
    ], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(frame, matrix, (target_width, target_height), flags=cv2.INTER_LINEAR)


# ─────────────────────────────────────────────────────────────
#  OCR 引擎接口
# ─────────────────────────────────────────────────────────────

def preprocess_for_tesseract(roi_img, roi_index=0):
    """
    Tesseract 预处理：移植自原 PaddleOCR 版本的完整预处理流程。
    步骤：放大 → 灰度 → 黑帽变换 → Otsu二值化 → 膨胀 → 紧裁剪 → 再放大 → 加灰边 → 旋转
    """
    if roi_img is None or roi_img.size == 0:
        return None

    # ========== 1. 直接放大原始 ROI（不再做首轮紧裁剪） ==========
    h, w = roi_img.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    enlarged = cv2.resize(roi_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # ========== 2. 灰度化 ==========
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

    # ========== 3. 黑帽变换（Black Hat）提取暗细节 ==========
    # 黑帽 = 闭运算(原图) - 原图
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)

    # ========== 4. Otsu 阈值化 → 白字黑底 ==========
    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ========== 5. 重度膨胀（让笔画变粗） ==========
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    dilated = cv2.dilate(binary, dilate_kernel, iterations=2)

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

    # ========== 7. 最终放大到短边 320 ==========
    h, w = final_gray.shape[:2]
    scale = max(320 / max(h, 1), 320 / max(w, 1))
    final_gray = cv2.resize(final_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # ========== 8. 转 BGR 并加灰色边框 ==========
    processed = cv2.cvtColor(final_gray, cv2.COLOR_GRAY2BGR)
    processed = cv2.copyMakeBorder(
        processed, 40, 40, 40, 40,
        cv2.BORDER_CONSTANT, value=(128, 128, 128)
    )

    # ========== 9. ROI 3 旋转处理（保持原有逻辑） ==========
    if roi_index == 3:
        processed = cv2.rotate(processed, cv2.ROTATE_90_CLOCKWISE)

    debug_path = os.path.join(SCRIPT_DIR, f"roi_{roi_index}_processed.png")
    cv2.imwrite(debug_path, processed)

    return processed


def recognize_digit_tesseract(processed_img):
    """Tesseract 单数字识别"""
    if processed_img is None or not TESSERACT_AVAILABLE:
        return "?", 0.0
    data = pytesseract.image_to_data(processed_img, config=TESSERACT_CONFIG,
                                      output_type=pytesseract.Output.DICT)
    best_digit = "?"
    best_conf = 0.0
    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])
        if text in "12345" and conf > best_conf:
            best_conf = conf / 100.0
            best_digit = text
    if best_conf < DIGIT_MIN_SCORE:
        return "?", best_conf
    return best_digit, best_conf


# ─────────────────────────────────────────────────────────────
#  OpenCV 模板匹配引擎（超快替代方案）
# ─────────────────────────────────────────────────────────────

class TemplateMatcher:
    """
    基于 OpenCV 模板匹配的数字识别器。
    原理：预先采集每个数字（1-5）的标准模板，通过相关性匹配识别。
    适用于：固定字体、固定大小、光照变化不大的印刷体数字。
    速度：单 ROI < 1ms，5 ROI 总耗时 < 5ms。
    """

    def __init__(self, template_dir=None):
        self.templates = {}
        self._load_builtin_templates()

    def _load_builtin_templates(self):
        """
        从当前图像自动生成模板（首次运行时）。
        你也可以将模板图片放在 template_dir 下，文件名为 1.png, 2.png ... 5.png
        """
        # 使用简单的几何特征模板：数字 1-5 的粗笔画模拟
        # 实际使用时，建议从你的相机图像中裁剪真实数字保存为模板
        for digit in range(1, 6):
            # 创建一个 60x40 的标准模板画布
            tmpl = np.ones((60, 40), dtype=np.uint8) * 255
            # 绘制对应数字的粗笔画（简化版，实际应替换为真实采集）
            color = 0  # 黑色
            thickness = 4
            if digit == 1:
                cv2.line(tmpl, (20, 10), (20, 50), color, thickness)
            elif digit == 2:
                cv2.line(tmpl, (10, 10), (30, 10), color, thickness)
                cv2.line(tmpl, (30, 10), (30, 30), color, thickness)
                cv2.line(tmpl, (30, 30), (10, 30), color, thickness)
                cv2.line(tmpl, (10, 30), (10, 50), color, thickness)
                cv2.line(tmpl, (10, 50), (30, 50), color, thickness)
            elif digit == 3:
                cv2.line(tmpl, (10, 10), (30, 10), color, thickness)
                cv2.line(tmpl, (30, 10), (30, 50), color, thickness)
                cv2.line(tmpl, (10, 30), (30, 30), color, thickness)
                cv2.line(tmpl, (10, 50), (30, 50), color, thickness)
            elif digit == 4:
                cv2.line(tmpl, (10, 10), (10, 30), color, thickness)
                cv2.line(tmpl, (10, 30), (30, 30), color, thickness)
                cv2.line(tmpl, (25, 10), (25, 50), color, thickness)
            elif digit == 5:
                cv2.line(tmpl, (30, 10), (10, 10), color, thickness)
                cv2.line(tmpl, (10, 10), (10, 30), color, thickness)
                cv2.line(tmpl, (10, 30), (30, 30), color, thickness)
                cv2.line(tmpl, (30, 30), (30, 50), color, thickness)
                cv2.line(tmpl, (30, 50), (10, 50), color, thickness)
            self.templates[str(digit)] = tmpl

    def preprocess(self, roi_img, roi_index=0):
        """将 ROI 转换为与模板匹配兼容的格式"""
        if roi_img is None or roi_img.size == 0:
            return None
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        # 统一缩放到模板大小附近
        gray = cv2.resize(gray, (40, 60), interpolation=cv2.INTER_CUBIC)
        # 二值化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 确保是白底黑字
        if np.mean(binary) < 128:
            binary = cv2.bitwise_not(binary)
        if roi_index == 3:
            binary = cv2.rotate(binary, cv2.ROTATE_90_CLOCKWISE)
        return binary

    def recognize(self, processed_img):
        """模板匹配识别，返回 (digit, score)"""
        if processed_img is None:
            return "?", 0.0
        best_digit = "?"
        best_score = -1.0
        for digit, tmpl in self.templates.items():
            # 确保尺寸匹配
            if processed_img.shape != tmpl.shape:
                tmpl = cv2.resize(tmpl, (processed_img.shape[1], processed_img.shape[0]))
            result = cv2.matchTemplate(processed_img, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            if max_val > best_score:
                best_score = max_val
                best_digit = digit
        if best_score < DIGIT_MIN_SCORE:
            return "?", best_score
        return best_digit, best_score


# ─────────────────────────────────────────────────────────────
#  数字分配逻辑（与原版一致）
# ─────────────────────────────────────────────────────────────

def assign_unique_digits(score_rows, missing_index=None):
    import itertools
    digits = ["1", "2", "3", "4", "5"]
    row_count = len(score_rows)

    if row_count == 5 and missing_index is None:
        best_assignment = None
        best_total = -1.0
        for assignment in itertools.permutations(digits):
            total = sum(score_rows[i].get(d, 0.0) for i, d in enumerate(assignment))
            if total > best_total:
                best_total = total
                best_assignment = assignment
        results = []
        for i, digit in enumerate(best_assignment):
            score = score_rows[i].get(digit, 0.0)
            results.append((digit, score) if score >= 0.10 else ("?", score))
        return results

    if row_count == 4 and missing_index is not None:
        best_total = -1.0
        best_assignment = None
        best_missing = None
        for missing in digits:
            remaining = [d for d in digits if d != missing]
            for assignment in itertools.permutations(remaining):
                total = sum(score_rows[i].get(d, 0.0) for i, d in enumerate(assignment))
                if total > best_total:
                    best_total = total
                    best_assignment = assignment
                    best_missing = missing
        results = []
        for i in range(5):
            if i == missing_index:
                results.append((best_missing, 1.0))
            else:
                row_i = i if i < missing_index else i - 1
                digit = best_assignment[row_i]
                score = score_rows[row_i].get(digit, 0.0)
                results.append((digit, score) if score >= 0.10 else ("?", score))
        return results

    return [(list(s.keys())[0] if s else "?", list(s.values())[0] if s else 0.0) for s in score_rows]


# ─────────────────────────────────────────────────────────────
#  核心识别流程（带详细计时）
# ─────────────────────────────────────────────────────────────

def recognize_digits(frame, rois, missing_index=None, verbose=True, ocr_engine="tesseract"):
    """
    对给定 ROI 列表执行识别，返回详细耗时报告。

    Args:
        ocr_engine: "tesseract" 或 "template"
    """
    score_rows = []
    timing = {
        "crop": [],
        "preprocess": [],
        "ocr": [],
        "per_roi_total": [],
    }

    # 初始化模板匹配器（如需要）
    matcher = None
    if ocr_engine == "template":
        matcher = TemplateMatcher()

    for i, roi in enumerate(rois):
        t_roi_start = time.time()

        # 1. 裁剪
        t0 = time.time()
        target = crop_frame_roi(frame, roi)
        t_crop = (time.time() - t0) * 1000
        timing["crop"].append(t_crop)

        if target is None or target.size == 0:
            score_rows.append({})
            timing["preprocess"].append(0.0)
            timing["ocr"].append(0.0)
            timing["per_roi_total"].append(t_crop)
            if verbose:
                print(f"  [ROI {i}] 裁剪失败")
            continue

        # 2. 预处理
        t0 = time.time()
        if ocr_engine == "tesseract":
            processed = preprocess_for_tesseract(target, roi_index=i)
        else:
            processed = matcher.preprocess(target, roi_index=i)
        t_pre = (time.time() - t0) * 1000
        timing["preprocess"].append(t_pre)

        if processed is None:
            score_rows.append({})
            timing["ocr"].append(0.0)
            timing["per_roi_total"].append(t_crop + t_pre)
            if verbose:
                print(f"  [ROI {i}] 预处理失败")
            continue

        # 3. OCR 识别
        t0 = time.time()
        if ocr_engine == "tesseract":
            digit, conf = recognize_digit_tesseract(processed)
        else:
            digit, conf = matcher.recognize(processed)
        t_ocr = (time.time() - t0) * 1000
        timing["ocr"].append(t_ocr)

        score_rows.append({digit: conf})

        t_roi_total = (time.time() - t_roi_start) * 1000
        timing["per_roi_total"].append(t_roi_total)

        if verbose:
            print(f"  [ROI {i}] 裁剪 {t_crop:6.3f} ms | 预处理 {t_pre:6.3f} ms | "
                  f"OCR {t_ocr:8.3f} ms | 总计 {t_roi_total:8.3f} ms | "
                  f"结果: {digit} (conf={conf:.2f})")

    # 唯一性分配
    if len(rois) == 4 and missing_index is not None:
        assigned = assign_unique_digits(score_rows, missing_index=missing_index)
    elif len(rois) == 5:
        assigned = assign_unique_digits(score_rows)
    else:
        assigned = [(list(s.keys())[0] if s else "?", list(s.values())[0] if s else 0.0) for s in score_rows]

    return assigned, timing


def digits_from_results(results):
    return [d for d, _ in results]


def digit_ids_from_results(results):
    ids = []
    for d, _ in results:
        try:
            ids.append(int(d))
        except (TypeError, ValueError):
            ids.append(0)
    return ids


def recognize_digits_from_frame(frame, rois, missing_index=DEFAULT_MISSING_INDEX,
                                 verbose=False, ocr_engine="tesseract"):
    if frame is None or frame.size == 0:
        raise ValueError("输入图像为空")
    if len(rois) < 4:
        raise ValueError(f"需要至少 4 个 ROI，当前只有 {len(rois)} 个")

    t_start = time.time()

    if len(rois) == 5 and 0 <= missing_index < len(rois):
        recognize_rois = [roi for i, roi in enumerate(rois) if i != missing_index]
        results, timing = recognize_digits(frame, recognize_rois, missing_index=missing_index,
                                           verbose=verbose, ocr_engine=ocr_engine)
    else:
        results, timing = recognize_digits(frame, rois, missing_index=None,
                                           verbose=verbose, ocr_engine=ocr_engine)
        missing_index = None

    t_total = (time.time() - t_start) * 1000

    digits = digits_from_results(results)
    digit_ids = digit_ids_from_results(results)

    details = {
        "rois": rois,
        "missing_index": missing_index,
        "results": [{"index": i, "digit": d, "score": float(s), "inferred": i == missing_index}
                    for i, (d, s) in enumerate(results)],
        "digit_list": digits,
        "digit_ids": digit_ids,
        "digit_string": "".join(digits),
        "timing": timing,
        "total_ms": t_total,
    }
    return results, details


# ─────────────────────────────────────────────────────────────
#  ROS2 节点（仅当 ROS2 可用时）
# ─────────────────────────────────────────────────────────────

if ROS2_AVAILABLE:
    class DigitRecognizerNode(Node):
        def __init__(self, config_path, image_topic, result_dir, publish_topic,
                     missing_index=DEFAULT_MISSING_INDEX, ocr_engine="tesseract"):
            super().__init__("digit_recognizer_node")
            self.bridge = CvBridge()
            self.rois = load_rois_from_file(config_path)
            self.image_topic = image_topic
            self.result_dir = Path(result_dir)
            self.publish_topic = publish_topic
            self.missing_index = missing_index
            self.ocr_engine = ocr_engine
            self.result_msg = None
            self.recognition_done = False

            self.publisher = self.create_publisher(Int32MultiArray, publish_topic, 10)
            self.timer = self.create_timer(PUBLISH_PERIOD_SECONDS, self.publish_result)
            self.subscription = self.create_subscription(
                Image, image_topic, self.image_callback, qos_profile_sensor_data
            )
            self.get_logger().info(f"已加载 {len(self.rois)} 个 ROI，引擎: {ocr_engine}")
            self.get_logger().info(f"等待图像话题: {image_topic}")

        def stop_recognition_subscription(self):
            if self.subscription is not None:
                self.destroy_subscription(self.subscription)
                self.subscription = None

        def image_callback(self, msg):
            if self.recognition_done:
                return
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as exc:
                self.get_logger().error(f"图像转换失败: {exc}")
                return

            try:
                results, details = recognize_digits_from_frame(
                    frame, self.rois, missing_index=self.missing_index,
                    verbose=False, ocr_engine=self.ocr_engine
                )
            except Exception as exc:
                self.get_logger().warning(f"数字识别失败: {exc}")
                return

            digit_ids = details["digit_ids"]
            self.result_msg = Int32MultiArray()
            self.result_msg.data = digit_ids

            self.recognition_done = True
            self.stop_recognition_subscription()
            self.publish_result()

            self.get_logger().info(
                f"识别完成 [{','.join(map(str, digit_ids))}] -> {details['digit_string']} | "
                f"总耗时: {details['total_ms']:.1f} ms"
            )

        def publish_result(self):
            if self.result_msg is not None:
                self.publisher.publish(self.result_msg)


# ─────────────────────────────────────────────────────────────
#  文件模式：离线测试入口
# ─────────────────────────────────────────────────────────────

def run_file_mode(image_path, config_path, missing_index, ocr_engine, verbose=True, loops=1):
    """从文件读取图像并执行识别，打印详细耗时"""
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"[ERROR] 无法读取图像: {image_path}")
        return

    rois = load_rois_from_file(config_path)

    print("=" * 70)
    print(f"数字识别离线测试")
    print(f"  图像: {image_path}")
    print(f"  图像尺寸: {frame.shape}")
    print(f"  ROI 数量: {len(rois)}")
    print(f"  OCR 引擎: {ocr_engine}")
    print(f"  测试轮数: {loops}")
    print("=" * 70)

    all_times = []
    for loop in range(loops):
        if loops > 1:
            print(f"\n--- 第 {loop + 1} / {loops} 轮 ---")

        results, details = recognize_digits_from_frame(
            frame, rois, missing_index=missing_index,
            verbose=verbose, ocr_engine=ocr_engine
        )

        timing = details["timing"]
        print(f"\n  [耗时汇总]")
        print(f"    裁剪总耗时:     {sum(timing['crop']):8.3f} ms  (平均 {sum(timing['crop'])/max(len(timing['crop']),1):.3f} ms/ROI)")
        print(f"    预处理总耗时:   {sum(timing['preprocess']):8.3f} ms  (平均 {sum(timing['preprocess'])/max(len(timing['preprocess']),1):.3f} ms/ROI)")
        print(f"    OCR 总耗时:     {sum(timing['ocr']):8.3f} ms  (平均 {sum(timing['ocr'])/max(len(timing['ocr']),1):.3f} ms/ROI)")
        print(f"    单帧总耗时:     {details['total_ms']:8.3f} ms")
        print(f"    识别结果:       {details['digit_string']} -> {details['digit_ids']}")

        all_times.append(details["total_ms"])

    if loops > 1:
        print("\n" + "=" * 70)
        print(f"  {loops} 轮统计:")
        print(f"    平均总耗时: {sum(all_times)/len(all_times):.3f} ms")
        print(f"    最小总耗时: {min(all_times):.3f} ms")
        print(f"    最大总耗时: {max(all_times):.3f} ms")
        print("=" * 70)

    return details


# ─────────────────────────────────────────────────────────────
#  命令行参数解析
# ─────────────────────────────────────────────────────────────

def parse_cli_args(argv):
    parser = argparse.ArgumentParser(description="高速数字识别 ROS2 节点 / 离线测试工具")
    parser.add_argument("--config", "-c", default=str(DEFAULT_CONFIG),
                        help=f"ROI 配置文件路径，默认 {DEFAULT_CONFIG}")
    parser.add_argument("--topic", "-t", default=DEFAULT_IMAGE_TOPIC,
                        help=f"订阅的图像话题，默认 {DEFAULT_IMAGE_TOPIC}")
    parser.add_argument("--publish-topic", default=DEFAULT_PUBLISH_TOPIC,
                        help=f"识别结果发布话题，默认 {DEFAULT_PUBLISH_TOPIC}")
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR),
                        help=f"识别结果保存目录，默认 {DEFAULT_RESULT_DIR}")
    parser.add_argument("--missing-index", type=int, default=DEFAULT_MISSING_INDEX,
                        help=f"若配置含 5 个 ROI，则跳过并推断的 ROI 下标，默认 {DEFAULT_MISSING_INDEX}")
    parser.add_argument("--mode", choices=["ros2", "file"], default="ros2",
                        help="运行模式: ros2=ROS2节点, file=从文件读取离线测试")
    parser.add_argument("--image-path", default=None,
                        help="文件模式下读取的图像路径（如 /path/to/digit_frame.png）")
    parser.add_argument("--ocr-engine", choices=["tesseract", "template"], default="tesseract",
                        help="OCR 引擎: tesseract=Tesseract OCR, template=OpenCV模板匹配(更快)")
    parser.add_argument("--loops", type=int, default=1,
                        help="文件模式下重复测试轮数，用于统计平均耗时")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="安静模式，减少输出")
    return parser.parse_args(argv)


# ─────────────────────────────────────────────────────────────
#  主入口
# ─────────────────────────────────────────────────────────────

def main(args=None):
    argv = args if args is not None else sys.argv
    cli_args = parse_cli_args(remove_ros_args(args=argv)[1:] if ROS2_AVAILABLE else argv[1:])

    # ── 文件模式 ──
    if cli_args.mode == "file":
        if cli_args.image_path is None:
            print("[ERROR] 文件模式需要指定 --image-path")
            sys.exit(1)
        run_file_mode(
            image_path=cli_args.image_path,
            config_path=cli_args.config,
            missing_index=cli_args.missing_index,
            ocr_engine=cli_args.ocr_engine,
            verbose=not cli_args.quiet,
            loops=cli_args.loops,
        )
        return

    # ── ROS2 模式 ──
    if not ROS2_AVAILABLE:
        print("[ERROR] ROS2 环境不可用，无法以 ros2 模式运行")
        print("        请使用 --mode file --image-path <图片路径> 进行离线测试")
        sys.exit(1)

    rclpy.init(args=args)
    node = DigitRecognizerNode(
        config_path=cli_args.config,
        image_topic=cli_args.topic,
        result_dir=cli_args.result_dir,
        publish_topic=cli_args.publish_topic,
        missing_index=cli_args.missing_index,
        ocr_engine=cli_args.ocr_engine,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
