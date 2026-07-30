#!/usr/bin/env python3
"""数字识别 ROS2 节点。"""

import argparse
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("FLAGS_enable_pir_api", "0")

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from std_msgs.msg import Int32MultiArray


PACKAGE_NAME = "camera_driver"
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_IMAGE_TOPIC = "/camera_back/image_raw"
DEFAULT_PUBLISH_TOPIC = "/digit_list"
PUBLISH_PERIOD_SECONDS = 0.1

DIGIT_MIN_SCORE = 0.16
UNIQUE_DIGIT_MIN_SCORE = 0.10
ROI_POINT_COUNT = 4
WARP_MIN_SIZE = 24
DEFAULT_MISSING_INDEX = 2


# ==================== TextRecognition 全局单例（来自文件一）====================
_rec = None

def get_recognizer():
    global _rec
    if _rec is None:
        from paddleocr import TextRecognition
        print("  [TextRecognition] 首次初始化，加载模型中...")
        _rec = TextRecognition()
        print("  [TextRecognition] 初始化完成。")
    return _rec


# ==================== 路径工具（保留文件二原样）====================
def find_default_roi_config():
    """定位默认的数字 ROI 配置文件。"""
    candidates = [
        SCRIPT_DIR.parent / "config" / "digit_roi_config.json",
        SCRIPT_DIR / "digit_roi_config.json",
    ]

    for parent in SCRIPT_DIR.parents:
        candidates.append(
            parent / "share" / PACKAGE_NAME / "config" / "digit_roi_config.json"
        )
        candidates.append(
            parent / "src" / PACKAGE_NAME / "config" / "digit_roi_config.json"
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


def find_workspace_package_dir():
    """尽量定位工作空间内的 src/camera_driver 目录。"""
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


# ==================== ROI 工具函数（保留文件二原样）====================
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
                data[key]
                for key in sorted(data.keys())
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
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"ROI 配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    rois = parse_roi_data(data)
    if not rois:
        raise ValueError(f"配置文件中未解析到有效 ROI: {path}")
    return rois


def crop_frame_roi(frame, roi):
    """根据四边形 ROI 裁剪并透视校正图像区域。"""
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
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(
        frame,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_LINEAR,
    )


# ==================== 预处理核心（来自文件一）====================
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


# ==================== Batch 结果解析（来自文件一）====================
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


# ==================== 评分与分配（保留文件二原样）====================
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
    row_count = len(score_rows)

    if row_count == 5 and missing_index is None:
        best_assignment = None
        best_total = -1.0
        for assignment in itertools.permutations(digits):
            total = sum(
                score_rows[index].get(digit, 0.0)
                for index, digit in enumerate(assignment)
            )
            if total > best_total:
                best_total = total
                best_assignment = assignment
        results = []
        for index, digit in enumerate(best_assignment):
            score = score_rows[index].get(digit, 0.0)
            if score < UNIQUE_DIGIT_MIN_SCORE:
                results.append(("?", score))
            else:
                results.append((digit, score))
        return results

    if row_count == 4 and missing_index is not None:
        best_total = -1.0
        best_assignment = None
        best_missing = None
        for missing in digits:
            remaining = [digit for digit in digits if digit != missing]
            for assignment in itertools.permutations(remaining):
                total = sum(
                    score_rows[index].get(digit, 0.0)
                    for index, digit in enumerate(assignment)
                )
                if total > best_total:
                    best_total = total
                    best_assignment = assignment
                    best_missing = missing
        results = []
        for index in range(5):
            if index == missing_index:
                results.append((best_missing, 1.0))
            else:
                row_index = index if index < missing_index else index - 1
                digit = best_assignment[row_index]
                score = score_rows[row_index].get(digit, 0.0)
                if score < UNIQUE_DIGIT_MIN_SCORE:
                    results.append(("?", score))
                else:
                    results.append((digit, score))
        return results

    return [best_digit_from_scores(scores) for scores in score_rows]


# ==================== 可视化（保留文件二原样）====================
def draw_annotated_image(frame, rois, results, missing_index=None):
    annotated = frame.copy()
    colors = [
        (0, 255, 0),
        (255, 0, 0),
        (128, 128, 128),
        (0, 255, 255),
        (255, 0, 255),
    ]
    for index, roi in enumerate(rois):
        if roi is None or index >= len(results):
            continue
        pts = np.array(roi, dtype=np.int32)
        color = colors[index % len(colors)]
        cv2.polylines(annotated, [pts], True, color, 2)
        digit, score = results[index]
        label = f"{digit} (推断)" if index == missing_index else f"{digit} ({score:.2f})"
        x = int(pts[:, 0].min())
        y = int(pts[:, 1].min()) - 10
        cv2.putText(
            annotated,
            label,
            (x, max(y, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    digit_text = ",".join(result[0] for result in results)
    cv2.rectangle(
        annotated,
        (0, annotated.shape[0] - 50),
        (annotated.shape[1], annotated.shape[0]),
        (30, 30, 30),
        -1,
    )
    cv2.putText(
        annotated,
        f"digit_list: [{digit_text}]",
        (12, annotated.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    return annotated


# ==================== 核心识别函数（已改为 batch 模式）====================
def recognize_digits(frame, rois, missing_index=None, verbose=True, debug_dir=None):
    """对给定 ROI 列表执行识别（batch 模式，来自文件一）。"""
    processed_list = []
    for idx, roi in enumerate(rois):
        target = crop_frame_roi(frame, roi)
        if target is None or target.size == 0:
            processed_list.append(None)
            if verbose:
                print(f"  [ROI {idx}] 裁剪失败")
            continue

        processed = preprocess_roi(target, roi_index=idx)
        processed_list.append(processed)

        if debug_dir is not None:
            debug_path = Path(debug_dir) / f"roi_{idx}_processed.png"
            debug_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_path), processed)
            if verbose:
                print(f"  [DEBUG] ROI {idx} 预处理完成，保存至: {debug_path}")

    # ===== 以下为文件一的核心 batch 识别逻辑 =====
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
        except Exception as exc:
            print(f"  [TextRecognition] 识别异常: {exc}")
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
    for index, (digit, score) in enumerate(assigned):
        results.append((digit, score))
        if verbose:
            tag = " (推断位)" if index == missing_index else ""
            print(f"位置 {index + 1}{tag}: Digit = {digit}, Score = {score:.3f}")
    return results


def digits_from_results(results):
    return [digit for digit, _ in results]


def digit_ids_from_results(results):
    digit_ids = []
    for digit, _ in results:
        try:
            digit_ids.append(int(digit))
        except (TypeError, ValueError):
            digit_ids.append(0)
    return digit_ids


def recognize_digits_from_frame(
    frame,
    rois,
    missing_index=DEFAULT_MISSING_INDEX,
    verbose=False,
    debug_dir=None,
):
    """从 OpenCV 图像帧中识别数字序列。"""
    if frame is None or frame.size == 0:
        raise ValueError("输入图像为空")
    if len(rois) < 4:
        raise ValueError(f"需要至少 4 个 ROI，当前只有 {len(rois)} 个")

    if len(rois) == 5 and 0 <= missing_index < len(rois):
        recognize_rois = [roi for index, roi in enumerate(rois) if index != missing_index]
        results = recognize_digits(
            frame,
            recognize_rois,
            missing_index=missing_index,
            verbose=verbose,
            debug_dir=debug_dir,
        )
    else:
        results = recognize_digits(
            frame,
            rois,
            missing_index=None,
            verbose=verbose,
            debug_dir=debug_dir,
        )
        missing_index = None

    digits = digits_from_results(results)
    digit_ids = digit_ids_from_results(results)
    digit_string = "".join(digits)

    details = {
        "rois": rois,
        "missing_index": missing_index,
        "results": [
            {
                "index": index,
                "digit": digit,
                "score": float(score),
                "inferred": index == missing_index,
            }
            for index, (digit, score) in enumerate(results)
        ],
        "digit_list": digits,
        "digit_ids": digit_ids,
        "digit_string": digit_string,
    }
    return results, details


def save_recognition_result(result_dir, frame, rois, results, details, source_topic):
    """保存识别结果、原图和标注图。"""
    result_path = Path(result_dir)
    result_path.mkdir(parents=True, exist_ok=True)

    annotated = draw_annotated_image(
        frame,
        rois,
        results,
        missing_index=details.get("missing_index"),
    )

    payload = {
        "recognized_at": datetime.now().isoformat(timespec="seconds"),
        "source_topic": source_topic,
        "digit_list": details["digit_list"],
        "digit_ids": details["digit_ids"],
        "digit_string": details["digit_string"],
        "details": details,
    }

    json_file = result_path / "digit_result.json"
    text_file = result_path / "digit_result.txt"
    raw_image_file = result_path / "digit_frame.png"
    annotated_file = result_path / "digit_result_annotated.png"

    with json_file.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    with text_file.open("w", encoding="utf-8") as file:
        file.write(",".join(str(digit_id) for digit_id in details["digit_ids"]))
        file.write("\n")

    cv2.imwrite(str(raw_image_file), frame)
    cv2.imwrite(str(annotated_file), annotated)

    return {
        "json": str(json_file),
        "text": str(text_file),
        "raw_image": str(raw_image_file),
        "annotated_image": str(annotated_file),
    }


# ==================== ROS2 节点（保留文件二原样）====================
class DigitRecognizerNode(Node):
    """后相机单次数字识别节点。"""

    def __init__(
        self,
        config_path,
        image_topic,
        result_dir,
        publish_topic,
        missing_index=DEFAULT_MISSING_INDEX,
        save_debug=False,
    ):
        super().__init__("digit_recognizer_node")
        self.bridge = CvBridge()
        self.rois = load_rois_from_file(config_path)
        self.image_topic = image_topic
        self.result_dir = Path(result_dir)
        self.publish_topic = publish_topic
        self.missing_index = missing_index
        self.save_debug = save_debug
        self.debug_dir = self.result_dir / "digit_debug" if save_debug else None
        self.result_msg = None
        self.recognition_done = False

        self.publisher = self.create_publisher(
            Int32MultiArray,
            publish_topic,
            10,
        )
        self.timer = self.create_timer(
            PUBLISH_PERIOD_SECONDS,
            self.publish_result,
        )
        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            f"已加载 {len(self.rois)} 个 ROI，等待图像话题: {image_topic}"
        )
        self.get_logger().info(
            f"识别完成后将持续以 10Hz 发布到 {publish_topic}"
        )
        self.get_logger().info(f"结果保存目录: {self.result_dir}")

    def stop_recognition_subscription(self):
        """识别完成后取消图像订阅，避免重复识别。"""
        if self.subscription is not None:
            self.destroy_subscription(self.subscription)
            self.subscription = None

    def image_callback(self, msg):
        """收到首个可识别图像后完成识别并停止继续处理。"""
        if self.recognition_done:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(f"图像转换失败: {exc}")
            return

        try:
            results, details = recognize_digits_from_frame(
                frame,
                self.rois,
                missing_index=self.missing_index,
                verbose=False,
                debug_dir=self.debug_dir,
            )
        except Exception as exc:
            self.get_logger().warning(f"数字识别失败，继续等待下一帧: {exc}")
            return

        digit_ids = details["digit_ids"]
        digit_string = details["digit_string"]

        self.result_msg = Int32MultiArray()
        self.result_msg.data = digit_ids

        saved_files = save_recognition_result(
            self.result_dir,
            frame,
            self.rois,
            results,
            details,
            self.image_topic,
        )

        self.recognition_done = True
        self.stop_recognition_subscription()
        self.publish_result()

        self.get_logger().info(
            f"识别完成，来源 {self.image_topic}，结果 [{','.join(map(str, digit_ids))}] -> {digit_string}"
        )
        self.get_logger().info(
            f"结果文件: {saved_files['text']}, {saved_files['json']}"
        )

        if 0 in digit_ids:
            self.get_logger().warning("结果中包含 0，表示存在未识别出的数字。")

    def publish_result(self):
        """识别完成后固定 10Hz 发布 digit_list。"""
        if self.result_msg is None:
            return
        self.publisher.publish(self.result_msg)


def parse_cli_args(argv):
    """解析节点启动参数。"""
    parser = argparse.ArgumentParser(description="数字识别 ROS2 节点")
    parser.add_argument(
        "--config",
        "-c",
        default=str(DEFAULT_CONFIG),
        help=f"ROI 配置文件路径，默认 {DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--topic",
        "-t",
        default=DEFAULT_IMAGE_TOPIC,
        help=f"订阅的图像话题，默认 {DEFAULT_IMAGE_TOPIC}",
    )
    parser.add_argument(
        "--publish-topic",
        default=DEFAULT_PUBLISH_TOPIC,
        help=f"识别结果发布话题，默认 {DEFAULT_PUBLISH_TOPIC}",
    )
    parser.add_argument(
        "--result-dir",
        default=str(DEFAULT_RESULT_DIR),
        help=f"识别结果保存目录，默认 {DEFAULT_RESULT_DIR}",
    )
    parser.add_argument(
        "--missing-index",
        type=int,
        default=DEFAULT_MISSING_INDEX,
        help=f"若配置含 5 个 ROI，则跳过并推断的 ROI 下标，默认 {DEFAULT_MISSING_INDEX}",
    )
    parser.add_argument(
        "--save-debug",
        action="store_true",
        help="保存每个 ROI 的 OCR 预处理图到 result/digit_debug",
    )
    return parser.parse_args(argv)


def main(args=None):
    """节点入口。"""
    argv = args if args is not None else sys.argv
    cli_args = parse_cli_args(remove_ros_args(args=argv)[1:])

    rclpy.init(args=args)
    node = DigitRecognizerNode(
        config_path=cli_args.config,
        image_topic=cli_args.topic,
        result_dir=cli_args.result_dir,
        publish_topic=cli_args.publish_topic,
        missing_index=cli_args.missing_index,
        save_debug=cli_args.save_debug,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("节点被中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()