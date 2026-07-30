#!/usr/bin/env python3
"""豆子识别工具与 ROS2 节点。"""

import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import sys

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

ALL_BEAN_TYPES = {"MungBean", "SoyBean", "WhiteBean"}
BEAN_NAME_TO_ID = {
    "WhiteBean": 3,
    "SoyBean": 1,
    "MungBean": 2,
}

COLORS = {
    "MungBean": (0, 255, 0),
    "SoyBean": (0, 255, 255),
    "WhiteBean": (255, 255, 255),
    "Unknown": (128, 128, 128),
}

DEFAULT_IMAGE_TOPICS = [
    "/camera_front/image_raw",
    "/camera_front/imgae_raw",
]
DEFAULT_PUBLISH_TOPIC = "bean_list"
PUBLISH_PERIOD_SECONDS = 0.1

X_THRESHOLD = 0.25
Y_THRESHOLD = 0.25
Z_THRESHOLD = 1.75


def find_default_roi_config():
    """定位默认的豆子 ROI 配置文件。"""
    candidates = [
        SCRIPT_DIR.parent / "config" / "bean_roi_config.json",
        SCRIPT_DIR / "bean_roi_config.json",
    ]

    for parent in SCRIPT_DIR.parents:
        candidates.append(
            parent / "share" / PACKAGE_NAME / "config" / "bean_roi_config.json"
        )
        candidates.append(
            parent / "src" / PACKAGE_NAME / "config" / "bean_roi_config.json"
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


def crop_frame_roi(frame, roi):
    """根据四边形 ROI 裁剪并透视校正图像区域。"""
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

    dst = np.array(
        [
            [0, 0],
            [target_w - 1, 0],
            [target_w - 1, target_h - 1],
            [0, target_h - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(frame, matrix, (target_w, target_h))


def classify_bean_probabilistic(roi_img, verbose=True):
    """
    概率法识别单个 ROI。

    返回:
        (
            primary_color,
            primary_prob,
            secondary_color,
            secondary_prob,
            probs_dict,
            ratios_dict,
        )
    """
    hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
    total_pixels = roi_img.shape[0] * roi_img.shape[1]
    if total_pixels == 0:
        return "Unknown", 0.0, "Unknown", 0.0, {}, {}


    # "green": {"name": "绿豆(MungBean)", "h_min": 29, "h_max": 61, "s_min": 30, "s_max": 130, "v_min": 34, "v_max": 208},
    # "yellow": {"name": "黄豆(SoyBean)", "h_min": 13, "h_max": 31, "s_min": 30, "s_max": 137, "v_min": 114, "v_max": 206},
    green_mask = cv2.inRange(
        hsv, np.array([29, 30, 34]), np.array([61, 130, 208])
    )
    # green_mask = cv2.inRange(
    #     hsv, np.array([31, 23, 70]), np.array([41, 229, 192])
    # )
    yellow_mask = cv2.inRange(
        hsv, np.array([13, 30, 114]), np.array([31, 137, 206])
    )

    kernel = np.ones((5, 5), np.uint8)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)

    green_pixels = cv2.countNonZero(green_mask)
    yellow_pixels = cv2.countNonZero(yellow_mask)

    x_ratio = green_pixels / total_pixels
    y_ratio = yellow_pixels / total_pixels
    z_ratio = max(0.0, 1.0 - x_ratio - y_ratio)

    p_green = x_ratio / X_THRESHOLD
    p_yellow = y_ratio / Y_THRESHOLD
    p_white = z_ratio / Z_THRESHOLD

    probs = {
        "MungBean": p_green,
        "SoyBean": p_yellow,
        "WhiteBean": p_white,
    }
    ratios = {
        "MungBean": x_ratio,
        "SoyBean": y_ratio,
        "WhiteBean": z_ratio,
    }

    sorted_items = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    primary_color, primary_prob = sorted_items[0]
    secondary_color, secondary_prob = sorted_items[1]

    if verbose:
        print(
            f"    占比: 绿{x_ratio * 100:.1f}% 黄{y_ratio * 100:.1f}% "
            f"白{z_ratio * 100:.1f}%"
        )
        print(
            f"    概率: 绿{p_green:.2f} 黄{p_yellow:.2f} 白{p_white:.2f}"
        )
        print(
            f"    初步: {primary_color}({primary_prob:.2f}), "
            f"次大: {secondary_color}({secondary_prob:.2f})"
        )

    return (
        primary_color,
        primary_prob,
        secondary_color,
        secondary_prob,
        probs,
        ratios,
    )


def resolve_conflict(left_result, right_result):
    """若左右初步判断相同，概率大者维持，小者改次大概率。"""
    left_pri, left_pri_p, left_sec, left_sec_p, _, _ = left_result
    right_pri, right_pri_p, right_sec, right_sec_p, _, _ = right_result

    left_final = left_pri
    right_final = right_pri

    if left_pri == right_pri:
        if left_pri_p >= right_pri_p:
            right_final = right_sec
            info = (
                f"冲突: 同={left_pri}, 左胜({left_pri_p:.2f}>{right_pri_p:.2f}), "
                f"右改{right_sec}({right_sec_p:.2f})"
            )
        else:
            left_final = left_sec
            info = (
                f"冲突: 同={right_pri}, 右胜({right_pri_p:.2f}>{left_pri_p:.2f}), "
                f"左改{left_sec}({left_sec_p:.2f})"
            )
    else:
        info = f"无冲突: 左={left_pri}, 右={right_pri}"

    return left_final, right_final, info


def infer_middle(left_final, right_final):
    """中间豆子推断：全集减去左右两个已识别豆子。"""
    identified = set()

    for result in (left_final, right_final):
        if result in ALL_BEAN_TYPES:
            identified.add(result)

    if len(identified) == 2:
        middle = (ALL_BEAN_TYPES - identified).pop()
        return middle, "inferred"

    return "Unknown", "failed"


def load_rois(json_path):
    """从 JSON 文件加载 ROI 配置。"""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"ROI 配置文件不存在: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    rois = data.get("rois", [])
    if not rois:
        raise ValueError("JSON 中未找到 'rois' 字段")

    parsed_rois = []
    for roi in rois:
        if isinstance(roi, dict) and all(
            key in roi for key in ("x1", "y1", "x2", "y2")
        ):
            x1 = roi["x1"]
            y1 = roi["y1"]
            x2 = roi["x2"]
            y2 = roi["y2"]
            parsed_rois.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        elif isinstance(roi, (list, tuple)) and len(roi) == 4:
            parsed_rois.append(
                [list(point) if isinstance(point, tuple) else point for point in roi]
            )
        else:
            raise ValueError(f"不支持的 ROI 格式: {roi}")

    return parsed_rois


def sort_rois_by_x(rois):
    """根据 ROI 中心 x 坐标从左到右排序。"""

    def center_x(roi):
        pts = np.array(roi, dtype=np.float32)
        return float(pts[:, 0].mean())

    return sorted(rois, key=center_x)


def bean_names_to_ids(bean_names):
    """将豆子名称转换为题目要求的编号。"""
    return [BEAN_NAME_TO_ID.get(bean_name, 0) for bean_name in bean_names]


def recognize_beans_from_frame(frame, rois, verbose=True):
    """
    从 OpenCV 图像帧中识别豆子顺序。

    返回:
        ([左, 中, 右], 详细信息字典)
    """
    if frame is None or frame.size == 0:
        raise ValueError("输入图像为空")

    sorted_rois = sort_rois_by_x(rois)
    if len(sorted_rois) >= 3:
        left_roi = sorted_rois[0]
        middle_roi = sorted_rois[len(sorted_rois) // 2]
        right_roi = sorted_rois[-1]
    elif len(sorted_rois) == 2:
        left_roi = sorted_rois[0]
        middle_roi = None
        right_roi = sorted_rois[1]
    else:
        raise ValueError(f"需要至少 2 个 ROI，当前只有 {len(sorted_rois)} 个")

    if verbose:
        print(f"图像尺寸: {frame.shape[1]}x{frame.shape[0]}")
        print("使用最左与最右 ROI 识别，并推断中间豆子。")
        print("-" * 55)

    left_target = crop_frame_roi(frame, left_roi)
    if left_target is None or left_target.size == 0:
        raise RuntimeError("左侧 ROI 裁剪失败")
    if verbose:
        print("[左] 概率分析:")
    left_result = classify_bean_probabilistic(left_target, verbose=verbose)

    right_target = crop_frame_roi(frame, right_roi)
    if right_target is None or right_target.size == 0:
        raise RuntimeError("右侧 ROI 裁剪失败")
    if verbose:
        print("[右] 概率分析:")
    right_result = classify_bean_probabilistic(right_target, verbose=verbose)

    left_final, right_final, conflict_info = resolve_conflict(
        left_result,
        right_result,
    )
    middle_final, middle_status = infer_middle(left_final, right_final)

    results = [left_final, middle_final, right_final]
    result_ids = bean_names_to_ids(results)

    if verbose:
        print("-" * 55)
        print(f"初步判断: 左={left_result[0]}, 右={right_result[0]}")
        print(f"冲突解决: {conflict_info}")
        print(
            "最终结果: "
            f"左={left_final}, 中={middle_final}({middle_status}), 右={right_final}"
        )
        print(f"编号结果: {result_ids}")

    details = {
        "rois_sorted": sorted_rois,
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
            "roi": middle_roi,
            "final": middle_final,
            "status": middle_status,
        },
        "conflict_info": conflict_info,
        "result_names": results,
        "result_ids": result_ids,
    }

    return results, details


def recognize_beans(image_path, roi_path, verbose=True):
    """兼容离线调用：从图像路径执行一次识别。"""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    rois = load_rois(roi_path)
    return recognize_beans_from_frame(frame, rois, verbose=verbose)


def annotate_results(frame, details):
    """在原图上绘制识别结果，供保存检查。"""
    annotated = frame.copy()

    for position in ("left", "right"):
        roi_data = details[position]
        roi = roi_data["roi"]
        final = roi_data["final"]
        probs = roi_data["probs"]
        color = COLORS.get(final, COLORS["Unknown"])
        points = np.array(roi, dtype=np.int32)

        cv2.polylines(annotated, [points], True, color, 3)

        center_x = int(points[:, 0].mean())
        top_y = int(points[:, 1].min())
        label = (
            f"{position}: {final} | "
            f"G:{probs['MungBean'] * 100:.0f}% "
            f"Y:{probs['SoyBean'] * 100:.0f}% "
            f"W:{probs['WhiteBean'] * 100:.0f}%"
        )
        cv2.putText(
            annotated,
            label,
            (max(center_x - 160, 10), max(top_y - 12, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    left_center = int(
        np.array(details["left"]["roi"], dtype=np.float32)[:, 0].mean()
    )
    right_center = int(
        np.array(details["right"]["roi"], dtype=np.float32)[:, 0].mean()
    )
    middle_x = (left_center + right_center) // 2
    middle_y = annotated.shape[0] // 2
    middle_final = details["middle"]["final"]
    middle_color = COLORS.get(middle_final, COLORS["Unknown"])
    middle_label = (
        f"middle: {middle_final} ({details['middle']['status']})"
    )

    cv2.putText(
        annotated,
        middle_label,
        (max(middle_x - 120, 10), middle_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        middle_color,
        2,
    )

    result_text = ",".join(str(bean_id) for bean_id in details["result_ids"])
    cv2.rectangle(
        annotated,
        (0, annotated.shape[0] - 50),
        (annotated.shape[1], annotated.shape[0]),
        (30, 30, 30),
        -1,
    )
    cv2.putText(
        annotated,
        f"bean_list: [{result_text}]",
        (12, annotated.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    return annotated


def save_recognition_result(result_dir, frame, details, source_topic):
    """保存识别结果、原图和标注图。"""
    result_path = Path(result_dir)
    result_path.mkdir(parents=True, exist_ok=True)

    annotated = annotate_results(frame, details)
    bean_ids = details["result_ids"]
    bean_names = details["result_names"]

    payload = {
        "recognized_at": datetime.now().isoformat(timespec="seconds"),
        "source_topic": source_topic,
        "bean_ids": bean_ids,
        "bean_names": bean_names,
        "details": details,
    }

    json_file = result_path / "bean_result.json"
    text_file = result_path / "bean_result.txt"
    raw_image_file = result_path / "bean_frame.png"
    annotated_file = result_path / "bean_result_annotated.png"

    with json_file.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    with text_file.open("w", encoding="utf-8") as file:
        file.write(",".join(str(bean_id) for bean_id in bean_ids))
        file.write("\n")

    cv2.imwrite(str(raw_image_file), frame)
    cv2.imwrite(str(annotated_file), annotated)

    return {
        "json": str(json_file),
        "text": str(text_file),
        "raw_image": str(raw_image_file),
        "annotated_image": str(annotated_file),
    }


class BeanRecognizerNode(Node):
    """前相机单次豆子识别节点。"""

    def __init__(self, config_path, image_topics, result_dir, publish_topic):
        super().__init__("bean_recognizer_node")
        self.bridge = CvBridge()
        self.rois = load_rois(config_path)
        self.result_dir = Path(result_dir)
        self.publish_topic = publish_topic
        self.result_msg = None
        self.recognition_done = False
        self.image_subscriptions = []

        self.publisher = self.create_publisher(
            Int32MultiArray,
            publish_topic,
            10,
        )
        self.timer = self.create_timer(
            PUBLISH_PERIOD_SECONDS,
            self.publish_result,
        )

        unique_topics = []
        for topic in image_topics:
            if topic and topic not in unique_topics:
                unique_topics.append(topic)

        for topic in unique_topics:
            subscription = self.create_subscription(
                Image,
                topic,
                partial(self.image_callback, source_topic=topic),
                qos_profile_sensor_data,
            )
            self.image_subscriptions.append(subscription)

        self.get_logger().info(
            f"已加载 {len(self.rois)} 个 ROI，等待图像话题: {unique_topics}"
        )
        self.get_logger().info(
            f"识别完成后将持续以 10Hz 发布到 {publish_topic}"
        )
        self.get_logger().info(f"结果保存目录: {self.result_dir}")

    def stop_recognition_subscriptions(self):
        """识别完成后取消所有图像订阅，避免重复识别。"""
        for subscription in self.image_subscriptions:
            self.destroy_subscription(subscription)
        self.image_subscriptions.clear()

    def image_callback(self, msg, source_topic):
        """收到首个可识别图像后完成识别并停止继续处理。"""
        if self.recognition_done:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(f"图像转换失败: {exc}")
            return

        try:
            result_names, details = recognize_beans_from_frame(
                frame,
                self.rois,
                verbose=False,
            )
        except Exception as exc:
            self.get_logger().warning(f"豆子识别失败，继续等待下一帧: {exc}")
            return

        result_ids = bean_names_to_ids(result_names)
        details["result_ids"] = result_ids
        details["result_names"] = result_names

        self.result_msg = Int32MultiArray()
        self.result_msg.data = result_ids

        saved_files = save_recognition_result(
            self.result_dir,
            frame,
            details,
            source_topic,
        )

        self.recognition_done = True
        self.stop_recognition_subscriptions()
        self.publish_result()

        ids_text = ",".join(str(bean_id) for bean_id in result_ids)
        names_text = ",".join(result_names)
        self.get_logger().info(
            f"识别完成，来源 {source_topic}，结果 [{ids_text}] -> {names_text}"
        )
        self.get_logger().info(
            f"结果文件: {saved_files['text']}, {saved_files['json']}"
        )

        if 0 in result_ids:
            self.get_logger().warning(
                "结果中包含 0，表示存在未识别出的豆子。"
            )

    def publish_result(self):
        """识别完成后固定 10Hz 发布 bean_list。"""
        if self.result_msg is None:
            return

        self.publisher.publish(self.result_msg)


def parse_cli_args(argv):
    """解析节点启动参数。"""
    parser = argparse.ArgumentParser(description="豆子识别 ROS2 节点")
    parser.add_argument(
        "--config",
        "-c",
        default=str(DEFAULT_CONFIG),
        help=f"ROI 配置文件路径，默认 {DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--topic",
        "-t",
        action="append",
        dest="topics",
        help=(
            "订阅的图像话题，可重复传入；默认同时监听 "
            "/camera_front/image_raw 和 /camera_front/imgae_raw"
        ),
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
    return parser.parse_args(argv)


def main(args=None):
    """节点入口。"""
    argv = args if args is not None else sys.argv
    cli_args = parse_cli_args(remove_ros_args(args=argv)[1:])
    image_topics = cli_args.topics or DEFAULT_IMAGE_TOPICS

    rclpy.init(args=args)
    node = BeanRecognizerNode(
        config_path=cli_args.config,
        image_topics=image_topics,
        result_dir=cli_args.result_dir,
        publish_topic=cli_args.publish_topic,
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
