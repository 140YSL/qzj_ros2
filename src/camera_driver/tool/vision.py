from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
import threading
import time

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BEAN_CAMERA_INDEX = 0
DIGIT_CAMERA_INDEX = 1

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30
CAPTURE_BUFFER_SIZE = 1
DISPLAY_SCALE = 1.0
ROI_POINT_COUNT = 4
WARP_MIN_SIZE = 24

BEAN_ROI_COUNT = 3
DIGIT_ROI_COUNT = 5

BEAN_WINDOW_NAME = "Bean Camera"
DIGIT_WINDOW_NAME = "Digit Camera"

BEAN_CONFIG_FILE = os.path.join(BASE_DIR, "bean_roi_config.json")
DIGIT_CONFIG_FILE = os.path.join(BASE_DIR, "digit_roi_config.json")
LEGACY_CONFIG_FILE = os.path.join(BASE_DIR, "roi_config.json")

DIGIT_CANVAS_SIZE = 64
DIGIT_MIN_SCORE = 0.16
UNIQUE_DIGIT_MIN_SCORE = 0.10
AUTO_RECOGNIZE_INTERVAL_SEC = 0.5
FIRST_FRAME_TIMEOUT_SEC = 3.0

COLORS = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 0, 255),
]

digit_templates = None
active_state = None


class CameraState:
    def __init__(
        self,
        name,
        window_name,
        camera_index,
        roi_count,
        config_file,
        fallback_files,
        mode,
    ):
        self.name = name
        self.window_name = window_name
        self.camera_index = camera_index
        self.roi_count = roi_count
        self.config_file = config_file
        self.fallback_files = fallback_files
        self.mode = mode

        self.cap = None
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.capture_thread = None
        self.latest_frame = None
        self.read_ok = False
        self.capture_fps = 0.0
        self._fps_frame_count = 0
        self._fps_last_time = time.perf_counter()

        self.rois = []
        self.results = [""] * roi_count
        self.roi_version = 0
        self.recognition_future = None
        self.last_auto_recognize = 0.0

        self.current_points = []

    def reset_results(self):
        self.results = [""] * self.roi_count

    def clear_rois(self):
        self.rois.clear()
        self.current_points.clear()
        self.roi_version += 1
        self.reset_results()


def unique_paths(paths):
    unique = []
    for path in paths:
        abs_path = os.path.abspath(path)
        if abs_path not in unique:
            unique.append(abs_path)
    return unique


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
    return [
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2),
    ]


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

    return [
        (int(round(x)), int(round(y)))
        for x, y in ordered
    ]


def normalize_roi_quad(roi, is_xywh=False):
    if not isinstance(roi, (list, tuple)):
        return None

    if len(roi) == ROI_POINT_COUNT and all(
        isinstance(point, (list, tuple)) and len(point) == 2
        for point in roi
    ):
        points = [
            (int(point[0]), int(point[1]))
            for point in roi
        ]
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
        fixed_roi = normalize_roi_quad(
            raw_roi,
            is_xywh=is_xywh and not is_quad,
        )
        if fixed_roi is not None:
            rois.append(fixed_roi)

    return rois


def config_candidates(state):
    return unique_paths([state.config_file] + state.fallback_files)


def save_rois(state):
    if len(state.rois) != state.roi_count:
        print(f"{state.name}: draw {state.roi_count} ROIs first")
        return

    data = {
        "name": state.name,
        "camera_index": state.camera_index,
        "format": "quad",
        "rois": [
            [list(point) for point in roi]
            for roi in state.rois
        ],
    }

    with open(state.config_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"{state.name}: ROI saved: {state.config_file}")


def set_rois(state, rois):
    state.rois = list(rois)
    state.current_points.clear()
    state.roi_version += 1
    state.reset_results()


def load_rois(state):
    first_valid = None
    first_path = None

    for path in config_candidates(state):
        if not os.path.exists(path):
            continue

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        boxes = parse_roi_data(data)
        if not boxes:
            continue

        if first_valid is None:
            first_valid = boxes
            first_path = path

        if len(boxes) >= state.roi_count:
            set_rois(state, boxes[:state.roi_count])
            print(f"{state.name}: ROI config loaded: {path}")
            return

    if first_valid is not None:
        set_rois(state, first_valid[:state.roi_count])
        print(f"{state.name}: partial ROI config loaded: {first_path}")


def largest_component(mask):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    h, w = mask.shape[:2]
    min_area = max(15, int(h * w * 0.002))
    contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]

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
        _, mask = cv2.threshold(
            gray,
            0,
            255,
            threshold_type | cv2.THRESH_OTSU
        )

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

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = np.zeros(
        (DIGIT_CANVAS_SIZE, DIGIT_CANVAS_SIZE),
        dtype=np.uint8
    )
    x_offset = (DIGIT_CANVAS_SIZE - new_w) // 2
    y_offset = (DIGIT_CANVAS_SIZE - new_h) // 2
    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas


def make_template(digit, font, scale, thickness):
    canvas = np.zeros((120, 120), dtype=np.uint8)
    text = str(digit)

    (text_w, text_h), baseline = cv2.getTextSize(
        text,
        font,
        scale,
        thickness
    )
    x = (canvas.shape[1] - text_w) // 2
    y = (canvas.shape[0] + text_h) // 2 - baseline

    cv2.putText(
        canvas,
        text,
        (x, y),
        font,
        scale,
        255,
        thickness,
        cv2.LINE_AA
    )

    _, mask = cv2.threshold(canvas, 20, 255, cv2.THRESH_BINARY)
    return normalize_digit_mask(mask)


def affine_digit_variant(mask, shear=0.0, rotate=0.0, scale_x=1.0):
    center = (DIGIT_CANVAS_SIZE / 2.0, DIGIT_CANVAS_SIZE / 2.0)
    rotation = cv2.getRotationMatrix2D(center, rotate, 1.0)
    rotated = cv2.warpAffine(
        mask,
        rotation,
        (DIGIT_CANVAS_SIZE, DIGIT_CANVAS_SIZE),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )

    matrix = np.array(
        [
            [scale_x, shear, (1.0 - scale_x) * center[0]],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    warped = cv2.warpAffine(
        rotated,
        matrix,
        (DIGIT_CANVAS_SIZE, DIGIT_CANVAS_SIZE),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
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

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return

    contour = max(contours, key=cv2.contourArea)
    templates[str(digit)].append((mask, contour))


def build_digit_templates():
    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
    ]
    scales = [2.0, 2.4, 2.8]
    thicknesses = [2, 3, 4]

    templates = {}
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

    for digit in range(1, 6):
        templates[str(digit)] = []
        for font in fonts:
            for scale in scales:
                for thickness in thicknesses:
                    template = make_template(digit, font, scale, thickness)
                    for shear, rotate, scale_x in variant_params:
                        variant = affine_digit_variant(
                            template,
                            shear=shear,
                            rotate=rotate,
                            scale_x=scale_x,
                        )
                        add_template_variant(templates, digit, variant)

    for digit in range(1, 6):
        templates.pop(f"{digit}_seen", None)

    return templates


def mask_iou(mask_a, mask_b):
    a = mask_a > 0
    b = mask_b > 0
    union = np.logical_or(a, b).sum()

    if union == 0:
        return 0.0

    intersection = np.logical_and(a, b).sum()
    return intersection / union


def shape_score(mask_a, contour_b):
    contours_a, _ = cv2.findContours(
        mask_a,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours_a:
        return 0.0

    contour_a = max(contours_a, key=cv2.contourArea)
    distance = cv2.matchShapes(
        contour_a,
        contour_b,
        cv2.CONTOURS_MATCH_I1,
        0
    )

    return 1.0 / (1.0 + distance)


def score_digit_mask(digit_mask):
    global digit_templates

    if digit_templates is None:
        digit_templates = build_digit_templates()

    scores = {
        str(digit): 0.0
        for digit in range(1, 6)
    }

    for digit, templates in digit_templates.items():
        best_score = 0.0
        for template, contour in templates:
            iou = mask_iou(digit_mask, template)
            shape = shape_score(digit_mask, contour)
            score = 0.75 * iou + 0.25 * shape
            best_score = max(best_score, score)

        scores[digit] = best_score

    return scores


def score_digit_candidates(roi):
    digit_mask = normalize_digit_mask(
        extract_digit_mask(roi)
    )

    if digit_mask is None:
        return {
            str(digit): 0.0
            for digit in range(1, 6)
        }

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


def classify_digit(roi):
    scores = score_digit_candidates(roi)
    return best_digit_from_scores(scores)


def assign_unique_digits(score_rows):
    if len(score_rows) != 5:
        return [
            best_digit_from_scores(scores)
            for scores in score_rows
        ]

    best_assignment = None
    best_total = -1.0
    digits = ["1", "2", "3", "4", "5"]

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


def classify_bean(roi, verbose=False):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv,
        np.array([18, 30, 70]),
        np.array([32, 130, 185])
    )
    yellow_mask = cv2.inRange(
        hsv,
        np.array([8, 18, 130]),
        np.array([18, 130, 235])
    )

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, white_mask = cv2.threshold(
        gray,
        170,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones((5, 5), np.uint8)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

    areas = {
        "MungBean": cv2.countNonZero(green_mask),
        "SoyBean": cv2.countNonZero(yellow_mask),
        "WhiteBean": cv2.countNonZero(white_mask),
    }

    if verbose:
        print(
            f"Green:{areas['MungBean']} "
            f"Yellow:{areas['SoyBean']} "
            f"White:{areas['WhiteBean']}"
        )

    if max(areas.values()) == 0:
        return "Unknown"

    return max(areas, key=areas.get)


def display_to_frame_point(x, y):
    scale = max(0.1, float(DISPLAY_SCALE))
    if scale == 1.0:
        return x, y

    return int(round(x / scale)), int(round(y / scale))


def mouse_callback(event, x, y, flags, param):
    global active_state

    state = param
    active_state = state
    x, y = display_to_frame_point(x, y)

    if len(state.rois) >= state.roi_count:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        state.current_points.append((x, y))

        if len(state.current_points) < ROI_POINT_COUNT:
            print(
                f"{state.name}: point {len(state.current_points)}/"
                f"{ROI_POINT_COUNT} added"
            )
            return

        roi = order_quad_points(state.current_points)
        state.current_points.clear()

        if roi is None:
            print(f"{state.name}: ROI is too small, click 4 points again")
            return

        state.rois.append(roi)
        state.roi_version += 1
        print(f"{state.name}: ROI{len(state.rois)} added")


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


def recognize_digits_snapshot(name, roi_count, rois, frame, verbose=True):
    results = [""] * roi_count
    score_rows = []

    if len(rois) != roi_count:
        if verbose:
            print(f"{name}: draw {roi_count} ROIs first")
        return results

    for roi in rois:
        target = crop_frame_roi(frame, roi)
        if target is None or target.size == 0:
            score_rows.append({})
            continue

        score_rows.append(score_digit_candidates(target))

    if roi_count == 5:
        assigned_digits = assign_unique_digits(score_rows)
    else:
        assigned_digits = [
            best_digit_from_scores(scores)
            for scores in score_rows
        ]

    for i, (digit, score) in enumerate(assigned_digits):
        results[i] = f"Digit:{digit}"

        if verbose:
            print(f"{name} ROI{i + 1}: Digit:{digit} score={score:.3f}")

    return results


def recognize_beans_snapshot(name, roi_count, rois, frame, verbose=True):
    results = [""] * roi_count

    if len(rois) != roi_count:
        if verbose:
            print(f"{name}: draw {roi_count} ROIs first")
        return results

    for i, roi in enumerate(rois):
        target = crop_frame_roi(frame, roi)
        if target is None or target.size == 0:
            continue

        results[i] = classify_bean(target, verbose=verbose)

        if verbose:
            print(f"{name} ROI{i + 1}: {results[i]}")

    return results


def recognize_state_snapshot(name, mode, roi_count, rois, frame, verbose=True):
    if mode == "bean":
        return recognize_beans_snapshot(
            name,
            roi_count,
            rois,
            frame,
            verbose=verbose,
        )

    if mode == "digit":
        return recognize_digits_snapshot(
            name,
            roi_count,
            rois,
            frame,
            verbose=verbose,
        )

    return [""] * roi_count


def recognize_state(state, frame, verbose=True):
    state.results = recognize_state_snapshot(
        state.name,
        state.mode,
        state.roi_count,
        list(state.rois),
        frame,
        verbose=verbose,
    )


def run_recognition_task(name, mode, roi_count, rois, frame, roi_version, verbose):
    results = recognize_state_snapshot(
        name,
        mode,
        roi_count,
        rois,
        frame,
        verbose=verbose,
    )
    return name, roi_version, results


def collect_finished_recognitions(states):
    for state in states:
        future = state.recognition_future
        if future is None or not future.done():
            continue

        state.recognition_future = None

        try:
            _, roi_version, results = future.result()
        except Exception as exc:
            print(f"{state.name}: recognition failed: {exc}")
            continue

        if roi_version == state.roi_version:
            state.results = results
        else:
            state.reset_results()


def schedule_recognition(executor, state, frame, verbose=False):
    if frame is None:
        return False

    if state.recognition_future is not None:
        if verbose:
            print(f"{state.name}: recognition is still running")
        return False

    state.recognition_future = executor.submit(
        run_recognition_task,
        state.name,
        state.mode,
        state.roi_count,
        list(state.rois),
        frame.copy(),
        state.roi_version,
        verbose,
    )
    return True


def schedule_all_recognitions(executor, states, frames, verbose=False):
    scheduled = False

    for state in states:
        frame = frames.get(state.name)
        if schedule_recognition(executor, state, frame, verbose=verbose):
            scheduled = True

    return scheduled


def draw_state(state, frame, display_scale=DISPLAY_SCALE):
    display = frame.copy()
    scale = max(0.1, float(display_scale))

    if state.current_points:
        points = np.array(state.current_points, dtype=np.int32)
        cv2.polylines(
            display,
            [points],
            False,
            (0, 255, 255),
            2
        )
        for index, point in enumerate(state.current_points):
            cv2.circle(display, point, 5, (0, 255, 255), cv2.FILLED)
            cv2.putText(
                display,
                str(index + 1),
                (point[0] + 6, point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

    for i, roi in enumerate(state.rois):
        color = COLORS[i % len(COLORS)]
        points = np.array(roi, dtype=np.int32)
        label_x = int(points[:, 0].min())
        label_y = int(points[:, 1].min())
        result_y = int(points[:, 1].max())

        cv2.polylines(display, [points], True, color, 2)
        for point in roi:
            cv2.circle(display, point, 4, color, cv2.FILLED)

        cv2.putText(
            display,
            f"ROI{i + 1}",
            (label_x, max(20, label_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        if state.results[i] != "":
            cv2.putText(
                display,
                state.results[i],
                (label_x, min(display.shape[0] - 10, result_y + 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

    label = f"{state.name} cam={state.camera_index}"
    if state is active_state:
        label += " ACTIVE"
    if state.recognition_future is not None:
        label += " REC"
    if state.capture_fps > 0:
        label += f" {state.capture_fps:.1f} FPS"

    cv2.putText(
        display,
        label,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    if scale != 1.0:
        display = cv2.resize(
            display,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    return display


def open_camera(state):
    cap = cv2.VideoCapture(state.camera_index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(state.camera_index)

    if not cap.isOpened():
        print(f"{state.name}: camera {state.camera_index} open failed")
        return False

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, CAPTURE_BUFFER_SIZE)
    state.cap = cap
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_text = "".join(
        chr((actual_fourcc >> 8 * i) & 0xFF)
        for i in range(4)
    )
    print(
        f"{state.name}: "
        f"{cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
        f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} "
        f"{cap.get(cv2.CAP_PROP_FPS):.1f} FPS "
        f"FOURCC={fourcc_text}"
    )
    return True


def capture_loop(state):
    while not state.stop_event.is_set():
        ret, frame = state.cap.read()
        now = time.perf_counter()

        with state.frame_lock:
            state.read_ok = ret
            if ret:
                state.latest_frame = frame
                state._fps_frame_count += 1

                elapsed = now - state._fps_last_time
                if elapsed >= 1.0:
                    state.capture_fps = state._fps_frame_count / elapsed
                    state._fps_frame_count = 0
                    state._fps_last_time = now

        if not ret:
            time.sleep(0.005)


def start_capture(state):
    state.stop_event.clear()
    state.capture_thread = threading.Thread(
        target=capture_loop,
        args=(state,),
        daemon=True,
        name=f"{state.name}Capture",
    )
    state.capture_thread.start()


def get_latest_frame(state, copy_frame=True):
    with state.frame_lock:
        if state.latest_frame is None:
            return None
        if copy_frame:
            return state.latest_frame.copy()
        return state.latest_frame


def wait_for_first_frame(states):
    deadline = time.perf_counter() + FIRST_FRAME_TIMEOUT_SEC

    while time.perf_counter() < deadline:
        if all(
            get_latest_frame(state, copy_frame=False) is not None
            for state in states
        ):
            return True
        time.sleep(0.01)

    missing = [
        state.name
        for state in states
        if get_latest_frame(state, copy_frame=False) is None
    ]
    print(f"Waiting for first frame timed out: {', '.join(missing)}")
    return False


def release_states(states):
    for state in states:
        state.stop_event.set()

    for state in states:
        if state.capture_thread is not None:
            state.capture_thread.join(timeout=1.0)
            state.capture_thread = None

    for state in states:
        if state.cap is not None:
            state.cap.release()
            state.cap = None


def main():
    global active_state

    bean_state = CameraState(
        name="Bean",
        window_name=BEAN_WINDOW_NAME,
        camera_index=BEAN_CAMERA_INDEX,
        roi_count=BEAN_ROI_COUNT,
        config_file=BEAN_CONFIG_FILE,
        fallback_files=[
            os.path.join(os.getcwd(), "bean_roi_config.json"),
            os.path.join(os.getcwd(), "roi_config.json"),
            LEGACY_CONFIG_FILE,
        ],
        mode="bean",
    )

    digit_state = CameraState(
        name="Digit",
        window_name=DIGIT_WINDOW_NAME,
        camera_index=DIGIT_CAMERA_INDEX,
        roi_count=DIGIT_ROI_COUNT,
        config_file=DIGIT_CONFIG_FILE,
        fallback_files=[
            os.path.join(os.getcwd(), "digit_roi_config.json"),
            LEGACY_CONFIG_FILE,
            os.path.join(os.getcwd(), "rois.json"),
        ],
        mode="digit",
    )

    states = [bean_state, digit_state]
    active_state = bean_state

    for state in states:
        if not open_camera(state):
            release_states(states)
            cv2.destroyAllWindows()
            raise SystemExit

        load_rois(state)
        cv2.namedWindow(state.window_name)
        cv2.setMouseCallback(state.window_name, mouse_callback, state)
        start_capture(state)

    if not wait_for_first_frame(states):
        release_states(states)
        cv2.destroyAllWindows()
        raise SystemExit

    auto_recognize = False
    latest_frames = {}
    executor = ThreadPoolExecutor(max_workers=len(states))

    print("================================")
    print("Two-camera detector")
    print(f"Bean camera index : {BEAN_CAMERA_INDEX}, ROI count: {BEAN_ROI_COUNT}")
    print(f"Digit camera index: {DIGIT_CAMERA_INDEX}, ROI count: {DIGIT_ROI_COUNT}")
    print("Draw each ROI by clicking 4 corner points")
    print("Click a window to make S/R operate on that window")
    print("W : recognize bean and digit once")
    print("A : toggle auto recognition")
    print("B : recognize bean once")
    print("D : recognize digit once")
    print("S : save active window ROI")
    print("R : clear active window ROI")
    print("C : clear unfinished ROI points")
    print("Q : quit")
    print("================================")

    try:
        while True:
            collect_finished_recognitions(states)
            now = time.perf_counter()

            for state in states:
                frame = get_latest_frame(state, copy_frame=False)
                if frame is None:
                    continue

                latest_frames[state.name] = frame

                if (
                    auto_recognize
                    and now - state.last_auto_recognize
                    >= AUTO_RECOGNIZE_INTERVAL_SEC
                ):
                    if schedule_recognition(
                        executor,
                        state,
                        frame,
                        verbose=False,
                    ):
                        state.last_auto_recognize = now

                cv2.imshow(state.window_name, draw_state(state, frame))

            key = cv2.waitKey(1) & 0xFF

            if key == ord("w"):
                schedule_all_recognitions(
                    executor,
                    states,
                    latest_frames,
                    verbose=True,
                )

            elif key == ord("a"):
                auto_recognize = not auto_recognize
                print(f"Auto recognition: {'ON' if auto_recognize else 'OFF'}")

            elif key == ord("b"):
                schedule_recognition(
                    executor,
                    bean_state,
                    latest_frames.get("Bean"),
                    verbose=True,
                )

            elif key == ord("d"):
                schedule_recognition(
                    executor,
                    digit_state,
                    latest_frames.get("Digit"),
                    verbose=True,
                )

            elif key == ord("s"):
                save_rois(active_state)

            elif key == ord("r"):
                active_state.clear_rois()
                print(f"{active_state.name}: ROI cleared")

            elif key == ord("c"):
                active_state.current_points.clear()
                print(f"{active_state.name}: unfinished ROI points cleared")

            elif key == ord("q"):
                break
    finally:
        executor.shutdown(wait=True)
        release_states(states)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
