SERVO_JOINT_NAMES = [
    'gripper',
    'guide_plate',
    'classify_joint',
    'release_joint1',
    'release_joint2',
]

SERVO_COMMAND_COUNT = len(SERVO_JOINT_NAMES)
LEGACY_TRAJECTORY_DIMS = 9
TIMED_MOTION_TRAJECTORY_DIMS = 12
TIMED_MOTION_PROTOCOL_LABEL = 'timed_motion_v1'
AXIS_MOTION_COMMAND_DIMS = 2
AXIS_MOTION_PROTOCOL_LABEL = 'axis_motion_v1'

LEGACY_SERVO_START_INDEX = 3
TIMED_SERVO_START_INDEX = 6


def is_timed_motion_layout(dim_label: str | None, n_dims: int) -> bool:
    return dim_label == TIMED_MOTION_PROTOCOL_LABEL or n_dims == TIMED_MOTION_TRAJECTORY_DIMS


def timed_servo_slice():
    return slice(TIMED_SERVO_START_INDEX, TIMED_SERVO_START_INDEX + SERVO_COMMAND_COUNT)


def legacy_servo_slice():
    return slice(LEGACY_SERVO_START_INDEX, LEGACY_SERVO_START_INDEX + SERVO_COMMAND_COUNT)


def _is_binary_flag(value: float, tolerance: float = 1e-6) -> bool:
    return abs(value - 0.0) <= tolerance or abs(value - 1.0) <= tolerance


def extract_servo_flags(poses, tolerance: float = 1e-6):
    if len(poses) < SERVO_COMMAND_COUNT:
        return None

    tail_poses = poses[-SERVO_COMMAND_COUNT:]
    print("tail_poses:", tail_poses)
    for pose in tail_poses:
        if not _is_binary_flag(pose.position.x, tolerance):
            return None
        if abs(pose.position.y) > tolerance or abs(pose.position.z) > tolerance:
            return None

    return [1 if pose.position.x >= 0.5 else 0 for pose in tail_poses]


def split_motion_and_servo_poses(poses, tolerance: float = 1e-6):
    servo_flags = extract_servo_flags(poses, tolerance=tolerance)
    if servo_flags is None:
        return poses, None

    return poses[:-SERVO_COMMAND_COUNT], servo_flags
