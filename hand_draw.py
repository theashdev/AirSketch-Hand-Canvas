from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
import numpy as np


WINDOW_NAME = "Index Finger Hand Drawing"
CAMERA_INDEX = 0
MODEL_FILE = "hand_landmarker.task"
CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720
PREVIEW_WIDTH = 260
PREVIEW_HEIGHT = 146
DRAW_COLOR = (255, 255, 255)
DRAW_THICKNESS = 7
SMOOTHING = 0.35
SHAKE_CLEAR_COOLDOWN = 1.0

HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)


@dataclass
class HandState:
    index_tip: tuple[int, int] | None = None
    previous_tip: tuple[int, int] | None = None
    smoothed_tip: tuple[float, float] | None = None
    last_clear_time: float = 0.0
    shake_positions: deque = None
    clear_flash_until: float = 0.0

    def __post_init__(self):
        if self.shake_positions is None:
            self.shake_positions = deque(maxlen=12)


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_extended(landmarks):
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    return [landmarks[tip].y < landmarks[pip].y for tip, pip in zip(tips, pips)]


def is_drawing_pose(landmarks):
    index, middle, ring, pinky = fingers_extended(landmarks)
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    pinch_distance = distance(thumb_tip, index_tip)

    # Draw when the index finger is clearly leading. Pinching pauses drawing,
    # which gives you a quick way to move around without leaving a mark.
    return index and not middle and not ring and not pinky and pinch_distance > 0.055


def is_open_hand(landmarks):
    extended = fingers_extended(landmarks)
    return sum(extended) >= 3


def palm_center(landmarks):
    palm_points = [landmarks[index] for index in (0, 5, 9, 13, 17)]
    x = sum(point.x for point in palm_points) / len(palm_points)
    y = sum(point.y for point in palm_points) / len(palm_points)
    return int(x * CANVAS_WIDTH), int(y * CANVAS_HEIGHT)


def map_to_canvas(point, frame_width, frame_height):
    x = int(point.x * CANVAS_WIDTH)
    y = int(point.y * CANVAS_HEIGHT)
    return np.clip(x, 0, CANVAS_WIDTH - 1), np.clip(y, 0, CANVAS_HEIGHT - 1)


def smooth_point(state, point):
    if state.smoothed_tip is None:
        state.smoothed_tip = (float(point[0]), float(point[1]))
    else:
        sx, sy = state.smoothed_tip
        state.smoothed_tip = (
            sx + (point[0] - sx) * SMOOTHING,
            sy + (point[1] - sy) * SMOOTHING,
        )

    return int(state.smoothed_tip[0]), int(state.smoothed_tip[1])


def detect_shake(state, landmarks, now):
    if not is_open_hand(landmarks):
        state.shake_positions.clear()
        return False

    point = palm_center(landmarks)
    state.shake_positions.append((now, point[0], point[1]))
    if len(state.shake_positions) < 6:
        return False

    first_time = state.shake_positions[0][0]
    elapsed = now - first_time
    if elapsed > 1.1:
        while state.shake_positions and now - state.shake_positions[0][0] > 1.1:
            state.shake_positions.popleft()
        return False

    xs = [item[1] for item in state.shake_positions]
    ys = [item[2] for item in state.shake_positions]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    total_x_motion = sum(abs(b - a) for a, b in zip(xs, xs[1:]))

    direction_changes = 0
    previous_direction = 0
    for a, b in zip(xs, xs[1:]):
        delta = b - a
        direction = 1 if delta > 7 else -1 if delta < -7 else 0
        if direction and previous_direction and direction != previous_direction:
            direction_changes += 1
        if direction:
            previous_direction = direction

    can_clear = now - state.last_clear_time > SHAKE_CLEAR_COOLDOWN
    quick_sweep = total_x_motion > 260 and x_span > 95
    back_and_forth = x_span > 85 and direction_changes >= 1
    mostly_horizontal = y_span < 260
    return can_clear and mostly_horizontal and (quick_sweep or back_and_forth)


def find_model_path():
    project_model = Path(__file__).with_name(MODEL_FILE)
    if project_model.exists():
        return project_model

    codex_root = Path.home() / "Documents" / "Codex"
    if codex_root.exists():
        for path in codex_root.rglob(MODEL_FILE):
            return path

    raise FileNotFoundError(
        f"Could not find {MODEL_FILE}. Put it next to hand_draw.py and run again."
    )


def draw_hand_overlay(preview, landmarks):
    height, width = preview.shape[:2]
    points = [(int(point.x * width), int(point.y * height)) for point in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(preview, points[start], points[end], (255, 255, 255), 2, cv2.LINE_AA)

    for point in points:
        cv2.circle(preview, point, 3, (0, 255, 180), -1, cv2.LINE_AA)


def draw_status(canvas, drawing, tracking, clear_flash_until):
    now = time.time()
    if now < clear_flash_until:
        text = "cleared"
        color = (40, 220, 255)
    elif not tracking:
        text = "show your hand"
        color = (120, 120, 120)
    elif drawing:
        text = "drawing"
        color = (255, 255, 255)
    else:
        text = "index finger up to draw | open hand shake to erase"
        color = (120, 120, 120)

    cv2.putText(
        canvas,
        text,
        (24, CANVAS_HEIGHT - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        color,
        2,
        cv2.LINE_AA,
    )


def add_preview(canvas, frame, hand_landmarks=None):
    preview = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT))
    if hand_landmarks is not None:
        draw_hand_overlay(preview, hand_landmarks)

    y0 = 18
    x0 = CANVAS_WIDTH - PREVIEW_WIDTH - 18
    cv2.rectangle(
        canvas,
        (x0 - 3, y0 - 3),
        (x0 + PREVIEW_WIDTH + 3, y0 + PREVIEW_HEIGHT + 3),
        (255, 255, 255),
        1,
    )
    canvas[y0 : y0 + PREVIEW_HEIGHT, x0 : x0 + PREVIEW_WIDTH] = preview


def main():
    capture = cv2.VideoCapture(CAMERA_INDEX)
    if not capture.isOpened():
        raise RuntimeError("Could not open the camera. Check camera permissions or CAMERA_INDEX.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    drawing_layer = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
    state = HandState()
    last_timestamp_ms = 0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, CANVAS_WIDTH, CANVAS_HEIGHT)

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(find_model_path())),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.68,
        min_hand_presence_confidence=0.68,
        min_tracking_confidence=0.68,
    )

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(capture.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= 0:
                timestamp_ms = int(time.time() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms
            result = landmarker.detect_for_video(image, timestamp_ms)

            canvas = drawing_layer.copy()
            tracking = False
            drawing = False
            overlay_landmarks = None

            if result.hand_landmarks:
                tracking = True
                hand_landmarks = result.hand_landmarks[0]
                overlay_landmarks = hand_landmarks
                landmarks = hand_landmarks
                raw_tip = map_to_canvas(landmarks[8], frame.shape[1], frame.shape[0])
                tip = smooth_point(state, raw_tip)
                now = time.time()

                if detect_shake(state, landmarks, now):
                    drawing_layer[:] = 0
                    canvas[:] = 0
                    state.previous_tip = None
                    state.smoothed_tip = None
                    state.last_clear_time = now
                    state.clear_flash_until = now + 0.45
                    state.shake_positions.clear()
                elif is_drawing_pose(landmarks):
                    drawing = True
                    if state.previous_tip is not None:
                        cv2.line(
                            drawing_layer,
                            state.previous_tip,
                            tip,
                            DRAW_COLOR,
                            DRAW_THICKNESS,
                            cv2.LINE_AA,
                        )
                    state.previous_tip = tip
                    cv2.circle(canvas, tip, 8, (255, 255, 255), -1, cv2.LINE_AA)
                else:
                    state.previous_tip = None

                if not drawing:
                    cv2.circle(canvas, tip, 7, (70, 190, 255), 2, cv2.LINE_AA)
            else:
                state.previous_tip = None
                state.smoothed_tip = None
                state.shake_positions.clear()

            add_preview(canvas, frame, overlay_landmarks)
            draw_status(canvas, drawing, tracking, state.clear_flash_until)

            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                drawing_layer[:] = 0

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
