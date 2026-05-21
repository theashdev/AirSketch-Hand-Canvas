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
        """
        Ensure `shake_positions` is initialized as a deque for recent shake samples.
        
        If `shake_positions` is None, sets it to a collections.deque with a maximum length of 12 to store recent (timestamp, x, y) samples for shake-detection.
        """
        if self.shake_positions is None:
            self.shake_positions = deque(maxlen=12)


def distance(a, b):
    """
    Compute Euclidean distance between two points that expose `.x` and `.y` attributes.
    
    Parameters:
        a: An object with numeric `x` and `y` attributes for the first point.
        b: An object with numeric `x` and `y` attributes for the second point.
    
    Returns:
        float: Euclidean distance between `a` and `b`.
    """
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_extended(landmarks):
    """
    Determine which of the four fingers (index, middle, ring, pinky) are extended.
    
    Parameters:
        landmarks (Sequence): Sequence of hand landmark objects with a `.y` attribute (normalized vertical coordinates).
    
    Returns:
        list[bool]: Four booleans indicating if each finger is extended (`True` if the tip's y coordinate is less than its pip's y coordinate), in order: index, middle, ring, pinky.
    """
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    return [landmarks[tip].y < landmarks[pip].y for tip, pip in zip(tips, pips)]


def is_drawing_pose(landmarks):
    """
    Determine whether the hand landmarks indicate the drawing pose: index finger extended, middle/ring/pinky folded, and the thumb is sufficiently separated from the index tip (not pinching).
    
    Parameters:
        landmarks (Sequence): Sequence of hand landmark objects (MediaPipe-style) where indices 4 and 8 are the thumb tip and index tip respectively; coordinates are normalized.
    
    Returns:
        bool: `true` if the index finger is extended while middle, ring, and pinky are not, and the thumb-index distance is greater than 0.055 (normalized), `false` otherwise.
    """
    index, middle, ring, pinky = fingers_extended(landmarks)
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    pinch_distance = distance(thumb_tip, index_tip)

    # Draw when the index finger is clearly leading. Pinching pauses drawing,
    # which gives you a quick way to move around without leaving a mark.
    return index and not middle and not ring and not pinky and pinch_distance > 0.055


def is_open_hand(landmarks):
    """
    Determine whether the detected hand is open (at least three tracked fingers extended).
    
    Parameters:
        landmarks: Iterable of landmark objects (MediaPipe-style) where each landmark exposes `.x` and `.y` coordinates; the function inspects index, middle, ring, and pinky finger landmarks.
    
    Returns:
        True if at least three of the four tracked fingers (index, middle, ring, pinky) are extended, False otherwise.
    """
    extended = fingers_extended(landmarks)
    return sum(extended) >= 3


def palm_center(landmarks):
    """
    Compute the palm center and return its position in canvas pixel coordinates.
    
    Parameters:
        landmarks (Sequence): Iterable of landmark objects with normalized `.x` and `.y` attributes (0..1).
    
    Returns:
        (x, y) (tuple[int, int]): Integer canvas coordinates of the averaged palm center scaled by CANVAS_WIDTH and CANVAS_HEIGHT.
    """
    palm_points = [landmarks[index] for index in (0, 5, 9, 13, 17)]
    x = sum(point.x for point in palm_points) / len(palm_points)
    y = sum(point.y for point in palm_points) / len(palm_points)
    return int(x * CANVAS_WIDTH), int(y * CANVAS_HEIGHT)


def map_to_canvas(point, frame_width, frame_height):
    """
    Map a normalized landmark point to integer canvas pixel coordinates.
    
    Parameters:
        point: An object with normalized `x` and `y` attributes (typically in [0, 1]) representing landmark coordinates.
        frame_width: Ignored; present for signature compatibility.
        frame_height: Ignored; present for signature compatibility.
    
    Returns:
        (x, y): A tuple of integers representing the clipped canvas coordinates (0 ≤ x < CANVAS_WIDTH, 0 ≤ y < CANVAS_HEIGHT).
    """
    x = int(point.x * CANVAS_WIDTH)
    y = int(point.y * CANVAS_HEIGHT)
    return np.clip(x, 0, CANVAS_WIDTH - 1), np.clip(y, 0, CANVAS_HEIGHT - 1)


def smooth_point(state, point):
    """
    Update the HandState's smoothed tip using exponential smoothing and return the smoothed canvas coordinates.
    
    Parameters:
    	state (HandState): Mutable state object that stores and updates `smoothed_tip`.
    	point (tuple[float, float]): Current tip position in canvas coordinates (x, y).
    
    Returns:
    	(x, y) (tuple[int, int]): Smoothed tip coordinates rounded down to integers.
    """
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
    """
    Detects whether the recent open-hand palm motion forms a shake gesture intended to clear the canvas.
    
    Appends the current palm center (mapped to canvas coordinates) with timestamp into state.shake_positions and evaluates recent samples for mostly-horizontal, back-and-forth or sweeping motion within a short time window. If the hand is not open, the stored samples are cleared. The function respects the configured SHAKE_CLEAR_COOLDOWN (it does not update last_clear_time itself).
    
    Parameters:
        state (HandState): Mutable drawing/gesture state holding the shake sample deque and cooldown timestamps.
        landmarks: Hand landmarks from the detector used to compute the palm center.
        now (float): Current time in seconds.
    
    Returns:
        True if the motion qualifies as a shake/erase gesture and the cooldown allows clearing, False otherwise.
    """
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
    """
    Locate the hand landmarker model file and return its filesystem path.
    
    Returns:
        model_path (Path): Path to the found model file.
    
    Raises:
        FileNotFoundError: If the model file cannot be found in the script directory or under ~/Documents/Codex.
    """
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
    """
    Draws the hand skeleton and landmark points onto the provided preview image in-place.
    
    Parameters:
        preview (numpy.ndarray): BGR image array to draw onto; modified in-place. Expected shape (H, W, ...).
        landmarks (Iterable): Sequence of landmark objects with normalized `.x` and `.y` coordinates in [0, 1]; index order must match the hand-landmark indexing used by the caller.
    """
    height, width = preview.shape[:2]
    points = [(int(point.x * width), int(point.y * height)) for point in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(preview, points[start], points[end], (255, 255, 255), 2, cv2.LINE_AA)

    for point in points:
        cv2.circle(preview, point, 3, (0, 255, 180), -1, cv2.LINE_AA)


def draw_status(canvas, drawing, tracking, clear_flash_until):
    """
    Render a short status message onto the provided canvas reflecting current tracking, drawing, and clear-flash state.
    
    Parameters:
        canvas (ndarray): BGR image on which to draw the status text (modified in place).
        drawing (bool): True when a drawing stroke is currently being made.
        tracking (bool): True when a hand is currently detected/tracked.
        clear_flash_until (float): Epoch time (seconds) until which the "cleared" message should be shown.
    """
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
    """
    Place a resized camera preview into the top-right corner of the main canvas and optionally overlay hand landmarks.
    
    Parameters:
        canvas (ndarray): The drawing canvas image onto which the preview will be copied.
        frame (ndarray): The current camera frame to be resized for the preview.
        hand_landmarks (iterable or None): Optional hand landmark collection (as returned by the hand landmarker); if provided, a hand skeleton is drawn on the preview before compositing.
    """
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
    """
    Start the camera, run the MediaPipe hand landmarker in video mode, and provide an interactive index-finger drawing canvas with preview and gesture controls.
    
    This function opens the configured camera, initializes the hand landmarker and a persistent drawing layer, and enters a frame loop that:
    - detects a single hand and maps the index-tip to canvas coordinates with smoothing,
    - draws continuous strokes while the index-finger drawing pose is held,
    - clears the canvas when an open-hand shake gesture is detected or when the user presses "c",
    - displays a preview inset with the hand overlay and a status message, and
    - exits when the user presses "q" or Esc or when the camera feed ends.
    
    Raises:
        RuntimeError: If the camera cannot be opened (suggests checking camera permissions or CAMERA_INDEX).
    """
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
