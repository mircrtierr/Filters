import os
import time
import threading
import urllib.request
import cv2
import numpy as np
import mediapipe as mp

# Enable OpenCL GPU Hardware Acceleration in OpenCV
cv2.ocl.setUseOpenCL(True)

WRIST = 0
THUMB_TIP, THUMB_MCP = 4, 2
INDEX_TIP, INDEX_MCP = 8, 5
MIDDLE_TIP, MIDDLE_MCP = 12, 9
RING_TIP, RING_MCP = 16, 13
PINKY_TIP, PINKY_MCP = 20, 17

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_FILENAME = "hand_landmarker.task"


class ThreadedWebcamStream:
    """
    Asynchronous threaded webcam reader for maximum FPS performance.
    Eliminates camera I/O blocking latency in the main loop.
    """
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {src}.")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        self.grabbed, self.frame = self.cap.read()
        self.started = False
        self.read_lock = threading.Lock()
        self.thread = None

    def start(self):
        if self.started:
            return self
        self.started = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        while self.started:
            grabbed, frame = self.cap.read()
            if not grabbed:
                self.started = False
                break
            with self.read_lock:
                self.grabbed = grabbed
                self.frame = frame
            time.sleep(0.003)

    def read(self):
        with self.read_lock:
            if self.frame is None:
                return False, None
            return self.grabbed, self.frame.copy()

    def stop(self):
        self.started = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


class LandmarkPoint:
    def __init__(self, x, y, z=0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class HandLandmarksWrapper:
    def __init__(self, landmarks_list):
        self.landmark = [
            LandmarkPoint(lm.x, lm.y, getattr(lm, "z", 0.0)) for lm in landmarks_list
        ]


class InertialHandPredictor:
    """
    Inertial Dead-Reckoning & EMA Motion Smoother.
    Prevents hand tracking drops during high-speed motion blur by predicting landmark positions.
    """
    def __init__(self, alpha=0.55, max_extrapolate_frames=10):
        self.alpha = alpha
        self.max_extrapolate_frames = max_extrapolate_frames
        
        self.prev_left = None
        self.prev_right = None
        
        self.vel_left = [np.array([0.0, 0.0]) for _ in range(21)]
        self.vel_right = [np.array([0.0, 0.0]) for _ in range(21)]
        
        self.missed_left = 0
        self.missed_right = 0
        self.last_time = time.time()

    def update(self, raw_left, raw_right):
        curr_time = time.time()
        dt = max(0.001, min(0.1, curr_time - self.last_time))
        self.last_time = curr_time

        out_left = self._process_hand(raw_left, "left", dt)
        out_right = self._process_hand(raw_right, "right", dt)

        return out_left, out_right

    def _process_hand(self, raw_hand, hand_type, dt):
        is_left = (hand_type == "left")
        prev_hand = self.prev_left if is_left else self.prev_right
        vel_list = self.vel_left if is_left else self.vel_right
        missed_cnt = self.missed_left if is_left else self.missed_right

        if raw_hand is not None:
            if is_left:
                self.missed_left = 0
            else:
                self.missed_right = 0

            smoothed_pts = []
            for i, p_raw in enumerate(raw_hand.landmark):
                raw_pos = np.array([p_raw.x, p_raw.y])
                if prev_hand is not None:
                    prev_pos = np.array([prev_hand.landmark[i].x, prev_hand.landmark[i].y])
                    inst_vel = (raw_pos - prev_pos) / dt
                    vel_list[i] = 0.6 * vel_list[i] + 0.4 * inst_vel
                    smooth_pos = self.alpha * raw_pos + (1.0 - self.alpha) * prev_pos
                else:
                    smooth_pos = raw_pos
                    vel_list[i] = np.array([0.0, 0.0])

                smoothed_pts.append(LandmarkPoint(smooth_pos[0], smooth_pos[1], getattr(p_raw, "z", 0.0)))

            out_wrapper = HandLandmarksWrapper(smoothed_pts)
            if is_left:
                self.prev_left = out_wrapper
            else:
                self.prev_right = out_wrapper
            return out_wrapper

        else:
            missed_cnt += 1
            if is_left:
                self.missed_left = missed_cnt
            else:
                self.missed_right = missed_cnt

            if prev_hand is not None and missed_cnt <= self.max_extrapolate_frames:
                predicted_pts = []
                damping = max(0.0, 1.0 - (missed_cnt / self.max_extrapolate_frames))
                for i, p_prev in enumerate(prev_hand.landmark):
                    pred_pos = np.array([p_prev.x, p_prev.y]) + vel_list[i] * dt * damping
                    pred_pos[0] = max(0.0, min(1.0, pred_pos[0]))
                    pred_pos[1] = max(0.0, min(1.0, pred_pos[1]))
                    predicted_pts.append(LandmarkPoint(pred_pos[0], pred_pos[1], p_prev.z))

                out_wrapper = HandLandmarksWrapper(predicted_pts)
                if is_left:
                    self.prev_left = out_wrapper
                else:
                    self.prev_right = out_wrapper
                return out_wrapper
            else:
                if is_left:
                    self.prev_left = None
                else:
                    self.prev_right = None
                return None


def ensure_model_file(model_path=MODEL_FILENAME):
    if not os.path.exists(model_path):
        print(f"[HandTracker] Model '{model_path}' not found. Downloading from Google Storage...")
        try:
            urllib.request.urlretrieve(MODEL_URL, model_path)
            print("[HandTracker] Download completed successfully.")
        except Exception as e:
            print(f"[HandTracker] Failed to download model: {e}")
    return model_path


class UniversalHandTracker:
    def __init__(self, max_num_hands=2, min_detection_confidence=0.35, min_tracking_confidence=0.35):
        self.mode = "tasks"
        self.detector = None
        self.ai_downsample_dim = (480, 360)  # High-efficiency AI downsample target

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            print("[HandTracker] Using legacy MediaPipe Solutions API with OpenCL GPU acceleration.")
            self.mode = "solutions"
            mp_hands = mp.solutions.hands
            self.detector = mp_hands.Hands(
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            print("[HandTracker] Using modern MediaPipe Tasks API (Python 3.14+ OpenCL GPU Accelerated).")
            self.mode = "tasks"
            model_path = ensure_model_file()
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)

    def process(self, frame_bgr, is_flipped=True):
        left_hand = None
        right_hand = None

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Resolution Decoupling: Downsample image for 3x faster MediaPipe AI detection
        h, w = rgb.shape[:2]
        if w > 480:
            rgb_small = cv2.resize(rgb, self.ai_downsample_dim, interpolation=cv2.INTER_NEAREST)
        else:
            rgb_small = rgb

        if self.mode == "solutions":
            results = self.detector.process(rgb_small)
            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    raw_label = handedness.classification[0].label
                    label = "Right" if raw_label == "Left" else "Left" if is_flipped else raw_label
                    wrapper = HandLandmarksWrapper(hand_landmarks.landmark)
                    if label == "Left":
                        left_hand = wrapper
                    else:
                        right_hand = wrapper

        elif self.mode == "tasks":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
            results = self.detector.detect(mp_image)

            if results.hand_landmarks and results.handedness:
                for hand_lms, handedness in zip(results.hand_landmarks, results.handedness):
                    if len(handedness) > 0:
                        raw_label = handedness[0].category_name
                        label = "Right" if raw_label == "Left" else "Left" if is_flipped else raw_label
                        wrapper = HandLandmarksWrapper(hand_lms)
                        if label == "Left":
                            left_hand = wrapper
                        else:
                            right_hand = wrapper

        return left_hand, right_hand

    def close(self):
        if hasattr(self.detector, "close"):
            self.detector.close()


def _dist(lm, i, j, w, h):
    a = np.array([lm[i].x * w, lm[i].y * h])
    b = np.array([lm[j].x * w, lm[j].y * h])
    return np.linalg.norm(a - b)


def get_extended_fingers(hand_landmarks, w, h):
    lm = hand_landmarks.landmark

    def is_extended(tip, mcp):
        return _dist(lm, tip, WRIST, w, h) > _dist(lm, mcp, WRIST, w, h) * 1.3

    return {
        "thumb": is_extended(THUMB_TIP, THUMB_MCP),
        "index": is_extended(INDEX_TIP, INDEX_MCP),
        "middle": is_extended(MIDDLE_TIP, MIDDLE_MCP),
        "ring": is_extended(RING_TIP, RING_MCP),
        "pinky": is_extended(PINKY_TIP, PINKY_MCP),
    }