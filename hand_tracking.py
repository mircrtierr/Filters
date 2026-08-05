import os
import time
import threading
import urllib.request
import cv2
import numpy as np
import mediapipe as mp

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
            time.sleep(0.005)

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
    def __init__(self, max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6):
        self.mode = "tasks"
        self.detector = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            print("[HandTracker] Using legacy MediaPipe Solutions API.")
            self.mode = "solutions"
            mp_hands = mp.solutions.hands
            self.detector = mp_hands.Hands(
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            print("[HandTracker] Using modern MediaPipe Tasks API (Python 3.14+ compatible).")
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
        """
        Process a BGR image frame and return (left_hand, right_hand).
        Each returned object has a `.landmark` list of LandmarkPoint objects.
        """
        left_hand = None
        right_hand = None

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.mode == "solutions":
            results = self.detector.process(rgb)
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
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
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