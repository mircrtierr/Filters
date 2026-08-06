import cv2
import numpy as np


class TouchDesignerEngine:
    """
    TouchDesigner-Style Generative Visual Processing Engine.
    Simulates Feedback TOP, Chromatic Shift, and Directional Motion Persistence.
    """
    def __init__(self, decay_rate=0.85):
        self.decay_rate = decay_rate
        self.feedback_buffer = None
        self.enabled = False

    def process(self, frame):
        if not self.enabled:
            return frame

        h, w = frame.shape[:2]

        if self.feedback_buffer is None or self.feedback_buffer.shape[:2] != (h, w):
            self.feedback_buffer = frame.astype(np.float32)

        # 1. TouchDesigner Feedback TOP Decay Accumulation
        self.feedback_buffer = cv2.addWeighted(
            frame.astype(np.float32),
            1.0 - self.decay_rate,
            self.feedback_buffer,
            self.decay_rate,
            0.0
        )

        feedback_output = np.clip(self.feedback_buffer, 0, 255).astype(np.uint8)

        # 2. Chromatic Channel Shift
        b, g, r = cv2.split(feedback_output)
        r_shifted = np.roll(r, 3, axis=1)
        b_shifted = np.roll(b, -3, axis=0)

        out = cv2.merge([b_shifted, g, r_shifted])

        # 3. Additive glowing blend
        result = cv2.addWeighted(frame, 0.6, out, 0.4, 0)
        return result

    def reset(self):
        self.feedback_buffer = None
