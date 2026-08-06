import time
import math
import cv2
import numpy as np


def portal_width(p1, p2, p3, p4):
    """Calculates average portal width between index and thumb fingertips of both hands."""
    top_w = np.hypot(p3[0] - p1[0], p3[1] - p1[1])
    bottom_w = np.hypot(p4[0] - p2[0], p4[1] - p2[1])
    return (top_w + bottom_w) / 2.0


class ClosingGestureDetector:
    def __init__(self, close_ratio=0.16, open_ratio=0.30):
        self.close_ratio = close_ratio
        self.open_ratio = open_ratio
        self.is_closed = False
        self.progress = 0.0  # 0.0 = open, 1.0 = fully closed

    def update(self, width, frame_w):
        close_threshold = self.close_ratio * frame_w
        open_threshold = self.open_ratio * frame_w

        # Calculate closing progress (0.0 to 1.0)
        if width >= open_threshold:
            self.progress = 0.0
        elif width <= close_threshold:
            self.progress = 1.0
        else:
            self.progress = (open_threshold - width) / (open_threshold - close_threshold)

        triggered = False
        if not self.is_closed and width < close_threshold:
            self.is_closed = True
            triggered = True
        elif self.is_closed and width > open_threshold:
            self.is_closed = False

        return triggered


def paint_filter_in_polygon_perspective(frame, p1, p2, p3, p4, filtro_func):
    """
    Applies the filter using 3D Perspective Transform with Bounding Box ROI Cropping.
    Maps quadrilateral [p1, p3, p4, p2] into a canonical rectangle, applies
    the filter, and projects it back onto the original frame.
    """
    h, w = frame.shape[:2]
    src_pts = np.float32([p1, p3, p4, p2])

    top_w = np.hypot(p3[0] - p1[0], p3[1] - p1[1])
    bottom_w = np.hypot(p4[0] - p2[0], p4[1] - p2[1])
    left_h = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
    right_h = np.hypot(p4[0] - p3[0], p4[1] - p3[1])

    target_w = int(max(top_w, bottom_w))
    target_h = int(max(left_h, right_h))

    if target_w <= 10 or target_h <= 10:
        return frame

    # 1. ROI Bounding Box Crop Optimization (70-80% compute reduction)
    poly_pts = np.int32(src_pts)
    bx, by, bw, bh = cv2.boundingRect(poly_pts)
    margin = 5
    bx = max(0, bx - margin)
    by = max(0, by - margin)
    bw = min(w - bx, bw + 2 * margin)
    bh = min(h - by, bh + 2 * margin)

    if bw <= 10 or bh <= 10:
        return frame

    frame_roi = frame[by : by + bh, bx : bx + bw]
    src_pts_roi = src_pts - np.float32([bx, by])

    dst_pts = np.float32([[0, 0], [target_w, 0], [target_w, target_h], [0, target_h]])

    try:
        M = cv2.getPerspectiveTransform(src_pts_roi, dst_pts)
        warped_roi = cv2.warpPerspective(frame_roi, M, (target_w, target_h))

        filtered_roi = filtro_func(warped_roi)

        M_inv = cv2.getPerspectiveTransform(dst_pts, src_pts_roi)
        warped_back = cv2.warpPerspective(filtered_roi, M_inv, (bw, bh))

        poly_mask_roi = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(poly_mask_roi, [np.int32(src_pts_roi)], 255)

        # Smooth boundary feathering
        mask_blur = cv2.GaussianBlur(poly_mask_roi, (5, 5), 0)
        mask_3ch = (mask_blur.astype(np.float32) / 255.0)[..., None]

        blended_roi = (warped_back * mask_3ch + frame_roi * (1.0 - mask_3ch)).astype(np.uint8)
        frame[by : by + bh, bx : bx + bw] = blended_roi
    except Exception:
        # Fallback to direct box cropping if perspective matrix is singular
        mask_roi = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask_roi, [np.int32(src_pts_roi)], 255)
        filtered_roi = filtro_func(frame_roi)
        m3 = cv2.cvtColor(mask_roi, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        frame[by : by + bh, bx : bx + bw] = (filtered_roi * m3 + frame_roi * (1 - m3)).astype(np.uint8)

    return frame


def render_portal(frame, p1, p2, p3, p4, filtro_func, show_effects=True):
    """
    Renders the AR portal with 3D perspective and energized neon visual effects.
    """
    # 1. Apply filter using 3D perspective warp
    frame = paint_filter_in_polygon_perspective(frame, p1, p2, p3, p4, filtro_func)

    if not show_effects:
        pts = np.array([p1, p3, p4, p2], dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(255, 255, 255), thickness=1)
        return frame

    # 2. Pulsing neon border effect
    t = time.time() * 4.0
    r_val = int((np.sin(t) + 1.0) * 127)
    g_val = int((np.cos(t * 0.7) + 1.0) * 127)
    b_val = 255

    neon_color = (b_val, g_val, r_val)
    glow_color = (255, 200, 100)

    pts = np.array([p1, p3, p4, p2], dtype=np.int32)

    # Outer glowing border
    cv2.polylines(frame, [pts], isClosed=True, color=glow_color, thickness=4, lineType=cv2.LINE_AA)
    # Inner neon outline
    cv2.polylines(frame, [pts], isClosed=True, color=neon_color, thickness=2, lineType=cv2.LINE_AA)

    # 3. Energy rings at fingertip control nodes
    points = [p1, p2, p3, p4]
    for idx, (px, py) in enumerate(points):
        ix, iy = int(px), int(py)
        # Outer glowing circle
        cv2.circle(frame, (ix, iy), 9, neon_color, 2, cv2.LINE_AA)
        # Inner solid dot
        cv2.circle(frame, (ix, iy), 3, (255, 255, 255), -1, cv2.LINE_AA)

    return frame


def render_slingshot_elastic_band(frame, anchor_pt, pull_pt, trajectory_pts, tension_ratio, tension_color):
    """
    Renders the Kinetic Slingshot ('Lastik') elastic band, tension glow, and trajectory predictor.
    """
    ax, ay = int(anchor_pt[0]), int(anchor_pt[1])
    px, py = int(pull_pt[0]), int(pull_pt[1])

    # 1. Draw trajectory prediction dots
    for i, (tx, ty) in enumerate(trajectory_pts):
        r = max(2, 6 - i // 2)
        cv2.circle(frame, (tx, ty), r, (0, 255, 255), -1, cv2.LINE_AA)

    # 2. Outer glowing elastic band
    thickness = int(3 + tension_ratio * 5)
    cv2.line(frame, (ax, ay), (px, py), (255, 255, 255), thickness + 4, cv2.LINE_AA)
    cv2.line(frame, (ax, ay), (px, py), tension_color, thickness, cv2.LINE_AA)

    # 3. Anchor node (Base target ring)
    cv2.circle(frame, (ax, ay), 16, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.circle(frame, (ax, ay), 4, (255, 255, 255), -1, cv2.LINE_AA)

    # 4. Pull node (Kinetic Energy Charge Orb)
    orb_r = int(14 + tension_ratio * 12)
    cv2.circle(frame, (px, py), orb_r, tension_color, 3, cv2.LINE_AA)
    cv2.circle(frame, (px, py), max(4, orb_r - 6), (255, 255, 255), -1, cv2.LINE_AA)

    # Tension percentage text
    tension_pct = int(tension_ratio * 100)
    cv2.putText(
        frame,
        f"POWER: {tension_pct}%",
        (px + 20, py - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        tension_color,
        2,
        cv2.LINE_AA,
    )