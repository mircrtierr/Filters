import os
import time
import datetime
import cv2
import numpy as np

from hand_tracking import UniversalHandTracker, INDEX_TIP, THUMB_TIP
from geometry import render_portal, portal_width, ClosingGestureDetector
from filters import FILTROS, FILTRO_NAMES


def draw_hud(frame, filtro_index, total_filtros, fps, gesture_detector, hands_detected, show_help=True, notification_msg=""):
    h, w = frame.shape[:2]

    # 1. Semi-transparent header banner
    header_h = 50
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_h), (15, 15, 20), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    # Project Title
    cv2.putText(
        frame,
        "AR PORTAL",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )

    # Current Filter Name & Index
    filter_name = FILTRO_NAMES[filtro_index] if filtro_index < len(FILTRO_NAMES) else f"Filter #{filtro_index + 1}"
    filter_text = f"[{filtro_index + 1}/{total_filtros}] {filter_name}"
    (tw, _), _ = cv2.getTextSize(filter_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(
        frame,
        filter_text,
        (w // 2 - tw // 2, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # FPS Counter
    fps_text = f"{fps:.1f} FPS"
    (fps_w, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(
        frame,
        fps_text,
        (w - fps_w - 15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 150),
        2,
        cv2.LINE_AA,
    )

    # Decorative Cyan Line under Header
    cv2.line(frame, (0, header_h), (w, header_h), (0, 200, 255), 1)

    # 2. Hand tracking status indicator & closing gesture progress bar
    status_y = header_h + 25
    if hands_detected:
        cv2.circle(frame, (25, status_y), 6, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "HANDS DETECTED",
            (40, status_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        # Closing gesture progress bar (when hands are approaching each other)
        if gesture_detector.progress > 0.05:
            bar_w = 120
            bar_h = 8
            bx = 40
            by = status_y + 12
            cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (50, 50, 50), -1)
            fill_w = int(bar_w * min(1.0, gesture_detector.progress))
            color = (0, 165, 255) if gesture_detector.progress < 0.9 else (0, 255, 255)
            cv2.rectangle(frame, (bx, by), (bx + fill_w, by + bar_h), color, -1)
            cv2.putText(
                frame,
                "CHANGING FILTER...",
                (bx + bar_w + 10, by + 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )
    else:
        cv2.circle(frame, (25, status_y), 6, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "BRING BOTH HANDS TOGETHER TO ACTIVATE PORTAL",
            (40, status_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 180, 255),
            1,
            cv2.LINE_AA,
        )

    # 3. Popup notification banner (e.g., Snapshot saved)
    if notification_msg:
        cv2.rectangle(frame, (0, h - 75), (w, h - 45), (0, 120, 50), -1)
        cv2.putText(
            frame,
            notification_msg,
            (20, h - 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # 4. Keyboard shortcuts footer banner
    if show_help:
        footer_h = 30
        overlay_foot = frame.copy()
        cv2.rectangle(overlay_foot, (0, h - footer_h), (w, h), (10, 10, 15), -1)
        frame = cv2.addWeighted(overlay_foot, 0.75, frame, 0.25, 0)

        help_text = "[N / SPACE]: Next | [P]: Prev | [S]: Snapshot | [H]: HUD | [Q / ESC]: Quit"
        (htw, _), _ = cv2.getTextSize(help_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(
            frame,
            help_text,
            (w // 2 - htw // 2, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    return frame


def main():
    print("==================================================")
    print("       AR PORTAL FILTERS - PYTHON 3.14.6 READY    ")
    print("==================================================")

    tracker = UniversalHandTracker(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera connection or permissions."
        )

    filtro_index = 0
    closing_detector = ClosingGestureDetector()

    show_hud = True
    notification_msg = ""
    notification_time = 0.0

    prev_frame_time = time.time()
    fps = 0.0

    os.makedirs("snapshots", exist_ok=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # FPS calculation
        curr_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(curr_time - prev_frame_time, 0.001))
        prev_frame_time = curr_time

        # Multi-version hand tracking
        left_hand, right_hand = tracker.process(frame, is_flipped=True)
        hands_detected = (left_hand is not None) and (right_hand is not None)

        if hands_detected:
            lm_left = left_hand.landmark
            lm_right = right_hand.landmark

            p1 = (int(lm_left[INDEX_TIP].x * w), int(lm_left[INDEX_TIP].y * h))
            p2 = (int(lm_left[THUMB_TIP].x * w), int(lm_left[THUMB_TIP].y * h))
            p3 = (int(lm_right[INDEX_TIP].x * w), int(lm_right[INDEX_TIP].y * h))
            p4 = (int(lm_right[THUMB_TIP].x * w), int(lm_right[THUMB_TIP].y * h))

            width = portal_width(p1, p2, p3, p4)

            if closing_detector.update(width, w):
                filtro_index = (filtro_index + 1) % len(FILTROS)

            frame = render_portal(frame, p1, p2, p3, p4, FILTROS[filtro_index], show_effects=show_hud)
        else:
            closing_detector.update(w, w)

        # Hide popup notification after 2.5 seconds
        if notification_msg and (curr_time - notification_time > 2.5):
            notification_msg = ""

        # Draw HUD interface
        if show_hud:
            frame = draw_hud(
                frame,
                filtro_index,
                len(FILTROS),
                fps,
                closing_detector,
                hands_detected,
                show_help=True,
                notification_msg=notification_msg,
            )

        cv2.imshow("AR Portal Filters - Python 3.14", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC to quit
            break
        elif key in (ord("n"), ord("N"), 32):  # 'n' or SPACE for next filter
            filtro_index = (filtro_index + 1) % len(FILTROS)
        elif key in (ord("p"), ord("P")):  # 'p' for previous filter
            filtro_index = (filtro_index - 1) % len(FILTROS)
        elif key in (ord("h"), ord("H")):  # 'h' to toggle HUD
            show_hud = not show_hud
        elif key in (ord("s"), ord("S")):  # 's' to capture photo snapshot
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"snapshots/portal_snapshot_{timestamp}.png"
            cv2.imwrite(filename, frame)
            notification_msg = f"SNAPSHOT SAVED: {filename}"
            notification_time = curr_time
            print(f"[AR Portal] Snapshot saved to: {filename}")

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()