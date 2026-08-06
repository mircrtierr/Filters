import os
import time
import datetime
import cv2
import numpy as np

from hand_tracking import ThreadedWebcamStream, UniversalHandTracker, InertialHandPredictor, INDEX_TIP, THUMB_TIP
from geometry import render_portal, portal_width, ClosingGestureDetector, render_slingshot_elastic_band
from filters import FILTROS, FILTRO_NAMES
from physics import SlingshotEngine
from touchdesigner_engine import TouchDesignerEngine

MODE_PORTAL = 0
MODE_SLINGSHOT = 1
MODE_HYBRID = 2
MODE_NAMES = ["AR Portal Filters", "Jarvis Slingshot ('Lastik')", "Hybrid Portal & Slingshot"]


def draw_hud(frame, current_mode, filtro_index, total_filtros, fps, gesture_detector, hands_detected, active_orbs_count, td_enabled, show_help=True, notification_msg=""):
    h, w = frame.shape[:2]

    # 1. Semi-transparent header banner
    header_h = 50
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_h), (15, 15, 20), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    # Project Title
    cv2.putText(
        frame,
        "TOUCHDESIGNER AR SYSTEM",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )

    # Current Mode & Filter Indicator
    mode_str = MODE_NAMES[current_mode]
    td_str = "[TD TRAILS: ON]" if td_enabled else "[TD TRAILS: OFF]"
    if current_mode in (MODE_PORTAL, MODE_HYBRID):
        filter_name = FILTRO_NAMES[filtro_index] if filtro_index < len(FILTRO_NAMES) else f"Filter #{filtro_index + 1}"
        hud_center_text = f"{mode_str} | [{filtro_index + 1}/{total_filtros}] {filter_name} | {td_str}"
    else:
        hud_center_text = f"{mode_str} | Orbs: {active_orbs_count} | {td_str}"

    (tw, _), _ = cv2.getTextSize(hud_center_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    cv2.putText(
        frame,
        hud_center_text,
        (w // 2 - tw // 2, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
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

    # 2. Hand tracking status indicator & mode-specific progress bar
    status_y = header_h + 25
    if hands_detected:
        cv2.circle(frame, (25, status_y), 6, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "INERTIAL TRACKING LOCKED",
            (40, status_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        if current_mode in (MODE_PORTAL, MODE_HYBRID) and gesture_detector.progress > 0.05:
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
            "RAISE HANDS TO ACTIVATE PORTAL / SLINGSHOT",
            (40, status_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 180, 255),
            1,
            cv2.LINE_AA,
        )

    # 3. Popup notification banner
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

        help_text = "[M]: Mode | [F]: TouchDesigner Trails | [N/Space]: Next | [C]: Clear | [S]: Snapshot | [Q]: Quit"
        (htw, _), _ = cv2.getTextSize(help_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(
            frame,
            help_text,
            (w // 2 - htw // 2, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    return frame


def main():
    print("==================================================")
    print("   TOUCHDESIGNER AR SYSTEM - INERTIAL TRACKING    ")
    print("==================================================")

    # Start non-blocking threaded camera stream for max FPS
    stream = ThreadedWebcamStream(src=0, width=1280, height=720).start()
    time.sleep(0.5)

    tracker = UniversalHandTracker(
        max_num_hands=2,
        min_detection_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    predictor = InertialHandPredictor(alpha=0.55, max_extrapolate_frames=10)
    td_engine = TouchDesignerEngine(decay_rate=0.85)

    slingshot_engine = SlingshotEngine()
    closing_detector = ClosingGestureDetector()

    current_mode = MODE_PORTAL
    filtro_index = 0
    show_hud = True
    notification_msg = ""
    notification_time = 0.0

    prev_frame_time = time.time()
    fps = 0.0

    os.makedirs("snapshots", exist_ok=True)

    was_aiming_last_frame = False

    while True:
        ok, frame = stream.read()
        if not ok or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # FPS Calculation
        curr_time = time.time()
        dt = max(0.001, curr_time - prev_frame_time)
        fps = 0.9 * fps + 0.1 * (1.0 / dt)
        prev_frame_time = curr_time

        # Multi-version Hand Tracking with Inertial Motion Prediction
        raw_left, raw_right = tracker.process(frame, is_flipped=True)
        left_hand, right_hand = predictor.update(raw_left, raw_right)
        hands_detected = (left_hand is not None) and (right_hand is not None)

        if hands_detected:
            lm_left = left_hand.landmark
            lm_right = right_hand.landmark

            p1 = (int(lm_left[INDEX_TIP].x * w), int(lm_left[INDEX_TIP].y * h))
            p2 = (int(lm_left[THUMB_TIP].x * w), int(lm_left[THUMB_TIP].y * h))
            p3 = (int(lm_right[INDEX_TIP].x * w), int(lm_right[INDEX_TIP].y * h))
            p4 = (int(lm_right[THUMB_TIP].x * w), int(lm_right[THUMB_TIP].y * h))

            # 1. AR Portal Mode Rendering (Modes 0 & 2)
            if current_mode in (MODE_PORTAL, MODE_HYBRID):
                width = portal_width(p1, p2, p3, p4)

                if closing_detector.update(width, w):
                    filtro_index = (filtro_index + 1) % len(FILTROS)

                frame = render_portal(frame, p1, p2, p3, p4, FILTROS[filtro_index], show_effects=show_hud)

            # 2. Jarvis Slingshot Mode Logic (Modes 1 & 2)
            if current_mode in (MODE_SLINGSHOT, MODE_HYBRID):
                anchor_pt = p1
                pull_pt = p3

                right_pinch_dist = np.hypot(p3[0] - p4[0], p3[1] - p4[1])
                is_pinching = right_pinch_dist < 45

                if is_pinching:
                    if not was_aiming_last_frame:
                        slingshot_engine.start_aim(anchor_pt[0], anchor_pt[1], pull_pt[0], pull_pt[1])
                        was_aiming_last_frame = True
                    else:
                        slingshot_engine.update_aim(pull_pt[0], pull_pt[1])

                    tension_ratio, tension_color = slingshot_engine.get_tension_info()
                    trajectory_pts = slingshot_engine.compute_trajectory_points()
                    render_slingshot_elastic_band(frame, anchor_pt, pull_pt, trajectory_pts, tension_ratio, tension_color)
                else:
                    if was_aiming_last_frame:
                        slingshot_engine.fire()
                        was_aiming_last_frame = False
                        notification_msg = "JARVIS ORB LAUNCHED!"
                        notification_time = curr_time
        else:
            if current_mode in (MODE_PORTAL, MODE_HYBRID):
                closing_detector.update(w, w)
            if was_aiming_last_frame:
                slingshot_engine.fire()
                was_aiming_last_frame = False

        # Update and render physics engine (orbs, particle explosions, collision trails)
        slingshot_engine.update_and_render(frame, curr_time, dt=dt)

        # Apply TouchDesigner Generative Feedback Trails
        frame = td_engine.process(frame)

        # Hide notification banner after 2.5 seconds
        if notification_msg and (curr_time - notification_time > 2.5):
            notification_msg = ""

        # Draw HUD interface
        if show_hud:
            active_orbs_count = len(slingshot_engine.launched_orbs)
            frame = draw_hud(
                frame,
                current_mode,
                filtro_index,
                len(FILTROS),
                fps,
                closing_detector,
                hands_detected,
                active_orbs_count,
                td_engine.enabled,
                show_help=True,
                notification_msg=notification_msg,
            )

        cv2.imshow("TouchDesigner AR System - Python 3.14", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC to quit
            break
        elif key in (ord("m"), ord("M")):  # 'm' to change mode
            current_mode = (current_mode + 1) % len(MODE_NAMES)
            notification_msg = f"MODE: {MODE_NAMES[current_mode].upper()}"
            notification_time = curr_time
        elif key in (ord("f"), ord("F")):  # 'f' to toggle TouchDesigner feedback trails
            td_engine.enabled = not td_engine.enabled
            status_str = "ENABLED" if td_engine.enabled else "DISABLED"
            notification_msg = f"TOUCHDESIGNER TRAILS: {status_str}"
            notification_time = curr_time
        elif key in (ord("c"), ord("C")):  # 'c' to clear launched orbs
            slingshot_engine.clear()
            td_engine.reset()
            notification_msg = "ALL ORBS & FEEDBACK BUFFERS CLEARED"
            notification_time = curr_time
        elif key in (ord("n"), ord("N"), 32):  # 'n' or SPACE for next filter
            filtro_index = (filtro_index + 1) % len(FILTROS)
        elif key in (ord("p"), ord("P")):  # 'p' for previous filter
            filtro_index = (filtro_index - 1) % len(FILTROS)
        elif key in (ord("h"), ord("H")):  # 'h' to toggle HUD
            show_hud = not show_hud
        elif key in (ord("s"), ord("S")):  # 's' to capture snapshot
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"snapshots/td_snapshot_{timestamp}.png"
            cv2.imwrite(filename, frame)
            notification_msg = f"SNAPSHOT SAVED: {filename}"
            notification_time = curr_time

    stream.stop()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()