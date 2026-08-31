import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
from screeninfo import get_monitors
from ultralytics import YOLO


WINDOW_NAME = "YOLO Fall + Hand Raise + OLED"
DEFAULT_MODEL = Path(__file__).with_name("yolo11n-pose.pt")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect falls and raised hands with a YOLO pose model."
    )
    parser.add_argument("--camera", type=int, default=1, help="OpenCV camera index.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO pose model path.")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold.")
    parser.add_argument(
        "--fall-seconds", type=float, default=0.8, help="Fall confirmation time."
    )
    parser.add_argument(
        "--hand-seconds", type=float, default=0.35, help="Hand-raise confirmation time."
    )
    parser.add_argument("--screen", type=int, default=0, help="Monitor index.")
    parser.add_argument("--fullscreen", action="store_true", help="Use fullscreen mode.")
    parser.add_argument("--width", type=int, default=1280, help="Capture width.")
    parser.add_argument("--height", type=int, default=720, help="Capture height.")
    parser.add_argument(
        "--serial", default="", help="Arduino port, COM5/auto; empty disables serial."
    )
    parser.add_argument("--baud", type=int, default=9600, help="Arduino baud rate.")
    return parser.parse_args()


def find_arduino_port(serial_module):
    ports = list(serial_module.tools.list_ports.comports())
    keywords = ("arduino", "mega", "ch340", "wch", "usb serial", "usb-serial")

    for port in ports:
        text = f"{port.description} {port.manufacturer} {port.hwid}".lower()
        if any(keyword in text for keyword in keywords):
            return port.device

    for port in ports:
        if port.vid is not None:
            return port.device

    return ""


def open_arduino_serial(port, baud):
    if not port:
        return None

    try:
        import serial
        import serial.tools.list_ports
    except ImportError:
        print("pyserial is not installed. Run: pip install pyserial")
        return None

    if port.lower() == "auto":
        port = find_arduino_port(serial)
        if not port:
            print("No Arduino USB serial port found. Detection will continue without it.")
            return None
        print(f"Auto-selected Arduino serial port: {port}")

    try:
        arduino = serial.Serial(port, baud, timeout=1)
        time.sleep(2.0)
        print(f"Arduino connected on {port} at {baud} baud.")
        return arduino
    except serial.SerialException as exc:
        print(f"Cannot open Arduino serial port {port}: {exc}")
        return None


def send_detection_state(arduino, state, last_state):
    """Send FALL, HAND or NORMAL only when the state changes."""
    if arduino is None or state == last_state:
        return last_state
    try:
        arduino.write((state + "\n").encode("ascii"))
        return state
    except Exception as exc:
        print(f"Failed to send Arduino state {state}: {exc}")
        return last_state


def choose_detection_state(fall_count, hand_count):
    if fall_count:
        return "FALL"
    if hand_count:
        return "HAND"
    return "NORMAL"


def choose_monitor(index):
    monitors = get_monitors()
    if not monitors:
        return None
    if index < 0 or index >= len(monitors):
        index = 0
    return monitors[index]


def draw_label(frame, text, x, y, color, scale=0.72):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )
    y = max(text_height + 10, y)
    cv2.rectangle(
        frame,
        (x, y - text_height - 10),
        (x + text_width + 12, y + baseline - 4),
        color,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x + 6, y - 6),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def visible_point(keypoints, index, min_conf=0.25):
    if index >= len(keypoints):
        return None
    point = keypoints[index]
    if len(point) >= 3 and point[2] < min_conf:
        return None
    return point[:2]


def is_fallen_from_box(x1, y1, x2, y2):
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    return width / height > 1.35 and width * height > 3500


def is_fallen_from_pose(keypoints):
    # COCO: shoulders 5/6, hips 11/12, knees 13/14, ankles 15/16.
    relevant = []
    for index in (5, 6, 11, 12, 13, 14, 15, 16):
        point = visible_point(keypoints, index)
        if point is not None:
            relevant.append(point)

    if len(relevant) < 4:
        return None

    xs = [point[0] for point in relevant]
    ys = [point[1] for point in relevant]
    horizontal_span = max(xs) - min(xs)
    vertical_span = max(1.0, max(ys) - min(ys))

    centers = []
    for indices in ((5, 6), (11, 12), (15, 16)):
        points = [visible_point(keypoints, index) for index in indices]
        points = [point for point in points if point is not None]
        if points:
            centers.append(sum(point[1] for point in points) / len(points))

    mostly_horizontal = horizontal_span > vertical_span * 1.25
    body_flat = len(centers) >= 2 and (
        max(centers) - min(centers) < vertical_span * 0.65
    )
    return mostly_horizontal and body_flat


def raised_hand_sides(keypoints, person_height):
    """Return L/R for wrists clearly above the matching shoulder and elbow."""
    raised = []
    margin = max(12.0, person_height * 0.06)

    # COCO: left shoulder/elbow/wrist 5/7/9; right 6/8/10.
    for side, shoulder_index, elbow_index, wrist_index in (
        ("L", 5, 7, 9),
        ("R", 6, 8, 10),
    ):
        shoulder = visible_point(keypoints, shoulder_index)
        elbow = visible_point(keypoints, elbow_index)
        wrist = visible_point(keypoints, wrist_index)
        if shoulder is None or wrist is None:
            continue

        above_shoulder = wrist[1] < shoulder[1] - margin
        above_elbow = elbow is None or wrist[1] < elbow[1]
        if above_shoulder and above_elbow:
            raised.append(side)

    return raised


def draw_raised_arms(frame, keypoints, raised_sides, color):
    indices_by_side = {"L": (5, 7, 9), "R": (6, 8, 10)}
    for side in raised_sides:
        points = [visible_point(keypoints, i) for i in indices_by_side[side]]
        points = [point for point in points if point is not None]
        for point in points:
            cv2.circle(frame, tuple(map(int, point)), 7, color, -1)
        for first, second in zip(points, points[1:]):
            cv2.line(
                frame,
                tuple(map(int, first)),
                tuple(map(int, second)),
                color,
                4,
            )


def open_camera(index, width, height):
    if os.name == "nt":
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return capture


def main():
    args = parse_args()
    model = YOLO(args.model)
    arduino = open_arduino_serial(args.serial, args.baud)
    last_sent_state = None
    capture = open_camera(args.camera, args.width, args.height)

    if not capture.isOpened():
        raise RuntimeError(
            f"Cannot open camera {args.camera}. Check the camera index and permissions."
        )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    monitor = choose_monitor(args.screen)
    if monitor is not None:
        cv2.moveWindow(WINDOW_NAME, monitor.x, monitor.y)
        cv2.resizeWindow(WINDOW_NAME, monitor.width, monitor.height)
    if args.fullscreen:
        cv2.setWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

    fall_started_at = defaultdict(lambda: None)
    hand_started_at = defaultdict(lambda: None)
    last_seen = {}

    print("Running. Press ESC or Q in the video window to exit.")
    print("Red = fall, magenta = raised hand, green = normal person.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera frame read failed.")
                break

            result = model(frame, conf=args.conf, verbose=False)[0]
            now = time.time()
            person_count = 0
            fall_count = 0
            hand_count = 0

            if result.boxes is not None:
                boxes = result.boxes
                xyxy = boxes.xyxy.cpu().numpy()
                classes = (
                    boxes.cls.cpu().numpy()
                    if boxes.cls is not None
                    else [0] * len(xyxy)
                )
                confidences = (
                    boxes.conf.cpu().numpy()
                    if boxes.conf is not None
                    else [0] * len(xyxy)
                )
                keypoints = (
                    result.keypoints.data.cpu().numpy()
                    if result.keypoints is not None
                    else None
                )

                for index, box in enumerate(xyxy):
                    class_id = int(classes[index])
                    class_name = model.names.get(class_id, str(class_id))
                    if class_name != "person":
                        continue

                    person_count += 1
                    x1, y1, x2, y2 = map(int, box[:4])
                    person_key = index
                    last_seen[person_key] = now
                    pose = (
                        keypoints[index]
                        if keypoints is not None and index < len(keypoints)
                        else None
                    )

                    fallen_by_pose = is_fallen_from_pose(pose) if pose is not None else None
                    fallen = (
                        fallen_by_pose
                        if fallen_by_pose is not None
                        else is_fallen_from_box(x1, y1, x2, y2)
                    )

                    if fallen:
                        if fall_started_at[person_key] is None:
                            fall_started_at[person_key] = now
                    else:
                        fall_started_at[person_key] = None

                    fall_confirmed = (
                        fall_started_at[person_key] is not None
                        and now - fall_started_at[person_key] >= args.fall_seconds
                    )

                    raised_sides = []
                    if pose is not None and not fallen:
                        raised_sides = raised_hand_sides(pose, max(1, y2 - y1))

                    if raised_sides:
                        if hand_started_at[person_key] is None:
                            hand_started_at[person_key] = now
                    else:
                        hand_started_at[person_key] = None

                    hand_confirmed = (
                        hand_started_at[person_key] is not None
                        and now - hand_started_at[person_key] >= args.hand_seconds
                    )

                    if fall_confirmed:
                        fall_count += 1
                    if hand_confirmed:
                        hand_count += 1

                    if fall_confirmed:
                        color = (0, 0, 255)
                        label = "FALL ALERT"
                    elif hand_confirmed:
                        color = (220, 0, 220)
                        side_text = "+".join(raised_sides)
                        label = f"HAND UP {side_text}"
                    elif fallen:
                        color = (0, 180, 255)
                        label = "Possible fall"
                    elif raised_sides:
                        color = (180, 60, 180)
                        label = "Possible hand raise"
                    else:
                        color = (0, 220, 0)
                        label = "Person"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    draw_label(
                        frame,
                        f"{label} {confidences[index]:.2f}",
                        x1,
                        y1,
                        color,
                    )
                    if pose is not None and raised_sides:
                        draw_raised_arms(frame, pose, raised_sides, color)

            stale_keys = [
                key for key, seen_at in last_seen.items() if now - seen_at > 2.0
            ]
            for key in stale_keys:
                last_seen.pop(key, None)
                fall_started_at.pop(key, None)
                hand_started_at.pop(key, None)

            if fall_count:
                status_color = (0, 0, 255)
            elif hand_count:
                status_color = (220, 0, 220)
            else:
                status_color = (40, 40, 40)

            status = (
                f"Persons: {person_count}   Falls: {fall_count}   "
                f"Hands up: {hand_count}   ESC/Q: exit"
            )
            draw_label(frame, status, 16, 38, status_color, scale=0.68)

            detection_state = choose_detection_state(fall_count, hand_count)

            last_sent_state = send_detection_state(
                arduino, detection_state, last_sent_state
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        capture.release()
        if arduino is not None:
            send_detection_state(arduino, "NORMAL", last_sent_state)
            arduino.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
