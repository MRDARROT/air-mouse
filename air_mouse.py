import sys
import time
from pathlib import Path
import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def get_model_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "assets" / "hand_landmarker.task"
    return Path(__file__).resolve().parent.parent / "assets" / "hand_landmarker.task"


def main() -> None:
    model_path = get_model_path()
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0

    screen_w, screen_h = pyautogui.size()
    margin = 0.20
    smoothing = 0.35

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    cap = cv2.VideoCapture(0)
    smooth_x, smooth_y = None, None
    was_pinching = False
    last_click_time = 0.0

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int(time.monotonic() * 1000))

            x1, y1 = int(w * margin), int(h * margin)
            x2, y2 = int(w * (1 - margin)), int(h * (1 - margin))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                index_tip = hand[8]
                thumb_tip = hand[4]

                ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

                nx = max(0.0, min(1.0, (index_tip.x - margin) / (1 - 2 * margin)))
                ny = max(0.0, min(1.0, (index_tip.y - margin) / (1 - 2 * margin)))

                target_x = nx * screen_w
                target_y = ny * screen_h

                if smooth_x is None:
                    smooth_x, smooth_y = target_x, target_y
                else:
                    smooth_x += (target_x - smooth_x) * smoothing
                    smooth_y += (target_y - smooth_y) * smoothing

                pyautogui.moveTo(int(smooth_x), int(smooth_y))

                wrist = hand[0]
                mid_mcp = hand[9]
                hand_scale = max(
                    20.0,
                    (((wrist.x - mid_mcp.x) * w) ** 2 + ((wrist.y - mid_mcp.y) * h) ** 2) ** 0.5,
                )
                pinch_dist = ((ix - tx) ** 2 + (iy - ty) ** 2) ** 0.5
                pinching = pinch_dist < hand_scale * 0.45

                now = time.monotonic()
                if pinching and not was_pinching and (now - last_click_time) > 0.25:
                    pyautogui.click()
                    last_click_time = now
                was_pinching = pinching

                cv2.circle(frame, (ix, iy), 8, (0, 255, 0) if pinching else (255, 255, 0), -1)
                cv2.line(frame, (ix, iy), (tx, ty), (0, 255, 0) if pinching else (200, 200, 200), 2)
            else:
                smooth_x, smooth_y = None, None
                was_pinching = False

            cv2.imshow("Air Mouse", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
