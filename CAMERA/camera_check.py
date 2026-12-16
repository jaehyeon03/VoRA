import os
import cv2
import numpy as np

CAMERAS = {
    "HP Webcam (/dev/video0)": 0,
    "Logitech C525 (/dev/video2)": 2,
}

captures = {}

for name, index in CAMERAS.items():
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"[실패] {name}을 열 수 없습니다.")
    else:
        print(f"[정상] {name} 연결됨")
        captures[name] = cap

if not captures:
    raise RuntimeError("열 수 있는 카메라가 없습니다.")
if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    print("[안내] 그래픽 디스플레이가 없어 영상 창 대신 스냅샷을 저장합니다.")

    for number, (name, cap) in enumerate(captures.items()):
        success, frame = cap.read()
        if success:
            output_path = f"camera_check_{number}.jpg"
            cv2.imwrite(output_path, frame)
            print(f"[저장] {name}: {output_path}")
        else:
            print(f"[실패] {name}: 프레임을 읽을 수 없습니다.")
        cap.release()

    raise SystemExit(0)


print("종료하려면 영상 창에서 q를 누르세요.")

try:
    while True:
        frames = []

        for name, cap in captures.items():
            success, frame = cap.read()

            if not success:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    frame,

                    f"FRAME ERROR: {name}",
                    (20, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
            else:
                frame = cv2.resize(frame, (640, 480))
                cv2.putText(
                    frame,
                    name,
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

            frames.append(frame)

        combined = np.hstack(frames)
        cv2.imshow("SO-101 Camera Check", combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    for cap in captures.values():
        cap.release()

    try:
        cv2.destroyAllWindows()
    except cv2.error:
        # opencv-python-headless에는 GUI 창 정리 기능이 없습니다.
        pass
