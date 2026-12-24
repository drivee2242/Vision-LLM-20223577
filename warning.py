
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


base_option = python.BaseOptions(
    model_asset_path="src/models/MediaPipe/hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_option,
    num_hands=2
)

hand_detector = vision.HandLandmarker.create_from_options(options)

connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
finger_tips = (4, 8, 12, 16, 20)


pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)


# 초록색(LAB) 범위
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([30, 60, 90], dtype=np.uint8)


# 거리별 경고 기준 (픽셀)
SAFE_DISTANCE = 150
WARNING_DISTANCE = 80


cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (5, 5)
)


while True:

    ret, frame = cap.read()

    if not ret:
        break

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # 이미지 좌우 반전 및 RGB 변환
    frame = cv2.flip(frame, 0)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    h, w = frame.shape[:2]

    # 손 탐지
    result = hand_detector.detect(
        mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
    )

    # 손 개수 및 좌우 표시
    labels = [
        "Left" if hand[0].category_name == "Right" else "Right"
        for hand in result.handedness
    ]

    cv2.putText(
        frame,
        f"Hands: {len(result.hand_landmarks)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        " / ".join(labels),
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # 손가락 끝 좌표 저장
    hand_points = []

    # 각 손의 Landmark 표시
    for hand in result.hand_landmarks:

        points = [
            (int(p.x * w), int(p.y * h))
            for p in hand
        ]

        # 손가락 끝 좌표 저장
        for tip_idx in finger_tips:
            hand_points.append(points[tip_idx])

        # Landmark 연결선
        for c in connections:
            cv2.line(
                frame,
                points[c.start],
                points[c.end],
                (0, 255, 0),
                2
            )

        # Landmark 점 표시
        for i, point in enumerate(points):

            color = (0, 0, 255) if i in finger_tips else (255, 0, 0)

            cv2.circle(
                frame,
                point,
                6 if i in finger_tips else 4,
                color,
                -1
            )

    # 이미지 전처리
    frame_blur = cv2.GaussianBlur(
        frame,
        (7, 7),
        0
    )

    frame_lab = cv2.cvtColor(
        frame_blur,
        cv2.COLOR_BGR2LAB
    )

    # Color Segmentation
    mask = cv2.inRange(
        frame_lab,
        green_lower,
        green_upper
    )

    # Morphological Operation
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    # Contour 추출
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # 공 검출
    if len(contours) > 0:

        largest_contour = max(
            contours,
            key=cv2.contourArea
        )

        # 작은 노이즈 제거
        if cv2.contourArea(largest_contour) > 100:

            (x, y), radius = cv2.minEnclosingCircle(
                largest_contour
            )

            ball_center = (int(x), int(y))
            radius = int(radius)

            # 초록색 공 표시
            cv2.circle(
                frame,
                ball_center,
                radius,
                (255, 0, 0),
                2
            )

            cv2.circle(
                frame,
                ball_center,
                5,
                (255, 0, 0),
                -1
            )

            # 손가락과 공 사이 거리 측정
            if len(hand_points) > 0:

                distances = []

                for point in hand_points:

                    center_distance = np.linalg.norm(
                        np.array(ball_center) - np.array(point)
                    )

                    # 공 중심 거리에서 공 반지름 차감
                    surface_distance = max(
                        0,
                        center_distance - radius
                    )

                    distances.append(surface_distance)

                # 가장 가까운 손가락 선택
                min_idx = np.argmin(distances)

                min_distance = distances[min_idx]
                nearest_point = hand_points[min_idx]

                # 상태 판정
                if min_distance <= WARNING_DISTANCE:

                    status = "STOP"
                    color = (0, 0, 255)

                elif min_distance <= SAFE_DISTANCE:

                    status = "WARNING"
                    color = (0, 255, 255)

                else:

                    status = "SAFE"
                    color = (0, 255, 0)

                # 손가락과 공 표면을 잇는 선
                cv2.line(
                    frame,
                    nearest_point,
                    ball_center,
                    color,
                    2
                )

                # 상태 출력
                cv2.putText(
                    frame,
                    f"STATUS: {status}",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    color,
                    3
                )

                # 거리 출력
                cv2.putText(
                    frame,
                    f"Distance: {min_distance:.1f} px",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "STATUS: NO HAND",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2
                )

    else:

        cv2.putText(
            frame,
            "NO BALL DETECTED",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # 화면 출력
    cv2.imshow(
        "MediaPipe Hand & Ball Detection",
        frame
    )


hand_detector.close()
cap.release()
cv2.destroyAllWindows()
