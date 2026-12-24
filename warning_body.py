
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# MediaPipe Hand Landmarker (손 21개 점)
hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task"),
    num_hands=2
)

# MediaPipe Pose Landmarker (몸 33개 점: 어깨, 팔꿈치, 손목, 몸통, 다리 등)
pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="src/models/MediaPipe/pose_landmarker_full.task"),
    num_poses=2,
    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
    min_tracking_confidence=0.3
)

hand_connections = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
finger_tips = (4, 8, 12, 16, 20)

# 몸 연결선 (Pose landmark 번호) 과 부위 이름
# 11/12 어깨, 13/14 팔꿈치, 15/16 손목, 17~22 손(새끼, 검지, 엄지), 23/24 골반
BODY_PARTS = {
    "L upper arm": (11, 13), "L forearm": (13, 15), "L hand": (15, 19),
    "R upper arm": (12, 14), "R forearm": (14, 16), "R hand": (16, 20),
    "shoulders": (11, 12), "L body": (11, 23), "R body": (12, 24), "hips": (23, 24),
}
ARM_PARTS = {"L upper arm", "L forearm", "L hand", "R upper arm", "R forearm", "R hand"}

# 화면에 보이는(가려지지 않은) 점으로 판단할 최소 visibility
VISIBILITY_MIN = 0.3

# 몸 인식은 머리·어깨가 화면에 있어야 사람을 찾는다. 팔만 보일 때는 손목(0)에서
# 중지 뿌리(9) 반대 방향으로 손바닥 길이의 FOREARM_SCALE 배만큼 아래팔을 추정한다.
FOREARM_SCALE = 2.5

# 손만 화면에 있을 때 몸 인식이 손바닥 위에 가짜 사람을 만들어내는 문제를 거른다.
# 양쪽 어깨가 보이고, 어깨 너비가 화면에 잡힌 가장 큰 손바닥 길이(손목~중지 뿌리)의
# SHOULDER_PALM_RATIO 배 이상일 때만 진짜 사람으로 인정한다. (실제 사람은 약 3~4배)
SHOULDER_PALM_RATIO = 1.5


# GStreamer Camera Pipeline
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


# 초록색 공 LAB 범위
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


# 거리 임계값 (픽셀)
SAFE_DISTANCE = 200
WARNING_DISTANCE = 80

# 화면 색상(반투명) 0.0 <= x <= 1.0
TINT_ALPHA = 0.15


def segment_distance(center, a, b):
    """공 중심에서 선분 a-b(팔뚝, 손가락 마디 등)까지의 최소 거리와 가장 가까운 점"""
    c, a, b = (np.array(v, dtype=np.float32) for v in (center, a, b))
    ab = b - a
    length = float(np.dot(ab, ab))
    t = 0.0 if length == 0 else float(np.clip(np.dot(c - a, ab) / length, 0.0, 1.0))
    nearest = a + t * ab
    return float(np.linalg.norm(c - nearest)), (int(nearest[0]), int(nearest[1]))


def detect_body(frame, hand_detector, pose_detector):
    """손·몸을 검출해 화면에 그리고, 거리 계산용 선분 목록 [(부위 이름, 점a, 점b)] 을 돌려준다"""
    h, w = frame.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    hand_result = hand_detector.detect(image)
    pose_result = pose_detector.detect(image)

    segments = []
    arm_sides = set()

    hands = [[(int(p.x * w), int(p.y * h)) for p in hand] for hand in hand_result.hand_landmarks]
    palm = max((float(np.linalg.norm(np.subtract(pts[0], pts[9]))) for pts in hands), default=0.0)

    # 몸(팔·어깨·몸통) 그리기 - 진짜 사람으로 인정된 것만
    poses = []
    for pose in pose_result.pose_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in pose]
        visible = [(p.visibility or 0) >= VISIBILITY_MIN for p in pose]
        shoulder_width = float(np.linalg.norm(np.subtract(points[11], points[12])))
        if visible[11] and visible[12] and shoulder_width >= SHOULDER_PALM_RATIO * palm:
            poses.append((points, visible))

    for points, visible in poses:
        for name, (a, b) in BODY_PARTS.items():
            if visible[a] and visible[b]:
                segments.append((name, points[a], points[b]))
                if name in ARM_PARTS:
                    arm_sides.add(name[0])
                color = (255, 128, 0) if name in ARM_PARTS else (200, 200, 200)
                cv2.line(frame, points[a], points[b], color, 4)

        for i in {i for pair in BODY_PARTS.values() for i in pair}:
            if visible[i]:
                cv2.circle(frame, points[i], 6, (255, 0, 255), -1)

    # 손 그리기 (손가락 마디 하나하나를 선분으로 사용)
    labels = []
    for points, handedness in zip(hands, hand_result.handedness):
        label = "Left" if handedness[0].category_name == "Right" else "Right"
        labels.append(label)

        for a, b in hand_connections:
            segments.append((f"{label} finger", points[a], points[b]))
            cv2.line(frame, points[a], points[b], (0, 255, 0), 2)

        for i, point in enumerate(points):
            color = (0, 0, 255) if i in finger_tips else (255, 0, 0)
            cv2.circle(frame, point, 6 if i in finger_tips else 4, color, -1)

        # 몸 인식이 이 쪽 팔을 못 잡았으면 손에서 아래팔(팔꿈치 방향)을 추정
        if label[0] not in arm_sides:
            wrist = np.array(points[0], dtype=np.float32)
            elbow = wrist + (wrist - np.array(points[9], dtype=np.float32)) * FOREARM_SCALE
            elbow = (int(elbow[0]), int(elbow[1]))
            segments.append((f"{label[0]} forearm(est)", points[0], elbow))
            cv2.line(frame, points[0], elbow, (0, 165, 255), 4)
            cv2.circle(frame, elbow, 7, (0, 165, 255), -1)

    body_text = f"Body: {len(poses)}"
    if len(poses) < len(pose_result.pose_landmarks):
        body_text += f" (fake {len(pose_result.pose_landmarks) - len(poses)} ignored)"
    if not poses:
        body_text += " (forearm estimated from hand)"
    cv2.putText(frame, f"Hands: {len(hand_result.hand_landmarks)}  {body_text}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, " / ".join(labels), (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    return segments


def detect_ball(frame):
    """초록 공의 중심·반지름과 마스크를 돌려준다. 없으면 중심은 None"""
    frame_blur = cv2.GaussianBlur(frame, (7, 7), 0)
    frame_lab = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2LAB)

    mask = cv2.inRange(frame_lab, green_lower, green_upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0, mask

    (x, y), radius = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
    return (int(x), int(y)), int(radius), mask


def nearest_body_part(ball_center, radius, segments):
    """공 표면에서 가장 가까운 신체 부위 (부위 이름, 거리, 그 부위 위의 가장 가까운 점)"""
    best = None
    for name, a, b in segments:
        center_distance, point = segment_distance(ball_center, a, b)
        surface_distance = max(0.0, center_distance - radius)
        if best is None or surface_distance < best[1]:
            best = (name, surface_distance, point)
    return best


def main():
    hand_detector = vision.HandLandmarker.create_from_options(hand_options)
    pose_detector = vision.PoseLandmarker.create_from_options(pose_options)
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    prev_time = time.time()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # esc키 인식
        if cv2.waitKey(1) & 0xFF == 27:
            break

        # 상하 반전 및 원본 프레임 보존 (공 검출은 그림이 없는 원본으로)
        frame = cv2.flip(frame, 0)
        ball_frame = frame.copy()

        # 화면 색상 초기화 변수
        screen_tint_color = None

        # 손 + 몸 검출
        segments = detect_body(frame, hand_detector, pose_detector)

        # 공 검출
        ball_center, radius, mask = detect_ball(ball_frame)

        if ball_center is not None:

            # 공 표시
            cv2.circle(frame, ball_center, radius, (255, 0, 0), 2)
            cv2.circle(frame, ball_center, 5, (255, 0, 0), -1)

            if segments:

                part, min_distance, nearest_point = nearest_body_part(ball_center, radius, segments)

                # 상태 판정
                if min_distance <= WARNING_DISTANCE:
                    status = "STOP"
                    color = (0, 0, 255)
                    screen_tint_color = color

                elif min_distance <= SAFE_DISTANCE:
                    status = "WARNING"
                    color = (0, 255, 255)
                    screen_tint_color = color

                else:
                    status = "SAFE"
                    color = (0, 255, 0)

                # 가장 가까운 신체 부위와 공 연결선
                cv2.line(frame, nearest_point, ball_center, color, 2)

                # 거리·부위·상태 표시
                cv2.putText(frame, f"Distance: {min_distance:.1f} px ({part})", (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"STATUS: {status}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

            else:

                cv2.putText(frame, "STATUS: NO BODY", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        else:

            cv2.putText(frame, "NO BALL DETECTED", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # 화면 색상 변경
        if screen_tint_color is not None:
            overlay = np.full(frame.shape, screen_tint_color, dtype=np.uint8)
            frame = cv2.addWeighted(frame, 1 - TINT_ALPHA, overlay, TINT_ALPHA, 0)

        # FPS 표시 (손·몸 모델 두 개를 돌리므로 속도 확인용)
        now = time.time()
        cv2.putText(frame, f"FPS: {1.0 / max(now - prev_time, 1e-6):.1f}", (20, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        prev_time = now

        # 화면 출력
        cv2.imshow("Object Detection_mask", mask)
        cv2.imshow("MediaPipe Hand & Body & Ball Detection", frame)

    hand_detector.close()
    pose_detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
