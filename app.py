import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, render_template

app = Flask(__name__)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -- helpers -----------------------------------------------------------------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark

            # left elbow angle
            l_shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x, lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
            l_elbow    = [lm[mp_pose.PoseLandmark.LEFT_ELBOW].x,    lm[mp_pose.PoseLandmark.LEFT_ELBOW].y]
            l_wrist    = [lm[mp_pose.PoseLandmark.LEFT_WRIST].x,    lm[mp_pose.PoseLandmark.LEFT_WRIST].y]
            left_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)

            # right elbow angle
            r_shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x, lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
            r_elbow    = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW].x,    lm[mp_pose.PoseLandmark.LEFT_ELBOW].y]
            r_wrist    = [lm[mp_pose.PoseLandmark.RIGHT_WRIST].x,    lm[mp_pose.PoseLandmark.LEFT_WRIST].y]
            right_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

            # left squat angle
            l_hip = [lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.LEFT_HIP].y]
            l_knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x, lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
            l_ankle = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]
            left_squat_angle = calculate_angle(l_hip, l_knee, l_ankle)

            # right squat angle
            r_hip = [lm[mp_pose.PoseLandmark.RIGHT_HIP].x, lm[mp_pose.PoseLandmark.RIGHT_HIP].y]
            r_knee = [lm[mp_pose.PoseLandmark.RIGHT_KNEE].x, lm[mp_pose.PoseLandmark.RIGHT_KNEE].y]
            r_ankle = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y]
            right_squat_angle = calculate_angle(r_hip, r_knee, r_ankle)

            # draw left squat angle at (inner) knee
            lkx, lky = int(l_knee[0] * w), int(l_knee[1] * h)
            cv2.putText(frame, f'{left_squat_angle:.0f}', (lkx + 10, lky),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # draw left elbow angle at (inner) elbow
            lex, ley = int(l_elbow[0] * w), int(l_elbow[1] * h)
            cv2.putText(frame, f'{left_elbow_angle:.0f}', (lex + 10, ley),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # draw right squat angle
            rkx, rky = int(r_knee[0] * w), int(r_knee[1] * h)
            cv2.putText(frame, f'{right_squat_angle:.0f}', (rkx+ 10, rky),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

            # draw skeleton
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(235, 213, 173), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(169, 169, 169), thickness=2)
            )

        # encode frame as JPEG and yield as stream
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)