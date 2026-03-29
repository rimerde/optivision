import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, render_template, jsonify, request
import threading
import time
import json
import urllib.request

app = Flask(__name__)

#mediapipe woopwoop
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -- shared state ----------------------------------------------------------
state = {
    "exercise": "bicep",        # "bicep" | "squat"
    "patient_name": "patient",  # pretty self explanatory

    # calibration
    "prep_duration": 3,         # seconds before calibration begins
    "calibrating": None,        # None | "start" | "end"
    "calib_buffer": [],         # angle samples during hold
    "calib_start": None,        # timestamp when hold began
    "calib_duration": 5,        # seconds to hold
    "calib_phase": None,        # indicating calibration phase

    # calibrated ranges (per exercise)
    "bicep": {"start": None, "end": None},
    "squat": {"start": None, "end": None},

    # rep counting
    "reps": {"bicep": 0, "squat": 0},
    "rep_state": {"bicep": "start", "squat": "start"},  # "start" | "end"
    "max_reps": 5,
    "session_complete": {"bicep": False, "squat": False},

    # rep angle tracking (for trend analysis)
    # each entry looks like this: { rep:N, min_angle:X, max_angle:Y }
    "rep_angles": {"bicep": [], "squat": []},
    "current_rep_min": {"bicep": 999, "squat": 999},
    "current_rep_max": {"bicep": 0,   "squat": 0},

    # trial history (in-memory mock trials for demo purposes + real sessions!)
    # each trial looks like this: { id, exercise, timestamp, reps, rep_angles, ai_insight }
    "trials": [],
    "trial_counter": 1,

    # feedback
    "current_angle": 0,
    "feedback": "", # warning text
    "calib_status": "", # status message for frontend
}
lock = threading.Lock()

# -- mock trial history ------------------------------------------------------
def make_mock_trials():
    mock = [
        {
            "id": 1,
            "exercise": "bicep",
            "timestamp": "Today, 9:14 AM",
            "reps": 5,
            "rep_angles": [
                {"rep": 1, "min_angle": 42, "max_angle": 158},
                {"rep": 2, "min_angle": 40, "max_angle": 162},
                {"rep": 3, "min_angle": 38, "max_angle": 160},
                {"rep": 4, "min_angle": 44, "max_angle": 155},
                {"rep": 5, "min_angle": 36, "max_angle": 163},
            ],
            "ai_insight": "Good range maintained throughout. Slight dip in rep 4 — possible fatigue. Overall trend is positive."
        },
        {
            "id": 2,
            "exercise": "squat",
            "timestamp": "Today, 9:22 AM",
            "reps": 5,
            "rep_angles": [
                {"rep": 1, "min_angle": 88, "max_angle": 172},
                {"rep": 2, "min_angle": 85, "max_angle": 170},
                {"rep": 3, "min_angle": 80, "max_angle": 168},
                {"rep": 4, "min_angle": 78, "max_angle": 165},
                {"rep": 5, "min_angle": 75, "max_angle": 163},
            ],
            "ai_insight": "Consistent depth improvement across reps. Watch knee angle on reps 4-5 — getting close to lower threshold."
        },
    ]
    with lock:
        state["trials"] = mock
        state["trial_counter"] = 3

make_mock_trials()

# -- helpers -----------------------------------------------------------------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

def get_color_for_deviation(angle, start, end):
    """
    Returns RGB color based on how far outside the calibrated range the angle is.
    green = within range, yellow = slightly out of range, orange = moderately out of range, red = far out of range.
    """
    lo, hi = min(start, end), max(start, end)
    margin = abs(hi - lo) * 0.05 # 5% of range = tolerance band

    if lo - margin <= angle <= hi + margin:
        return (0, 255, 0) # green: within range
    
    deviation = max(lo - margin - angle, angle - hi - margin)
    range_size = abs(hi - lo) if abs(hi - lo) > 0 else 1

    ratio = min(deviation / (range_size * 0.5), 1.0)

    if ratio < 0.4:
        return (0, 200, 255) # yellow
    elif ratio < 0.75:
        return (0, 120, 255) # orange
    else:
        return (0, 0, 255) # red

def get_feedback(angle, start, end):
    lo, hi = min(start, end), max(start, end)
    margin = abs(hi - lo) * 0.1
    if angle < lo - margin:
        return "Too low - ease up"
    elif angle > hi + margin:
        return "Too high - ease up"
    return ""

def posture_score(rep_angles):
    # simple score: average range of motion as % of best rep's range
    if not rep_angles:
        return 0
    ranges = [r["max_angle"] - r["min_angle"] for r in rep_angles]
    best = max(ranges)
    if best == 0:
        return 0
    return round(sum(ranges) / len(ranges) / best * 100)

def call_gemini(prompt, api_key):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}]
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except urllib.error.HTTPError as e:
        # -- print full error body so we can see what's wrong --
        error_body = e.read().decode("utf-8")
        print(f"Gemini error {e.code}: {error_body}")
        return f"AI insight unavailable ({e.code}: {error_body[:200]})"
    except Exception as e:
        return f"AI insight unavailable ({e})"
    
def generate_ai_insight(exercise, rep_angles, api_key):
    # build a prompt with the session data
    lines = "\n".join(
        f"  Rep {r['rep']}: min={r['min_angle']:.1f}° max={r['max_angle']:.1f}° range={r['max_angle']-r['min_angle']:.1f}°"
        for r in rep_angles
    )
    prompt = (
        f"You are a physiotherapy assistant AI. A patient just completed 5 reps of {exercise} curls. "
        f"Here is their joint angle data:\n{lines}\n\n"
        f"In 2-3 sentences, give a concise clinical insight about their range of motion, "
        f"consistency, and any concerns. Be encouraging but precise."
    )
    return call_gemini(prompt, api_key)

def update_reps(exercise, angle, start, end):
    """Counts a rep when user moves from start zone -> end zone -> start zone."""
    lo, hi = min(start, end), max(start, end)
    zone_size = abs(hi - lo) * 0.15

    in_start_zone = abs(angle - start) < zone_size
    in_end_zone   = abs(angle - end)   < zone_size

    if state["session_complete"][exercise]:
        return
    
    # track min/max for current in-progress rep
    state["current_rep_min"][exercise] = min(state["current_rep_min"][exercise], angle)
    state["current_rep_max"][exercise] = max(state["current_rep_max"][exercise], angle)

    current = state["rep_state"][exercise]
    if current == "start" and in_end_zone:
        state["rep_state"][exercise] = "end"
    elif current == "end" and in_start_zone:
        state["rep_state"][exercise] = "start"
        state["reps"][exercise] += 1
        # save this rep's angle range
        state["rep_angles"][exercise].append({
            "rep":       state["reps"][exercise],
            "min_angle": round(state["current_rep_min"][exercise], 1),
            "max_angle": round(state["current_rep_max"][exercise], 1),
        })
        # reset per-rep trackers
        state["current_rep_min"][exercise] = 999
        state["current_rep_max"][exercise] = 0

        if state["reps"][exercise] >= state["max_reps"]:
            state["session_complete"][exercise] = True

# -- frame generation ----------------------------------------------------------------------
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        with lock:
            exercise    = state["exercise"]
            calibrating = state["calibrating"]

        angle    = None
        joint_px = None

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark

        # -- revamped coord pull -----------------------------------------------------------------------
            if exercise == "bicep":
                    a = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x, lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
                    b = [lm[mp_pose.PoseLandmark.LEFT_ELBOW].x,    lm[mp_pose.PoseLandmark.LEFT_ELBOW].y]
                    c = [lm[mp_pose.PoseLandmark.LEFT_WRIST].x,    lm[mp_pose.PoseLandmark.LEFT_WRIST].y]
            else:   # squat
                    a = [lm[mp_pose.PoseLandmark.LEFT_HIP].x,   lm[mp_pose.PoseLandmark.LEFT_HIP].y]
                    b = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x,  lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
                    c = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]

            angle    = calculate_angle(a, b, c)
            joint_px = (int(b[0] * w), int(b[1] * h))

            # -- calibration sampling ------------------------------------------------------------------------
            with lock:
                if calibrating:
                    elapsed = time.time() - state["calib_start"]
                    phase   = state["calib_phase"]

                    if phase == 'prep':
                        remaining = int(state["prep_duration"] - elapsed) + 1
                        state["calib_status"] = f"Get into position... {remaining}s"
                        if elapsed >= state["prep_duration"]:
                            # switch to hold phase
                            state["calib_phase"]  = 'hold'
                            state["calib_start"]  = time.time()  # reser timer for hold
                            state["calib_status"] = f"Hold still... {state['calib_duration']}s"

                    elif phase == 'hold':
                        remaining = int(state["calib_duration"] - elapsed) + 1
                        state["calib_buffer"].append(angle)
                        state["calib_status"] = f"Hold still... {remaining}s"

                        if elapsed >= state["calib_duration"]:
                            avg = float(np.mean(state["calib_buffer"]))
                            state[exercise][calibrating] = avg
                            state["calib_buffer"]  = []
                            state["calibrating"]   = None
                            state["calib_phase"]   = None
                            state["calib_status"]  = (
                                f"{'Start' if calibrating == 'start' else 'End'} position set to {avg:.1f}°"
                            )

            # -- color & feedback ----------------------------------------------
            with lock:
                start_val = state[exercise]["start"]
                end_val   = state[exercise]["end"]

            fully_calibrated = start_val is not None and end_val is not None

            if fully_calibrated:
                color   = get_color_for_deviation(angle, start_val, end_val)
                warning = get_feedback(angle, start_val, end_val)
                with lock:
                    state["feedback"] = warning
                update_reps(exercise, angle, start_val, end_val)
            else:
                color = (235, 213, 173) # default light blue
                with lock:
                    state["feedback"] = ""

            with lock:
                state["current_angle"] = round(angle, 1)

            # -- phizzy the stick figure! :) ----------------------------------------
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=color,          thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(169, 169, 169), thickness=2)
            )

            # -- angle labels ---------------------------------------------------
            if joint_px:
                cv2.putText(frame, f'{angle:.0f}deg',
                            (joint_px[0] + 10, joint_px[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # encode frame as JPEG and yield as stream
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# -- routes -------------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_exercise', methods=['POST'])
def set_exercise():
    ex = request.json.get('exercise')
    if ex in ('bicep', 'squat'):
        with lock:
            state['exercise']     = ex
            state['feedback']     = ''
            state['calib_status'] = '' # clear status on switch
            state['calib_phase']  = None
            state['calibrating']  = None
    return jsonify(ok=True)

@app.route('/start_calibration', methods=['POST'])
def start_calibration():
    position = request.json.get('position') # "start" | "end"
    with lock:
        state['calibrating']  = position
        state['calib_phase']  = 'prep'
        state['calib_buffer'] = []
        state['calib_start']  = time.time()
        state['calib_status'] = 'Get into position...'
    return jsonify(ok=True)

@app.route('/reset', methods=['POST'])
def reset():
    ex = request.json.get('exercise')
    with lock:
        state['reps'][ex]             = 0
        state['rep_state'][ex]        = 'start'
        state['session_complete'][ex] = False
        state['rep_angles'][ex]       = []
        state['current_rep_min'][ex]  = 999
        state['current_rep_max'][ex]  = 0
        state['feedback']             = ''
    return jsonify(ok=True)

@app.route('/finish_session', methods=['POST'])
def finish_session():
    """
    Called when session completes. Optionally calls Gemini for AI insight.
    POST body: { exercise, gemini_key (optional) }
    """
    data      = request.json
    ex        = data.get('exercise')
    api_key   = data.get('gemini_key', '').strip()

    with lock:
        rep_angles = list(state['rep_angles'][ex])
        reps       = state['reps'][ex]
        trial_id   = state['trial_counter']
        state['trial_counter'] += 1
        name       = state['patient_name']

    # -- get AI insight (if key provided) --
    if api_key and rep_angles:
        insight = generate_ai_insight(ex, rep_angles, api_key)
    else:
        insight = "No AI key provided — insight unavailable."

    score = posture_score(rep_angles)

    trial = {
        "id":         trial_id,
        "exercise":   ex,
        "timestamp":  time.strftime("Today, %I:%M %p"),
        "reps":       reps,
        "rep_angles": rep_angles,
        "score":      score,
        "ai_insight": insight,
    }

    with lock:
        state['trials'].insert(0, trial)    # newest first

    return jsonify(trial=trial)

@app.route('/trials')
def trials():
    with lock:
        return jsonify(trials=state['trials'])

@app.route('/set_patient', methods=['POST'])
def set_patient():
    name = request.json.get('name', '').strip()
    if name:
        with lock:
            state['patient_name'] = name
    return jsonify(ok=True)

@app.route('/list_models')
def list_models():
    api_key = request.args.get('key')
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read())
        names = [m["name"] for m in data["models"] if "generateContent" in m.get("supportedGenerationMethods", [])]
        return jsonify(names)

@app.route('/status')
def status():
    with lock:
        ex = state['exercise']
        return jsonify(
            exercise         = ex,
            angle            = state['current_angle'],
            feedback         = state['feedback'],
            calib_status     = state['calib_status'],
            calib_phase      = state['calib_phase'],
            calibrating      = state['calibrating'],
            reps             = state['reps'][ex],
            start_set        = state[ex]['start'] is not None,
            end_set          = state[ex]['end']   is not None,
            start_val        = state[ex]['start'],
            end_val          = state[ex]['end'],
            session_complete = state['session_complete'][ex],
            patient_name     = state['patient_name'],
        )

if __name__ == '__main__':
    app.run(debug=True)