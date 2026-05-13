from flask import Flask, render_template, Response, jsonify, request, redirect, url_for, session, flash
import cv2
import os
import struct
from datetime import datetime
import threading
from functools import wraps
from test_db import insert_detection, create_tables, get_all_detections, get_detection_summary
from dotenv import load_dotenv
import base64
import numpy as np

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'supersecretkey123')
USERNAME = os.getenv('APP_USERNAME', 'admin')
PASSWORD = os.getenv('APP_PASSWORD', '1234')

# =====================================
# MODEL FILES AND CONFIGURATION
# =====================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_FOLDER = os.path.join(BASE_DIR, "recorded_videos")
os.makedirs(VIDEO_FOLDER, exist_ok=True)

faceProto = os.path.join(BASE_DIR, "opencv_face_detector.pbtxt")
faceModel = os.path.join(BASE_DIR, "opencv_face_detector_uint8.pb")
ageProto = os.path.join(BASE_DIR, "age_deploy.prototxt")
ageModel = os.path.join(BASE_DIR, "age_net.caffemodel")
genderProto = os.path.join(BASE_DIR, "gender_deploy.prototxt")
genderModel = os.path.join(BASE_DIR, "gender_net.caffemodel")

faceNet = cv2.dnn.readNet(faceModel, faceProto)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
genderList = ['Male', 'Female']
padding = 20

def parse_confidence(value):
    if value is None:
        return 0.0
    if isinstance(value, float):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            return float(value.decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            if len(value) == 4:
                return struct.unpack('<f', bytes(value))[0]
            if len(value) == 8:
                return struct.unpack('<d', bytes(value))[0]
            return float(str(value))
    return float(value)


def login_required(view):
    @wraps(view)
    def wrapped_view(**kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login', next=request.path))
        return view(**kwargs)
    return wrapped_view


@app.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('logged_in'):
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        if username == USERNAME and password == PASSWORD:
            session.clear()
            session['logged_in'] = True
            session['username'] = username
            next_page = request.args.get('next') or url_for('index')
            return redirect(next_page)

        flash('Invalid username or password')

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# =====================================
# CAMERA VARIABLES
# =====================================
camera = None
is_recording = False
video_writer = None
video_path = None

# =====================================
# FACE DETECTION
# =====================================
def faceBox(faceNet, frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=False)
    faceNet.setInput(blob)
    detection = faceNet.forward()
    bboxs = []
    for i in range(detection.shape[2]):
        confidence = detection[0, 0, i, 2]
        if confidence > 0.7:
            x1 = int(detection[0, 0, i, 3] * w)
            y1 = int(detection[0, 0, i, 4] * h)
            x2 = int(detection[0, 0, i, 5] * w)
            y2 = int(detection[0, 0, i, 6] * h)
            bboxs.append([x1, y1, x2, y2])
    return bboxs

# =====================================
# ROUTES
# =====================================
@app.route('/')
@login_required
def index():
    return render_template('index.html')

@app.route('/video_feed')
@login_required
def video_feed():
    global camera, is_recording, video_writer, video_path
    
    if camera is None:
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    def generate():
        global is_recording, video_writer, video_path
        
        while True:
            ret, frame = camera.read()
            if not ret:
                break
            
            # Flip frame horizontally
            frame = cv2.flip(frame, 1)
            
            # Face detection
            bboxs = faceBox(faceNet, frame)
            
            # Process each face
            for bbox in bboxs:
                x1, y1, x2, y2 = bbox
                face = frame[max(0, y1 - padding):min(frame.shape[0], y2 + padding),
                             max(0, x1 - padding):min(frame.shape[1], x2 + padding)]
                
                if face.size == 0:
                    continue
                
                # Age and gender prediction
                blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
                
                genderNet.setInput(blob)
                genderPred = genderNet.forward()
                gender = genderList[genderPred[0].argmax()]
                genderScore = genderPred[0].max()
                
                ageNet.setInput(blob)
                agePred = ageNet.forward()
                age = ageList[agePred[0].argmax()]
                
                # Draw rectangle and label
                label = f"{gender} {age}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Track best detection for this recording session
                if is_recording:
                    current_confidence = float(genderScore)
                    if current_video_detection is None or current_confidence > current_video_detection['gender_confidence']:
                        current_video_detection = {
                            'gender': gender,
                            'age': age,
                            'gender_confidence': current_confidence
                        }
            
            # Write frame to video file if recording
            if is_recording and video_writer is not None:
                video_writer.write(frame)
            
            # Encode frame to JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_recording', methods=['POST'])
@login_required
def start_recording():
    global is_recording, video_writer, video_path, current_video_detection
    
    if not is_recording:
        is_recording = True
        video_path = os.path.join(VIDEO_FOLDER, f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi")
        current_video_detection = None
        
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        video_writer = cv2.VideoWriter(video_path, fourcc, 20.0, (640, 480))
        
        return jsonify({'status': 'Recording started'})
    
    return jsonify({'status': 'Already recording'})

@app.route('/stop_recording', methods=['POST'])
@login_required
def stop_recording():
    global is_recording, video_writer, video_path, current_video_detection
    
    if is_recording:
        is_recording = False
        if video_writer:
            video_writer.release()
            video_writer = None

        if current_video_detection and video_path:
            try:
                insert_detection(
                    timestamp=datetime.now(),
                    video_path=video_path,
                    gender=current_video_detection['gender'],
                    age=current_video_detection['age'],
                    gender_confidence=current_video_detection['gender_confidence']
                )
            except Exception:
                pass

        current_video_detection = None
        return jsonify({'status': f'Recording stopped. Video saved to {video_path}'})
    
    return jsonify({'status': 'Not recording'})

@app.route('/get_detections')
@login_required
def get_detections():
    detections = get_all_detections(existing_only=True)
    unique_detections = []
    seen_paths = set()
    for d in detections:
        if d[2] not in seen_paths:
            seen_paths.add(d[2])
            unique_detections.append(d)

    return jsonify({
        'detections': [
            {
                'id': d[0],
                'timestamp': str(d[1]),
                'video_path': d[2],
                'gender': d[3],
                'age': d[4],
                'gender_confidence': parse_confidence(d[5])
            }
            for d in unique_detections
        ]
    })

@app.route('/get_detection_summary')
@login_required
def get_detection_summary_route():
    summary = get_detection_summary()
    try:
        total_videos = len([f for f in os.listdir(VIDEO_FOLDER)
                            if f.lower().endswith(('.avi', '.mp4'))])
    except Exception:
        total_videos = summary.get('total_videos', 0)
    summary['total_videos'] = total_videos
    return jsonify(summary)

@app.route('/health')
def health():
    return jsonify({'status': 'OK'})

# =====================================
# INITIALIZATION
# =====================================
if __name__ == '__main__':
    create_tables()
    app.run(debug=True, host='localhost', port=5000)
