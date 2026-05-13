import tkinter as tk
from tkinter import messagebox, ttk
import cv2
from PIL import Image, ImageTk
import os
from datetime import datetime
from dotenv import load_dotenv
from test_db import insert_detection, create_tables, get_gender_totals
import uuid
import threading
from queue import Queue, Empty
import time

# Load environment variables from .env file
load_dotenv()

# =====================================
# LOGIN CREDENTIALS
# =====================================
USERNAME = "admin"
PASSWORD = "Fidel@2026"

# =====================================
# FOLDER SETUP
# =====================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_FOLDER = os.path.join(BASE_DIR, "recorded_videos")
LOG_FILE = os.path.join(BASE_DIR, "capture_log.txt")
os.makedirs(VIDEO_FOLDER, exist_ok=True)

# =====================================
# MODEL FILES
# =====================================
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

# =====================================
# FACE DETECTION
# =====================================
def faceBox(faceNet, frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300,300), [104,117,123], swapRB=False)
    faceNet.setInput(blob)
    detection = faceNet.forward()
    bboxs = []
    for i in range(detection.shape[2]):
        confidence = detection[0,0,i,2]
        if confidence > 0.7:
            x1 = int(detection[0,0,i,3]*w)
            y1 = int(detection[0,0,i,4]*h)
            x2 = int(detection[0,0,i,5]*w)
            y2 = int(detection[0,0,i,6]*h)
            bboxs.append([x1, y1, x2, y2])
    return bboxs

# =====================================
# LOG FUNCTION
# =====================================
def log_capture(video_path):
    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - VIDEO: {video_path}\n")

# =====================================
# CAMERA WINDOW
# =====================================
def open_camera(parent_window):
    camera_window = tk.Toplevel()
    camera_window.title("Live Camera")
    camera_window.geometry("850x700")
    camera_window.configure(bg="#1e1e2f")

    video_label = tk.Label(camera_window, bg="#0a0e27")
    video_label.pack(pady=10, fill="both", expand=True)
    
    status_var = tk.StringVar(value="Recording...")
    status_label = tk.Label(camera_window, textvariable=status_var, fg="green", bg="#1e1e2f", font=("Arial", 10))
    status_label.pack()

    record_button = tk.Button(camera_window,
                              text="● Recording",
                              bg="#c41e3a",
                              fg="white",
                              width=25,
                              state="disabled",
                              disabledforeground="white")
    record_button.pack(pady=(5, 10))

    cap = None
    video_writer = None
    video_path = None
    
    # Simple shared state
    state = {
        'running': True,
        'frame': None,
        'lock': threading.Lock(),
        'detections': [],  # Store detections to persist across frames
        'status': 'Recording...'
    }

    def init_camera():
        nonlocal cap, video_writer, video_path
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                messagebox.showerror("Camera Error", "Cannot access webcam.")
                state['running'] = False
                return False
            
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            filename = f"recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex}.avi"
            video_path = os.path.join(VIDEO_FOLDER, filename)
            
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (640, 480))
            
            return True
        except Exception as e:
            messagebox.showerror("Camera Error", f"Failed to initialize camera: {str(e)}")
            state['running'] = False
            return False

    def capture_worker():
        """Background thread: capture frames and process AI"""
        try:
            frame_count = 0
            while state['running']:
                try:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    
                    # Resize to target size
                    frame = cv2.resize(frame, (640, 480))
                    
                    # Add timestamp
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    cv2.putText(frame, timestamp, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Process AI every 4th frame to avoid overhead
                    frame_count += 1
                    if frame_count % 4 == 0:
                        try:
                            # Face detection
                            bboxs = faceBox(faceNet, frame.copy())
                            new_detections = []
                            for bbox in bboxs:
                                # Extract face region
                                face = frame[max(0, bbox[1]-padding):min(bbox[3]+padding, frame.shape[0]),
                                           max(0, bbox[0]-padding):min(bbox[2]+padding, frame.shape[1])]
                                
                                if face.size == 0:
                                    continue
                                
                                # Prepare blob for neural networks
                                blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
                                
                                # Gender detection
                                try:
                                    genderNet.setInput(blob)
                                    gender_output = genderNet.forward()[0]
                                    gender = genderList[gender_output.argmax()]
                                    gender_confidence = gender_output[gender_output.argmax()]
                                except:
                                    gender = "Unknown"
                                    gender_confidence = 0.0
                                
                                # Age detection
                                try:
                                    ageNet.setInput(blob)
                                    age_output = ageNet.forward()[0]
                                    age = ageList[age_output.argmax()]
                                    age_confidence = age_output[age_output.argmax()]
                                except:
                                    age = "Unknown"
                                    age_confidence = 0.0
                                
                                new_detections.append({
                                    'bbox': bbox,
                                    'gender': gender,
                                    'age': age,
                                    'gender_confidence': gender_confidence
                                })
                                
                                # Save detection to database
                                try:
                                    insert_detection(datetime.now(), video_path, gender, age, gender_confidence)
                                except:
                                    pass
                            
                            detection_message = "Face detected" if new_detections else "No face found"
                            # Update stored detections
                            with state['lock']:
                                state['detections'] = new_detections
                                state['status'] = detection_message
                            video_label.after(0, status_var.set, detection_message)
                        except Exception as e:
                            # Skip AI processing on error, continue capturing
                            pass
                    
                    # Draw persisted detections on every frame
                    with state['lock']:
                        detections_copy = list(state['detections'])
                    if detections_copy:
                        for detection in detections_copy:
                            bbox = detection['bbox']
                            gender = detection['gender']
                            age = detection['age']
                            label = f"{gender}, {age}"
                            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
                            cv2.rectangle(frame, (bbox[0], bbox[1]-30), (bbox[2], bbox[1]), (0, 255, 0), -1)
                            cv2.putText(frame, label, (bbox[0], bbox[1]-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    else:
                        cv2.putText(frame, "No face found", (10, 470),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    
                    # Save to video file
                    try:
                        video_writer.write(frame)
                    except:
                        pass
                    
                    # Update shared frame for display
                    with state['lock']:
                        state['frame'] = frame.copy()
                    
                except Exception as e:
                    continue
        except Exception as e:
            pass
        finally:
            pass

    def display_worker():
        """Main thread: display frames from capture"""
        if not state['running']:
            return
        
        try:
            with state['lock']:
                frame = state['frame']
            
            if frame is not None:
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    imgtk = ImageTk.PhotoImage(img)
                    video_label.imgtk = imgtk
                    video_label.configure(image=imgtk)
                except Exception as e:
                    pass
        except Exception as e:
            pass
        
        # Schedule next update
        if state['running']:
            video_label.after(33, display_worker)

    def stop_camera():
        """Stop and cleanup"""
        state['running'] = False
        
        time.sleep(0.3)
        
        try:
            if cap and cap.isOpened():
                cap.release()
        except:
            pass
        
        try:
            if video_writer:
                video_writer.release()
        except:
            pass
        
        try:
            if video_path:
                log_capture(video_path)
                status_var.set(f"Saved recording: {os.path.basename(video_path)}")
        except:
            pass
        
        try:
            camera_window.destroy()
        except:
            pass
        
        try:
            parent_window.deiconify()
        except:
            pass

    # Initialize camera
    if not init_camera():
        return

    # Start capture thread
    capture_thread = threading.Thread(target=capture_worker, daemon=True)
    capture_thread.start()

    # Start display updates
    display_worker()

    # Create back button
    tk.Button(
        camera_window,
        text="Back to Dashboard",
        bg="#FF8C00",
        fg="white",
        width=25,
        command=stop_camera
    ).pack(pady=10)

    camera_window.protocol("WM_DELETE_WINDOW", stop_camera)
    parent_window.withdraw()

# =====================================
# VIDEO PLAYER WITH DATE SELECTION
# =====================================
class VideoPlayer:
    def __init__(self, master):
        self.master = master
        self.master.title("Video Management System")
        self.master.geometry("1000x700")
        self.master.configure(bg="#0a0e27")
        
        # Main container
        main_container = tk.Frame(self.master, bg="#0a0e27")
        main_container.pack(fill="both", expand=True, padx=0, pady=0)
        
        # Header
        header = tk.Frame(main_container, bg="#1a1f3a", height=70)
        header.pack(fill="x", padx=0, pady=0)
        header.pack_propagate(False)
        
        tk.Label(header, text="📹 Video Management System", 
                fg="#00d4ff", bg="#1a1f3a", 
                font=("Segoe UI", 18, "bold")).pack(side="left", padx=20, pady=12)
        
        # Content container
        content = tk.Frame(main_container, bg="#0a0e27")
        content.pack(fill="both", expand=True, padx=15, pady=15)
        
        # Left panel - Video display
        left_panel = tk.Frame(content, bg="#1a1f3a", relief="flat", bd=1)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        tk.Label(left_panel, text="Now Playing", fg="#00d4ff", bg="#1a1f3a",
                font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=12, pady=(8, 3))
        
        self.video_label = tk.Label(left_panel, bg="#0a0e27")
        self.video_label.pack(padx=8, pady=8, fill="both", expand=True)
        
        # Video info display
        info_frame = tk.Frame(left_panel, bg="#16213e", height=50)
        info_frame.pack(fill="x", padx=8, pady=(0, 8))
        info_frame.pack_propagate(False)
        
        self.info_label = tk.Label(info_frame, text="No video selected", 
                                   fg="#00d4ff", bg="#16213e",
                                   font=("Segoe UI", 9), justify="left")
        self.info_label.pack(anchor="w", padx=10, pady=8)
        
        # Right panel - Controls
        right_panel = tk.Frame(content, bg="#1a1f3a", width=230)
        right_panel.pack(side="right", fill="both", padx=(10, 0))
        right_panel.pack_propagate(False)
        
        # Load all videos button
        tk.Label(right_panel, text="VIDEO MANAGEMENT", fg="#00d4ff", bg="#1a1f3a",
                font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 3))
        
        tk.Button(right_panel, text="🔄 Refresh Videos", bg="#00d4ff", fg="#0a0e27",
                 font=("Segoe UI", 9, "bold"), command=self.load_all_videos,
                 relief="flat", cursor="hand2").pack(padx=8, pady=(0, 10), fill="x", ipady=6)
        
        # Video list
        tk.Label(right_panel, text="VIDEO LIST", fg="#00d4ff", bg="#1a1f3a",
                font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 3))
        
        list_frame = tk.Frame(right_panel, bg="#1a1f3a")
        list_frame.pack(padx=8, pady=(0, 8), fill="both", expand=True)
        
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")
        
        self.video_listbox = tk.Listbox(list_frame, bg="#16213e", fg="#00d4ff",
                                        yscrollcommand=scrollbar.set,
                                        font=("Segoe UI", 8), relief="solid", bd=1,
                                        selectmode="single", activestyle="none")
        self.video_listbox.pack(side="left", fill="both", expand=True)
        self.video_listbox.bind("<<ListboxSelect>>", self.on_video_select)
        scrollbar.config(command=self.video_listbox.yview)
        
        # Summary labels below the video list
        summary_frame = tk.Frame(right_panel, bg="#16213e", relief="flat", bd=1)
        summary_frame.pack(fill="x", padx=8, pady=(0, 10))

        tk.Label(summary_frame, text="Captured Video Breach Summary", fg="#00d4ff", bg="#16213e",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(8, 2))

        self.total_videos_label = tk.Label(summary_frame, text="Total Videos Captured: 0",
                                           fg="#ffffff", bg="#16213e",
                                           font=("Segoe UI", 9), anchor="w")
        self.total_videos_label.pack(fill="x", padx=10)

        self.total_detections_label = tk.Label(summary_frame, text="Total Breach Events: 0",
                                               fg="#ffffff", bg="#16213e",
                                               font=("Segoe UI", 9), anchor="w")
        self.total_detections_label.pack(fill="x", padx=10, pady=(0, 8))

        self.male_summary_label = tk.Label(summary_frame, text="Male Breaches: 0 (0.0%)",
                                           fg="#ffffff", bg="#16213e",
                                           font=("Segoe UI", 9), anchor="w")
        self.male_summary_label.pack(fill="x", padx=10)

        self.female_summary_label = tk.Label(summary_frame, text="Female Breaches: 0 (0.0%)",
                                             fg="#ffffff", bg="#16213e",
                                             font=("Segoe UI", 9), anchor="w")
        self.female_summary_label.pack(fill="x", padx=10)

        self.unknown_summary_label = tk.Label(summary_frame, text="Unknown Gender Breaches: 0 (0.0%)",
                                              fg="#ffffff", bg="#16213e",
                                              font=("Segoe UI", 9), anchor="w")
        self.unknown_summary_label.pack(fill="x", padx=10, pady=(0, 8))

        # Control buttons
        button_frame = tk.Frame(right_panel, bg="#1a1f3a")
        button_frame.pack(fill="x", pady=(0, 8))
        
        tk.Button(button_frame, text="⏮ First", bg="#2d5a7b", fg="white",
                 font=("Segoe UI", 8, "bold"), command=self.first_video,
                 relief="flat", cursor="hand2").pack(side="left", padx=2, fill="x", expand=True, ipady=4)
        
        tk.Button(button_frame, text="◀ Prev", bg="#2d5a7b", fg="white",
                 font=("Segoe UI", 8, "bold"), command=self.previous_video,
                 relief="flat", cursor="hand2").pack(side="left", padx=2, fill="x", expand=True, ipady=4)
        
        tk.Button(button_frame, text="Next ▶", bg="#2d5a7b", fg="white",
                 font=("Segoe UI", 8, "bold"), command=self.next_video,
                 relief="flat", cursor="hand2").pack(side="left", padx=2, fill="x", expand=True, ipady=4)
        
        tk.Button(button_frame, text="Last ⏭", bg="#2d5a7b", fg="white",
                 font=("Segoe UI", 8, "bold"), command=self.last_video,
                 relief="flat", cursor="hand2").pack(side="left", padx=2, fill="x", expand=True, ipady=4)
        
        # Action buttons
        tk.Button(right_panel, text="⏹ Back", bg="#ff8c00", fg="white",
                 font=("Segoe UI", 9, "bold"), command=self.back_to_videos,
                 relief="flat", cursor="hand2").pack(fill="x", padx=8, pady=3, ipady=6)
        
        tk.Button(right_panel, text="❌ Close", bg="#c41e3a", fg="white",
                 font=("Segoe UI", 9, "bold"), command=self.close_player,
                 relief="flat", cursor="hand2").pack(fill="x", padx=8, pady=(3, 0), ipady=6)
        
        self.files = []
        self.index = 0
        self.cap = None
        self.is_playing = False
        self.load_all_videos()
        self.refresh_summary_loop()

    def load_all_videos(self, show_message=True):
        """Load all videos from the VIDEO_FOLDER"""
        if os.path.exists(VIDEO_FOLDER):
            previous_selection = None
            if self.files and 0 <= self.index < len(self.files):
                previous_selection = self.files[self.index]

            self.files = sorted([f for f in os.listdir(VIDEO_FOLDER) if f.endswith((".avi", ".mp4"))], reverse=True)
            self.update_listbox()

            if previous_selection and previous_selection in self.files:
                self.index = self.files.index(previous_selection)
                self.video_listbox.selection_clear(0, tk.END)
                self.video_listbox.selection_set(self.index)
                self.video_listbox.see(self.index)
            else:
                self.index = 0

            self.load_summary()
            if not self.files and show_message:
                messagebox.showinfo("No Videos", "No recorded videos found.")
        else:
            if show_message:
                messagebox.showerror("Error", "Video folder not found.")

    def update_listbox(self):
        self.video_listbox.delete(0, tk.END)
        for i, filename in enumerate(self.files):
            self.video_listbox.insert(i, filename)

    def on_video_select(self, event):
        selection = self.video_listbox.curselection()
        if selection:
            self.index = selection[0]
            self.play_video()

    def play_video(self):
        if not self.files:
            return
        if self.cap:
            self.cap.release()
        
        filename = self.files[self.index]
        video_path = os.path.join(VIDEO_FOLDER, filename)
        
        self.cap = cv2.VideoCapture(video_path)
        self.is_playing = True
        
        # Update info label
        info_text = f"Video: {self.files[self.index]}\nIndex: {self.index + 1}/{len(self.files)}"
        self.info_label.config(text=info_text)
        self.update_frame()

    def update_frame(self):
        if not self.cap or not self.is_playing:
            return
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.resize(frame,(640,480))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
            self.master.after(30, self.update_frame)
        else:
            # Video ended, stop playing
            self.is_playing = False

    def next_video(self):
        if self.files:
            self.index = (self.index+1) % len(self.files)
            self.video_listbox.selection_clear(0, tk.END)
            self.video_listbox.selection_set(self.index)
            self.video_listbox.see(self.index)
            self.play_video()

    def previous_video(self):
        if self.files:
            self.index = (self.index-1) % len(self.files)
            self.video_listbox.selection_clear(0, tk.END)
            self.video_listbox.selection_set(self.index)
            self.video_listbox.see(self.index)
            self.play_video()

    def load_summary(self):
        totals = get_gender_totals(existing_only=True)
        male_count = totals.get('Male', 0)
        female_count = totals.get('Female', 0)
        unknown_count = totals.get('Unknown', 0)
        total = male_count + female_count + unknown_count
        male_percent = (male_count / total * 100) if total else 0.0
        female_percent = (female_count / total * 100) if total else 0.0
        unknown_percent = (unknown_count / total * 100) if total else 0.0
        total_detections = total
        total_videos = len(self.files) if self.files else 0

        self.male_summary_label.config(text=f"Male Breaches: {male_count} ({male_percent:.1f}% of captured breaches)")
        self.female_summary_label.config(text=f"Female Breaches: {female_count} ({female_percent:.1f}% of captured breaches)")
        self.unknown_summary_label.config(text=f"Unknown Gender Breaches: {unknown_count} ({unknown_percent:.1f}% of captured breaches)")
        self.total_videos_label.config(text=f"Total Videos Captured: {total_videos}")
        self.total_detections_label.config(text=f"Total Breach Events: {total_detections}")


    def refresh_summary_loop(self):
        self.load_all_videos(show_message=False)
        try:
            self.master.after(3000, self.refresh_summary_loop)
        except tk.TclError:
            # Window closed, stop periodic refresh
            pass

    def first_video(self):
        if self.files:
            self.index = 0
            self.video_listbox.selection_clear(0, tk.END)
            self.video_listbox.selection_set(self.index)
            self.video_listbox.see(self.index)
            self.play_video()

    def last_video(self):
        if self.files:
            self.index = len(self.files) - 1
            self.video_listbox.selection_clear(0, tk.END)
            self.video_listbox.selection_set(self.index)
            self.video_listbox.see(self.index)
            self.play_video()

    def back_to_videos(self):
        """Stop playing and return to video list"""
        self.is_playing = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.video_label.configure(image='')
        self.video_label.image = None
        self.info_label.config(text="No video selected")
        self.video_listbox.selection_clear(0, tk.END)

    def close_player(self):
        self.is_playing = False
        if self.cap:
            self.cap.release()
        self.master.destroy()

def request_video_password(parent):
    """Prompt for password before opening the saved videos viewer."""
    password_window = tk.Toplevel(parent)
    password_window.title("Authorized Access Required")
    password_window.geometry("420x240")
    password_window.configure(bg="#0a0e27")
    password_window.resizable(False, False)
    password_window.grab_set()

    tk.Label(password_window, text="Enter password to view saved videos",
             fg="#00d4ff", bg="#0a0e27", font=("Segoe UI", 12, "bold")).pack(pady=(20, 10))
    tk.Label(password_window, text="This action requires additional authorization.",
             fg="#a0aec0", bg="#0a0e27", font=("Segoe UI", 9)).pack(pady=(0, 15))

    password_entry = tk.Entry(password_window, show="•", font=("Segoe UI", 12),
                              bg="#0a0e27", fg="#ffffff", relief="solid", bd=1,
                              insertbackground="#00d4ff")
    password_entry.pack(fill="x", padx=30, ipady=10)
    password_entry.focus()

    def verify_password():
        if password_entry.get() == PASSWORD:
            password_window.destroy()
            view_videos(parent)
        else:
            messagebox.showerror("Access Denied", "Incorrect password. Saved videos are protected.")
            password_entry.delete(0, tk.END)
            password_entry.focus()

    button_frame = tk.Frame(password_window, bg="#0a0e27")
    button_frame.pack(fill="x", padx=30, pady=20)

    tk.Button(button_frame, text="Unlock Videos", bg="#00d4ff", fg="#0a0e27",
              font=("Segoe UI", 10, "bold"), command=verify_password,
              relief="flat", cursor="hand2", activebackground="#00b8ff").pack(side="left", fill="x", expand=True, ipady=8)

    tk.Button(button_frame, text="Cancel", bg="#c41e3a", fg="white",
              font=("Segoe UI", 10, "bold"), command=password_window.destroy,
              relief="flat", cursor="hand2", activebackground="#a01830").pack(side="left", fill="x", expand=True, padx=(10, 0), ipady=8)

    password_window.transient(parent)
    password_window.wait_window()


def view_videos(parent=None):
    viewer = tk.Toplevel(parent)
    VideoPlayer(viewer)

# =====================================
# DASHBOARD
# =====================================

def open_dashboard():
    dashboard = tk.Tk()
    dashboard.title("Face Security System - Dashboard")
    dashboard.geometry("900x750")
    dashboard.configure(bg="#0a0e27")
    
    # Main container
    main_container = tk.Frame(dashboard, bg="#0a0e27")
    main_container.pack(fill="both", expand=True)
    
    # Header
    header = tk.Frame(main_container, bg="#1a1f3a", height=90)
    header.pack(fill="x", padx=0, pady=0)
    header.pack_propagate(False)
    
    tk.Label(header, text="🔐 Face Security System", 
             font=("Segoe UI", 28, "bold"),
             fg="#00d4ff", bg="#1a1f3a").pack(pady=20)
    
    tk.Label(header, text="Advanced Surveillance Dashboard", 
             font=("Segoe UI", 12),
             fg="#a0aec0", bg="#1a1f3a").pack()
    
    # Content area
    content = tk.Frame(main_container, bg="#0a0e27")
    content.pack(fill="both", expand=True, padx=40, pady=40)
    
    # Buttons container
    button_container = tk.Frame(content, bg="#0a0e27")
    button_container.pack(fill="both", expand=True)
    
    # Live Camera Button
    live_camera_frame = tk.Frame(button_container, bg="#1a1f3a", relief="flat", bd=0)
    live_camera_frame.pack(fill="x", pady=10)
    
    live_camera_inner = tk.Frame(live_camera_frame, bg="#1a1f3a")
    live_camera_inner.pack(fill="both", expand=True, padx=20, pady=15)
    
    tk.Label(live_camera_inner, text="📹 Live Camera Feed",
             font=("Segoe UI", 13, "bold"),
             fg="#00d4ff", bg="#1a1f3a").pack(anchor="w", pady=(0, 3))
    
    tk.Label(live_camera_inner, text="Start real-time facial recognition and capture live video",
             font=("Segoe UI", 9),
             fg="#a0aec0", bg="#1a1f3a").pack(anchor="w", pady=(0, 10))
    
    tk.Button(live_camera_inner, text="▶ Open Live Camera",
              bg="#00d4ff", fg="#0a0e27", font=("Segoe UI", 10, "bold"),
              command=lambda: open_camera(dashboard),
              relief="flat", cursor="hand2", activebackground="#00b8cc",
              activeforeground="#0a0e27").pack(fill="x", ipady=10)
    
    # View Videos Button
    videos_frame = tk.Frame(button_container, bg="#1a1f3a", relief="flat", bd=0)
    videos_frame.pack(fill="x", pady=10)
    
    videos_inner = tk.Frame(videos_frame, bg="#1a1f3a")
    videos_inner.pack(fill="both", expand=True, padx=20, pady=15)
    
    tk.Label(videos_inner, text="📼 Recorded Videos",
             font=("Segoe UI", 13, "bold"),
             fg="#00d4ff", bg="#1a1f3a").pack(anchor="w", pady=(0, 3))
    
    tk.Label(videos_inner, text="Browse and manage previously recorded surveillance videos",
             font=("Segoe UI", 9),
             fg="#a0aec0", bg="#1a1f3a").pack(anchor="w", pady=(0, 10))
    
    tk.Button(videos_inner, text="▶ View Recorded Videos",
              bg="#00d4ff", fg="#0a0e27", font=("Segoe UI", 10, "bold"),
              command=lambda: request_video_password(dashboard),
              relief="flat", cursor="hand2", activebackground="#00b8cc",
              activeforeground="#0a0e27").pack(fill="x", ipady=10)
    
    # Exit Button
    exit_frame = tk.Frame(button_container, bg="#1a1f3a", relief="flat", bd=0)
    exit_frame.pack(fill="x", pady=10)
    
    exit_inner = tk.Frame(exit_frame, bg="#1a1f3a")
    exit_inner.pack(fill="both", expand=True, padx=20, pady=15)
    
    tk.Label(exit_inner, text="🔐 Account & System",
             font=("Segoe UI", 13, "bold"),
             fg="#00d4ff", bg="#1a1f3a").pack(anchor="w", pady=(0, 3))
    
    tk.Label(exit_inner, text="Manage your account and exit the system",
             font=("Segoe UI", 9),
             fg="#a0aec0", bg="#1a1f3a").pack(anchor="w", pady=(0, 10))
    
    # Button container for logout and exit
    button_row = tk.Frame(exit_inner, bg="#1a1f3a")
    button_row.pack(fill="x")
    
    def logout():
        if messagebox.askyesno("Logout", "Are you sure you want to logout?"):
            dashboard.destroy()
            create_login_window()
    
    tk.Button(button_row, text="🔓 Logout",
              bg="#ff9500", fg="white", font=("Segoe UI", 10, "bold"),
              command=logout,
              relief="flat", cursor="hand2", activebackground="#ff7c02",
              activeforeground="white").pack(side="left", fill="x", expand=True, padx=(0, 5), ipady=10)
    
    tk.Button(button_row, text="❌ Exit System",
              bg="#c41e3a", fg="white", font=("Segoe UI", 10, "bold"),
              command=dashboard.destroy,
              relief="flat", cursor="hand2", activebackground="#a01830",
              activeforeground="white").pack(side="left", fill="x", expand=True, padx=(5, 0), ipady=10)
    
    # Footer
    footer = tk.Frame(main_container, bg="#0f1729", height=50)
    footer.pack(fill="x", side="bottom", padx=0, pady=0)
    footer.pack_propagate(False)
    
    tk.Label(footer, text="© 2026 Face Security System | All Rights Reserved",
             fg="#00d4ff", bg="#0f1729", font=("Segoe UI", 9)).pack(side="left", padx=20, pady=10)
    
    tk.Label(footer, text="Version 1.0 | Powered by Advanced Facial Recognition",
             fg="#a0aec0", bg="#0f1729", font=("Segoe UI", 8)).pack(side="right", padx=20, pady=10)

    dashboard.mainloop()

# =====================================
# LOGIN WINDOW
# =====================================
def create_login_window():
    """Create and display the login window"""
    login_root = tk.Tk()
    login_root.title("Face Security System - Login")
    login_root.geometry("900x700")
    login_root.configure(bg="#0a0e27")
    login_root.resizable(False, False)
    
    # Main container
    main_container = tk.Frame(login_root, bg="#0a0e27")
    main_container.pack(fill="both", expand=True)
    
    # Left side - Logo/Info section
    left_panel = tk.Frame(main_container, bg="#1a1f3a")
    left_panel.pack(side="left", fill="both", expand=True)
    
    logo_frame = tk.Frame(left_panel, bg="#1a1f3a")
    logo_frame.pack(fill="both", expand=True, padx=40, pady=60)
    
    tk.Label(logo_frame, text="🔐", font=("Segoe UI", 80), fg="#00d4ff", bg="#1a1f3a").pack(pady=(0, 20))
    
    tk.Label(logo_frame, text="Face Security System", 
             font=("Segoe UI", 22, "bold"), fg="#00d4ff", bg="#1a1f3a").pack(pady=(0, 10))
    
    tk.Label(logo_frame, text="Advanced Facial Recognition\n& Access Control", 
             font=("Segoe UI", 12), fg="#a0aec0", bg="#1a1f3a", justify="center").pack(pady=(0, 30))
    
    tk.Label(logo_frame, text="Secure • Reliable • Professional", 
             font=("Segoe UI", 10, "italic"), fg="#00d4ff", bg="#1a1f3a").pack()
    
    # Right side - Login form section
    right_panel = tk.Frame(main_container, bg="#0a0e27")
    right_panel.pack(side="right", fill="both", expand=True, padx=40, pady=40)
    
    form_container = tk.Frame(right_panel, bg="#16213e", relief="flat", bd=0)
    form_container.pack(fill="both", expand=True)
    
    form_inner = tk.Frame(form_container, bg="#16213e")
    form_inner.pack(fill="both", expand=True, padx=30, pady=40)
    
    # Title
    tk.Label(form_inner, text="Login to System", 
             font=("Segoe UI", 20, "bold"), fg="#00d4ff", bg="#16213e").pack(pady=(0, 30))
    
    # Username field
    tk.Label(form_inner, text="USERNAME", 
             font=("Segoe UI", 10, "bold"), fg="#00d4ff", bg="#16213e").pack(anchor="w", pady=(15, 5))
    
    username_entry = tk.Entry(form_inner, font=("Segoe UI", 12), 
                              bg="#0a0e27", fg="#ffffff", relief="solid", bd=1,
                              insertbackground="#00d4ff")
    username_entry.pack(fill="x", ipady=10)
    
    # Password field
    tk.Label(form_inner, text="PASSWORD", 
             font=("Segoe UI", 10, "bold"), fg="#00d4ff", bg="#16213e").pack(anchor="w", pady=(20, 5))
    
    password_entry = tk.Entry(form_inner, show="•", font=("Segoe UI", 12),
                              bg="#0a0e27", fg="#ffffff", relief="solid", bd=1,
                              insertbackground="#00d4ff")
    password_entry.pack(fill="x", ipady=10)
    
    # Remember me checkbox
    remember_var = tk.BooleanVar()
    tk.Checkbutton(form_inner, text="Remember me", variable=remember_var,
                   font=("Segoe UI", 10), fg="#a0aec0", bg="#16213e",
                   activebackground="#16213e", activeforeground="#00d4ff",
                   selectcolor="#16213e").pack(anchor="w", pady=(15, 0))
    
    # Local login function
    def login():
        if username_entry.get() == USERNAME and password_entry.get() == PASSWORD:
            messagebox.showinfo("Login Success","✅ Authentication Successful!")
            create_tables()  # Initialize database tables
            login_root.destroy()
            open_dashboard()
        else:
            messagebox.showerror("Login Failed","❌ Invalid Username or Password")

    def forgot_password():
        messagebox.showinfo(
            "Forgot Password",
            "Please contact the system administrator to reset your password."
        )

    def open_support():
        support_window = tk.Toplevel(login_root)
        support_window.title("Support Request")
        support_window.geometry("500x400")
        support_window.configure(bg="#0a0e27")
        support_window.resizable(False, False)

        # Header
        header = tk.Frame(support_window, bg="#1a1f3a", height=60)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="📞 Support Request", fg="#00d4ff", bg="#1a1f3a",
                 font=("Segoe UI", 16, "bold")).pack(pady=15)

        # Form
        form_frame = tk.Frame(support_window, bg="#16213e", padx=20, pady=20)
        form_frame.pack(fill="both", expand=True)

        tk.Label(form_frame, text="Name:", fg="#00d4ff", bg="#16213e",
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 5))
        name_entry = tk.Entry(form_frame, font=("Segoe UI", 10), bg="#0a0e27", fg="#ffffff",
                              relief="solid", bd=1, insertbackground="#00d4ff")
        name_entry.pack(fill="x", pady=(0, 10))

        tk.Label(form_frame, text="Email:", fg="#00d4ff", bg="#16213e",
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 5))
        email_entry = tk.Entry(form_frame, font=("Segoe UI", 10), bg="#0a0e27", fg="#ffffff",
                               relief="solid", bd=1, insertbackground="#00d4ff")
        email_entry.pack(fill="x", pady=(0, 10))

        tk.Label(form_frame, text="Issue:", fg="#00d4ff", bg="#16213e",
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 5))
        issue_text = tk.Text(form_frame, height=5, font=("Segoe UI", 10), bg="#0a0e27", fg="#ffffff",
                             relief="solid", bd=1, insertbackground="#00d4ff")
        issue_text.pack(fill="both", expand=True, pady=(0, 10))

        def submit_support():
            name = name_entry.get().strip()
            email = email_entry.get().strip()
            issue = issue_text.get("1.0", tk.END).strip()
            if not name or not email or not issue:
                messagebox.showerror("Error", "Please fill in all fields.")
                return
            messagebox.showinfo("Support Request Submitted",
                                "Thank you for your support request. We will get back to you soon.")
            support_window.destroy()

        tk.Button(form_frame, text="Submit Request", bg="#00d4ff", fg="#0a0e27",
                  font=("Segoe UI", 10, "bold"), command=submit_support,
                  relief="flat", cursor="hand2").pack(fill="x", ipady=8)

        support_window.transient(login_root)
        support_window.grab_set()
        login_root.wait_window(support_window)
    
    # Login button
    tk.Button(form_inner, text="🔓 LOGIN", 
              bg="#00d4ff", fg="#0a0e27", font=("Segoe UI", 12, "bold"),
              command=login, relief="flat", cursor="hand2",
              activebackground="#00b8cc", activeforeground="#0a0e27").pack(fill="x", ipady=12, pady=(30, 15))
    
    tk.Button(form_inner, text="Forgot Password?", 
              bg="#16213e", fg="#00d4ff", font=("Segoe UI", 9, "underline"),
              command=forgot_password, relief="flat", cursor="hand2",
              activebackground="#16213e", activeforeground="#00d4ff").pack(pady=(0, 10))
    
    # Support link
    support_frame = tk.Frame(form_inner, bg="#16213e")
    support_frame.pack(pady=(10, 0))
    
    tk.Label(support_frame, text="Need help? ", font=("Segoe UI", 9), fg="#a0aec0", bg="#16213e").pack(side="left")
    tk.Button(support_frame, text="Contact Support", 
              bg="#16213e", fg="#00d4ff", font=("Segoe UI", 9, "underline"),
              command=open_support, relief="flat", cursor="hand2",
              activebackground="#16213e", activeforeground="#00d4ff").pack(side="left")
    
    # Footer
    footer = tk.Frame(login_root, bg="#0a0e27", height=50)
    footer.pack(fill="x", side="bottom")
    footer.pack_propagate(False)
    
    tk.Label(footer, text="© 2026 Face Security System | Secure Login | Protected by Advanced Encryption",
             fg="#a0aec0", bg="#0a0e27", font=("Segoe UI", 9)).pack(pady=12)
    
    # Bind Enter key to login
    login_root.bind('<Return>', lambda event: login())
    
    login_root.mainloop()

# Start the application
if __name__ == "__main__":
    create_login_window()