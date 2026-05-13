from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.popup import Popup
from kivy.garden.matplotlib.backend_kivyagg import FigureCanvasKivyAgg
from kivy.core.window import Window
from kivy.clock import Clock
from kivy.uix.camera import Camera
from kivy.garden.treeview import TreeView, TreeViewLabel
import cv2
import os
from datetime import datetime
import threading
from test_db import insert_detection, create_tables, get_all_detections
from dotenv import load_dotenv
import numpy as np

# Load environment variables
load_dotenv()

Window.size = (1080, 1920)

class AgeGenderDetectionApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Model files
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.VIDEO_FOLDER = os.path.join(BASE_DIR, "recorded_videos")
        os.makedirs(self.VIDEO_FOLDER, exist_ok=True)
        
        self.faceProto = os.path.join(BASE_DIR, "opencv_face_detector.pbtxt")
        self.faceModel = os.path.join(BASE_DIR, "opencv_face_detector_uint8.pb")
        self.ageProto = os.path.join(BASE_DIR, "age_deploy.prototxt")
        self.ageModel = os.path.join(BASE_DIR, "age_net.caffemodel")
        self.genderProto = os.path.join(BASE_DIR, "gender_deploy.prototxt")
        self.genderModel = os.path.join(BASE_DIR, "gender_net.caffemodel")
        
        # Load models
        self.faceNet = cv2.dnn.readNet(self.faceModel, self.faceProto)
        self.ageNet = cv2.dnn.readNet(self.ageModel, self.ageProto)
        self.genderNet = cv2.dnn.readNet(self.genderModel, self.genderProto)
        
        self.MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
        self.ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
        self.genderList = ['Male', 'Female']
        self.padding = 20
        
        # Camera and recording variables
        self.is_recording = False
        self.video_writer = None
        self.video_path = None
        self.camera = None
        
        # Initialize database
        create_tables()
    
    def build(self):
        self.title = "Age & Gender Detection"
        
        main_layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        # Title
        title_label = Label(text='Age & Gender Detection', size_hint_y=0.1, bold=True, font_size='20sp')
        main_layout.add_widget(title_label)
        
        # Camera frame (placeholder)
        camera_layout = BoxLayout(size_hint_y=0.5)
        self.camera = Camera(play=True, index=0)
        camera_layout.add_widget(self.camera)
        main_layout.add_widget(camera_layout)
        
        # Control buttons
        button_layout = GridLayout(cols=2, size_hint_y=0.15, spacing=10)
        
        self.record_btn = Button(text='Start Recording', background_color=(0.2, 0.6, 0.8, 1))
        self.record_btn.bind(on_press=self.start_recording)
        button_layout.add_widget(self.record_btn)
        
        self.stop_btn = Button(text='Stop Recording', background_color=(0.8, 0.2, 0.2, 1), disabled=True)
        self.stop_btn.bind(on_press=self.stop_recording)
        button_layout.add_widget(self.stop_btn)
        
        self.refresh_btn = Button(text='Refresh Data', background_color=(0.2, 0.8, 0.2, 1))
        self.refresh_btn.bind(on_press=self.load_detections)
        button_layout.add_widget(self.refresh_btn)
        
        self.view_btn = Button(text='View Detections', background_color=(0.8, 0.8, 0.2, 1))
        self.view_btn.bind(on_press=self.show_detections)
        button_layout.add_widget(self.view_btn)
        
        main_layout.add_widget(button_layout)
        
        # Status label
        self.status_label = Label(text='Ready', size_hint_y=0.1)
        main_layout.add_widget(self.status_label)
        
        # Detection info
        self.info_layout = BoxLayout(orientation='vertical', size_hint_y=0.15)
        self.info_label = Label(text='No detections', markup=True)
        self.info_layout.add_widget(self.info_label)
        main_layout.add_widget(self.info_layout)
        
        Clock.schedule_interval(self.update_display, 0.5)
        
        return main_layout
    
    def start_recording(self, instance):
        if not self.is_recording:
            self.is_recording = True
            self.video_path = os.path.join(
                self.VIDEO_FOLDER, 
                f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
            )
            self.status_label.text = '[color=00ff00]Recording started[/color]'
            self.record_btn.disabled = True
            self.stop_btn.disabled = False
    
    def stop_recording(self, instance):
        if self.is_recording:
            self.is_recording = False
            self.status_label.text = f'[color=0000ff]Stopped: {os.path.basename(self.video_path)}[/color]'
            self.record_btn.disabled = False
            self.stop_btn.disabled = True
    
    def load_detections(self, instance):
        detections = get_all_detections()
        if detections:
            last_detection = detections[0]
            self.info_label.text = (
                f'[b]Latest Detection:[/b]\n'
                f'Gender: {last_detection[3]}\n'
                f'Age: {last_detection[4]}\n'
                f'Confidence: {last_detection[5]:.2f}'
            )
            self.status_label.text = f'[color=00ff00]Loaded {len(detections)} detections[/color]'
        else:
            self.info_label.text = 'No detections available'
    
    def show_detections(self, instance):
        detections = get_all_detections()
        
        content = BoxLayout(orientation='vertical')
        scroll = ScrollView()
        
        grid = GridLayout(cols=1, spacing=10, size_hint_y=None)
        grid.bind(minimum_height=grid.setter('height'))
        
        if detections:
            for d in detections[:20]:  # Show last 20
                label = Label(
                    text=f"[{d[1]}] {d[3]} {d[4]} - {d[5]:.2f}%",
                    size_hint_y=None,
                    height=40
                )
                grid.add_widget(label)
        else:
            label = Label(text='No detections', size_hint_y=None, height=40)
            grid.add_widget(label)
        
        scroll.add_widget(grid)
        content.add_widget(scroll)
        
        close_btn = Button(text='Close', size_hint_y=0.1)
        content.add_widget(close_btn)
        
        popup = Popup(title='Detection History', content=content, size_hint=(0.9, 0.9))
        close_btn.bind(on_press=popup.dismiss)
        popup.open()
    
    def update_display(self, dt):
        pass

if __name__ == '__main__':
    app = AgeGenderDetectionApp()
    app.run()
