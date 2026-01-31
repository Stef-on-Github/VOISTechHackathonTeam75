import sys
import os
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pickle
import requests
import pyttsx3
import threading

# PyQt6 Imports
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget,
    QProgressBar, QHBoxLayout, QPushButton, QSizePolicy
)
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap, QColor, QFont

# ---------------------------------------------------------
# 1. CORE AI COMPONENTS (Custom Layer)
# ---------------------------------------------------------
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs): super(TemporalAttention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1), initializer='random_normal', trainable=True)
        self.b = self.add_weight(shape=(1,), initializer='zeros', trainable=True)
    def call(self, inputs):
        e = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        a = tf.nn.softmax(tf.squeeze(e, axis=-1), axis=1)
        return tf.reduce_sum(a[:, :, tf.newaxis] * inputs, axis=1)

# ---------------------------------------------------------
# 2. THE INFERENCE ENGINE (Worker Thread - From Code B)
# ---------------------------------------------------------
class VideoWorker(QThread):
    image_signal = pyqtSignal(np.ndarray)
    top_3_signal = pyqtSignal(list)
    status_signal = pyqtSignal(str, float, bool)
    sentence_signal = pyqtSignal(str, str) # Buffer, Final Result

    def __init__(self):
        super().__init__()

        def resource_path(relative_path):
            """ Get absolute path to resource, works for dev and for PyInstaller """
            base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
            return os.path.join(base_path, relative_path)

        # Update paths as per your specific file structure
        self.ACTIONS_PATH = resource_path(r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\actions_v2.pkl')
        self.MODEL_PATH = resource_path(r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras')
        
        with open(self.ACTIONS_PATH, 'rb') as f: self.ACTIONS = pickle.load(f)
        self.model = tf.keras.models.load_model(self.MODEL_PATH, custom_objects={'TemporalAttention': TemporalAttention})
        
        self.OLLAMA_URL = "http://localhost:11434/api/generate"
        self.OLLAMA_MODEL = "my-asl-translator:latest"
        self.engine = pyttsx3.init()
        
        self.mp_holistic = mp.solutions.holistic
        self.SEQUENCE_LENGTH = 30
        self.CONFIDENCE_THRESHOLD = 0.7
        self.STABILITY_FRAMES = 5
        self.INFERENCE_SKIP = 2
        self.running = True
        self.llm_enabled = True

    def speak_text(self, text):
        def run():
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except: pass
        threading.Thread(target=run, daemon=True).start()

    def process_with_llm(self, words):
        prompt = f"Convert ASL keywords into one proper English sentence. ONLY output the sentence: {', '.join(words)}"
        try:
            response = requests.post(self.OLLAMA_URL, json={"model": self.OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=5)
            return response.json().get('response', "").strip()
        except: return " ".join(words)

    def extract_keypoints(self, results):
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
        
        def calc_dist(p1, p2): return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)
        
        distances = []
        for hand in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand:
                l = hand.landmark
                tips = [[l[i].x, l[i].y, l[i].z] for i in [4, 8, 12, 16, 20]]
                distances.extend([calc_dist(tips[0], tips[1]), calc_dist(tips[0], tips[2]), calc_dist(tips[0], tips[3]), calc_dist(tips[0], tips[4]), calc_dist(tips[1], tips[4])])
            else: distances.extend([0.0] * 5)
        
        if results.face_landmarks:
            fl = results.face_landmarks.landmark
            eye_mid = [(fl[33].x + fl[263].x)/2, (fl[33].y + fl[263].y)/2, (fl[33].z + fl[263].z)/2]
            for hand in [results.left_hand_landmarks, results.right_hand_landmarks]:
                if hand:
                    w, i = [hand.landmark[0].x, hand.landmark[0].y, hand.landmark[0].z], [hand.landmark[8].x, hand.landmark[8].y, hand.landmark[8].z]
                    distances.extend([calc_dist(eye_mid, i), calc_dist([fl[1].x, fl[1].y, fl[1].z], w), calc_dist([fl[152].x, fl[152].y, fl[152].z], w), calc_dist([fl[10].x, fl[10].y, fl[10].z], w)])
                else: distances.extend([0.0] * 4)
        else: distances.extend([0.0] * 8)
        return np.concatenate([pose, face, lh, rh, distances])

    def run(self):
        cap = cv2.VideoCapture(0)
        sequence, predictions, collected_words = [], [], []
        frame_count = 0
        
        with self.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            while self.running:
                ret, frame = cap.read()
                if not ret: break
                frame_count += 1
                
                # AI Processing on RAW RGB
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb_image)
                
                keypoints = self.extract_keypoints(results)
                sequence.append(keypoints)
                sequence = sequence[-self.SEQUENCE_LENGTH:]
                
                if len(sequence) == self.SEQUENCE_LENGTH and frame_count % self.INFERENCE_SKIP == 0:
                    res = self.model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                    top_3_idx = np.argsort(res)[-3:][::-1]
                    
                    self.top_3_signal.emit([(self.ACTIONS[i], res[i]) for i in top_3_idx])
                    
                    curr_idx = top_3_idx[0]
                    conf = res[curr_idx]
                    predictions.append(curr_idx)
                    predictions = predictions[-(self.STABILITY_FRAMES * 4):]
                    stable = len(predictions) >= self.STABILITY_FRAMES and len(np.unique(predictions[-self.STABILITY_FRAMES:])) == 1
                    det_action = self.ACTIONS[curr_idx].replace("'", "")
                    
                    self.status_signal.emit(det_action, conf, stable)

                    # Logic: If stable blank -> process words
                    if stable and conf > self.CONFIDENCE_THRESHOLD:
                        if det_action.lower() == 'blank':
                            if len(collected_words) >= 2:
                                words_to_send = list(collected_words)
                                if self.llm_enabled:
                                    self.sentence_signal.emit("", "Processing...")
                                    def run_llm_task():
                                        res_sentence = self.process_with_llm(words_to_send)
                                        self.sentence_signal.emit("", res_sentence)
                                        self.speak_text(res_sentence)
                                    threading.Thread(target=run_llm_task, daemon=True).start()
                                else:
                                    joined = " ".join(words_to_send)
                                    self.sentence_signal.emit("", joined)
                                collected_words = []
                        else:
                            if not collected_words or det_action != collected_words[-1]:
                                collected_words.append(det_action)
                                self.sentence_signal.emit(" > ".join(collected_words), "...")

                # CRITICAL DISPLAY FIX: ascontiguousarray prevents image skew/tilt
                display_frame = np.ascontiguousarray(cv2.flip(frame, 1))
                self.image_signal.emit(display_frame)
        cap.release()

    def stop(self):
        self.running = False
        self.wait()

# ---------------------------------------------------------
# 3. UI IMPLEMENTATION (Mobile Style + Logic Controls)
# ---------------------------------------------------------
class ASLMobileWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        
        # 1. Setup Window Flags (Frameless + On Top)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        # 2. Dynamic Sizing based on Monitor Resolution (Phone Ratio)
        screen_geometry = QApplication.primaryScreen().availableGeometry()
        screen_height = screen_geometry.height()
        
        self.phone_height = int(screen_height * 0.85)
        self.phone_width = int(self.phone_height * (9 / 16))
        self.setFixedSize(self.phone_width, self.phone_height)
        self.move(screen_geometry.center() - self.rect().center())

        # 3. Create the "Phone Body" (Bezel)
        self.central_widget = QWidget()
        self.central_widget.setObjectName("PhoneBody")
        self.central_widget.setStyleSheet(f"""
            QWidget#PhoneBody {{
                background-color: #2b2b2b; 
                border-radius: 30px; 
                border: 2px solid #1a1a1a;
            }}
        """)
        self.setCentralWidget(self.central_widget)

        # Layout for the phone body
        body_layout = QVBoxLayout(self.central_widget)
        body_layout.setContentsMargins(15, 20, 15, 20) # Bezel thickness

        # 4. Create the "Phone Screen" (Display)
        self.screen_widget = QWidget()
        self.screen_widget.setObjectName("PhoneScreen")
        self.screen_widget.setStyleSheet("""
            QWidget#PhoneScreen {
                background-color: #121212;
                border-radius: 20px;
            }
        """)
        
        screen_layout = QVBoxLayout(self.screen_widget)
        screen_layout.setContentsMargins(10, 15, 10, 15)
        screen_layout.setSpacing(10)

        # --- HEADER (Status) ---
        self.header = QLabel("Initializing...")
        self.header.setFixedHeight(45)
        self.header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.header.setStyleSheet("font-size: 16px; font-weight: bold; background-color: #333; border-radius: 10px; color: white;")
        # Clicking header closes app
        self.header.mousePressEvent = self.close_app
        screen_layout.addWidget(self.header)

        # --- VIDEO FEED ---
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: #000; border-radius: 15px;")
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding) 
        screen_layout.addWidget(self.video_label, stretch=5)

        # --- CONFIDENCE BARS ---
        bars_container = QWidget()
        bars_container.setStyleSheet("background-color: #1e1e1e; border-radius: 12px; padding: 5px;")
        bars_layout = QVBoxLayout()
        self.bars = []
        self.bar_labels = []
        
        for i in range(3):
            h_layout = QHBoxLayout()
            lbl = QLabel(f"Rank {i+1}")
            lbl.setFixedWidth(70)
            lbl.setStyleSheet("font-size: 11px; color: #aaa; border: none;")
            
            pb = QProgressBar()
            pb.setTextVisible(True)
            pb.setFixedHeight(14)
            pb.setStyleSheet("""
                QProgressBar { border: none; background-color: #333; border-radius: 7px; color: white; font-size: 9px; }
                QProgressBar::chunk { background-color: #FFD700; border-radius: 7px; }
            """)
            pb.setRange(0, 100)
            
            h_layout.addWidget(lbl)
            h_layout.addWidget(pb)
            bars_layout.addLayout(h_layout)
            self.bar_labels.append(lbl)
            self.bars.append(pb)
            
        bars_container.setLayout(bars_layout)
        screen_layout.addWidget(bars_container, stretch=1)

        # --- RESULT AREA ---
        self.sentence_label = QLabel("Buffer: \nResult: ")
        self.sentence_label.setStyleSheet("""
            font-size: 13px; padding: 10px; background-color: #000; 
            border-left: 3px solid #2196F3; border-radius: 8px; color: #eee;
        """)
        self.sentence_label.setWordWrap(True)
        self.sentence_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        screen_layout.addWidget(self.sentence_label, stretch=1)

        # --- NEW: CONTROLS (From Code B, styled for Mobile) ---
        controls_container = QWidget()
        controls_layout = QHBoxLayout()
        controls_layout.setContentsMargins(0, 0, 0, 0)
        
        # Start/Stop Button
        self.btn_camera = QPushButton("Start Cam")
        self.btn_camera.setCheckable(True)
        self.btn_camera.setFixedHeight(40)
        self.btn_camera.setStyleSheet("""
            QPushButton { background-color: #0ea5ff; color: white; border-radius: 10px; font-weight: bold; font-size: 14px; }
            QPushButton:checked { background-color: #ef4444; } /* Red when running */
        """)
        self.btn_camera.clicked.connect(self._on_camera_toggle)
        
        # LLM Toggle Button
        self.btn_llm = QPushButton("LLM: ON")
        self.btn_llm.setCheckable(True)
        self.btn_llm.setChecked(True)
        self.btn_llm.setFixedHeight(40)
        self.btn_llm.setStyleSheet("""
            QPushButton { background-color: #333; color: #aaa; border: 1px solid #555; border-radius: 10px; font-weight: bold; }
            QPushButton:checked { background-color: #0ea5ff; color: white; border: none; }
        """)
        self.btn_llm.clicked.connect(self._on_llm_toggle_btn)

        controls_layout.addWidget(self.btn_camera, stretch=2)
        controls_layout.addWidget(self.btn_llm, stretch=1)
        controls_container.setLayout(controls_layout)
        screen_layout.addWidget(controls_container)

        # Add Screen to Body
        body_layout.addWidget(self.screen_widget)

        # State Variables
        self.worker = None
        self.llm_enabled = True

        # Initial UI State
        self.header.setText("Ready to Start")

    # --- LOGIC METHODS ---
    def _create_and_start_worker(self):
        self.worker = VideoWorker()
        self.worker.llm_enabled = self.llm_enabled
        self.worker.image_signal.connect(self.update_img)
        self.worker.top_3_signal.connect(self.update_bars)
        self.worker.status_signal.connect(self.update_status)
        self.worker.sentence_signal.connect(self.update_sentence)
        self.worker.start()

    def _on_camera_toggle(self, checked):
        if checked:
            if getattr(self, "worker", None):
                self.worker.stop()
            self.btn_camera.setText("Stop Cam")
            self.btn_llm.setEnabled(False) # Lock LLM while starting
            self._create_and_start_worker()
            self.btn_llm.setEnabled(True)
        else:
            self.btn_camera.setText("Start Cam")
            if self.worker:
                self.worker.stop()
                self.worker = None
            
            # Clear Video
            pix = QPixmap(self.video_label.size())
            pix.fill(QColor("#000"))
            self.video_label.setPixmap(pix)
            self.header.setText("Stopped")
            self.header.setStyleSheet("font-size: 16px; font-weight: bold; background-color: #333; border-radius: 10px; color: white;")

    def _on_llm_toggle_btn(self, checked):
        self.llm_enabled = bool(checked)
        self.btn_llm.setText("LLM: ON" if checked else "LLM: OFF")
        if self.worker:
            self.worker.llm_enabled = self.llm_enabled

    def update_img(self, frame):
        h, w, ch = frame.shape
        qt_img = QImage(frame.data, w, h, ch * w, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(qt_img)
        if not self.video_label.size().isEmpty():
            scaled = pixmap.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.video_label.setPixmap(scaled)

    def update_bars(self, data):
        for i, (act, prob) in enumerate(data):
            self.bars[i].setValue(int(prob * 100))
            self.bar_labels[i].setText(f"{act}")

    def update_status(self, act, conf, stable):
        color = "#4CAF50" if stable and act.lower() != "blank" else "#FF9800"
        self.header.setText(f"● {act} ({conf:.2f})")
        self.header.setStyleSheet(f"font-size: 16px; font-weight: bold; background-color: {color}; border-radius: 10px; color: white;")

    def update_sentence(self, buffer, result):
        self.sentence_label.setText(f"Buffer: {buffer}\nResult: {result}")

    def close_app(self, event):
        self.close()

    def closeEvent(self, event):
        if getattr(self, "worker", None):
            self.worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ASLMobileWindow()
    window.show()
    sys.exit(app.exec())