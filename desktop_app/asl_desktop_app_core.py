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
from PyQt6.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QProgressBar
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QSizePolicy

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
# 2. THE INFERENCE ENGINE (Worker Thread)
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

        # Update your paths to use this helper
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

    def speak_text(self, text):
        def run():
            self.engine.say(text)
            self.engine.runAndWait()
        threading.Thread(target=run, daemon=True).start()

    def process_with_llm(self, words):
        prompt = f"Convert ASL keywords into one proper English sentence. ONLY output the sentence: {', '.join(words)}"
        try:
            response = requests.post(self.OLLAMA_URL, json={"model": self.OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=5)
            return response.json().get('response', "").strip()
        except: return " ".join(words)

    def extract_keypoints(self, results):
        # Strict 1680 Parity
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
                
                # --- NO FLIP HERE! Process raw frame for AI ---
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
                    stable = len(predictions) >= self.STABILITY_FRAMES and len(np.unique(predictions[-self.STABILITY_FRAMES:])) == 1
                    det_action = self.ACTIONS[curr_idx].replace("'", "")
                    
                    self.status_signal.emit(det_action, conf, stable)

                    # BLANK TRIGGER LOGIC
                    if stable and conf > self.CONFIDENCE_THRESHOLD:
                        if det_action.lower() == 'blank':
                            if len(collected_words) >= 2:
                                words_to_send = list(collected_words)
                                def run_llm_task():
                                    res_sentence = self.process_with_llm(words_to_send)
                                    self.sentence_signal.emit("", res_sentence)
                                    self.speak_text(res_sentence)
                                threading.Thread(target=run_llm_task, daemon=True).start()
                                collected_words = []
                                self.sentence_signal.emit("", "Processing...")
                        else:
                            if not collected_words or det_action != collected_words[-1]:
                                collected_words.append(det_action)
                                self.sentence_signal.emit(" > ".join(collected_words), "...")

                # Flip ONLY for the GUI display signal
                display_frame = cv2.flip(frame, 1)
                self.image_signal.emit(display_frame)
        cap.release()

    def stop(self):
        self.running = False
        self.wait()

# ---------------------------------------------------------
# 3. MAIN WINDOW (GUI) - DYNAMIC FIT OPTIMIZED
# ---------------------------------------------------------
class ASLMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ASL Intelligence Desktop - Optimized View")
        self.setMinimumSize(1000, 700) # Minimum usable size
        self.setStyleSheet("background-color: #121212; color: white;")

        # --- UI ELEMENTS ---
        # A. Video Display (Dynamic Fit)
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Allows the label to expand but we will handle scaling manually for quality
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.video_label.setStyleSheet("background-color: black;")

        # B. Live Detection Header
        self.header = QLabel("Initializing System...")
        self.header.setFixedHeight(50)
        self.header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.header.setStyleSheet("font-size: 22px; font-weight: bold; background-color: #333;")

        # C. Side Panel: Confidence Bars (Compact)
        self.bar_layout = QVBoxLayout()
        self.bars, self.bar_labels = [], []
        for i in range(3):
            lbl = QLabel(f"Rank {i+1}")
            lbl.setStyleSheet("font-size: 12px; color: #BBB;")
            pb = QProgressBar()
            pb.setFixedWidth(180) # Keep sidebar narrow
            pb.setStyleSheet("""
                QProgressBar { border: 1px solid #444; border-radius: 3px; height: 15px; text-align: center; }
                QProgressBar::chunk { background-color: #FFFF00; }
            """)
            self.bar_layout.addWidget(lbl)
            self.bar_layout.addWidget(pb)
            self.bars.append(pb); self.bar_labels.append(lbl)
        self.bar_layout.addStretch()

        # D. Bottom Sentence Area
        self.sentence_label = QLabel("Buffer: \nResult: ")
        self.sentence_label.setStyleSheet("font-size: 18px; padding: 12px; background-color: #000; border-top: 2px solid #2196F3;")
        self.sentence_label.setFixedHeight(110)

        # --- LAYOUT CONSTRUCTION ---
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        main_layout.addWidget(self.header)
        
        body = QHBoxLayout()
        body.setContentsMargins(5, 5, 5, 5)
        body.addWidget(self.video_label, stretch=10) # Heavy stretch for video
        body.addLayout(self.bar_layout, stretch=0)    # Sidebar stays fixed width
        
        main_layout.addLayout(body)
        main_layout.addWidget(self.sentence_label)

        widget = QWidget(); widget.setLayout(main_layout); self.setCentralWidget(widget)

        # --- INITIALIZE ENGINE ---
        self.worker = VideoWorker()
        self.worker.image_signal.connect(self.update_img)
        self.worker.top_3_signal.connect(self.update_bars)
        self.worker.status_signal.connect(self.update_status)
        self.worker.sentence_signal.connect(self.update_sentence)
        self.worker.start()

    def update_img(self, frame):
        """Scales the frame dynamically to fit the label size."""
        h, w, ch = frame.shape
        qt_img = QImage(frame.data, w, h, ch*w, QImage.Format.Format_BGR888)
        
        # Performance Hint: SmoothTransformation looks better, FastTransformation is faster.
        # We scale the pixmap to the current size of the video_label widget.
        pixmap = QPixmap.fromImage(qt_img)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(), 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)

    def update_bars(self, data):
        for i, (act, prob) in enumerate(data):
            self.bars[i].setValue(int(prob*100))
            self.bar_labels[i].setText(f"{act}: {prob:.2f}")

    def update_status(self, act, conf, stable):
        # [cite_start]Header logic matching optimized script [cite: 1739-1740]
        color = "#4CAF50" if stable and act.lower() != "blank" else "#FF9800"
        self.header.setText(f"LIVE: {act} ({conf:.2f})")
        self.header.setStyleSheet(f"font-size: 22px; font-weight: bold; background-color: {color}; color: white;")

    def update_sentence(self, buffer, result):
        self.sentence_label.setText(f"Buffer: {buffer}\nResult: {result}")

    def closeEvent(self, event):
        self.worker.stop(); event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ASLMainWindow(); window.show()
    sys.exit(app.exec())