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
from PyQt6.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QProgressBar, QPushButton, QCheckBox
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap, QFont, QColor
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
        self.llm_enabled = True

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
                    predictions = predictions[-(self.STABILITY_FRAMES * 4):]  # keep a short rolling history
                    stable = len(predictions) >= self.STABILITY_FRAMES and len(np.unique(predictions[-self.STABILITY_FRAMES:])) == 1
                    det_action = self.ACTIONS[curr_idx].replace("'", "")
                    
                    self.status_signal.emit(det_action, conf, stable)

                    # BLANK TRIGGER LOGIC (LLM toggle respected)
                    if stable and conf > self.CONFIDENCE_THRESHOLD:
                        if det_action.lower() == 'blank':
                            if len(collected_words) >= 2:
                                words_to_send = list(collected_words)
                                if self.llm_enabled:
                                    # show processing, then run LLM in background
                                    self.sentence_signal.emit("", "Processing...")
                                    def run_llm_task():
                                        res_sentence = self.process_with_llm(words_to_send)
                                        self.sentence_signal.emit("", res_sentence)
                                        self.speak_text(res_sentence)
                                    threading.Thread(target=run_llm_task, daemon=True).start()
                                else:
                                    # LLM disabled — show joined words immediately
                                    joined = " ".join(words_to_send)
                                    self.sentence_signal.emit("", joined)

                                # clear buffer in either case
                                collected_words = []

                        else:
                            if not collected_words or det_action != collected_words[-1]:
                                collected_words.append(det_action)
                                self.sentence_signal.emit(" > ".join(collected_words), "...")

                # Flip ONLY for the GUI display signal
                # CRITICAL FIX: np.ascontiguousarray fixes the "Tilted/Skewed" video bug
                display_frame = np.ascontiguousarray(cv2.flip(frame, 1))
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
        self.setWindowTitle("ASL Real-Time Translator v2.0")
        self.setMinimumSize(1200, 800)

        # Minimal dark theme for low overhead
        self.setStyleSheet("""
            QMainWindow { background-color: #07101a; color: #dbe7ef; }
            QLabel { font-family: 'Segoe UI', Arial, sans-serif; }

            QLabel#header { color: #ffffff; }
            QWidget.card { background-color: #09121a; border: 1px solid #1f2b33; border-radius: 10px; }

            /* FIX: Use property selector for titles */
            QLabel[class="title"] { color: #58a6ff; font-weight: 700; }

            QProgressBar {
                border: 1px solid #18303a;
                border-radius: 8px;
                background-color: #081018;
                text-align: left;
                padding-left: 10px;
                height: 20px;
            }
            QProgressBar::chunk {
                border-radius: 8px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #58a6ff, stop:1 #2ea3ff);
            }

            /* FIX: Use property selector for muted text */
            QLabel[class="muted"] { color: #9aa6b2; font-size: 12px; }

            QLabel#wordsLabel { color: #dbe7ef; font-size: 16px; }
            QLabel#sentenceLabel { color: #7fd1ff; font-size: 18px; font-weight: 800; }
        """)

        # --- UI ELEMENTS ---
        # A. Video Feed - Primary, full height to bottom
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.video_label.setStyleSheet("background-color: #010409; border: 2px solid #30363d; border-radius: 8px;")
        
        # B. Header (dynamic sizing, green-friendly default)
        self.header = QLabel("Initializing System...")
        self.header.setObjectName("header")
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.setMinimumHeight(56)
        self.header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.header.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        # neutral background; update_status will set green for active state
        self.header.setStyleSheet("background-color: #162029; color: white; padding: 10px;")

        # C. Right Pane - dynamic, card-based, shows predicted words
        right_pane = QWidget()
        right_pane.setObjectName("rightPane")
        # Let the right pane be resizable; use size policy rather than fixed width
        right_pane.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(12)

        # === Top Predictions card ===
        pred_box = QWidget()
        pred_box.setProperty("class", "card")
        pred_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        pred_layout = QVBoxLayout(pred_box)
        pred_layout.setContentsMargins(10, 10, 10, 10)
        pred_layout.setSpacing(10)

        pred_title = QLabel("Top Predictions")
        pred_title.setProperty("class", "title")
        pred_title.setFont(QFont("Segoe UI", 16, QFont.Weight.DemiBold))
        pred_title.setAlignment(Qt.AlignmentFlag.AlignLeft)
        pred_layout.addWidget(pred_title)

        # Now display actual predicted words (action label + bar + percent)
        self.pred_labels = []        # action (word) labels
        self.bars = []               # progress bars
        self.bar_pct_labels = []     # percent labels

        for i in range(3):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(10)

            # Action (word) label — will be replaced with actual word
            lbl_action = QLabel("—")
            lbl_action.setFont(QFont("Segoe UI", 14))
            lbl_action.setStyleSheet("color: #e6edf3;")  # <-- MAKE TEXT VISIBLE
            lbl_action.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            lbl_action.setFixedWidth(140)
            row_layout.addWidget(lbl_action)

            # Progress bar
            pb = QProgressBar()
            pb.setTextVisible(False)
            pb.setRange(0, 100)
            pb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            pb.setFixedHeight(20)
            row_layout.addWidget(pb, stretch=1)

            # Percent label
            pct = QLabel("0%")
            pct.setProperty("class", "muted")
            pct.setFont(QFont("Segoe UI", 13))
            pct.setFixedWidth(48)
            pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row_layout.addWidget(pct)

            self.pred_labels.append(lbl_action)
            self.bars.append(pb)
            self.bar_pct_labels.append(pct)

            pred_layout.addWidget(row)

        right_layout.addWidget(pred_box)

        # === Detected Words card ===
        words_box = QWidget()
        words_box.setProperty("class", "card")
        words_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        words_layout = QVBoxLayout(words_box)
        words_layout.setContentsMargins(10, 10, 10, 10)
        words_layout.setSpacing(8)

        words_title = QLabel("Detected Words")
        words_title.setProperty("class", "title")
        words_title.setFont(QFont("Segoe UI", 15, QFont.Weight.DemiBold))
        words_title.setAlignment(Qt.AlignmentFlag.AlignLeft)
        words_layout.addWidget(words_title)

        self.words_lbl = QLabel("...")
        self.words_lbl.setObjectName("wordsLabel")
        self.words_lbl.setFont(QFont("Segoe UI", 16))
        self.words_lbl.setWordWrap(True)
        self.words_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        words_layout.addWidget(self.words_lbl)

        right_layout.addWidget(words_box)

        # === Translated Sentence card ===
        sentence_box = QWidget()
        sentence_box.setProperty("class", "card")
        sentence_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        sentence_layout = QVBoxLayout(sentence_box)
        sentence_layout.setContentsMargins(10, 10, 10, 10)
        sentence_layout.setSpacing(8)

        sentence_title = QLabel("Translated Sentence")
        sentence_title.setProperty("class", "title")
        sentence_title.setFont(QFont("Segoe UI", 15, QFont.Weight.DemiBold))
        sentence_title.setAlignment(Qt.AlignmentFlag.AlignLeft)
        sentence_layout.addWidget(sentence_title)

        self.sentence_lbl = QLabel("Waiting for sentence...")
        self.sentence_lbl.setObjectName("sentenceLabel")
        self.sentence_lbl.setFont(QFont("Segoe UI", 18, QFont.Weight.Bold))
        self.sentence_lbl.setWordWrap(True)
        self.sentence_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        sentence_layout.addWidget(self.sentence_lbl)
        
                # --- Controls: Start/Stop Camera and LLM toggle (styled) ---
        controls_row = QWidget()
        controls_layout = QHBoxLayout(controls_row)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(8)

        # Start / Stop camera button (styled)
        self.btn_camera = QPushButton("Start Camera")
        self.btn_camera.setCheckable(True)
        self.btn_camera.setMinimumHeight(36)
        self.btn_camera.setStyleSheet("""
            QPushButton {
                background-color: #0ea5ff;
                color: white;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }
            QPushButton:checked {
                background-color: #ef4444;  /* Stop color */
            }
            QPushButton:disabled {
                background-color: #27303a;
                color: #9aa6b2;
            }
        """)
        self.btn_camera.clicked.connect(self._on_camera_toggle)
        controls_layout.addWidget(self.btn_camera, stretch=1)

        # LLM toggle as a checkable push button (clear ON/OFF state)
        self.btn_llm = QPushButton("LLM: ON")
        self.btn_llm.setCheckable(True)
        self.btn_llm.setChecked(True)
        self.btn_llm.setMinimumHeight(36)
        self.btn_llm.setStyleSheet("""
            QPushButton {
                background-color: #0f1724;
                color: #dbe7ef;
                border: 1px solid #27303a;
                border-radius: 6px;
                padding: 6px 10px;
            }
            QPushButton:checked {
                background-color: #0ea5ff;
                color: white;
                border: none;
            }
        """)
        self.btn_llm.clicked.connect(self._on_llm_toggle_btn)
        controls_layout.addWidget(self.btn_llm, stretch=0)

        right_layout.addWidget(sentence_box)
        right_layout.addWidget(controls_row)
        right_layout.addStretch()

        # --- MAIN LAYOUT ---
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(10)

        main_layout.addWidget(self.header)

        body = QHBoxLayout()
        body.setContentsMargins(8, 8, 8, 8)
        body.setSpacing(12)
        # Give video the majority of width, right pane gets a proportional share
        body.addWidget(self.video_label, stretch=4)
        body.addWidget(right_pane, stretch=1)

        main_layout.addLayout(body, stretch=1)

        central = QWidget()
        central.setLayout(main_layout)
        self.setCentralWidget(central)
        
        # --- WORKER STATE (camera starts when user presses Start) ---
        self.worker = None
        self.llm_enabled = True   # keep UI state for LLM toggle before worker exists


    def update_img(self, frame):
        h, w, ch = frame.shape
        qt_img = QImage(frame.data, w, h, ch * w, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(qt_img)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation  # Maximum performance, minimal overhead
        )
        self.video_label.setPixmap(scaled_pixmap)

    def update_bars(self, data):
        """
        data: list of (action, prob) tuples for top 3 returned by worker.
        We update the action label (word), progress bar, and percent label.
        """
        for i, (act, prob) in enumerate(data):
            pct = int(round(prob * 100))
            # set action word (shorten if necessary)
            self.pred_labels[i].setText(act if len(act) <= 22 else act[:20] + "…")
            # update progress
            self.bars[i].setValue(pct)
            # percent text
            self.bar_pct_labels[i].setText(f"{pct}%")
            # tooltip keeps full precision
            self.bars[i].setToolTip(f"{act}: {prob:.3f}")

    def update_status(self, act, conf, stable):
        # Use compact bullet + color band for status (no emoji)
        bullet = "●"
        color = "#238636" if stable and act.lower() != "blank" else "#1f6feb"
        text = f"{bullet} LIVE: {act} ({conf:.2f})"
        # update the header text and keep styling minimal; background color signals status
        self.header.setText(text)
        self.header.setStyleSheet(
            "font-size: 22px; font-weight: 700; padding: 10px; color: white;"
            f"background-color: {color};"
        )

    def update_sentence(self, buffer, result):
        self.words_lbl.setText(buffer if buffer else "...")
        if result and result != "Processing...":
            self.sentence_lbl.setText(result)
            self.sentence_lbl.setStyleSheet("color: #79c0ff; font-weight: bold;")
        else:
            self.sentence_lbl.setText(result if result else "Waiting for sentence...")
            self.sentence_lbl.setStyleSheet("color: #8b949e;")

    def _create_and_start_worker(self):
        """Helper: instantiate worker, connect signals, and start thread."""
        self.worker = VideoWorker()
        # Set initial LLM flag from UI state
        self.worker.llm_enabled = self.llm_enabled
        # Connect signals
        self.worker.image_signal.connect(self.update_img)
        self.worker.top_3_signal.connect(self.update_bars)
        self.worker.status_signal.connect(self.update_status)
        self.worker.sentence_signal.connect(self.update_sentence)
        # Start thread
        self.worker.start()

    def _on_camera_toggle(self, checked):
        """Handler for Start Camera button (checked => started)."""
        if checked:
            # ensure previous worker is stopped (defensive)
            if getattr(self, "worker", None):
                try:
                    self.worker.stop()
                except Exception:
                    pass
                self.worker = None

            self.btn_camera.setText("Stop Camera")
            self.btn_llm.setEnabled(False)
            self._create_and_start_worker()
            self.btn_llm.setEnabled(True)

        else:
            # Stop camera
            self.btn_camera.setText("Start Camera")
            if self.worker:
                try:
                    self.worker.stop()   # VideoWorker.stop calls wait() — this blocks until thread ended
                except Exception:
                    pass

                # disconnect signals (safe-guard)
                try:
                    self.worker.image_signal.disconnect(self.update_img)
                    self.worker.top_3_signal.disconnect(self.update_bars)
                    self.worker.status_signal.disconnect(self.update_status)
                    self.worker.sentence_signal.disconnect(self.update_sentence)
                except Exception:
                    pass

                self.worker = None

            # After worker is fully stopped, clear the UI...
            pix = QPixmap(self.video_label.size())
            pix.fill(QColor("#010409"))
            self.video_label.setPixmap(pix)

            # Reset prediction UI to neutral state
            for i in range(len(self.pred_labels)):
                self.pred_labels[i].setText("—")
                try:
                    self.bars[i].setValue(0)
                except Exception:
                    pass
                try:
                    self.bar_pct_labels[i].setText("0%")
                except Exception:
                    pass
            self.words_lbl.setText("...")
            self.sentence_lbl.setText("Waiting for sentence...")
            # Reset header to neutral idle text/color
            self.header.setText("● LIVE: idle (0.00)")
            self.header.setStyleSheet("font-size: 22px; font-weight: 700; padding: 10px; color: white; background-color: #162029;")

    def _on_llm_toggle_btn(self, checked):
        """Handler for LLM toggle push-button."""
        self.llm_enabled = bool(checked)
        self.btn_llm.setText("LLM: ON" if checked else "LLM: OFF")
        # Update worker flag immediately if worker exists
        if self.worker:
            self.worker.llm_enabled = self.llm_enabled
    
    def closeEvent(self, event):
        if getattr(self, "worker", None):
            try:
                self.worker.stop()
            except Exception:
                pass
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ASLMainWindow(); window.show()
    sys.exit(app.exec())