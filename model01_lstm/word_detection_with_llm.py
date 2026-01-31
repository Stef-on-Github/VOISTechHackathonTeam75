import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pickle
import requests
import pyttsx3
import threading

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------
ACTIONS_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\actions_v2.pkl'
MODEL_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras'

SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.7  
STABILITY_FRAMES = 5 
LLM_MIN_WORDS = 2
INFERENCE_SKIP = 2 # Process model every 2nd frame to boost FPS

# TTS and LLM Config
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "my-asl-translator:latest"
engine = pyttsx3.init()

def speak_text(text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

def process_with_llm(words):
    prompt = f"Convert ASL keywords into one proper English sentence. ONLY output the sentence: {', '.join(words)}"
    try:
        response = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=5)
        return response.json().get('response', "").strip()
    except: return " ".join(words)

# ---------------------------------------------------------
# 2. MODEL & EXTRACTION (STRICT 1680 PARITY)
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

model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'TemporalAttention': TemporalAttention})
with open(ACTIONS_PATH, 'rb') as f: ACTIONS = pickle.load(f)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def calculate_distance(p1, p2):
    return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    distances = []
    for hand in [results.left_hand_landmarks, results.right_hand_landmarks]:
        if hand:
            l = hand.landmark
            tips = [[l[i].x, l[i].y, l[i].z] for i in [4, 8, 12, 16, 20]]
            distances.extend([calculate_distance(tips[0], tips[1]), calculate_distance(tips[0], tips[2]), calculate_distance(tips[0], tips[3]), calculate_distance(tips[0], tips[4]), calculate_distance(tips[1], tips[4])])
        else: distances.extend([0.0] * 5)
    if results.face_landmarks and (results.left_hand_landmarks or results.right_hand_landmarks):
        fl = results.face_landmarks.landmark
        eye_mid = [(fl[33].x + fl[263].x)/2, (fl[33].y + fl[263].y)/2, (fl[33].z + fl[263].z)/2]
        for hand in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand:
                w, i = [hand.landmark[0].x, hand.landmark[0].y, hand.landmark[0].z], [hand.landmark[8].x, hand.landmark[8].y, hand.landmark[8].z]
                distances.extend([calculate_distance(eye_mid, i), calculate_distance([fl[1].x, fl[1].y, fl[1].z], w), calculate_distance([fl[152].x, fl[152].y, fl[152].z], w), calculate_distance([fl[10].x, fl[10].y, fl[10].z], w)])
            else: distances.extend([0.0] * 4)
    else: distances.extend([0.0] * 8)
    return np.concatenate([pose, face, lh, rh, distances])

# ---------------------------------------------------------
# 3. MAIN LOOP
# ---------------------------------------------------------
sequence, predictions, collected_words = [], [], []
llm_final_sentence = ""
current_top_res = np.zeros(len(ACTIONS))
current_top_3_indices = []
detected_action = "Waiting..."
confidence = 0.0
is_stable = False

cap = cv2.VideoCapture(0)
cap.set(3, 1280); cap.set(4, 720)
frame_count = 0

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]

        # --- PERSISTENT INFERENCE LOGIC ---
        if len(sequence) == SEQUENCE_LENGTH and frame_count % INFERENCE_SKIP == 0:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            current_top_res = res # Update global results
            current_top_3_indices = np.argsort(res)[-3:][::-1]
            
            top_idx = current_top_3_indices[0]
            confidence = res[top_idx]
            predictions.append(top_idx)
            
            is_stable = len(predictions) >= STABILITY_FRAMES and len(np.unique(predictions[-STABILITY_FRAMES:])) == 1
            detected_action = ACTIONS[top_idx].replace("'", "")

            if is_stable and confidence > CONFIDENCE_THRESHOLD:
                if detected_action.lower() == 'blank':
                    if len(collected_words) >= LLM_MIN_WORDS:
                        words_to_send = list(collected_words)
                        def run_llm():
                            global llm_final_sentence
                            sentence = process_with_llm(words_to_send)
                            llm_final_sentence = sentence
                            speak_text(sentence)
                        threading.Thread(target=run_llm).start()
                        collected_words = [] 
                else:
                    if not collected_words or detected_action != collected_words[-1]:
                        collected_words.append(detected_action)

        # --- STABLE UI RENDER (Outside the inference block to stop blinking) ---
        if len(current_top_3_indices) > 0:
            for i, idx in enumerate(current_top_3_indices):
                prob = current_top_res[idx]
                act = ACTIONS[idx]
                bar_w = int(prob * 200)
                # Drawing Bars
                cv2.rectangle(image, (10, 80+i*35-20), (210, 80+i*35+5), (50,50,50), -1)
                cv2.rectangle(image, (10, 80+i*35-20), (10+bar_w, 80+i*35+5), (0, 255, 255) if i == 0 else (200, 200, 200), -1)
                cv2.putText(image, f"{act}: {prob:.2f}", (15, 80+i*35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

            # Top Header
            header_c = (0, 255, 0) if is_stable and detected_action.lower() != 'blank' else (0, 165, 255)
            cv2.rectangle(image, (0,0), (1280, 40), header_c, -1)
            cv2.putText(image, f"LIVE: {detected_action} ({confidence:.2f})", (10, 30), 1, 2, (255,255,255), 2)

        # Bottom Area
        cv2.rectangle(image, (0, 640), (1280, 720), (0,0,0), -1)
        cv2.putText(image, f"Buffer: {' > '.join(collected_words)}", (10, 670), 1, 1, (0,255,255), 1)
        cv2.putText(image, f"Result: {llm_final_sentence}", (10, 705), 1, 1.5, (255,255,255), 2)

        cv2.imshow('ASL Integrated System', image)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()