import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pickle
import requests
import threading
import pyttsx3
import time
import re # Make sure to import re at the top of your file

# ----- Text-to-Speech & Ollama Setup -----
engine = pyttsx3.init()
def setup_tts(rate=130, volume=0.9, voice_index=1):
    engine.setProperty('rate', rate)
    voices = engine.getProperty('voices')
    if len(voices) > voice_index:
        engine.setProperty('voice', voices[voice_index].id)
    else:
        engine.setProperty('voice', voices[0].id)
    engine.setProperty('volume', volume)

setup_tts()

# Ollama LLM configuration
LLM_API_URL = 'http://localhost:11434/api/generate'
LLM_MODEL = 'my-asl-translator'  # Change model name as needed

# Shared sentence storage
sentence = []
corrected_sentence = ''
sentence_lock = threading.Lock()

# Function to get corrected sentence from Ollama
def get_corrected_sentence(words):
    if not words:
        return ''
    # In your get_corrected_sentence function:
    prompt = (
        f"You are an AI language expert. Your task is to convert a sequence of American Sign Language (ASL) keywords into a single, clear, and grammatically correct English sentence. "
        f"Keywords: '{' '.join(words)}'. "
        f"The final sentence should be concise. Do not use parentheses. "
        f"You MUST return only the corrected sentence and nothing else. No explanations, no commentary."
    )
    try:
        resp = requests.post(
            LLM_API_URL,
            json={"model": LLM_MODEL, "prompt": prompt, "stream": False},
            timeout=10
        )
        if resp.status_code == 200:
            return resp.json().get('response', '').strip()
    except Exception as e:
        print(f"Ollama error: {e}")
    return ' '.join(words)

# Async correction & speak
def async_correct_sentence(words):
    global corrected_sentence
    result = get_corrected_sentence(words)
    
    # ADD THIS LINE to remove any text inside parentheses
    result = re.sub(r'\s*\([^)]*\)', '', result).strip()

    with sentence_lock:
        corrected_sentence = result
    engine.say(result)
    engine.runAndWait()

# ----- MediaPipe & Model Setup -----
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs): super().__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1), initializer='random_normal', trainable=True)
        self.b = self.add_weight(shape=(1,), initializer='zeros', trainable=True)
    def call(self, inputs):
        e = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        e = tf.squeeze(e, axis=-1)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(a[:, :, tf.newaxis] * inputs, axis=1)

with open(r'C:\Projects\MPII\slr_project01\03_new_20_words_1680_allpoints\model01_lstm\actions.pkl', 'rb') as f:
    ACTIONS = pickle.load(f)

model = tf.keras.models.load_model(
    r'C:\Projects\MPII\slr_project01\03_new_20_words_1680_allpoints\model01_lstm\asl_model_lstm_attention_02.keras',
    custom_objects={'TemporalAttention': TemporalAttention}
)

# Constants
SEQUENCE_LENGTH = 30
threshold = 0.6

# Helper functions
def mediapipe_detection(image, model):
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img.flags.writeable = False
    res = model.process(img)
    img.flags.writeable = True
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), res

def draw_styled_landmarks(image, results):
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
            mp_drawing.DrawingSpec(thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
        )
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(thickness=2, circle_radius=2)
        )
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def extract_keypoints(results):
    # Extract pose landmarks
    pose = np.array([[res.x, res.y, res.z, res.visibility] 
                     for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    # Extract face landmarks
    face = np.array([[res.x, res.y, res.z] 
                     for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    # Extract hand landmarks
    lh = np.array([[res.x, res.y, res.z] 
                   for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] 
                   for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    
    # Initialize distances array
    distances = []
    
    # Hand-specific distances
    if results.left_hand_landmarks:
        lh_landmarks = results.left_hand_landmarks.landmark
        thumb_tip = [lh_landmarks[4].x, lh_landmarks[4].y, lh_landmarks[4].z]
        index_tip = [lh_landmarks[8].x, lh_landmarks[8].y, lh_landmarks[8].z]
        middle_tip = [lh_landmarks[12].x, lh_landmarks[12].y, lh_landmarks[12].z]
        ring_tip = [lh_landmarks[16].x, lh_landmarks[16].y, lh_landmarks[16].z]
        pinky_tip = [lh_landmarks[20].x, lh_landmarks[20].y, lh_landmarks[20].z]
        distances.extend([
            calculate_distance(thumb_tip, index_tip),
            calculate_distance(thumb_tip, middle_tip),
            calculate_distance(thumb_tip, ring_tip),
            calculate_distance(thumb_tip, pinky_tip),
            calculate_distance(index_tip, pinky_tip)
        ])
    else:
        distances.extend([0.0] * 5)
    
    if results.right_hand_landmarks:
        rh_landmarks = results.right_hand_landmarks.landmark
        thumb_tip = [rh_landmarks[4].x, rh_landmarks[4].y, rh_landmarks[4].z]
        index_tip = [rh_landmarks[8].x, rh_landmarks[8].y, rh_landmarks[8].z]
        middle_tip = [rh_landmarks[12].x, rh_landmarks[12].y, rh_landmarks[12].z]
        ring_tip = [rh_landmarks[16].x, rh_landmarks[16].y, rh_landmarks[16].z]
        pinky_tip = [rh_landmarks[20].x, rh_landmarks[20].y, rh_landmarks[20].z]
        distances.extend([
            calculate_distance(thumb_tip, index_tip),
            calculate_distance(thumb_tip, middle_tip),
            calculate_distance(thumb_tip, ring_tip),
            calculate_distance(thumb_tip, pinky_tip),
            calculate_distance(index_tip, pinky_tip)
        ])
    else:
        distances.extend([0.0] * 5)
    
    # Face-to-hand distances
    if results.face_landmarks and (results.left_hand_landmarks or results.right_hand_landmarks):
        face_landmarks = results.face_landmarks.landmark
        eye_left = [face_landmarks[33].x, face_landmarks[33].y, face_landmarks[33].z]
        eye_right = [face_landmarks[263].x, face_landmarks[263].y, face_landmarks[263].z]
        eye_midpoint = [(eye_left[0] + eye_right[0]) / 2, (eye_left[1] + eye_right[1]) / 2, (eye_left[2] + eye_right[2]) / 2]
        nose = [face_landmarks[1].x, face_landmarks[1].y, face_landmarks[1].z]
        chin = [face_landmarks[152].x, face_landmarks[152].y, face_landmarks[152].z]
        head_top = [face_landmarks[10].x, face_landmarks[10].y, face_landmarks[10].z]
        
        if results.left_hand_landmarks:
            lh_wrist = [lh_landmarks[0].x, lh_landmarks[0].y, lh_landmarks[0].z]
            lh_index = [lh_landmarks[8].x, lh_landmarks[8].y, lh_landmarks[8].z]
            distances.extend([
                calculate_distance(eye_midpoint, lh_index),
                calculate_distance(nose, lh_wrist),
                calculate_distance(chin, lh_wrist),
                calculate_distance(head_top, lh_wrist)
            ])
        else:
            distances.extend([0.0] * 4)
        
        if results.right_hand_landmarks:
            rh_wrist = [rh_landmarks[0].x, rh_landmarks[0].y, rh_landmarks[0].z]
            rh_index = [rh_landmarks[8].x, rh_landmarks[8].y, rh_landmarks[8].z]
            distances.extend([
                calculate_distance(eye_midpoint, rh_index),
                calculate_distance(nose, rh_wrist),
                calculate_distance(chin, rh_wrist),
                calculate_distance(head_top, rh_wrist)
            ])
        else:
            distances.extend([0.0] * 4)
    else:
        distances.extend([0.0] * 8)
    
    # Concatenate keypoints and distances
    keypoints = np.concatenate([pose, face, lh, rh])
    return np.concatenate([keypoints, np.array(distances)])

# Main loop
cap = cv2.VideoCapture(0)
hands_detected_prev = False
sequence = []
sentence = []
hands_off_timer = None  # Timer to track when hands are not visible
COOLDOWN_PERIOD = 1.0   # Grace period in seconds (2 seconds)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        image, results = mediapipe_detection(frame, holistic)
        draw_styled_landmarks(image, results)

        # Current hand presence
        hands_detected = bool(results.left_hand_landmarks or results.right_hand_landmarks)

        if hands_detected:
            # If hands just reappeared, reset everything
            if not hands_detected_prev:
                with sentence_lock:
                    sentence.clear()
                    corrected_sentence = ''
                sequence.clear()
            
            # Reset the hands-off timer since hands are now visible
            hands_off_timer = None
            
            # Collect keypoints for prediction
            kp = extract_keypoints(results)
            sequence.append(kp)
            sequence = sequence[-SEQUENCE_LENGTH:]

            # Predict the action if sequence is full
            if len(sequence) == SEQUENCE_LENGTH:
                data = np.expand_dims(np.array(sequence), axis=0)
                preds = model.predict(data, verbose=0)[0]
                conf = np.max(preds)
                if conf > threshold:
                    action = ACTIONS[np.argmax(preds)]
                    if not sentence or action != sentence[-1]:
                        sentence.append(action)
                        # Clear corrected sentence when a new word is added
                        with sentence_lock:
                            corrected_sentence = ''
        
        else: # Hands are not detected
            # If hands were previously detected, start the cooldown timer
            if hands_detected_prev:
                if hands_off_timer is None:
                    hands_off_timer = time.time()
            
            # If the timer is running and has exceeded the cooldown period
            if hands_off_timer and (time.time() - hands_off_timer > COOLDOWN_PERIOD):
                if len(sentence) >= 1: # Trigger correction for 1 or more words
                    print("Hands off for long enough, correcting sentence...")
                    threading.Thread(target=async_correct_sentence, args=(sentence.copy(),)).start()
                
                # IMPORTANT: Reset the sentence and timer to prevent re-triggering
                sentence.clear() 
                hands_off_timer = None

        # Update the previous state for the next frame
        hands_detected_prev = hands_detected

        # Fetch the latest corrected sentence for display
        with sentence_lock:
            corr = corrected_sentence

        # Display text on the screen
        cv2.rectangle(image, (0,0), (640,80), (0,0,0), -1)
        cv2.putText(image, 'Raw: ' + ' '.join(sentence), (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(image, 'Corrected: ' + corr, (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.imshow('ASL Recognition', image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()