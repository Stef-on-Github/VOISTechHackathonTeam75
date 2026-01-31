import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pickle
import requests
import json
import threading
from queue import Queue

# MediaPipe setup
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Define the custom TemporalAttention layer
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(TemporalAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], 1),
                                 initializer='random_normal',
                                 trainable=True)
        self.b = self.add_weight(shape=(1,),
                                 initializer='zeros',
                                 trainable=True)

    def call(self, inputs):
        e = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        e = tf.squeeze(e, axis=-1)
        a = tf.nn.softmax(e, axis=1)
        context = tf.reduce_sum(a[:, :, tf.newaxis] * inputs, axis=1)
        return context


ACTIONS_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\actions.pkl'
MODEL_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_lstm_attention.keras'

try:
    with open(ACTIONS_PATH, 'rb') as f:
        ACTIONS = pickle.load(f)
except Exception as e:
    print(f"[ERROR] Failed to load actions.pkl: {e}")
    raise

try:
    model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'TemporalAttention': TemporalAttention})
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    raise

# Constants
SEQUENCE_LENGTH = 30
FEATURES_PER_FRAME = 1680
threshold = 0.7  # Confidence threshold for predictions
NO_HANDS_TRIGGER = 10  # Frames without hands to trigger sentence formation
MIN_WORDS_FOR_LLM = 2  # Minimum words before sending to LLM
OLLAMA_URL = 'http://localhost:11434/api/generate'
OLLAMA_MODEL = 'my-asl-translator:latest'

# Queue for LLM responses (thread-safe)
llm_queue = Queue()

# Function to query Ollama for sentence formation (non-blocking)
def form_sentence_async(words):
    if len(words) < MIN_WORDS_FOR_LLM:
        llm_queue.put(("Insufficient words", ""))
        return
    prompt = f"Form a natural, grammatically correct English sentence from these ASL words: {', '.join(words)}. Output only the sentence."
    try:
        response = requests.post(OLLAMA_URL, json={
            'model': OLLAMA_MODEL,
            'prompt': prompt,
            'stream': False
        }, timeout=5)  # 5s timeout to avoid hangs
        response.raise_for_status()
        result = response.json()
        sentence = result.get('response', '').strip()
        print(f"LLM Response: {sentence}")
        llm_queue.put((words, sentence))
    except Exception as e:
        print(f"Ollama error: {e}")
        llm_queue.put((words, "Error forming sentence."))

# Function to process frame with MediaPipe
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

# Function to draw landmarks for visualization
def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
        mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
        mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1))
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2))
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2))
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))

# Function to calculate distances (from datacollection_1680.py)
def calculate_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)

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

# Webcam setup
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)  # Set FPS to reduce lag

sequence = []
predicted_action = ""
word_buffer = []  # Accumulate detected words
formed_sentence = ""  # LLM-generated sentence
no_hands_count = 0  # Counter for no hands detected
frame_count = 0  # For logging FPS

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame. Exiting.")
            break
        frame_count += 1

        # Process frame with MediaPipe
        image, results = mediapipe_detection(frame, holistic)
        draw_styled_landmarks(image, results)

        # Check hand visibility
        hands_visible = results.left_hand_landmarks is not None or results.right_hand_landmarks is not None
        print(f"Frame {frame_count}: Hands visible: {hands_visible}, No hands count: {no_hands_count}")
        if hands_visible:
            no_hands_count = 0
        else:
            no_hands_count += 1

        # Extract keypoints
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]  # Keep only the last 30 frames

        # Predict when sequence is full
        current_pred = ""
        confidence = 0.0
        if len(sequence) == SEQUENCE_LENGTH:
            input_data = np.expand_dims(np.array(sequence), axis=0)  # Shape: (1, 30, 1680)
            prediction = model.predict(input_data, verbose=0)
            confidence = np.max(prediction[0])
            if confidence > threshold:
                pred_idx = np.argmax(prediction[0])
                current_pred = ACTIONS[pred_idx]
                print(f"Prediction: {current_pred} (conf: {confidence:.2f})")

        # Accumulate words if hands visible and new prediction (avoid duplicates)
        if hands_visible and current_pred and (not word_buffer or current_pred != word_buffer[-1]):
            word_buffer.append(current_pred)
            predicted_action = current_pred  # Show current for feedback
            print(f"Added to buffer: {current_pred}. Buffer: {word_buffer}")
        elif not hands_visible:
            predicted_action = ""  # Clear current pred when no hands
            print("No hands: Clearing current prediction")

        # Trigger sentence formation on no-hands streak (min 2 words)
        if no_hands_count >= NO_HANDS_TRIGGER and len(word_buffer) >= MIN_WORDS_FOR_LLM:
            print(f"Triggering LLM with buffer: {word_buffer}")
            # Non-blocking LLM call
            threading.Thread(target=form_sentence_async, args=(word_buffer[:],), daemon=True).start()
            word_buffer = []  # Clear buffer immediately
            no_hands_count = 0  # Reset counter
        elif no_hands_count >= NO_HANDS_TRIGGER and word_buffer:
            print(f"Buffer too short ({len(word_buffer)} < {MIN_WORDS_FOR_LLM}), skipping LLM")

        # Check LLM queue for new sentence
        try:
            while not llm_queue.empty():
                processed_words, new_sentence = llm_queue.get_nowait()
                if new_sentence and new_sentence != "Error forming sentence.":
                    formed_sentence = new_sentence
                    print(f"New formed sentence: {formed_sentence}")
                else:
                    print(f"LLM failed for words: {processed_words}")
        except:
            pass  # Queue empty

        # Improved UI: Larger, non-overlapping display with better layout
        # Background rectangle for text area
        text_area_height = 220 if formed_sentence else 140
        cv2.rectangle(image, (5, 5), (635, text_area_height), (245, 117, 16), -1)  # Dark green bg
        
        # Title
        cv2.putText(image, 'ASL Recognition System', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Words buffer (wrapped if long)
        words_text = f"Detected Words: {' -> '.join(word_buffer)}" if word_buffer else "Detected Words: ..."
        # Wrap text if too long
        if len(words_text) > 50:
            words_text = ' -> '.join(word_buffer[-3:])  # Show last 3
        cv2.putText(image, words_text, (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Current prediction
        if predicted_action:
            cv2.putText(image, f'Current Prediction: {predicted_action} (Conf: {confidence:.2f})', (15, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2, cv2.LINE_AA)
        
        # Formed sentence (larger, bold)
        if formed_sentence:
            # Split long sentences
            y_offset = 110
            sentence_lines = [formed_sentence[i:i+60] for i in range(0, len(formed_sentence), 60)]
            for line in sentence_lines:
                cv2.putText(image, f'Generated Sentence: {line}', (15, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 200), 2, cv2.LINE_AA)
                y_offset += 25
        
        # Status indicator
        status = "Hands Visible" if hands_visible else f"No Hands ({no_hands_count}/{NO_HANDS_TRIGGER})"
        cv2.putText(image, status, (15, text_area_height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

        # FPS logging every 30 frames
        if frame_count % 30 == 0:
            fps = cap.get(cv2.CAP_PROP_FPS)
            print(f"Current FPS: {fps:.1f}")

        cv2.imshow('ASL Recognition', image)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # Reduced delay to 1ms for smoother FPS
            break

cap.release()
cv2.destroyAllWindows()
print("Session ended. Final buffer:", word_buffer)
print("Last sentence:", formed_sentence)