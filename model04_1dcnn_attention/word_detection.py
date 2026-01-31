import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pickle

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


with open(r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model04_1dcnn_attention\actions.pkl', 'rb') as f:
    ACTIONS = pickle.load(f)

# Load the trained model with custom_objects
model = tf.keras.models.load_model(
    r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model04_1dcnn_attention\asl_model_1d_cnn_attention.keras',
    custom_objects={'TemporalAttention': TemporalAttention}
)

# Constants
SEQUENCE_LENGTH = 30
FEATURES_PER_FRAME = 1680
threshold = 0.6  # Confidence threshold for predictions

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
sequence = []
predicted_action = ""

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame. Exiting.")
            break

        # Process frame with MediaPipe
        image, results = mediapipe_detection(frame, holistic)
        draw_styled_landmarks(image, results)

        # Extract keypoints
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]  # Keep only the last 30 frames

        # Predict when sequence is full
        if len(sequence) == SEQUENCE_LENGTH:
            input_data = np.expand_dims(np.array(sequence), axis=0)  # Shape: (1, 30, 1680)
            prediction = model.predict(input_data, verbose=0)
            confidence = np.max(prediction[0])
            if confidence > threshold:
                predicted_action = ACTIONS[np.argmax(prediction[0])]
            else:
                predicted_action = ""

        # Display prediction on video feed
        cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, f'Action: {predicted_action}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('ASL Recognition', image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()