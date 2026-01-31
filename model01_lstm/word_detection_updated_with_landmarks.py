import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pickle

# ---------------------------------------------------------
# 1. CONFIGURATION & CONSTANTS
# ---------------------------------------------------------
ACTIONS_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\actions_v2.pkl'
MODEL_PATH = r'C:\Projects\MPII\slr_project01\02_new_20_words_1680\model01_lstm\asl_model_v2_with_blank.keras'

SEQUENCE_LENGTH = 30
FEATURES_PER_FRAME = 1680
CONFIDENCE_THRESHOLD = 0.7  
STABILITY_FRAMES = 5 

# Visual constants from datacollection_1680.py 
COLORS = {
    'face': (80, 110, 10),
    'pose': (80, 22, 10),
    'hands': {'left': (121, 22, 76), 'right': (245, 117, 66)}
}

# ---------------------------------------------------------
# 2. CUSTOM MODEL ARCHITECTURE
# ---------------------------------------------------------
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

# Load model and labels
try:
    model = tf.keras.models.load_model(MODEL_PATH, 
                                     custom_objects={'TemporalAttention': TemporalAttention})
    with open(ACTIONS_PATH, 'rb') as f:
        ACTIONS = pickle.load(f)
    print("✅ System ready: Model and Actions loaded.")
except Exception as e:
    print(f"❌ Initialization error: {e}")
    exit()

# ---------------------------------------------------------
# 3. VISUALIZATION & FEATURE EXTRACTION
# ---------------------------------------------------------
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def draw_styled_landmarks(image, results):
    """Mirror of the visualization logic in datacollection_1680.py."""
    # Draw face mesh contours
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
        mp_drawing.DrawingSpec(color=COLORS['face'], thickness=1, circle_radius=1),
        mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1))
    
    # Draw pose skeleton
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=COLORS['pose'], thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2))
    
    # Draw hand skeletons
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=COLORS['hands']['left'], thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2))
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=COLORS['hands']['right'], thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))

def calculate_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)

def extract_keypoints(results):
    """Strictly synchronized 1680-feature extraction."""
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    
    distances = []
    for hand_lms in [results.left_hand_landmarks, results.right_hand_landmarks]:
        if hand_lms:
            l = hand_lms.landmark
            tips = [[l[i].x, l[i].y, l[i].z] for i in [4, 8, 12, 16, 20]]
            distances.extend([calculate_distance(tips[0], tips[1]), calculate_distance(tips[0], tips[2]),
                              calculate_distance(tips[0], tips[3]), calculate_distance(tips[0], tips[4]),
                              calculate_distance(tips[1], tips[4])])
        else:
            distances.extend([0.0] * 5)
    
    if results.face_landmarks and (results.left_hand_landmarks or results.right_hand_landmarks):
        fl = results.face_landmarks.landmark
        eye_mid = [(fl[33].x + fl[263].x)/2, (fl[33].y + fl[263].y)/2, (fl[33].z + fl[263].z)/2]
        nose, chin, head_top = [fl[1].x, fl[1].y, fl[1].z], [fl[152].x, fl[152].y, fl[152].z], [fl[10].x, fl[10].y, fl[10].z]
        for hand in [results.left_hand_landmarks, results.right_hand_landmarks]:
            if hand:
                wrist, idx = [hand.landmark[0].x, hand.landmark[0].y, hand.landmark[0].z], [hand.landmark[8].x, hand.landmark[8].y, hand.landmark[8].z]
                distances.extend([calculate_distance(eye_mid, idx), calculate_distance(nose, wrist), calculate_distance(chin, wrist), calculate_distance(head_top, wrist)])
            else:
                distances.extend([0.0] * 4)
    else:
        distances.extend([0.0] * 8)
    
    return np.concatenate([pose, face, lh, rh, distances])

# ---------------------------------------------------------
# 4. MAIN INFERENCE LOOP
# ---------------------------------------------------------
sequence, predictions, sentence = [], [], []
cap = cv2.VideoCapture(0)
cap.set(3, 1280); cap.set(4, 720)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # ADDED: Landmarks and Points visibility 
        draw_styled_landmarks(image, results)
        
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]

        if len(sequence) == SEQUENCE_LENGTH:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            top_3 = np.argsort(res)[-3:][::-1]
            current_idx, confidence = top_3[0], res[top_3[0]]
            
            predictions.append(current_idx)
            recent = predictions[-STABILITY_FRAMES:]
            is_stable = len(recent) == STABILITY_FRAMES and len(np.unique(recent)) == 1
            
            color = (0, 255, 0) if is_stable and confidence > CONFIDENCE_THRESHOLD else (0, 165, 255)
            if is_stable and confidence > CONFIDENCE_THRESHOLD and (not sentence or ACTIONS[current_idx] != sentence[-1]):
                sentence.append(ACTIONS[current_idx])
            
            # Probability Bars
            for i in range(3):
                cv2.rectangle(image, (10, 80+i*35-20), (210, 80+i*35+5), (50,50,50), -1)
                cv2.rectangle(image, (10, 80+i*35-20), (10+int(res[top_3[i]]*200), 80+i*35+5), (0,255,255) if i==0 else (200,200,200), -1)
                cv2.putText(image, f"{ACTIONS[top_3[i]]}: {res[top_3[i]]:.2f}", (15, 80+i*35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

            cv2.rectangle(image, (0,0), (1280, 40), color, -1)
            cv2.putText(image, f"Live: {ACTIONS[current_idx]} ({confidence:.2f})" + ("" if is_stable else " [Stabilizing]"), (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        cv2.rectangle(image, (0, 680), (1280, 720), (0,0,0), -1)
        cv2.putText(image, "Sentence: " + ' '.join(sentence[-5:]), (10, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.imshow('ASL Parity Visualization', image)
        if cv2.waitKey(10) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()