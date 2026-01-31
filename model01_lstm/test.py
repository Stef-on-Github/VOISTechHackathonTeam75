import cv2
import mediapipe as mp

mp_holistic = mp.solutions.holistic

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert the frame to RGB for MediaPipe
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True

        # Check if hands are detected
        left_hand_detected = results.left_hand_landmarks is not None
        right_hand_detected = results.right_hand_landmarks is not None

        print(f"Left hand detected: {left_hand_detected}, Right hand detected: {right_hand_detected}")

        # Show the video feed
        cv2.imshow('Hand Detection Check', frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()