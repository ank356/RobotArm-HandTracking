import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math

base_options = python.BaseOptions(model_asset_path=r'C:\Users\arnav\Documents\VSCode\hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

def get_distance(p1, p2):
    return math.hypot(p1.x-p2.x, p1.y-p2.y)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
   
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect(mp_image)

    gesture = "None"

    if results.hand_landmarks:
        for hand in results.hand_landmarks:
            dist = get_distance(hand[4], hand[8])
            
            if dist < 0.05:
                gesture = "Pinch"
            
            elif hand[8].y < hand[6].y and hand[12].y > hand[10].y:
                gesture = "Pointing"
 
            elif hand[8].y > hand[6].y and hand[12].y > hand[10].y and hand[16].y > hand[14].y:
                gesture = "Fist/Grab"

            for landmark in hand:
                h, w, _ = frame.shape
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    cv2.putText(frame, f"Gesture: {gesture}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()