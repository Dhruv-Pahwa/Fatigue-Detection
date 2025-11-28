import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist

EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 30
COUNTER = 0
ALARM_ON = False
ALERT_MESSAGE = "Eyes Open"
ALERT_COLOR = (0, 255, 0)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

L_H_P1 = 33
L_H_P4 = 133
L_V_P2 = 160
L_V_P3 = 158
L_V_P5 = 153
L_V_P6 = 144
LEFT_EYE = [L_H_P1, L_V_P2, L_V_P3, L_H_P4, L_V_P5, L_V_P6] 

R_H_P1 = 362
R_H_P4 = 263
R_V_P2 = 387
R_V_P3 = 385
R_V_P5 = 380
R_V_P6 = 373
RIGHT_EYE = [R_H_P1, R_V_P2, R_V_P3, R_H_P4, R_V_P5, R_V_P6] 

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    exit()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)
    
    h, w, c = frame.shape
    
    if results.multi_face_landmarks:
        mesh_points = results.multi_face_landmarks[0].landmark
        
        all_points = []
        for point in mesh_points:
            x = int(point.x * w)
            y = int(point.y * h)
            all_points.append((x, y))

        left_eye_points = np.array([all_points[i] for i in LEFT_EYE])
        right_eye_points = np.array([all_points[i] for i in RIGHT_EYE])

        left_ear = eye_aspect_ratio(left_eye_points)
        right_ear = eye_aspect_ratio(right_eye_points)
        
        avg_ear = (left_ear + right_ear) / 2.0
        
        if avg_ear < EYE_AR_THRESH:
            COUNTER += 1
            
            if COUNTER >= EYE_AR_CONSEC_FRAMES:
                if not ALARM_ON:
                    ALARM_ON = True
                
                ALERT_MESSAGE = "🚨 DROWSINESS ALERT! 🚨"
                ALERT_COLOR = (0, 0, 255)
        
        else:
            COUNTER = 0
            ALARM_ON = False
            ALERT_MESSAGE = "Eyes Open"
            ALERT_COLOR = (0, 255, 0)
            
        cv2.polylines(frame, [left_eye_points], True, (255, 255, 0), 1)
        cv2.polylines(frame, [right_eye_points], True, (255, 255, 0), 1)
        
        ear_text = f"EAR: {avg_ear:.2f}"
        counter_text = f"Frames Closed: {COUNTER}"
        cv2.putText(frame, ear_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ALERT_COLOR, 2)
        cv2.putText(frame, counter_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ALERT_COLOR, 2)

    cv2.putText(frame, ALERT_MESSAGE, (w // 2 - 150, 400),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, ALERT_COLOR, 3)

    cv2.imshow("Drowsiness Detector", frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
