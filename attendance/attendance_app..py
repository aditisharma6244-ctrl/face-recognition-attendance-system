import cv2
import os
import json
from datetime import datetime

# ------------------- FOLDER SETUP -------------------
attendance_dir = "attendance"
os.makedirs(attendance_dir, exist_ok=True)

today = datetime.now().strftime("%Y-%m-%d")
attendance_file = os.path.join(attendance_dir, f"attendance_{today}.csv")

if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        f.write("Name,RollNo,Time\n")

marked = set()

# ------------------- LOAD MODEL -------------------
model_path = "models\\face_model.xml"
labels_path = "models\\labels.json"

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_path)

with open(labels_path, "r") as f:
    label_map = {int(k): v for k, v in json.load(f).items()}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ------------------- START CAMERA -------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        label, confidence = recognizer.predict(face)

        name = "Unknown"
        color = (0, 0, 255)

        if confidence < 110:
            name = label_map.get(label, "Unknown")
            color = (0, 255, 0)

            if name not in marked:
                student_name, roll_no = name.split("_")
                time_now = datetime.now().strftime("%H:%M:%S")
                with open(attendance_file, "a", newline="") as f:
                    f.write(f"{student_name},{roll_no},{time_now}\n")
                marked.add(name)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Smart Attendance - Press Q to Exit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()