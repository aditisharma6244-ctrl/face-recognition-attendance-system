import cv2
import psycopg2
from datetime import datetime

# ---------------- DATABASE CONNECTION ----------------
conn = psycopg2.connect(
    host="localhost",
    database="face_attendance",
    user="postgres",
    password="your_password"   # change this
)

cursor = conn.cursor()

# ---------------- LOAD RECOGNIZER ----------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("models/face_model.xml")

# ---------------- FACE DETECTOR ----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not opened")
    exit()

marked = set()

print("System started... Press Q to exit")

# ---------------- MAIN LOOP ----------------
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

        # ---------------- FETCH FROM DB ----------------
        cursor.execute(
            "SELECT name, roll_no FROM students WHERE id = %s",
            (label,)
        )
        result = cursor.fetchone()

        if result and confidence < 110:
            student_name, roll_no = result
            name = f"{student_name}_{roll_no}"
            color = (0, 255, 0)

            # ---------------- TIME & DATE ----------------
            time_now = datetime.now().strftime("%H:%M:%S")
            today = datetime.now().strftime("%Y-%m-%d")

            # ---------------- ATTENDANCE INSERT ----------------
            if name not in marked:
                cursor.execute(
                    "INSERT INTO attendance (name, roll_no, time, date) VALUES (%s, %s, %s, %s)",
                    (student_name, roll_no, time_now, today)
                )
                conn.commit()
                marked.add(name)

                print(f"Attendance marked: {student_name} ({roll_no})")

        # ---------------- DRAW BOX ----------------
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()
conn.close()

print("System closed")