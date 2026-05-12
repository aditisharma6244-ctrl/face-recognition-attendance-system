import os
import cv2
import face_recognition
from datetime import datetime

images_path = "images"
attendance_dir = "attendance"
os.makedirs(attendance_dir, exist_ok=True)

known_encodings = []
known_names = []

for file in os.listdir(images_path):

    path = os.path.join(images_path, file)
    image = face_recognition.load_image_file(path)

    encodings = face_recognition.face_encodings(image)

    if encodings:
        known_encodings.append(encodings[0])
        known_names.append(os.path.splitext(file)[0])

print("Loaded students:", known_names)


today = datetime.now().strftime("%Y-%m-%d")
attendance_file = os.path.join(attendance_dir, f"attendance_{today}.csv")

if not os.path.exists(attendance_file):
    with open(attendance_file, "w") as f:
        f.write("Name,RollNo,Time\n")

marked = set()


cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        distances = face_recognition.face_distance(known_encodings, face_encoding)

        name = "Unknown"

        if len(distances) > 0:
            best_match = distances.argmin()

            if distances[best_match] < 0.5:
                name = known_names[best_match]

        color = (0,255,0) if name!="Unknown" else (0,0,255)

        cv2.rectangle(frame,(left,top),(right,bottom),color,2)
        cv2.putText(frame,name,(left,top-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)

        if name != "Unknown" and name not in marked:

            try:
                student, roll = name.split("_")
            except:
                student = name
                roll = "NA"

            time_now = datetime.now().strftime("%H:%M:%S")

            with open(attendance_file,"a") as f:
                f.write(f"{student},{roll},{time_now}\n")

            marked.add(name)

            print(f"Attendance marked for {student}")

    cv2.imshow("Smart Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()