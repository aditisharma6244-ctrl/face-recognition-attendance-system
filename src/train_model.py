import cv2
import os
import json
import numpy as np

images_path = "images"
model_path = "models/face_model.xml"
labels_path = "models/labels.json"
os.makedirs("models", exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

current_label = 0
label_map = {}
training_data = []
training_labels = []

for filename in os.listdir(images_path):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        path = os.path.join(images_path, filename)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        faces = face_cascade.detectMultiScale(img, 1.3, 5)

        for (x, y, w, h) in faces:
            face = cv2.resize(img[y:y+h, x:x+w], (200, 200))
            name = os.path.splitext(filename)[0] 
            if name not in label_map.values():
                label_map[current_label] = name
                current_label += 1
            label_id = [k for k,v in label_map.items() if v==name][0]
            training_data.append(face)
            training_labels.append(label_id)

training_data = np.array(training_data)
training_labels = np.array(training_labels)

recognizer.train(training_data, training_labels)
recognizer.save(model_path)

with open(labels_path, "w") as f:
    json.dump(label_map, f)

print("Model trained and saved successfully!")