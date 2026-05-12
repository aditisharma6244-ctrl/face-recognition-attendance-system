import face_recognition
import os

images_path = "images"

for file in os.listdir(images_path):

    path = os.path.join(images_path, file)

    image = face_recognition.load_image_file(path)

    encodings = face_recognition.face_encodings(image)

    if encodings:
        print(file, "→ Face detected")
    else:
        print(file, "→ No face detected")