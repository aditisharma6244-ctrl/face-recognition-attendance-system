import cv2
import os

name = input("Enter student name: ")

save_dir = os.path.join("data", "students", name)

os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Camera could not be opened")
    exit()

count = 0

print("Press SPACE to capture image")
print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print(" Failed to grab frame")
        break

    cv2.imshow("Face Capture", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):   # SPACE key
        img_path = os.path.join(save_dir, f"{count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Saved: {img_path}")
        count += 1

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()