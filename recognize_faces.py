import cv2
import numpy as np
import pickle
import os

# ---------------- Load Models ----------------
with open("models/pca.pkl", "rb") as f:
    pca = pickle.load(f)

with open("models/lda.pkl", "rb") as f:
    lda = pickle.load(f)

with open("models/label_map.pkl", "rb") as f:
    label_map = pickle.load(f)

# ---------------- Initialize Webcam ----------------
cap = cv2.VideoCapture(0)  # 0 = default camera
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Distance threshold for "Unknown" faces (tune based on your dataset)
THRESHOLD = 2000.0
print("Press 'q' to quit.")

# ---------------- Helper Function ----------------
def preprocess_face(face_img):
    """Convert to grayscale, resize, and flatten"""
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
    resized = cv2.resize(gray, (64, 64))
    flat = resized.flatten().reshape(1, -1)
    return flat

# ---------------- Recognition Loop ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_crop = gray_frame[y:y+h, x:x+w]
        face_flat = preprocess_face(face_crop)

        # Apply PCA and LDA
        face_pca = pca.transform(face_flat)
        face_lda = lda.transform(face_pca)

        # Compare to LDA class means
        min_dist = float("inf")
        predicted_label = "Unknown"

        for idx, class_val in enumerate(lda.classes_):
            dist = np.linalg.norm(face_lda - lda.means_[idx])
            if dist < min_dist:
                min_dist = dist
                predicted_label = label_map[class_val]

        # Apply threshold for unknown faces
        if min_dist > THRESHOLD:
            predicted_label = "Unknown"

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame, predicted_label, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
        )

    cv2.imshow("Face Recognition - Press 'q' to exit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
