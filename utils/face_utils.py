import cv2
import numpy as np
import pickle
from sklearn.decomposition import PCA
import os

# Load or create PCA model
PCA_MODEL_PATH = "models/pca_model.pkl"

if os.path.exists(PCA_MODEL_PATH):
    with open(PCA_MODEL_PATH, "rb") as f:
        pca = pickle.load(f)
else:
    pca = PCA(n_components=50)  # Placeholder, train later

def preprocess_face(img):
    """Convert image to grayscale, resize, normalize, and flatten"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (100, 100))
    normalized = resized / 255.0
    vector = normalized.flatten()
    return vector

def project_face_pca(face_vector):
    """Project face vector to PCA space"""
    face_vector = face_vector.reshape(1, -1)
    try:
        pca_feature = pca.transform(face_vector)
    except:
        # If PCA is not fitted yet, fit it temporarily
        pca.fit(face_vector)
        pca_feature = pca.transform(face_vector)
        save_pca_model()
    return pca_feature.flatten()

def save_pca_model():
    with open(PCA_MODEL_PATH, "wb") as f:
        pickle.dump(pca, f)
