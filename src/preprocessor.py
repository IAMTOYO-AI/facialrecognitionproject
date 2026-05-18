import cv2
import numpy as np
import os
from typing import List, Tuple

class FacePreprocessor:
    def __init__(self, target_size: Tuple[int, int] = (100, 100)):
        self.target_size = target_size
        
        # FIX: Different ways to get the cascade path based on OpenCV version
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        except AttributeError:
            try:
                cascade_path = '/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'
                if os.path.exists(cascade_path):
                    self.face_cascade = cv2.CascadeClassifier(cascade_path)
                else:
                    import glob
                    possible_paths = [
                        '/usr/local/share/OpenCV/haarcascades/haarcascade_frontalface_default.xml',
                        '/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml',
                        '/opt/homebrew/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'
                    ]
                    for path in possible_paths:
                        if os.path.exists(path):
                            self.face_cascade = cv2.CascadeClassifier(path)
                            break
                    else:
                        cascade_file = 'haarcascade_frontalface_default.xml'
                        if os.path.exists(cascade_file):
                            self.face_cascade = cv2.CascadeClassifier(cascade_file)
                        else:
                            print("⚠️  Haar cascade not found. Using simple center cropping.")
                            self.face_cascade = None
            except Exception as e:
                print(f"⚠️  Could not load Haar cascade: {e}")
                self.face_cascade = None
                
    def detect_and_align(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            if len(faces) > 0:
                (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
                face_img = gray[y:y+h, x:x+w]
            else:
                face_img = gray
        else:
            h, w = gray.shape
            crop_size = min(h, w)
            start_h = (h - crop_size) // 2
            start_w = (w - crop_size) // 2
            face_img = gray[start_h:start_h+crop_size, start_w:start_w+crop_size]
        
        face_img = cv2.resize(face_img, self.target_size)
        face_img = face_img / 255.0
        return face_img
    
    def load_dataset(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        face_vectors = []
        labels = []
        label_names = []
        label_map = {}
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        for person_dir in os.listdir(data_dir):
            person_path = os.path.join(data_dir, person_dir)
            if not os.path.isdir(person_path):
                continue
            
            if person_dir not in label_map:
                label_map[person_dir] = len(label_map)
                label_names.append(person_dir)
            
            label_id = label_map[person_dir]
            image_count = 0
            
            for img_file in os.listdir(person_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(person_path, img_file)
                    try:
                        face_img = self.detect_and_align(img_path)
                        face_vectors.append(face_img.flatten())
                        labels.append(label_id)
                        image_count += 1
                    except Exception as e:
                        print(f"⚠️  Error processing {img_path}: {e}")
            
            if image_count > 0:
                print(f"  Loaded {image_count} images for {person_dir}")
        
        if len(face_vectors) == 0:
            raise ValueError(f"No images found in {data_dir}")
        
        print(f"✅ Successfully loaded {len(face_vectors)} images")
        print(f"✅ Number of persons: {len(label_names)}")
        
        return np.array(face_vectors), np.array(labels), label_names


# ✅ Add this function so app.py can import it
def preprocess_image(image_path: str) -> np.ndarray:
    """
    Simple wrapper to match the expected import in app.py
    """
    processor = FacePreprocessor()
    return processor.detect_and_align(image_path)
