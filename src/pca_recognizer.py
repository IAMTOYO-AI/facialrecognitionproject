import numpy as np
import pickle
import os
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

class EigenfaceRecognizer:
    def __init__(self, n_components=50):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components, whiten=True)
        self.mean_face = None
        self.label_names = None
        self.training_features = None
        self.training_labels = None
    
    def train(self, X_train, y_train, label_names):
        """Train PCA model and project training data."""
        self.mean_face = np.mean(X_train, axis=0)
        self.label_names = label_names
        
        X_centered = X_train - self.mean_face
        self.pca.fit(X_centered)
        self.training_features = self.pca.transform(X_centered)
        self.training_labels = y_train
        
        explained_variance = np.sum(self.pca.explained_variance_ratio_)
        print(f"PCA Training Complete:")
        print(f"  - Components: {self.n_components}")
        print(f"  - Explained Variance: {explained_variance:.3%}")
        print(f"  - Training samples: {len(X_train)}")
        
        return self
    
    def extract_features(self, face_vector):
        """Extract PCA features from a face vector."""
        face_centered = face_vector - self.mean_face
        return self.pca.transform(face_centered.reshape(1, -1)).flatten()
    
    def recognize(self, face_vector, threshold=0.6):
        """Recognize a face using nearest neighbor in PCA space."""
        features = self.extract_features(face_vector)
        distances = []
        
        for train_feat in self.training_features:
            dist = np.linalg.norm(features - train_feat)
            distances.append(dist)
        
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]
        predicted_label = self.training_labels[min_idx]
        
        if min_dist < threshold:
            return {
                'label': predicted_label,
                'name': self.label_names[predicted_label],
                'distance': min_dist,
                'confidence': 1 - min_dist/threshold,
                'match': True
            }
        else:
            return {
                'label': -1,
                'name': 'Unknown',
                'distance': min_dist,
                'confidence': 0,
                'match': False
            }
    
    def visualize_eigenfaces(self, img_shape, n_faces=None):
        """Visualize the eigenfaces."""
        # Show all eigenfaces by default
        if n_faces is None:
            n_faces = self.n_components
        
        # Don't try to show more than we have
        n_to_show = min(n_faces, self.n_components)
        
        if n_to_show == 0:
            print("No eigenfaces to display")
            return None
        
        eigenfaces = self.pca.components_.reshape(
            (self.n_components, img_shape[0], img_shape[1])
        )
        
        # Create subplot grid
        n_cols = 4
        n_rows = (n_to_show + n_cols - 1) // n_cols  # Ceiling division
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
        
        # Handle different array shapes
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Plot eigenfaces
        for i in range(n_to_show):
            row = i // n_cols
            col = i % n_cols
            axes[row, col].imshow(eigenfaces[i], cmap='gray')
            axes[row, col].set_title(f'PC {i+1}')
            axes[row, col].axis('off')
        
        # Hide empty subplots
        for i in range(n_to_show, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            axes[row, col].axis('off')
        
        plt.suptitle(f'Top {n_to_show} Eigenfaces (of {self.n_components})', fontsize=14)
        plt.tight_layout()
        return fig
    
    def visualize_variance(self):
        """Create scree plot for explained variance."""
        explained_variance = self.pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Individual variance
        ax1.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.6)
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title('Variance per Component')
        ax1.grid(True, alpha=0.3)
        
        # Cumulative variance
        ax2.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'b-', marker='o')
        ax2.axhline(y=0.95, color='r', linestyle='--', label='95% Variance')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance')
        ax2.set_title('Cumulative Variance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def save(self, filepath):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'pca': self.pca,
            'mean_face': self.mean_face,
            'label_names': self.label_names,
            'training_features': self.training_features,
            'training_labels': self.training_labels,
            'n_components': self.n_components,
            'model_type': 'EigenfaceRecognizer'
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """Load a trained model from disk."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        if model_data.get('model_type') != 'EigenfaceRecognizer':
            raise ValueError("File does not contain an EigenfaceRecognizer model")
        
        model = cls(n_components=model_data['n_components'])
        model.pca = model_data['pca']
        model.mean_face = model_data['mean_face']
        model.label_names = model_data['label_names']
        model.training_features = model_data['training_features']
        model.training_labels = model_data['training_labels']
        
        print(f"Model loaded from {filepath}")
        return model