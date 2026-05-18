import numpy as np
import pickle
import os
from typing import List, Tuple  # ADD THIS LINE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import matplotlib.pyplot as plt

class FisherfaceRecognizer:
    def __init__(self, n_components: int = None):
        self.n_components = n_components
        self.lda = LDA(n_components=n_components)
        self.mean_face = None
        self.label_names = None
        self.training_features = None
        self.training_labels = None
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray, label_names: List[str]):
        """Train LDA model."""
        self.mean_face = np.mean(X_train, axis=0)
        self.label_names = label_names
        
        # Center the data
        X_centered = X_train - self.mean_face
        
        # Fit LDA (supervised - uses labels)
        self.training_features = self.lda.fit_transform(X_centered, y_train)
        self.training_labels = y_train
        
        # Print information
        n_classes = len(np.unique(y_train))
        max_components = min(n_classes - 1, X_train.shape[1])
        actual_components = self.lda.explained_variance_ratio_.shape[0]
        
        print(f"LDA Training Complete:")
        print(f"  - Classes: {n_classes}")
        print(f"  - Maximum possible components: {max_components}")
        print(f"  - Actual components used: {actual_components}")
        print(f"  - Training samples: {len(X_train)}")
        
        return self
    
    
        
    def extract_features(self, face_vector: np.ndarray) -> np.ndarray:
        """Extract LDA features from a face vector."""
        face_centered = face_vector - self.mean_face
        return self.lda.transform(face_centered.reshape(1, -1)).flatten()
    
    def recognize(self, face_vector: np.ndarray, threshold: float = 0.5):
        """Recognize a face using LDA features."""
        features = self.extract_features(face_vector)
        
        # Calculate distances
        distances = []
        for train_feat in self.training_features:
            dist = np.linalg.norm(features - train_feat)
            distances.append(dist)
        
        # Find closest match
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
    
    def visualize_fisherfaces(self, img_shape: Tuple[int, int], n_faces: int = 16):
        """Visualize Fisherfaces."""
        fisherfaces = self.lda.scalings_.T.reshape(
            (-1, img_shape[0], img_shape[1])
        )
        
        n_to_show = min(n_faces, fisherfaces.shape[0])
        
        fig, axes = plt.subplots(4, 4, figsize=(12, 10))
        for i, ax in enumerate(axes.flat):
            if i < n_to_show:
                ax.imshow(fisherfaces[i], cmap='gray')
                ax.set_title(f'Fisherface {i+1}')
                ax.axis('off')
        plt.suptitle(f'Top {n_to_show} Fisherfaces (LDA Components)', fontsize=16)
        plt.tight_layout()
        return fig
    
    def visualize_separability(self, X_test: np.ndarray = None, y_test: np.ndarray = None):
        """Visualize class separability in LDA space."""
        if X_test is None:
            X_plot = self.training_features
            y_plot = self.training_labels
            title_suffix = "(Training)"
        else:
            X_centered = X_test - self.mean_face
            X_plot = self.lda.transform(X_centered)
            y_plot = y_test
            title_suffix = "(Test)"
        
        # For 2D or 3D visualization
        if X_plot.shape[1] >= 2:
            fig = plt.figure(figsize=(12, 5))
            
            # 2D scatter
            ax1 = fig.add_subplot(121)
            scatter = ax1.scatter(X_plot[:, 0], X_plot[:, 1], c=y_plot, 
                                 cmap='tab20', alpha=0.7, edgecolors='k')
            ax1.set_xlabel('LDA Component 1')
            ax1.set_ylabel('LDA Component 2')
            ax1.set_title(f'2D Class Separation {title_suffix}')
            
            # Create legend
            unique_labels = np.unique(y_plot)
            legend_labels = [self.label_names[l] for l in unique_labels]
            handles, _ = scatter.legend_elements()
            ax1.legend(handles, legend_labels, title="Persons")
            
            if X_plot.shape[1] >= 3:
                # 3D scatter
                ax2 = fig.add_subplot(122, projection='3d')
                scatter3d = ax2.scatter(X_plot[:, 0], X_plot[:, 1], X_plot[:, 2], 
                                       c=y_plot, cmap='tab20', alpha=0.7)
                ax2.set_xlabel('LDA Component 1')
                ax2.set_ylabel('LDA Component 2')
                ax2.set_zlabel('LDA Component 3')
                ax2.set_title(f'3D Class Separation {title_suffix}')
            
            plt.tight_layout()
            return fig
        
    def save(self, filepath: str):
        """Save the model to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'lda': self.lda,
                'mean_face': self.mean_face,
                'label_names': self.label_names,
                'training_features': self.training_features,
                'training_labels': self.training_labels,
                'n_components': self.n_components
            }, f)
    
    @classmethod
    def load(cls, filepath: str):
        """Load a saved model."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        model = cls(n_components=data['n_components'])
        model.lda = data['lda']
        model.mean_face = data['mean_face']
        model.label_names = data['label_names']
        model.training_features = data['training_features']
        model.training_labels = data['training_labels']
        return model