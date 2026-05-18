#!/usr/bin/env python3
"""
Main script to train PCA and LDA models for facial recognition.
"""

import os
import argparse
import matplotlib.pyplot as plt

from src.preprocessor import FacePreprocessor
from src.pca_recognizer import EigenfaceRecognizer
from src.lda_recognizer import FisherfaceRecognizer


def main():
    parser = argparse.ArgumentParser(description='Train PCA/LDA facial recognition models')
    parser.add_argument('--data_dir', type=str, default='data/train',
                        help='Directory containing training data')
    parser.add_argument('--pca_components', type=int, default=50,
                        help='Number of PCA components')
    parser.add_argument('--output_dir', type=str, default='models',
                        help='Directory to save trained models')
    parser.add_argument('--img_size', type=int, default=100,
                        help='Image size for preprocessing')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("FACIAL RECOGNITION SYSTEM - PCA/LDA TRAINING")
    print("=" * 60)

    # Step 1: Load and preprocess data
    print("\n1. Loading and preprocessing dataset...")
    preprocessor = FacePreprocessor(target_size=(args.img_size, args.img_size))
    X, y, label_names = preprocessor.load_dataset(args.data_dir)

    print(f"   Loaded {len(X)} images")
    print(f"   Number of persons: {len(label_names)}")
    print(f"   Feature dimension: {X.shape[1]}")

    # ===============================
    # SAVE LABEL MAP (FIXED)
    # ===============================
    label_map_path = os.path.join(args.output_dir, "label_map.txt")
    with open(label_map_path, "w") as f:
        for idx, name in enumerate(label_names):
            f.write(f"{idx}:{name}\n")

    print(f"✅ label_map.txt saved to {label_map_path}")

    # Step 2: Train PCA model
    # Step 2: Train PCA model
    print("\n2. Training PCA (Eigenfaces) model...")
# Set n_components to be less than or equal to the number of samples - 1
    n_components = min(50, len(X) - 1)  # Use the smaller value between 50 and len(X)-1
    pca_model = EigenfaceRecognizer(n_components=n_components)
    pca_model.train(X, y, label_names)

    # Step 3: PCA visualizations
    print("\n3. Generating PCA visualizations...")
    fig1 = pca_model.visualize_eigenfaces((args.img_size, args.img_size))
    fig1.savefig(os.path.join(args.output_dir, 'eigenfaces.png'), dpi=150)

    fig2 = pca_model.visualize_variance()
    fig2.savefig(os.path.join(args.output_dir, 'pca_variance.png'), dpi=150)

    # Step 4: Train LDA model
    print("\n4. Training LDA (Fisherfaces) model...")
    lda_model = FisherfaceRecognizer()
    lda_model.train(X, y, label_names)

    # Step 5: LDA visualizations
    print("\n5. Generating LDA visualizations...")
    fig3 = lda_model.visualize_fisherfaces((args.img_size, args.img_size))
    fig3.savefig(os.path.join(args.output_dir, 'fisherfaces.png'), dpi=150)

    # Step 6: Save models
    print("\n6. Saving trained models...")
    pca_model.save(os.path.join(args.output_dir, 'pca_model.pkl'))
    lda_model.save(os.path.join(args.output_dir, 'lda_model.pkl'))

    print("\n✅ Training complete!")
    print(f"   Models saved to: {args.output_dir}/")
    print(f"   Visualizations saved in: {args.output_dir}/")

    plt.show()


if __name__ == "__main__":
    main()
