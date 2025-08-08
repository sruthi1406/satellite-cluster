import os
import cv2
import numpy as np
import pickle
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from collections import Counter
from scipy.stats import mode

# -----------------------------
# CONFIGURATION
# -----------------------------
DATASET_PATH = "C:/Users/Administrator/Desktop/satellite cluster/cubesatdataset"  # 🔁 Change this to your dataset root
CLASS_NAMES = ['cloud', 'land', 'water']
IMAGE_SIZE = (64, 64)
N_CLUSTERS = 3

# -----------------------------
# FEATURE EXTRACTION FUNCTION
# -----------------------------
def extract_features(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, IMAGE_SIZE)

    mean_rgb = img.mean(axis=(0, 1))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clarity = cv2.Laplacian(gray, cv2.CV_64F).var()

    features = np.concatenate([mean_rgb, [clarity]])
    return features

# -----------------------------
# LOAD DATASET
# -----------------------------
def load_dataset():
    features = []
    labels = []

    for class_idx, class_name in enumerate(CLASS_NAMES):
        folder_path = os.path.join(DATASET_PATH, class_name)
        if not os.path.exists(folder_path):
            print(f"⚠️ Folder not found: {folder_path}")
            continue

        for img_file in tqdm(os.listdir(folder_path), desc=f"Loading {class_name}"):
            img_path = os.path.join(folder_path, img_file)
            try:
                feat = extract_features(img_path)
                features.append(feat)
                labels.append(class_idx)
            except Exception as e:
                print(f"❌ Error processing {img_path}: {e}")

    return np.array(features), np.array(labels)

# -----------------------------
# MAP CLUSTER IDs TO CLASS LABELS
# -----------------------------
def map_clusters_to_labels(cluster_ids, true_labels):
    mapping = {}
    for cluster_id in np.unique(cluster_ids):
        indices = np.where(cluster_ids == cluster_id)
        majority_label = mode(true_labels[indices], keepdims=False).mode
        mapping[cluster_id] = majority_label
    return mapping

# -----------------------------
# MAIN FUNCTION
# -----------------------------
def main():
    print("[INFO] Loading dataset...")
    features, labels = load_dataset()

    print("[INFO] Training KMeans clustering model...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42)
    cluster_ids = kmeans.fit_predict(features)

    print("[INFO] Mapping clusters to labels using majority voting...")
    cluster_to_label = map_clusters_to_labels(cluster_ids, labels)

    predicted_labels = np.array([cluster_to_label[c] for c in cluster_ids])
    accuracy = accuracy_score(labels, predicted_labels)
    print(f"[RESULT] Clustering Accuracy: {accuracy:.4f}")

    print("[INFO] Cluster-to-Class Mapping:")
    for c, l in cluster_to_label.items():
        print(f"  Cluster {c} → Class {CLASS_NAMES[l]}")

    # Save model and mapping
    with open("kmeans_model.pkl", "wb") as f:
        pickle.dump(kmeans, f)
    with open("cluster_to_label.pkl", "wb") as f:
        pickle.dump(cluster_to_label, f)
    print("✅ Model and label mapping saved successfully.")

if __name__ == "__main__":
    main()
