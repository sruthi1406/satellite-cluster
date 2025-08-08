import streamlit as st
import numpy as np
import cv2
from sklearn.cluster import KMeans
from PIL import Image
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Satellite Image Clustering", layout="wide")
st.title("🛰️ Satellite Image Clustering using KMeans")

# Upload image
uploaded_file = st.file_uploader("Upload a satellite image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    image_np = np.array(image)

    st.image(image_np, caption="Original Image", use_column_width=True)

    # Sidebar for parameters
    st.sidebar.header("🔧 Clustering Options")
    num_clusters = st.sidebar.slider("Number of clusters (K)", 2, 10, 4)

    if st.button("🔍 Perform Clustering"):
        with st.spinner("Clustering in progress..."):

            # Resize for faster computation
            resized_image = cv2.resize(image_np, (200, 200), interpolation=cv2.INTER_AREA)
            h, w, _ = resized_image.shape

            # Flatten image pixels
            pixels = resized_image.reshape((-1, 3))
            pixels = np.float32(pixels)

            # KMeans clustering
            kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
            kmeans.fit(pixels)
            labels = kmeans.labels_
            centers = np.uint8(kmeans.cluster_centers_)

            # Replace pixel values with cluster centers
            segmented_data = centers[labels.flatten()]
            segmented_image = segmented_data.reshape((h, w, 3))

            # Show clustered image
            st.subheader("🧩 Clustered Image")
            st.image(segmented_image, use_column_width=True, caption=f"Segmented into {num_clusters} clusters")

            # Cluster distribution
            unique, counts = np.unique(labels, return_counts=True)
            st.subheader("📊 Cluster Distribution")
            total_pixels = h * w
            for i in range(len(unique)):
                percent = (counts[i] / total_pixels) * 100
                rgb = centers[i]
                st.markdown(f"**Cluster {i}** – {percent:.2f}% – Color: RGB{tuple(rgb)}")

            # Visual color bar of clusters
            st.subheader("🎨 Cluster Colors")
            fig, ax = plt.subplots(figsize=(num_clusters, 1))
            for i, color in enumerate(centers):
                ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=color / 255))
                ax.text(i + 0.5, 0.5, f"{i}", ha='center', va='center',
                        color='white' if np.mean(color) < 128 else 'black', fontsize=12)
            ax.set_xlim(0, num_clusters)
            ax.set_ylim(0, 1)
            ax.axis('off')
            st.pyplot(fig)
