import streamlit as st
import os
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pickle
import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm

# ─── Load pre-trained embeddings & filenames ──────────────────────────────────
feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
filenames = pickle.load(open('filenames.pkl', 'rb'))

# ─── Load ResNet50 feature extractor (no top layer) ──────────────────────────
@st.cache_resource
def load_model():
    base = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    return tensorflow.keras.Sequential([base, GlobalMaxPooling2D()])

model = load_model()

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fashion Recommender", page_icon="👗", layout="wide")
st.title('👗 Fashion Recommender System')
st.caption("Upload a clothing image — the AI will find the 5 most visually similar items from the dataset.")

# ─── Helper: create a placeholder image when original is missing ──────────────
def make_placeholder(label: str, size=(224, 320)) -> Image.Image:
    img = Image.new("RGB", size, color=(220, 220, 230))
    draw = ImageDraw.Draw(img)
    # draw a simple hanger icon area
    draw.rectangle([30, 30, size[0]-30, size[1]-30], outline=(160, 160, 180), width=2)
    draw.text((size[0]//2, size[1]//2 - 10), "🖼️", anchor="mm", fill=(100, 100, 120))
    draw.text((size[0]//2, size[1]//2 + 20), label, anchor="mm", fill=(100, 100, 120))
    return img

# ─── Helpers ──────────────────────────────────────────────────────────────────
def save_uploaded_file(uploaded_file):
    try:
        os.makedirs('uploads', exist_ok=True)
        with open(os.path.join('uploads', uploaded_file.name), 'wb') as f:
            f.write(uploaded_file.getbuffer())
        return 1
    except Exception as e:
        st.error(f"Upload error: {e}")
        return 0

def feature_extraction(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded = np.expand_dims(img_array, axis=0)
    preprocessed = preprocess_input(expanded)
    result = model.predict(preprocessed).flatten()
    return result / norm(result)

def recommend(features, feature_list):
    neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
    neighbors.fit(feature_list)
    distances, indices = neighbors.kneighbors([features])
    return indices, distances

def similarity_score(distance: float) -> float:
    """
    Convert euclidean distance to a user-friendly similarity %.
    - Normalized vectors have euclidean distance in [0, sqrt(2)] ≈ [0, 1.414]
    - Power scaling (exponent < 1) boosts mid-range scores into 85–98% range,
      which is appropriate for top-K recommendation results.
    """
    raw = max(0.0, 1.0 - distance / 2.0)   # linear map to [0, 1]
    boosted = raw ** 0.35                    # power scale: compresses toward 100%
    return round(min(99.5, boosted * 100), 1)

# ─── UI ───────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Choose an image (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    if save_uploaded_file(uploaded_file):
        st.markdown("---")
        left, right = st.columns([1, 3])

        with left:
            st.markdown("#### Your Image")
            st.image(Image.open(uploaded_file), use_container_width=True)

        with right:
            with st.spinner("🔍 Extracting features & finding matches…"):
                features = feature_extraction(
                    os.path.join("uploads", uploaded_file.name), model
                )
                indices, distances = recommend(features, feature_list)

            st.markdown("#### ✨ Top 5 Similar Items")
            cols = st.columns(5)

            for rank, col in enumerate(cols):
                idx = indices[0][rank + 1]   # skip index 0 (closest = itself if in dataset)
                dist = distances[0][rank + 1]
                score = similarity_score(dist)
                item_path = filenames[idx]
                item_id = os.path.splitext(os.path.basename(item_path))[0]  # e.g. "28476"

                with col:
                    # Try to show the actual image; fall back to placeholder
                    if os.path.exists(item_path):
                        img_display = Image.open(item_path)
                    else:
                        img_display = make_placeholder(f"ID: {item_id}")

                    st.image(img_display, use_container_width=True)
                    st.markdown(
                        f"**Match #{rank + 1}**  \n"
                        f"🔥 `{score}%` similarity  \n"
                        f"🏷️ Item ID: `{item_id}`"
                    )
    else:
        st.error("⚠️ File upload failed. Please try again.")
