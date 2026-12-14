
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -----------------------------
# 1. Page Configuration
# -----------------------------

st.set_page_config(
    page_title="WasteWise AI",
    page_icon="♻️",
    layout="centered"
)

# -----------------------------
# 2. Custom CSS Design
# -----------------------------

st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

h1 {
    color: #166534;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
}

.result-box {
    background-color: #f0fdf4;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #16a34a;
    margin-top: 15px;
}

.recommendation-box {
    background-color: #ecfdf5;
    padding: 20px;
    border-radius: 12px;
    margin-top: 15px;
    color: #166534;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# 3. Waste Categories
# -----------------------------

categories = [
    'cardboard',
    'glass',
    'metal',
    'paper',
    'plastic',
    'trash'
]

# -----------------------------
# 4. Recycling Recommendations
# -----------------------------

recycling_recommendations = {
    'cardboard': 'Keep cardboard clean and dry. Flatten it before sending it for recycling.',
    'glass': 'Separate glass from other waste. Check local facilities for glass recycling.',
    'metal': 'Separate metal items and check local metal recycling services.',
    'paper': 'Keep paper clean and dry. Separate it for paper recycling.',
    'plastic': 'Check the plastic type and local recycling facilities before recycling.',
    'trash': 'This category contains mixed or other waste. Check local waste disposal guidelines.'
}

# -----------------------------
# 5. Load Trained CNN Model
# -----------------------------

@st.cache_resource
def load_waste_model():
    model_path = 'waste_cnn_model.keras'
    return tf.keras.models.load_model(model_path)

model = load_waste_model()

# -----------------------------
# 6. Application Header
# -----------------------------

st.title("♻️ WasteWise AI")

st.markdown(
    '<p class="subtitle">AI-Based Waste Classification and Recycling Recommendation System</p>',
    unsafe_allow_html=True
)

st.write(
    "Upload an image of waste. Our CNN model will identify its category "
    "and provide a recycling recommendation."
)

st.divider()

# -----------------------------
# 7. Image Upload
# -----------------------------

st.subheader("📸 Upload Waste Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Your Uploaded Image",
        use_container_width=True
    )

    if st.button("🔍 Classify Waste", use_container_width=True):

        with st.spinner("Analyzing your image..."):

            # Image preprocessing
            processed_image = tf.keras.utils.img_to_array(
                tf.keras.utils.load_img(
                    uploaded_file,
                    target_size=(128, 128),
                    color_mode="rgb"
                )
            )

            processed_image = processed_image / 255.0

            processed_image = np.expand_dims(
                processed_image, axis=0
            )

            # Model prediction
            predictions = model.predict(
                processed_image,
                verbose=0
            )

            predicted_index = np.argmax(predictions[0])

            predicted_category = categories[predicted_index]

            confidence = float(
                predictions[0][predicted_index] * 100
            )

        # -----------------------------
        # 8. Display Prediction
        # -----------------------------

        st.divider()

        st.subheader("📊 Classification Results")

        st.markdown(
            f"""
            <div class="result-box">
                <p>Predicted Waste Category</p>
                <h2>{predicted_category.title()}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("**Model Confidence**")

        st.progress(confidence / 100)

        st.write(f"{confidence:.2f}%")

        # Low confidence warning
        if confidence < 50:
            st.warning(
                "Low confidence: The model is uncertain about this "
                "prediction. Please verify the waste category."
            )

        # -----------------------------
        # 9. Recycling Recommendation
        # -----------------------------

        st.subheader("♻️ Recycling Recommendation")

        recommendation = recycling_recommendations[
            predicted_category
        ]

        st.markdown(
            f"""
            <div class="recommendation-box">
                <h4>{predicted_category.title()} Waste</h4>
                <p>{recommendation}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------
# 10. Footer
# -----------------------------

st.divider()

st.caption(
    "WasteWise AI | CNN-Based Waste Classification Project"
)

st.caption(
    "Note: Predictions are model estimates and should be verified."
)
