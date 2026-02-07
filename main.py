import streamlit as st
from src.Human_emotions.pipelines.prediction_pipeline import Prediction
from PIL import Image
import os


import tensorflow as tf

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)



from tensorflow.keras.models import load_model

@st.cache_resource
def load_emotion_model(model_path):
    return load_model(model_path)






st.title("Human Emotion Prediction System")
model_path = "artifacts/model.h5"
classes = {'angry': 0, 'fear': 1, 'happy': 2, 'neutral': 3, 'sad': 4, 'surprise': 5}


uploaded_file = st.file_uploader(
    "Upload a Human Emotion Image",
    type=['jpg','png','jpeg']
)
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)



    if st.button('Predict'):
        with st.spinner("Prediction ..."):
            temp_path = "temp_path.jpg"
            img.save(temp_path)
            model = load_emotion_model(model_path)

            pred = Prediction()
            label, confidence = pred.predict_image(temp_path, model, classes)

            
            os.remove(temp_path)

        st.success("Prediction Done ✅")
        st.write(f"🌱 **Emotions:** {label}")
        st.write(f"📊 **Confidence:** {confidence} %")