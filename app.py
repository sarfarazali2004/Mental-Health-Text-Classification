
import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification


# =========================
# Page Settings
# =========================
st.set_page_config(
    page_title="Mental Health Text Classification",
    page_icon="🧠",
    layout="centered"
)


# =========================
# Custom UI Styling
# =========================
st.markdown("""
<style>

.main {
    padding-top: 2rem;
}

.title {
    text-align: center;
    font-size: 38px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    margin-bottom: 30px;
}

.result-box {
    padding: 25px;
    border-radius: 12px;
    border: 1px solid #ddd;
    text-align: center;
    margin-top: 25px;
}

.prediction {
    font-size: 30px;
    font-weight: 700;
    margin: 10px;
}

.confidence {
    font-size: 20px;
    margin-top: 10px;
}

.footer {
    text-align: center;
    font-size: 13px;
    margin-top: 35px;
}

</style>
""", unsafe_allow_html=True)


# =========================
# Model Path
# =========================
MODEL_PATH = "mental_health_bert_deployment"


# =========================
# Load Model
# =========================
@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = TFAutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    with open(
        f"{MODEL_PATH}/label_encoder.pkl",
        "rb"
    ) as file:
        label_encoder = pickle.load(file)

    return tokenizer, model, label_encoder


tokenizer, model, label_encoder = load_model()


# =========================
# Header
# =========================
st.markdown(
    '<div class="title">🧠 Mental Health Text Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">BERT-powered NLP text classification</div>',
    unsafe_allow_html=True
)


# =========================
# Disclaimer
# =========================
st.info(
    "⚠️ Educational and research use only. "
    "This application does not provide medical diagnosis or advice."
)


# =========================
# Text Input
# =========================
text = st.text_area(
    "Enter your text",
    height=180,
    placeholder="Example: I feel anxious and worried all the time..."
)


# =========================
# Prediction
# =========================
if st.button("🔍 Predict", use_container_width=True):

    if text.strip():

        inputs = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="tf"
        )

        output = model(inputs)

        logits = output.logits

        probabilities = tf.nn.softmax(
            logits,
            axis=1
        ).numpy()[0]

        predicted_class = np.argmax(probabilities)

        predicted_label = label_encoder.inverse_transform(
            [predicted_class]
        )[0]

        confidence = probabilities[predicted_class]


        # =========================
        # Result
        # =========================
        st.markdown(
            '<div class="result-box">',
            unsafe_allow_html=True
        )

        st.write("### Prediction")

        st.markdown(
            f'<div class="prediction">{predicted_label}</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="confidence">Confidence: {confidence * 100:.2f}%</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.warning("Please enter some text.")


# =========================
# Footer
# =========================
st.markdown(
    '<div class="footer">Mental Health Text Classification • BERT NLP Project</div>',
    unsafe_allow_html=True
)

