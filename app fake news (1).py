
import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🛡️",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    accuracy = joblib.load("accuracy.pkl")
    return model, vectorizer, accuracy

model, vectorizer, accuracy = load_model()

# NLP preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Website interface
st.title("🛡️ TruthLens AI")
st.subheader("Fake News Detection System")

st.write(
    "Analyze news articles using Natural Language "
    "Processing and Machine Learning."
)

st.divider()

col1, col2 = st.columns(2)

col1.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("ML Algorithm", "Logistic Regression")

news = st.text_area(
    "Enter News Article",
    height=220,
    placeholder="Paste an English news article here..."
)

if st.button("🔍 Analyze News", use_container_width=True):

    cleaned = clean_text(news)

    if not cleaned:
        st.warning("Please enter a valid news article.")

    else:
        transformed = vectorizer.transform([cleaned])

        prediction = model.predict(transformed)[0]
        confidence = model.predict_proba(
            transformed
        )[0].max()

        if transformed.nnz == 0 or confidence < 0.70:
            st.warning(
                "Uncertain - Manual verification required"
            )
        elif prediction == 0:
            st.error("⚠️ Potentially Fake News")
        else:
            st.success("✅ Potentially Real News")

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.progress(float(confidence))

st.sidebar.title("About TruthLens AI")
st.sidebar.write("NLP: TF-IDF Vectorization")
st.sidebar.write("Model: Logistic Regression")
st.sidebar.write("Language: English")
st.sidebar.write(f"Test Accuracy: {accuracy * 100:.2f}%")

st.divider()

st.caption(
    "Disclaimer: This AI model analyzes text patterns. "
    "It does not independently verify news or facts."
)

st.caption("Developed by Rohit Lowanshi")
