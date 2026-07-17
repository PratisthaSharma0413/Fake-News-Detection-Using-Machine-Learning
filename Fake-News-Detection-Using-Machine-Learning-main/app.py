import streamlit as st
import joblib
import os

st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("🧠 Fake News Detection System")
st.write("Enter a news headline to check if it's REAL or FAKE")

# Load model and vectorizer
@st.cache_resource
def load_model():
    try:
        model = joblib.load('artifacts/model.joblib')
        vectorizer = joblib.load('artifacts/vectorizer.joblib')
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

model, vectorizer = load_model()

# Input
news_text = st.text_area("📰 News Headline or Article:", height=150)

if st.button("🔍 Predict", type="primary"):
    if news_text:
        if model is not None and vectorizer is not None:
            # Preprocess and predict
            text_vec = vectorizer.transform([news_text])
            prediction = model.predict(text_vec)[0]
            confidence = model.predict_proba(text_vec)[0].max()
            
            if prediction == 1:
                st.error(f"🚨 **FAKE NEWS** (Confidence: {confidence:.2%})")
            else:
                st.success(f"✅ **REAL NEWS** (Confidence: {confidence:.2%})")
        else:
            st.warning("⚠️ Model not found! Please train the model first.")
    else:
        st.warning("⚠️ Please enter some text to predict.")