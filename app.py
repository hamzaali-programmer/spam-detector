import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---- File ke naam ----
DATA_FILE = "sms_spam_dataset.csv"
MODEL_FILE = "spam_model.pkl"
VEC_FILE = "vectorizer.pkl"


# ---- Model train karne wala function ----
def train_model():
    df = pd.read_csv(DATA_FILE)
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(df["message"])
    model = MultinomialNB()
    model.fit(X_vec, df["label"])
    # save kar do taake baad mein wapas load ho sake
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VEC_FILE)
    return model, vectorizer, len(df)


# ---- Model load karo, ya agar mojood nahi to train karo ----
def load_or_train():
    if os.path.exists(MODEL_FILE) and os.path.exists(VEC_FILE):
        return joblib.load(MODEL_FILE), joblib.load(VEC_FILE)
    model, vectorizer, _ = train_model()
    return model, vectorizer


# ---- Naya message + confirmed label CSV ke aakhir mein add karo ----
def save_feedback(message, correct_label):
    new_row = pd.DataFrame([[message, correct_label]], columns=["message", "label"])
    new_row.to_csv(DATA_FILE, mode="a", header=False, index=False)


# ---- Model ko sirf ek baar load karo (session ke liye) ----
if "model" not in st.session_state:
    model, vectorizer = load_or_train()
    st.session_state.model = model
    st.session_state.vectorizer = vectorizer


# ====================  UI  ====================
st.title("SMS Spam Detector — Khud Seekhne Wala")
st.write("Message daalein, check karein, aur feedback de kar model ko behtar banate jayein.")

# Abhi data mein kitne messages hain
try:
    total = len(pd.read_csv(DATA_FILE))
    st.caption(f"Is waqt model ke paas {total} messages ka data hai.")
except Exception:
    pass

user_msg = st.text_area("Apna message yahan likhein:")

# ---- Check button ----
if st.button("Check Karein"):
    if user_msg.strip() == "":
        st.warning("Pehle koi message likhein.")
    else:
        vec = st.session_state.vectorizer.transform([user_msg])
        pred = st.session_state.model.predict(vec)[0]
        # result ko session mein rakho taake feedback buttons kaam karein
        st.session_state.last_msg = user_msg
        st.session_state.last_pred = pred

# ---- Result + Feedback ----
if "last_pred" in st.session_state:
    pred = st.session_state.last_pred
    msg = st.session_state.last_msg

    if pred == "spam":
        st.error("Model kehta hai: ye SPAM / SCAM lag raha hai. Hoshiyar rahein.")
    else:
        st.success("Model kehta hai: ye message SAFE lag raha hai.")

    st.write("---")
    st.write("**Model ko sikhayein — asal mein ye message kya tha?**")
    col1, col2 = st.columns(2)

    with col1:
        if st.button("Ye SPAM tha"):
            save_feedback(msg, "spam")
            st.toast("SPAM ke tor par save ho gaya. Shukriya!")
            del st.session_state.last_pred

    with col2:
        if st.button("Ye SAFE tha"):
            save_feedback(msg, "ham")
            st.toast("SAFE ke tor par save ho gaya. Shukriya!")
            del st.session_state.last_pred

# ---- Retrain section ----
st.write("---")
st.subheader("Model Ko Dobara Train Karein")
st.write("Jab kuch naye messages save ho jayein, ye button daba kar model ko unse seekhayein.")

if st.button("Retrain Karein"):
    with st.spinner("Model seekh raha hai..."):
        model, vectorizer, n = train_model()
        st.session_state.model = model
        st.session_state.vectorizer = vectorizer
    st.success(f"Ho gaya! Model ab {n} messages se seekh chuka hai.")