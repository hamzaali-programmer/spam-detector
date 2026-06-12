import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---- File names ----
DATA_FILE = "sms_spam_dataset.csv"
MODEL_FILE = "spam_model.pkl"
VEC_FILE = "vectorizer.pkl"

# ---- Page setup ----
st.set_page_config(page_title="SMS Spam Detector", page_icon="🛡️", layout="centered")

# ---- Custom styling ----
st.markdown("""
<style>
.stApp { background: #f4f6fb; }
#MainMenu, footer {visibility: hidden;}
.block-container { padding-top: 2rem; max-width: 760px; }

.hero {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    padding: 28px 30px; border-radius: 18px; color: white;
    box-shadow: 0 10px 30px rgba(79,70,229,0.25); margin-bottom: 22px;
}
.hero h1 { margin: 0; font-size: 1.7rem; font-weight: 800; }
.hero p { margin: 6px 0 0; opacity: 0.92; font-size: 0.97rem; }

.card {
    background: white; padding: 22px 24px; border-radius: 16px;
    box-shadow: 0 4px 18px rgba(30,41,59,0.06); margin-bottom: 18px;
}

.stTextArea textarea {
    border-radius: 12px !important; border: 1.5px solid #e2e8f0 !important;
    font-size: 0.98rem !important;
}
.stButton > button {
    width: 100%; border-radius: 11px; border: none; padding: 0.6rem 1rem;
    font-weight: 700; font-size: 0.95rem;
    background: linear-gradient(135deg, #4F46E5, #6366F1); color: white;
    transition: all 0.18s ease;
}
.stButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 8px 20px rgba(79,70,229,0.35);
    color: white;
}

.result {
    padding: 18px 20px; border-radius: 14px; margin-top: 6px;
    display: flex; align-items: center; gap: 14px;
}
.result .emoji { font-size: 2rem; line-height: 1; }
.result .title { font-weight: 800; font-size: 1.1rem; margin: 0; }
.result .sub { font-size: 0.9rem; margin: 3px 0 0; opacity: 0.85; }
.spam { background: #FEE2E2; border-left: 6px solid #DC2626; }
.spam .title, .spam .sub { color: #991B1B; }
.safe { background: #DCFCE7; border-left: 6px solid #16A34A; }
.safe .title, .safe .sub { color: #166534; }

.confbar-track { background:#e5e7eb; border-radius:99px; height:10px; width:100%; margin-top:4px; }
.confbar-fill { height:10px; border-radius:99px; }

.pill {
    display:inline-block; background:#EEF2FF; color:#4338CA;
    padding:5px 14px; border-radius:99px; font-weight:700; font-size:0.85rem;
}
.section-title { font-weight:800; font-size:1.15rem; color:#1e293b; margin:0 0 4px; }
.section-sub { color:#64748b; font-size:0.9rem; margin:0 0 14px; }
</style>
""", unsafe_allow_html=True)


# ---- ML functions ----
def train_model():
    df = pd.read_csv(DATA_FILE)
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(df["message"])
    model = MultinomialNB()
    model.fit(X_vec, df["label"])
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VEC_FILE)
    return model, vectorizer, len(df)


def load_or_train():
    if os.path.exists(MODEL_FILE) and os.path.exists(VEC_FILE):
        return joblib.load(MODEL_FILE), joblib.load(VEC_FILE)
    model, vectorizer, _ = train_model()
    return model, vectorizer


def save_feedback(message, correct_label):
    new_row = pd.DataFrame([[message, correct_label]], columns=["message", "label"])
    new_row.to_csv(DATA_FILE, mode="a", header=False, index=False)


def total_messages():
    try:
        return len(pd.read_csv(DATA_FILE))
    except Exception:
        return 0


# ---- Load model once ----
if "model" not in st.session_state:
    model, vectorizer = load_or_train()
    st.session_state.model = model
    st.session_state.vectorizer = vectorizer


# ==================  UI  ==================

# Hero header
st.markdown("""
<div class="hero">
    <h1>🛡️ SMS Spam & Scam Detector</h1>
    <p>A self-learning AI that gets smarter from your feedback</p>
</div>
""", unsafe_allow_html=True)

# Stat pill
st.markdown(
    f'<span class="pill">📊 {total_messages()} messages in training data</span>',
    unsafe_allow_html=True,
)
st.write("")

# Input card
user_msg = st.text_area("Paste or type a message to check:", height=120,
                        placeholder="e.g. Mubarak ho aap ne inaam jeet liya, PIN bhejein...")

if st.button("🔍 Check Message"):
    if user_msg.strip() == "":
        st.warning("Please type a message first.")
    else:
        vec = st.session_state.vectorizer.transform([user_msg])
        proba = st.session_state.model.predict_proba(vec)[0]
        pred = st.session_state.model.predict(vec)[0]
        st.session_state.last_msg = user_msg
        st.session_state.last_pred = pred
        st.session_state.last_conf = round(float(max(proba)) * 100, 1)

# Result + confidence + feedback
if "last_pred" in st.session_state:
    pred = st.session_state.last_pred
    conf = st.session_state.last_conf
    msg = st.session_state.last_msg

    if pred == "spam":
        st.markdown(f"""
        <div class="result spam">
            <div class="emoji">🚨</div>
            <div>
                <p class="title">This looks like SPAM / SCAM</p>
                <p class="sub">Be careful — do not share PINs, OTPs, or send money.</p>
            </div>
        </div>""", unsafe_allow_html=True)
        bar_color = "#DC2626"
    else:
        st.markdown(f"""
        <div class="result safe">
            <div class="emoji">✅</div>
            <div>
                <p class="title">This message looks SAFE</p>
                <p class="sub">No obvious scam patterns were detected.</p>
            </div>
        </div>""", unsafe_allow_html=True)
        bar_color = "#16A34A"

    # Confidence bar
    st.markdown(f"""
    <div style="margin-top:14px;">
        <div style="display:flex;justify-content:space-between;font-size:0.85rem;color:#475569;font-weight:600;">
            <span>Model confidence</span><span>{conf}%</span>
        </div>
        <div class="confbar-track">
            <div class="confbar-fill" style="width:{conf}%;background:{bar_color};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<p class="section-title">Teach the model</p>'
                '<p class="section-sub">What was this message actually? Your answer trains the model.</p>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🚩 It was SPAM"):
            save_feedback(msg, "spam")
            st.toast("Saved as SPAM. Thank you!", icon="🚩")
            del st.session_state.last_pred
    with col2:
        if st.button("🟢 It was SAFE"):
            save_feedback(msg, "ham")
            st.toast("Saved as SAFE. Thank you!", icon="✅")
            del st.session_state.last_pred

# Retrain section
st.write("")
st.markdown('<p class="section-title">🔄 Retrain the Model</p>'
            '<p class="section-sub">Once a few new messages are saved, click below so the model '
            'learns from them.</p>', unsafe_allow_html=True)

if st.button("⚡ Retrain Now"):
    with st.spinner("The model is learning..."):
        model, vectorizer, n = train_model()
        st.session_state.model = model
        st.session_state.vectorizer = vectorizer
    st.success(f"Done! The model has now learned from {n} messages.")