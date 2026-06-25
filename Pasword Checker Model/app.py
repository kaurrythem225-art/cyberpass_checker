import math
import pickle
import re
import pandas as pd
import streamlit as st


def calculate_single_entropy(password):
    if not password:
        return 0
    frequencies = {}
    for char in password:
        frequencies[char] = frequencies.get(char, 0) + 1
    entropy = 0
    total_chars = len(password)
    for count in frequencies.values():
        p = count / total_chars
        entropy -= p * math.log2(p)
    return entropy


def extract_live_features(password, feature_cols):
    length = len(password)
    if length == 0:
        return pd.DataFrame([[0] * len(feature_cols)], columns=feature_cols)

    up_c = len(re.findall(r"[A-Z]", password))
    lo_c = len(re.findall(r"[a-z]", password))
    di_c = len(re.findall(r"[0-9]", password))
    sp_c = len(re.findall(r"[^A-Za-z0-9]", password))
    entropy = calculate_single_entropy(password)

    data = {
        "length": length,
        "uppercase_count": up_c,
        "lowercase_count": lo_c,
        "digit_count": di_c,
        "special_count": sp_c,
        "entropy": entropy,
        "digit_ratio": di_c / length,
        "special_ratio": sp_c / length,
    }
    return pd.DataFrame([data])[feature_cols]


# Set Page Config
st.set_page_config(page_title="AI Password Strength Evaluator", page_icon="🔐")

st.title("🔐 Machine Learning Password Strength Inspector")
st.markdown(
    "This system processes passwords using a classic **Random Forest Classifier** trained on cybersecurity leak records."
)

# Load Saved Assets
@st.cache_resource
def load_model_assets():
    with open("password_rf_model.pkl", "rb") as f:
        return pickle.load(f)


try:
    assets = load_model_assets()
    model = assets["model"]
    feature_cols = assets["feature_columns"]

    # Input Box
    user_password = st.text_input(
        "Enter a test password string:", type="password"
    )

    if user_password:
        # Runtime extraction
        live_features_df = extract_live_features(user_password, feature_cols)

        # Classifier Inference
        prediction = model.predict(live_features_df)[0]
        probabilities = model.predict_proba(live_features_df)[0]

        st.subheader("Inspection Analysis Results:")

        if prediction == 1 and len(user_password) >= 8:
            st.success(f"🔒 **STRONG PASSWORD** (Confidence: {probabilities[1]*100:.2f}%)")
        else:
            st.error(
                f"🚨 **WEAK / COMPROMISED CHARACTER PROFILE** (Confidence: {probabilities[0]*100:.2f}%)"
            )

        # Display Metrics to the user
        st.markdown("### Structural Metrics Extracted by AI Engine:")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Length", live_features_df["length"].values[0])
        col2.metric(
            "Entropy Score", f"{live_features_df['entropy'].values[0]:.2f}"
        )
        col3.metric("Digits Count", live_features_df["digit_count"].values[0])
        col4.metric(
            "Special Symbols", live_features_df["special_count"].values[0]
        )

except FileNotFoundError:
    st.error(
        "⚠️ Complete execution array missing! Please run `python train.py` first to generate the required model artifacts base file."
    )