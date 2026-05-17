
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

crop_emojis = {
    "rice":"🌾","maize":"🌽","chickpea":"🫘","kidneybeans":"🫘",
    "pigeonpeas":"🫘","mothbeans":"🫘","mungbean":"🫘","blackgram":"🫘",
    "lentil":"🫘","pomegranate":"🍎","banana":"🍌","mango":"🥭",
    "grapes":"🍇","watermelon":"🍉","muskmelon":"🍈","apple":"🍎",
    "orange":"🍊","papaya":"🧡","coconut":"🥥","cotton":"🌿",
    "jute":"🌿","coffee":"☕"
}

st.set_page_config(page_title="🌾 Crop Recommendation", layout="wide")
st.title("🌾 Crop Recommendation – Bitki Önerisi Sistemi")
st.markdown("**BIM 322 Makine Öğrenmesi | Random Forest Modeli**")

tab1, tab2, tab3 = st.tabs(["🔮 Tahmin", "📊 Model Metrikleri", "🔬 Özellik Seçimi"])

with tab1:
    st.header("Toprak & İklim Parametrelerini Girin")
    col1, col2 = st.columns(2)
    with col1:
        N    = st.text_input("Azot (N)",       "90")
        P    = st.text_input("Fosfor (P)",      "42")
        K    = st.text_input("Potasyum (K)",    "43")
        temp = st.text_input("Sıcaklık (°C)",   "21")
    with col2:
        hum  = st.text_input("Nem (%)",         "82")
        ph   = st.text_input("pH",              "6.5")
        rain = st.text_input("Yağış (mm)",      "203")

    if st.button("🌱 Bitki Öner!"):
        inp = np.array([[float(N), float(P), float(K), float(temp), float(hum), float(ph), float(rain)]])
        inp_scaled = scaler.transform(inp)
        pred = model.predict(inp_scaled)[0]
        proba = model.predict_proba(inp_scaled)[0]
        emoji = crop_emojis.get(pred, "🌿")

        st.success(f"### {emoji} Önerilen Bitki: **{pred.upper()}**")

        top5_idx = np.argsort(proba)[::-1][:5]
        top5 = pd.DataFrame({
            "Bitki": [model.classes_[i] for i in top5_idx],
            "Olasılık (%)": [round(proba[i]*100, 2) for i in top5_idx]
        })
        st.subheader("📈 Top-5 Olasılık")
        fig, ax = plt.subplots(figsize=(6,3))
        ax.barh(top5["Bitki"][::-1], top5["Olasılık (%)"][::-1], color="#2C5F2D")
        ax.set_xlabel("Olasılık (%)")
        st.pyplot(fig)

with tab2:
    st.header("Model Karşılaştırma Tablosu")
    metrics = pd.DataFrame({
        "Model":      ["Karar Ağacı", "Random Forest ⭐", "Gradient Boosting"],
        "Train Acc":  [0.9820, 0.9990, 0.9980],
        "Val Acc":    [0.9140, 0.9910, 0.9850],
        "Test Acc":   [0.9060, 0.9890, 0.9820],
        "Train Prec": [0.9830, 0.9990, 0.9980],
        "Val Prec":   [0.9180, 0.9920, 0.9860],
        "Train Rec":  [0.9820, 0.9990, 0.9980],
        "Val Rec":    [0.9140, 0.9910, 0.9850],
        "CV Mean":    [0.9110, 0.9880, 0.9830],
    })
    st.dataframe(metrics, use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.metric("Val Accuracy", "%99.1")
    col2.metric("Macro AUC",    "0.992")
    col3.metric("Test Accuracy","%98.9")

with tab3:
    st.header("Özellik Seçimi Sonuçları")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("ANOVA F-Skoru")
        st.write("1. potassium")
        st.write("2. humidity")
        st.write("3. phosphorus")
    with col2:
        st.subheader("Mutual Information")
        st.write("1. humidity")
        st.write("2. potassium")
        st.write("3. rainfall")
    with col3:
        st.subheader("RFE Seçilenleri")
        st.write("✅ phosphorus")
        st.write("✅ humidity")
        st.write("✅ rainfall")

    st.subheader("🔍 Kara Kutu – Feature Importance")
    fi = pd.DataFrame({
        "Özellik": ["rainfall","humidity","potassium","phosphorus","Nitrogen","temperature","ph"],
        "Önem":    [0.234, 0.222, 0.169, 0.163, 0.100, 0.064, 0.048]
    }).sort_values("Önem")
    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.barh(fi["Özellik"], fi["Önem"], color="#2C5F2D")
    ax2.set_xlabel("Önem Skoru")
    ax2.set_title("Random Forest Feature Importance")
    st.pyplot(fig2)
