"""Streamlit dashboard: predict machine failure risk and compare models."""
import joblib
import pandas as pd
import streamlit as st
from train import FEATURES

st.set_page_config(page_title="Predictive Maintenance", page_icon="🛠️")
st.title("🛠️ Predictive Maintenance Demo")
st.caption("Predicts machine failure from sensor readings. Data is simulated; swap in real plant data.")

model = joblib.load("best_model.joblib")
rf = joblib.load("rf_model.joblib")

st.sidebar.header("Sensor readings")
air = st.sidebar.slider("Air temperature (K)", 294.0, 306.0, 300.0)
proc = st.sidebar.slider("Process temperature (K)", 305.0, 316.0, 310.0)
speed = st.sidebar.slider("Rotational speed (rpm)", 1000, 2000, 1500)
torque = st.sidebar.slider("Torque (Nm)", 10.0, 70.0, 40.0)
wear = st.sidebar.slider("Tool wear (min)", 0, 250, 100)

row = pd.DataFrame([[air, proc, speed, torque, wear]], columns=FEATURES)
p = model.predict_proba(row)[0, 1]

st.subheader("Failure risk")
st.metric("Probability of failure", f"{p:.0%}")
if p >= 0.5:
    st.error("High risk: schedule maintenance now.")
elif p >= 0.2:
    st.warning("Medium risk: inspect soon.")
else:
    st.success("Low risk: running normally.")

st.subheader("Model comparison")
st.dataframe(pd.read_csv("model_results.csv"), hide_index=True)

st.subheader("What drives failures (Random Forest)")
st.bar_chart(pd.Series(rf.feature_importances_, index=FEATURES).sort_values())
