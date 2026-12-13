import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Smart Home Energy Management | ANN", page_icon="🏠", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "smart_home_ann_dataset.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_ann():
    data = load_data()
    X = data[["Occupancy", "Temperature", "Natural_Light"]]
    y = data[["AC_Power", "Lighting_Power"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ann", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=600,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions, multioutput="uniform_average"),
        "iterations": model.named_steps["ann"].n_iter_
    }
    return model, metrics, X_test, y_test, predictions, data

st.markdown("""
<style>
.stApp {background:#0e1117; color:#e6edf3;}
[data-testid="stHeader"] {background:rgba(14,17,23,.96);}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#151b26 0%,#1b2635 100%);
    border-right:1px solid #2b3545;
}
[data-testid="stSidebar"] * {color:#e6edf3 !important;}
.block-container {padding-top:2rem; padding-bottom:2rem;}
h1,h2,h3,h4,p,label {color:#e6edf3;}
div[data-testid="stMetric"] {
    background:#171f2b; border:1px solid #2b394b; padding:16px;
    border-radius:14px; box-shadow:0 3px 12px rgba(0,0,0,.18);
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] {color:#aebed0 !important;}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#f4f7fb !important;}
div[data-testid="stFormSubmitButton"] > button {
    background:#16a085; color:#fff; border:1px solid #16a085;
    border-radius:10px; padding:.65rem 1.2rem; font-weight:700; width:100%;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    background:#12806b; color:#fff; border-color:#12806b;
}
[data-testid="stDataFrame"] {background:#171f2b; border:1px solid #2b394b; border-radius:12px;}
[data-testid="stExpander"] {background:#171f2b; border:1px solid #2b394b; border-radius:12px;}
[data-testid="stAlert"] {border-radius:12px;}
hr {border-color:#2b394b;}
</style>
""", unsafe_allow_html=True)

st.title("🏠 Smart Home Energy Management")
st.subheader("Artificial Neural Network (ANN) Application")
st.write("Predict air-conditioning and lighting power demand from occupancy, room temperature, and natural light.")

with st.spinner("Training the Artificial Neural Network..."):
    model, metrics, X_test, y_test, predictions, data = train_ann()

with st.sidebar:
    st.header("⚙️ Input Settings")
    st.write("Set the current conditions of your home.")
    with st.form("ann_prediction_form"):
        occupancy = st.slider("Number of people", 0, 10, 2, 1)
        temperature = st.slider("Room temperature (°C)", 15, 35, 30, 1)
        natural_light = st.slider("Natural light (%)", 0, 100, 40, 1)
        calculate = st.form_submit_button("Calculate Energy Usage")
    st.caption("The ANN model was trained using the dataset included with this project.")

if calculate:
    input_df = pd.DataFrame([{
        "Occupancy": occupancy,
        "Temperature": temperature,
        "Natural_Light": natural_light
    }])
    pred = model.predict(input_df)[0]
    ac_value = float(np.clip(pred[0], 0, 100))
    light_value = float(np.clip(pred[1], 0, 100))

    st.markdown("### Prediction Results")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("❄️ Predicted AC Power", f"{ac_value:.1f}%")
        st.progress(int(round(ac_value)))
    with c2:
        st.metric("💡 Predicted Lighting Power", f"{light_value:.1f}%")
        st.progress(int(round(light_value)))

    st.markdown("### Current Input")
    st.dataframe(input_df.rename(columns={
        "Occupancy": "Number of People",
        "Temperature": "Temperature (°C)",
        "Natural_Light": "Natural Light (%)"
    }), use_container_width=True, hide_index=True)
else:
    st.info("Adjust the input values in the sidebar, then click Calculate Energy Usage to see the prediction.")

st.markdown("### Model Performance")
m1, m2, m3, m4 = st.columns(4)
m1.metric("MAE", f"{metrics['MAE']:.2f}")
m2.metric("RMSE", f"{metrics['RMSE']:.2f}")
m3.metric("R² Score", f"{metrics['R2']:.3f}")
m4.metric("Training Iterations", str(metrics["iterations"]))
st.caption("Metrics are calculated on a held-out test set (20% of the dataset).")

left, right = st.columns(2)
with left:
    st.markdown("### ANN Architecture")
    st.write("3 input features → 64 neurons → 32 neurons → 2 output values")
    st.write("- Hidden-layer activation: ReLU")
    st.write("- Training optimizer: Adam")
    st.write("- Feature scaling: StandardScaler")
with right:
    st.markdown("### Dataset Overview")
    st.write(f"Total records: **{len(data):,}**")
    st.write("Inputs: Occupancy, Temperature, Natural Light")
    st.write("Targets: AC Power, Lighting Power")
    st.write("Dataset type: **Synthetic educational dataset**")

st.markdown("### Dataset Sample")
st.dataframe(data.head(10), use_container_width=True, hide_index=True)

st.markdown("### Actual vs Predicted (Test Set)")
fig, ax = plt.subplots()
fig.patch.set_facecolor("#0e1117")
ax.set_facecolor("#171f2b")
ax.tick_params(colors="#e6edf3")
ax.xaxis.label.set_color("#e6edf3")
ax.yaxis.label.set_color("#e6edf3")
for spine in ax.spines.values():
    spine.set_color("#526176")
ax.scatter(y_test["AC_Power"], predictions[:, 0], alpha=0.45, label="AC Power")
ax.scatter(y_test["Lighting_Power"], predictions[:, 1], alpha=0.45, label="Lighting Power")
ax.plot([0, 100], [0, 100], linestyle="--")
ax.set_xlabel("Actual Power (%)")
ax.set_ylabel("Predicted Power (%)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
legend = ax.legend(facecolor="#171f2b", edgecolor="#526176")
for item in legend.get_texts():
    item.set_color("#e6edf3")
ax.grid(alpha=0.18, color="#9aa9ba")
st.pyplot(fig)
plt.close(fig)

with st.expander("How does the ANN work in this project?"):
    st.write("""
    1. The three input values are passed to the input layer.
    2. StandardScaler puts the input features on comparable scales.
    3. Two hidden layers (64 and 32 neurons) learn nonlinear relationships using ReLU.
    4. The output layer predicts two continuous values: AC Power and Lighting Power.
    5. The model is trained with the Adam optimizer and evaluated on data it did not train on.
    """)

st.info("Educational note: this project uses generated synthetic examples, not real measurements from a physical smart home. The ANN learns the patterns represented in this dataset.")
