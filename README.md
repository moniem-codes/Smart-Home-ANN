# Smart Home Energy Management using ANN

An interactive Streamlit mini-project that uses an Artificial Neural Network (ANN) to predict:
- AC Power (%)
- Lighting Power (%)

## Inputs
- Occupancy: 0–10 people
- Temperature: 15–35 °C
- Natural Light: 0–100%

## ANN model
- Input features: 3
- Hidden layers: 64 and 32 neurons
- Activation: ReLU
- Optimizer: Adam
- Feature scaling: StandardScaler
- Outputs: 2 continuous predictions

## Dataset
`data/smart_home_ann_dataset.csv` contains 6,000 generated synthetic examples. It is an educational dataset created to demonstrate supervised ANN training; it is not collected from real homes or sensors.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## GitHub and deployment
Upload the complete project folder to GitHub. On Streamlit Community Cloud, select the repository and set the main file path to `app.py`.

## Project comparison
This project keeps the same smart-home problem and inputs/outputs as the Fuzzy Logic version, but replaces fuzzy inference rules with a trained ANN model.
