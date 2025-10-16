# app.py
import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import smtplib
from email.mime.text import MIMEText

st.title("Base Station Anomaly Detection Prototype")

# ------------------------------
# 1️⃣ Load trained model
# ------------------------------
try:
    model = load_model("model_tf.keras")  # Make sure this file is in the same folder
    st.success(" Model loaded successfully!")
except Exception as e:
    st.error(f" Could not load model: {e}")

# ------------------------------
# 2️⃣ Upload testing dataset
# ------------------------------
uploaded_file = st.file_uploader("Upload testing CSV", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write(" Dataset uploaded successfully!")
    st.write(data.head())

    # ------------------------------
    # 3️⃣ Preprocess data
    # ------------------------------
    data['Time'] = pd.to_datetime(data['Time'])
    data['hour'] = data['Time'].dt.hour
    data['day_of_week'] = data['Time'].dt.dayofweek
    data['is_weekend'] = data['day_of_week'].isin([5,6]).astype(int)
    data['traffic'] = data['Total _Traffic(GigaBytes)']
    window = 12
    data['rolling_mean'] = data['traffic'].rolling(window).mean()
    data['rolling_std'] = data['traffic'].rolling(window).std()
    data['traffic_zscore'] = (data['traffic'] - data['rolling_mean']) / data['rolling_std']
    data = data.dropna()

    features = ['traffic', 'hour', 'day_of_week', 'is_weekend', 'rolling_mean', 'rolling_std', 'traffic_zscore']
    values = data[features].values

    # ------------------------------
    # 4️⃣ Convert to sequences
    # ------------------------------
    seq_length = 12
    sequences = []
    indices = []
    for i in range(len(values) - seq_length):
        sequences.append(values[i:i+seq_length])
        indices.append(i + seq_length - 1)  # track the last index of each sequence
    sequences = np.array(sequences)
    st.write(f" Data converted into sequences. Shape: {sequences.shape}")

    # ------------------------------
    # 5️⃣ Predict reconstructions
    # ------------------------------
    reconstructions = model.predict(sequences)

    # ------------------------------
    # 6️⃣ Calculate MSE and detect anomalies
    # ------------------------------
    mse = np.mean((sequences - reconstructions)**2, axis=(1,2))
    threshold = np.percentile(mse, 95)
    anomalies = mse > threshold

    st.write(f" Number of anomalies detected: {anomalies.sum()}")

    # ------------------------------
    # 7️⃣ Classify spike vs drop
    # ------------------------------
    anomaly_types = []
    for i, is_anomaly in enumerate(anomalies):
        if is_anomaly:
            actual = sequences[i,-1,0]          # last traffic value in the sequence
            reconstructed = reconstructions[i,-1,0]  # reconstructed traffic
            if actual > reconstructed:
                anomaly_types.append("Spike")
            else:
                anomaly_types.append("Drop")
        else:
            anomaly_types.append("Normal")

    data_anomalies = data.iloc[indices].copy()
    data_anomalies['MSE'] = mse
    data_anomalies['Anomaly'] = anomaly_types

    # ------------------------------
    # 8️⃣ Send email alerts for anomalies
    # ------------------------------
    def send_email(cell_id, anomaly_type, timestamp):
        sender = "husseinchimedza@gmail.com"
        receiver = "thabomzo38@gmail.com"
        password = "hicw hggp zkfs kcoc"

        subject = f" Anomaly detected on Cell {cell_id}"
        body = f"An anomaly ({anomaly_type}) detected at {timestamp} on Cell {cell_id}"

        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = sender
        msg['To'] = receiver

        try:
            server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
            server.login(sender, password)
            server.send_message(msg)
            server.quit()
        except Exception as e:
            st.error(f" Could not send email: {e}")

   
    for idx, row in data_anomalies[data_anomalies['Anomaly'] != "Normal"].iterrows():
     send_email(row['Cell_ID'], row['Anomaly'], row['Time'])

    # ------------------------------
    # 9️⃣ Display top anomalies
    # ------------------------------
    st.subheader("Top 10 anomalies by MSE")
    top_anoms = data_anomalies.sort_values(by='MSE', ascending=False).head(10)
    st.write(top_anoms[['Time','Cell_ID','traffic','MSE','Anomaly']])

    # ------------------------------
    # 🔟 Plot MSE
    # ------------------------------
    st.subheader("Reconstruction Error (MSE)")
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(mse, label='MSE')
    ax.axhline(threshold, color='r', linestyle='--', label='Threshold')
    ax.set_xlabel("Sequence index")
    ax.set_ylabel("MSE")
    ax.legend()
    st.pyplot(fig)
