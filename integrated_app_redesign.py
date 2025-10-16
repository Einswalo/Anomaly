# integrated_app_redesign.py
# pip install streamlit streamlit-echarts pandas numpy tensorflow matplotlib

import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from streamlit_echarts import st_echarts
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import smtplib
from email.mime.text import MIMEText

import io

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Base Station Anomaly Detection — Modern", layout="wide", initial_sidebar_state="expanded")

# ---------- SESSION STATE ----------
if "data_uploaded" not in st.session_state:
    st.session_state["data_uploaded"] = False
if "model" not in st.session_state:
    st.session_state["model"] = None
if "data_anomalies" not in st.session_state:
    st.session_state["data_anomalies"] = None
if "page" not in st.session_state:
    st.session_state["page"] = "Upload"
if "threshold" not in st.session_state:
    st.session_state["threshold"] = None
if "processed_data" not in st.session_state:
    st.session_state["processed_data"] = None
# two thresholds
if "high_threshold" not in st.session_state:
    st.session_state["high_threshold"] = None
if "low_threshold" not in st.session_state:
    st.session_state["low_threshold"] = None

# ---------- STYLES: MODERN DARK + GLASS ----------
st.markdown(
    """
    <style>
    :root{
        --bg:#0b1220;
        --card:#0f1724;
        --muted:#94a3b8;
        --accent:#7c3aed;
        --accent-2:#06b6d4;
        --glass: rgba(255,255,255,0.03);
        --glass-2: rgba(255,255,255,0.02);
        --border: rgba(255,255,255,0.06);
        --accent-grad: linear-gradient(90deg,var(--accent),var(--accent-2));
        color-scheme: dark;
    }

    html, body, [data-testid="stAppViewContainer"]{
        background: radial-gradient(circle at 10% 10%, rgba(12,18,32,1) 0%, rgba(6,8,16,1) 50%);
        color: #e6eef8;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial;
    }

    /* top navbar */
    .topbar{display:flex;align-items:center;justify-content:space-between;padding:14px 20px;border-radius:12px;margin-bottom:18px;background:linear-gradient(90deg, rgba(124,58,237,0.09), rgba(6,182,212,0.03));border:1px solid var(--border)}
    .brand{display:flex;gap:14px;align-items:center}
    .brand .logo{width:44px;height:44px;border-radius:10px;background:var(--accent);display:flex;align-items:center;justify-content:center;font-weight:700;box-shadow:0 6px 18px rgba(124,58,237,0.12)}
    .brand h1{margin:0;font-size:18px}
    .user{display:flex;gap:10px;align-items:center}

    /* cards and containers */
    .card{background:var(--glass);border:1px solid var(--border);border-radius:12px;padding:18px}
    .metric{font-size:22px;font-weight:700}
    .metric-label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:1px}

    /* dataframe styling */
    .stDataFrame>div{background:transparent}

    /* buttons */
    .stButton>button{background:var(--accent-grad);border-radius:10px;padding:10px 14px;border:none;color:white;font-weight:700}
    .stButton>button:hover{filter:brightness(1.05);transform:translateY(-2px)}

    /* sidebar tweaks */
    [data-testid="stSidebar"]{background:linear-gradient(180deg, rgba(8,10,16,0.85), rgba(8,10,16,0.95));border-right:1px solid var(--border)}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- UTILITIES ----------
@st.cache_resource
def load_trained_model(path: str = "model_tf.keras"):
    try:
        mdl = load_model(path)
        return mdl
    except Exception as e:
        st.session_state['model_error'] = str(e)
        return None


def preprocess_data(data: pd.DataFrame):
    try:
        data = data.copy()
        if 'Time' not in data.columns:
            raise ValueError("CSV must contain 'Time' column")
        data['Time'] = pd.to_datetime(data['Time'])
        data = data.sort_values('Time').reset_index(drop=True)
        data['hour'] = data['Time'].dt.hour
        data['day_of_week'] = data['Time'].dt.dayofweek
        data['is_weekend'] = data['day_of_week'].isin([5,6]).astype(int)
        # use exact column name if present, otherwise find traffic-like column
        traffic_col = None
        if 'Total _Traffic(GigaBytes)' in data.columns:
            traffic_col = 'Total _Traffic(GigaBytes)'
        else:
            tcands = [c for c in data.columns if 'traffic' in c.lower()]
            traffic_col = tcands[0] if tcands else None
        if traffic_col is None:
            raise ValueError("CSV must contain a column with 'traffic' in its name (e.g. 'Total _Traffic(GigaBytes)')")
        data['traffic'] = pd.to_numeric(data[traffic_col], errors='coerce')
        data = data.dropna(subset=['traffic']).reset_index(drop=True)

        window = 12
        data['rolling_mean'] = data['traffic'].rolling(window, min_periods=1).mean()
        data['rolling_std'] = data['traffic'].rolling(window, min_periods=1).std().fillna(0.0)
        # avoid division by zero
        data['traffic_zscore'] = (data['traffic'] - data['rolling_mean']) / (data['rolling_std'].replace(0, np.nan))
        data['traffic_zscore'] = data['traffic_zscore'].fillna(0.0)
        return data
    except Exception as e:
        st.error(f"Preprocessing error: {e}")
        return None


def detect_anomalies(data: pd.DataFrame, model, seq_length: int = 12, high_threshold=None, low_threshold=None):
    try:
        features = ['traffic', 'hour', 'day_of_week', 'is_weekend', 'rolling_mean', 'rolling_std', 'traffic_zscore']
        if any(f not in data.columns for f in features):
            st.error("Some required features are missing after preprocessing.")
            return None, None

        values = data[features].values
        sequences = []
        indices = []
        for i in range(len(values) - seq_length):
            sequences.append(values[i:i+seq_length])
            indices.append(i + seq_length - 1)
        sequences = np.array(sequences)
        if sequences.size == 0:
            st.error("Not enough rows to create sequences. Increase data or reduce seq_length.")
            return None, None

        reconstructions = model.predict(sequences, verbose=0)
        mse = np.mean((sequences - reconstructions)**2, axis=(1,2))

        result = data.iloc[indices].copy().reset_index(drop=True)
        result['MSE'] = mse

        if high_threshold is not None and low_threshold is not None:
            def classify_by_threshold(row):
                if row['traffic'] > high_threshold:
                    return 'Spike'
                elif row['traffic'] < low_threshold:
                    return 'Drop'
                else:
                    return 'Normal'
            result['Anomaly'] = result.apply(classify_by_threshold, axis=1)
            return result, (high_threshold, low_threshold)
        else:
            thresh = np.percentile(mse, 95)
            anomalies_mask = mse > thresh
            anomaly_types = []
            for i, is_anom in enumerate(anomalies_mask):
                if is_anom:
                    actual = sequences[i, -1, 0]
                    reconstructed = reconstructions[i, -1, 0]
                    anomaly_types.append("Spike" if actual > reconstructed else "Drop")
                else:
                    anomaly_types.append("Normal")
            result['Anomaly'] = anomaly_types
            return result, thresh
    except Exception as e:
        st.error(f"Anomaly detection error: {e}")
        return None, None


# ---------- GAUGE ----------
def create_gauge(value, name, max_val, zones, unit=""):
    option = {
        "series": [{
            "type": "gauge",
            "min": 0,
            "max": max_val,
            "radius": "95%",
            "axisLine": {
                "lineStyle": {
                    "width": 16,
                    "color": [[(z['max'] / max_val), z['color']] for z in zones]
                }
            },
            "pointer": {"width": 6},
            "detail": {"formatter": f"{{value}} {unit}"},
            "data": [{"value": value, "name": name}]
        }]
    }
    return option

# ---------- SIDEBAR NAV ----------
with st.sidebar:
    st.markdown("""
    <div style='display:flex;flex-direction:column;align-items:center;padding:18px'>
        <div style='width:64px;height:64px;border-radius:12px;background:linear-gradient(90deg,#7c3aed,#06b6d4);display:flex;align-items:center;justify-content:center;font-weight:800;font-size:22px'>BS</div>
        <h3 style='margin:8px 0 0 0'>Base Station AI</h3>
        <p style='margin:0;color:#94a3b8;font-size:12px'>Anomaly Detection</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    if st.button("📤 Upload Dataset", use_container_width=True):
        st.session_state['page'] = 'Upload'
    if st.session_state['data_uploaded']:
        if st.button("📊 Dashboard", use_container_width=True):
            st.session_state['page'] = 'Dashboard'
        if st.button("📈 Analysis", use_container_width=True):
            st.session_state['page'] = 'Analysis'
        if st.button("🔔 Notifications", use_container_width=True):
            st.session_state['page'] = 'Notifications'
        if st.button("⚙️ Settings", use_container_width=True):
            st.session_state['page'] = 'Settings'
    st.divider()
    if st.button("❓ Help", use_container_width=True):
        st.session_state['page'] = 'Help'

page = st.session_state['page']

# ---------- TOP NAV ----------
st.markdown(f"""
<div class='topbar'>
    <div class='brand'>
        <div class='logo'>🛰</div>
        <div>
            <h1 style='margin:0'>Base Station Anomaly Detection</h1>
            <div style='font-size:12px;color:#94a3b8'>Realtime monitoring • Autoencoder</div>
        </div>
    </div>
    <div class='user'>
        <div style='text-align:right'>
            <div style='font-size:13px'>Admin User</div>
            <div style='font-size:12px;color:#94a3b8'>vuyi@example.com</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------- UPLOAD PAGE ----------
if page == 'Upload':
    st.title("Upload dataset")
    st.markdown("Upload a CSV with base station traffic. The app will preprocess and detect anomalies.")

    col1, col2 = st.columns([2,1], gap='large')
    with col1:
        model = st.session_state.get('model')
        if model is None and 'model_error' not in st.session_state:
            with st.spinner('Loading model...'):
                model = load_trained_model()
                st.session_state['model'] = model
        if model is None and 'model_error' in st.session_state:
            st.error(f"Could not load model: {st.session_state['model_error']}")
        elif model is not None:
            st.success('Model loaded successfully')

        uploaded_file = st.file_uploader('Choose CSV', type=['csv'])
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")
                df = None

            if df is not None:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader('Preview')
                st.dataframe(df.head(8), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

                cols = st.columns(3)
                cols[0].metric('Rows', len(df))
                cols[1].metric('Cols', len(df.columns))
                traffic_col = 'Total _Traffic(GigaBytes)' if 'Total _Traffic(GigaBytes)' in df.columns else ([c for c in df.columns if 'traffic' in c.lower()][0] if any('traffic' in c.lower() for c in df.columns) else 'N/A')
                cols[2].metric('Traffic Column', traffic_col)

                if st.button('🔍 Process Dataset'):
                    with st.spinner('Preprocessing...'):
                        processed = preprocess_data(df)
                        if processed is None:
                            st.stop()
                        model = st.session_state.get('model')
                        if model is None:
                            st.error('Model is not available')
                            st.stop()

                        # initialize thresholds to default values if not set
                        if st.session_state.get('high_threshold') is None:
                            st.session_state['high_threshold'] = 5.0
                        if st.session_state.get('low_threshold') is None:
                            st.session_state['low_threshold'] = 2.0

                        anomalies, th = detect_anomalies(
                            processed,
                            model,
                            high_threshold=st.session_state['high_threshold'],
                            low_threshold=st.session_state['low_threshold']
                        )
                        if anomalies is None:
                            st.stop()

                        st.session_state['processed_data'] = processed
                        st.session_state['data_anomalies'] = anomalies
                        st.session_state['threshold'] = th
                        st.session_state['data_uploaded'] = True
                        st.success(f"Processing complete — detected {(anomalies['Anomaly'] != 'Normal').sum()} anomalies")
                        st.session_state['page'] = 'Dashboard'
                        st.rerun()

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader('Requirements')
        st.write('- Time (datetime)')
        st.write('- Cell_ID (identifier)')
        st.write("- Total _Traffic(GigaBytes) or any column containing the word traffic")
        st.markdown('')
        st.subheader('Tips')
        st.write('Use time series data with consistent sampling interval for best results.')
        st.markdown('</div>', unsafe_allow_html=True)

# ---------- DASHBOARD ----------
elif page == 'Dashboard':
    if not st.session_state['data_uploaded']:
        st.warning('Please upload a dataset first')
    else:
        anomalies = st.session_state['data_anomalies']
        processed = st.session_state['processed_data']
        high_threshold = st.session_state.get('high_threshold', 5)
        low_threshold = st.session_state.get('low_threshold', 2)

        st.title('Dashboard')

        # ---------- FILTERS ----------
        st.subheader('Filters')
        unique_cells = processed['Cell_ID'].unique() if 'Cell_ID' in processed.columns else []
        selected_cell = st.selectbox('Select Cell_ID', options=unique_cells)
        min_date = processed['Time'].min()
        max_date = processed['Time'].max()
        selected_date = st.date_input('Select Date', value=min_date, min_value=min_date, max_value=max_date)

        # Filter anomalies based on selection
        filtered_anomalies = anomalies.copy()
        if selected_cell:
            filtered_anomalies = filtered_anomalies[filtered_anomalies['Cell_ID'] == selected_cell]
        if selected_date:
            filtered_anomalies = filtered_anomalies[filtered_anomalies['Time'].dt.date == selected_date]

        # ---------- METRICS ----------
        total = (filtered_anomalies['Anomaly'] != 'Normal').sum()
        spikes = (filtered_anomalies['Anomaly'] == 'Spike').sum()
        drops = (filtered_anomalies['Anomaly'] == 'Drop').sum()
        normals = (filtered_anomalies['Anomaly'] == 'Normal').sum()
        avg_mse = filtered_anomalies['MSE'].mean()

        c1, c2, c3, c4, c5, c6 = st.columns([1,1,1,1,1,1], gap='small')
        c1.markdown(f'<div class="card" style="background:red"><div class="metric">{high_threshold:.2f}</div><div class="metric-label">High Threshold</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="card" style="background:orange"><div class="metric">{low_threshold:.2f}</div><div class="metric-label">Low Threshold</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="card"><div class="metric">{total}</div><div class="metric-label">Total Anomalies</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="card"><div class="metric">{spikes}</div><div class="metric-label">Spikes</div></div>', unsafe_allow_html=True)
        c5.markdown(f'<div class="card"><div class="metric">{drops}</div><div class="metric-label">Drops</div></div>', unsafe_allow_html=True)
        c6.markdown(f'<div class="card"><div class="metric">{normals}</div><div class="metric-label">Normals</div></div>', unsafe_allow_html=True)

        st.markdown('---')

        # ---------- TRAFFIC OVER TIME BAR CHART ----------
        st.subheader('Traffic Over Time')

        # Map anomaly to color
        color_map = {'Spike': 'red', 'Drop': 'orange', 'Normal': 'green'}
        bar_colors = filtered_anomalies['Anomaly'].map(color_map)

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=filtered_anomalies['Time'],
            y=filtered_anomalies['traffic'],
            marker_color=bar_colors,
            name='Traffic',
            width=0.6  # Adds spacing between bars
        ))

        # Add threshold lines
        fig.add_hline(y=high_threshold, line_dash="dot", line_color="red", annotation_text="High Threshold", annotation_position="top right")
        fig.add_hline(y=low_threshold, line_dash="dot", line_color="orange", annotation_text="Low Threshold", annotation_position="bottom right")

        fig.update_layout(
            xaxis_title='Time',
            yaxis_title='Traffic (GB)',
            plot_bgcolor="#0b1220",
            paper_bgcolor="#0b1220",
            font_color="#e6eef8",
            xaxis_tickangle=-45,
            bargap=0.2,  # spacing between bars
            xaxis=dict(tickmode='auto')
        )

        st.plotly_chart(fig, use_container_width=True)

        # ---------- ANOMALY DISTRIBUTION ----------
        st.subheader('Anomaly Distribution')
        counts = filtered_anomalies['Anomaly'].value_counts()

        # Ensure all types exist
        for t in ['Spike', 'Drop', 'Normal']:
            if t not in counts:
                counts[t] = 0

        # Sort to maintain order
        counts = counts[['Spike', 'Drop', 'Normal']]

        fig2 = go.Figure(go.Pie(
            labels=counts.index,
            values=counts.values,
            marker_colors=[color_map[t] for t in counts.index],
            hole=0.4
        ))

        fig2.update_layout(
            plot_bgcolor="#0b1220",
            paper_bgcolor="#0b1220",
            font_color="#e6eef8",
            showlegend=True
        )

        st.plotly_chart(fig2, use_container_width=True)

        # ---------- RECENT ANOMALIES TABLE ----------
        st.subheader('Recent Anomalies')
        display_cols = ['Time','Cell_ID','traffic','MSE','Anomaly']
        df_view = filtered_anomalies[display_cols].sort_values('Time', ascending=False).head(30)
        st.dataframe(df_view, use_container_width=True)

        # Export button
        import io
        csv_buffer = io.StringIO()
        filtered_anomalies.to_csv(csv_buffer, index=False)
        st.download_button('⬇️ Download anomalies (CSV)', csv_buffer.getvalue(), file_name='anomalies.csv', mime='text/csv')



# ---------- ANALYSIS ----------
elif page == 'Analysis':
    if not st.session_state['data_uploaded']:
        st.warning('Please upload a dataset first')
    else:
        st.title('Detailed Analysis')
        anomalies = st.session_state['data_anomalies']

        tab1, tab2 = st.tabs(['Anomaly Counts','MSE Distribution'])
        with tab1:
            st.subheader('Anomaly Counts by Type')
            counts = anomalies['Anomaly'].value_counts()
            fig, ax = plt.subplots(figsize=(8,4), facecolor='#0b1220')
            ax.bar(counts.index, counts.values, edgecolor='none')
            ax.set_facecolor('#0b1220')
            ax.set_ylabel('Count')
            st.pyplot(fig)
        with tab2:
            st.subheader('MSE Distribution')
            fig, ax = plt.subplots(figsize=(8,4), facecolor='#0b1220')
            ax.hist(anomalies['MSE'], bins=30)
            th = st.session_state.get('threshold')
            if th is not None and isinstance(th, (int, float)):
                ax.axvline(th, linestyle='--', linewidth=2)
            st.pyplot(fig)

# ---------- NOTIFICATIONS ----------
elif page == 'Notifications':
    if not st.session_state['data_uploaded']:
        st.warning('Upload a dataset to see notifications')
    else:
        st.title('Notifications & Alerts')
        recent = st.session_state['data_anomalies']
        alerts = recent[recent['Anomaly'] != 'Normal'].sort_values('Time', ascending=False).head(50)
        if alerts.empty:
            st.success('No recent alerts — system healthy')
        else:
            for _, r in alerts.iterrows():
                if r['Anomaly'] == 'Spike':
                    st.warning(f"🔺 SPIKE | {r['Time']} | Cell: {r.get('Cell_ID','-')} | {r['traffic']:.2f} GB | MSE: {r['MSE']:.4f}")
                else:
                    st.info(f"🔻 DROP  | {r['Time']} | Cell: {r.get('Cell_ID','-')} | {r['traffic']:.2f} GB | MSE: {r['MSE']:.4f}")
# ----------------emails------------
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
    

# ---------- SETTINGS ----------
elif page == 'Settings':
    if not st.session_state['data_uploaded']:
        st.warning('Please upload a dataset first')
    else:
        st.title('Settings')
        st.subheader('Threshold Configuration (Manual)')
        st.info('Adjust the High and Low traffic thresholds. Records above High -> Spike; below Low -> Drop.')

        processed = st.session_state.get('processed_data')
        if processed is None:
            st.error('Processed data not available — re-upload or re-process dataset.')
        else:
            traffic_min = float(processed['traffic'].min())
            traffic_max = float(processed['traffic'].max())

            cols = st.columns([1,1])
            with cols[0]:
                high = st.slider('High Threshold (Spike)', min_value=traffic_min, max_value=traffic_max,
                                 value=float(st.session_state.get('high_threshold',5.0)),
                                 step=(traffic_max-traffic_min)/100.0)
            with cols[1]:
                low = st.slider('Low Threshold (Drop)', min_value=traffic_min, max_value=traffic_max,
                                value=float(st.session_state.get('low_threshold',2.0)),
                                step=(traffic_max-traffic_min)/100.0)

            st.write(f"Current data range: {traffic_min:.3f} — {traffic_max:.3f} (GB)")
            st.metric('High Threshold', f"{high:.3f} GB")
            st.metric('Low Threshold', f"{low:.3f} GB")

            if st.button('💾 Update Thresholds'):
                if low >= high:
                    st.error('Low threshold must be less than High threshold')
                else:
                    st.session_state['high_threshold'] = float(high)
                    st.session_state['low_threshold'] = float(low)
                    model = st.session_state.get('model')
                    processed = st.session_state.get('processed_data')
                    if model is None or processed is None:
                        st.error('Model or processed data missing')
                    else:
                        anomalies, th = detect_anomalies(processed, model,
                                                         high_threshold=st.session_state['high_threshold'],
                                                         low_threshold=st.session_state['low_threshold'])
                        if anomalies is not None:
                            st.session_state['data_anomalies'] = anomalies
                            st.success(f'✅ Thresholds updated — detected {(anomalies["Anomaly"]!="Normal").sum()} anomalies')

        st.markdown('---')
        st.subheader('System')
        if st.button('🔄 Reload Model'):
            with st.spinner('Reloading model...'):
                mdl = load_trained_model()
                if mdl is None:
                    st.error('Failed to reload model')
                else:
                    st.session_state['model'] = mdl
                    st.success('Model reloaded')
        if st.button('♻️ Reset Session'):
            st.session_state.clear()
            st.success('Session reset — re-open the app to start fresh')
            st.experimental_rerun()

# ---------- HELP ----------
elif page == 'Help':
    st.title('Help & Docs')
    st.markdown('''
    **Getting started**
    1. Upload a CSV that contains a Time column and a traffic column (any column containing the word "traffic").
    2. Process dataset to run the autoencoder and detect anomalies.
    3. Use Dashboard and Analysis to explore results.

    **Notes**
    - Model file must be named `model_tf.keras` and located in the same folder as the app.
    - Thresholds are manually adjustable on the Settings page and compare directly to the traffic value (GB).
    ''')

# ---------- EOF ----------
