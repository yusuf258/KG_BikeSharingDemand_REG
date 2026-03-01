import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

st.set_page_config(page_title="Bike Sharing Demand Prediction", layout="wide")


# ── KagglePro: Competition Banner
st.html(
    """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">
    🏆 <a href="https://www.kaggle.com/competitions/bike-sharing-demand" target="_blank" style="color:#4fc3f7;text-decoration:none;">Bike Sharing Demand</a>
    &nbsp;|&nbsp; 📊 Regression
    &nbsp;|&nbsp; Metric: <b>RMSLE</b>
    </div>"""
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
FEATURES = ['season', 'holiday', 'workingday', 'weather', 'temp', 'atemp', 'humidity', 'windspeed', 'year', 'month', 'hour', 'dayofweek']

# Model Loading Function
@st.cache_resource
def load_model():
    paths = [
        'models/best_model.pkl',
        '../models/best_model.pkl',
        'best_model.pkl',
        'src/best_model.pkl',
        os.path.join(MODEL_DIR, "best_model.pkl")
    ]
    for p in paths:
        if os.path.exists(p):
            return joblib.load(p)
    return None

model = load_model()

# Title and Description
st.title("🚲 Bike Sharing Demand Prediction")
# ── KagglePro: About Expander
with st.expander("ℹ️ About this Competition"):
    st.markdown(
        """
        **Competition:** [Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand)  \n
        **Type:** Regression &nbsp;|&nbsp; **Metric:** RMSLE  \n

        Hava durumu ve takvim özelliklerini kullanarak saatlik bisiklet kiralama talebini tahmin ediyoruz.

        > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*
        """
    )

st.markdown("This application predicts hourly bike sharing demand using weather and calendar data.")

if model is None:
    st.error("Model file (best_model.pkl) not found! Please ensure the model is trained.")
else:
    # Tabs
    tab1, tab2 = st.tabs(["🎯 Single Data Entry", "📂 Batch Data Entry"])

    # --- TAB 1: SINGLE DATA ENTRY ---
    with tab1:
        st.header("Manual Data Entry")
        st.write("Fill in the information below to make a prediction.")

        col1, col2, col3 = st.columns(3)

        with col1:
            input_date = st.date_input("Select Date", datetime(2012, 1, 1))
            input_hour = st.slider("Hour", 0, 23, 12)
            season = st.selectbox("Season", [1, 2, 3, 4], format_func=lambda x: {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}[x])
            weather = st.selectbox("Weather Condition", [1, 2, 3, 4], format_func=lambda x: {
                1: "Clear / Partly Cloudy", 
                2: "Mist / Cloudy", 
                3: "Light Snow / Rain", 
                4: "Heavy Rain / Snow"
            }[x])

        with col2:
            temp = st.number_input("Temperature (°C)", value=20.0, step=0.5)
            atemp = st.number_input("Feeling Temperature (°C)", value=20.0, step=0.5)
            humidity = st.slider("Humidity (%)", 0, 100, 50)
            windspeed = st.number_input("Wind Speed", value=10.0, step=0.1)

        with col3:
            holiday = st.radio("Is it a Holiday?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            workingday = st.radio("Is it a Working Day?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

        if st.button("Predict"):
            # Prepare input data
            dt = datetime.combine(input_date, datetime.min.time()).replace(hour=input_hour)
            
            single_data = pd.DataFrame({
                'datetime': [dt],
                'season': [season],
                'holiday': [holiday],
                'workingday': [workingday],
                'weather': [weather],
                'temp': [temp],
                'atemp': [atemp],
                'humidity': [humidity],
                'windspeed': [windspeed]
            })

            # Feature Engineering
            single_data['year'] = single_data['datetime'].dt.year
            single_data['month'] = single_data['datetime'].dt.month
            single_data['day'] = single_data['datetime'].dt.day
            single_data['hour'] = single_data['datetime'].dt.hour
            single_data['dayofweek'] = single_data['datetime'].dt.dayofweek
            single_data['is_weekend'] = single_data['dayofweek'].apply(lambda x: 1 if x >= 5 else 0)

            # Prediction
            X_single = single_data[FEATURES]
            pred_log = model.predict(X_single)
            prediction = np.expm1(pred_log)[0]
            prediction = max(0, prediction)

            st.success(f"Predicted Number of Bike Rentals: **{int(prediction)}**")
            st.metric("Predicted Demand (Count)", f"{int(prediction)} Units")

    # --- TAB 2: BATCH DATA ENTRY (CSV) ---
    with tab2:
        st.header("Batch Prediction with CSV")
        st.write("Upload a CSV file in the test data format.")
        
        uploaded_file = st.file_uploader("Choose CSV File", type=["csv"])

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.subheader("Uploaded Data Preview")
                st.dataframe(df.head())

                if 'datetime' in df.columns:
                    # Feature Engineering
                    df_proc = df.copy()
                    df_proc['datetime'] = pd.to_datetime(df_proc['datetime'])
                    df_proc['year'] = df_proc['datetime'].dt.year
                    df_proc['month'] = df_proc['datetime'].dt.month
                    df_proc['day'] = df_proc['datetime'].dt.day
                    df_proc['hour'] = df_proc['datetime'].dt.hour
                    df_proc['dayofweek'] = df_proc['datetime'].dt.dayofweek
                    df_proc['is_weekend'] = df_proc['dayofweek'].apply(lambda x: 1 if x >= 5 else 0)

                    # Predict
                    preds_log = model.predict(df_proc[FEATURES])
                    preds = np.expm1(preds_log)
                    preds = np.maximum(preds, 0)

                    # Results
                    df['predicted_count'] = preds.astype(int)
                    
                    st.subheader("Prediction Results")
                    st.dataframe(df[['datetime', 'predicted_count']].head(10))

                    # Visualization
                    st.subheader("Prediction Distribution")
                    fig, ax = plt.subplots(figsize=(10, 4))
                    sns.histplot(df['predicted_count'], kde=True, ax=ax, color='blue')
                    ax.set_xlabel("Predicted Count")
                    st.pyplot(fig)

                    # Download Button
                    csv = df[['datetime', 'predicted_count']].rename(columns={'predicted_count': 'count'}).to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Predictions (submission.csv)",
                        data=csv,
                        file_name="submission.csv",
                        mime="text/csv"
                    )
                else:
                    st.error("'datetime' column not found in CSV file!")
            except Exception as e:
                st.error(f"An error occurred: {e}")
        else:
            st.info("Please upload a CSV file to proceed.")

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>11_BikeSharingDemand_REG</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/bike-sharing-demand' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: RMSLE"
    "</div>",
    unsafe_allow_html=True,
)
