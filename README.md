🌫️ Air Quality Index (AQI) Prediction System

A Machine Learning–based Air Quality Index (AQI) prediction system with an interactive Streamlit web interface.
The application predicts AQI for historical dates and future dates up to 2026 using time-series features and optimized forecasting logic.

🚀 Features

📅 Historical AQI Prediction

Predicts AQI for dates present in the dataset

Uses trained ML regression model

🔮 Future AQI Prediction (Till 2026)

Fast trend-based forecasting using historical monthly averages

No recursive loops → instant UI response

🏷️ AQI Category Classification

Good, Satisfactory, Moderate, Poor, Very Poor, Severe

⚡ Optimized Streamlit UI

Instant predictions

Clean and user-friendly interface

🧠 Machine Learning Approach

Model Used: Random Forest Regressor

Target Variable: AQI (numerical)

Feature Engineering:

Lag features (previous AQI values)

Rolling averages

Date-based features (day, month, year, weekday)

Train/Test Split: Time-based (no data leakage)

Performance:

R² ≈ 0.97

MAE ≈ 13

⚠️ Future Prediction Assumption

Future AQI values are predicted using historical monthly averages and learned trends because future pollutant and weather data is unavailable.

⚠️ Actual AQI may vary due to climate changes, policy interventions, and unforeseen environmental factors.

📁 Project Structure
AQI_predicter/
├── app.py                     # Streamlit application
├── preprocessing.py           # Data cleaning & preprocessing
├── feature_engineering.py     # Feature creation
├── train_model.py             # Model training
├── evaluation.py              # Model evaluation
├── model.pkl                  # Trained ML model
├── scaler.pkl                 # Feature scaler
├── data/
│   └── delhi_aqi_weather_merged.csv
└── README.md

🛠️ Installation & Setup
1️⃣ Clone the Repository
git clone <repository-url>
cd AQI_predicter

2️⃣ Install Dependencies
pip install pandas numpy scikit-learn matplotlib joblib streamlit

3️⃣ Train the Model (One Time)
python train_model.py

▶️ Run the Streamlit App
python -m streamlit run app.py


The application will open in your browser at:

http://localhost:8501

🖥️ How to Use the App

Choose Prediction Mode

Historical Date

Future Date (Till 2026)

Select a date using the date picker

Click Predict AQI

View:

Predicted AQI value

AQI category with visual indicator

📊 AQI Categories
AQI Range	Category
0 – 50	Good
51 – 100	Satisfactory
101 – 200	Moderate
201 – 300	Poor
301 – 400	Very Poor
401+	Severe
🧪 Technologies Used

Python 3.12

Pandas, NumPy

Scikit-learn

Streamlit

Joblib

Matplotlib

🎓 Academic & Resume Use

This project is suitable for:

Mini / Major Projects

AI & ML Internships

Hackathons

Portfolio Demonstrations

Resume Line Example:

Developed a time-series based AQI prediction system using Random Forest Regression with a Streamlit interface, achieving an R² score of 0.97 and supporting future AQI forecasting up to 2026.

🚀 Future Enhancements

LSTM / GRU based forecasting

AQI trend visualization till 2026

Weather-aware future predictions

Multi-city support

Cloud deployment (Streamlit Cloud)