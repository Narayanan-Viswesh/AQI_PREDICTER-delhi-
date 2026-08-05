import pandas as pd
import joblib

from preprocessing import load_and_preprocess
from feature_engineering import engineer_features

def predict_aqi(input_date: str):
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")

    df, date_col = load_and_preprocess("data/delhi_aqi_weather_merged.csv")
    df = engineer_features(df, date_col)

    input_date = pd.to_datetime(input_date)

    if input_date not in df[date_col].values:
        raise ValueError("Date not available in dataset")

    row = df[df[date_col] == input_date]
    X = row.drop(columns=["AQI", date_col])
    X = X.select_dtypes(include=["number"])

    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]

    return round(prediction, 2)

if __name__ == "__main__":
    date = "2023-01-15"
    print(f"Predicted AQI for {date}: {predict_aqi(date)}")
