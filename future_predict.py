import pandas as pd
import joblib
from datetime import timedelta

from preprocessing import load_and_preprocess
from feature_engineering import engineer_features

def predict_future_aqi(end_year=2026):
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")

    df, date_col = load_and_preprocess("data/delhi_aqi_weather_merged.csv")
    df = engineer_features(df, date_col)

    last_date = df[date_col].max()
    future_dates = pd.date_range(
        start=last_date + timedelta(days=1),
        end=f"{end_year}-12-31"
    )

    history = df.copy()
    predictions = []

    for date in future_dates:
        row = history.iloc[-1:].copy()

        # Update date-based features
        row[date_col] = date
        row["day"] = date.day
        row["month"] = date.month
        row["year"] = date.year
        row["day_of_week"] = date.dayofweek
        row["is_weekend"] = 1 if date.dayofweek >= 5 else 0

        # Use rolling AQI stats
        row["aqi_lag_1"] = history["AQI"].iloc[-1]
        row["aqi_lag_3"] = history["AQI"].tail(3).mean()
        row["aqi_lag_7"] = history["AQI"].tail(7).mean()
        row["aqi_roll_3"] = history["AQI"].tail(3).mean()
        row["aqi_roll_7"] = history["AQI"].tail(7).mean()

        X = row.drop(columns=["AQI", date_col])
        X = X.select_dtypes(include=["number"])
        X_scaled = scaler.transform(X)

        pred_aqi = model.predict(X_scaled)[0]

        row["AQI"] = pred_aqi
        history = pd.concat([history, row], ignore_index=True)

        predictions.append({"date": date, "predicted_aqi": pred_aqi})

    return pd.DataFrame(predictions)


if __name__ == "__main__":
    future_df = predict_future_aqi(2026)
    print(future_df.head())
    print(future_df.tail())
    future_df.to_csv("future_aqi_predictions.csv", index=False)