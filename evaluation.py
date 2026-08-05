import matplotlib.pyplot as plt
import joblib

from preprocessing import load_and_preprocess
from feature_engineering import engineer_features

def evaluate():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")

    df, date_col = load_and_preprocess("data/delhi_aqi_weather_merged.csv")
    df = engineer_features(df, date_col)

    # IMPORTANT: same feature selection as training
    X = df.drop(columns=["AQI", date_col])
    X = X.select_dtypes(include=["number"])
    y = df["AQI"]

    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)

    plt.figure(figsize=(12, 5))
    plt.plot(y.values, label="Actual AQI", alpha=0.8)
    plt.plot(preds, label="Predicted AQI", alpha=0.8)
    plt.legend()
    plt.title("Actual vs Predicted AQI")
    plt.xlabel("Samples (Time Order)")
    plt.ylabel("AQI")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate()
