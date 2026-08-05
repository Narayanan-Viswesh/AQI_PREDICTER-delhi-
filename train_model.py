import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


from preprocessing import load_and_preprocess
from feature_engineering import engineer_features

def train():
    df, date_col = load_and_preprocess("data/delhi_aqi_weather_merged.csv")

    target_col = "AQI"
    df = engineer_features(df, date_col, target_col)

    # Drop non-numeric columns (e.g., AQI_Bucket)
    X = df.drop(columns=[target_col, date_col])
    X = X.select_dtypes(include=["number"])

    y = df[target_col]

    # Time-based split
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)

    print("MAE:", mean_absolute_error(y_test, preds))
    print("RMSE:", root_mean_squared_error(y_test, preds))
    print("R2:", r2_score(y_test, preds))

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")

    print("✅ Model saved successfully")

if __name__ == "__main__":
    train()
