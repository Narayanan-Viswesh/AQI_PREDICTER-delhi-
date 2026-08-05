import pandas as pd

def engineer_features(df, date_col, target_col="AQI"):
    df = df.copy()

    # Time features
    df["day"] = df[date_col].dt.day
    df["month"] = df[date_col].dt.month
    df["year"] = df[date_col].dt.year
    df["day_of_week"] = df[date_col].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    # Lag features
    df["aqi_lag_1"] = df[target_col].shift(1)
    df["aqi_lag_3"] = df[target_col].shift(3)
    df["aqi_lag_7"] = df[target_col].shift(7)

    # Rolling averages
    df["aqi_roll_3"] = df[target_col].rolling(3).mean()
    df["aqi_roll_7"] = df[target_col].rolling(7).mean()

    df = df.dropna()
    return df

if __name__ == "__main__":
    from preprocessing import load_and_preprocess
    df, date_col = load_and_preprocess("data/delhi_aqi_weather_merged.csv")
    df = engineer_features(df, date_col)
    print(df.head())
