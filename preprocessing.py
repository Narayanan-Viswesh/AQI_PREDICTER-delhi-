import pandas as pd

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)

    # Detect date column
    date_col = [c for c in df.columns if 'date' in c.lower()][0]
    df[date_col] = pd.to_datetime(df[date_col])

    # Sort by date
    df = df.sort_values(date_col)

    # Set date as index for time interpolation
    df = df.set_index(date_col)

    # Keep only numeric columns for interpolation
    numeric_cols = df.select_dtypes(include=["number"]).columns

    # Time-based interpolation (NOW VALID)
    df[numeric_cols] = df[numeric_cols].interpolate(method="time")

    # Fill remaining NaNs
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Reset index back
    df = df.reset_index()

    return df, date_col


if __name__ == "__main__":
    df, date_col = load_and_preprocess("data/delhi_aqi_weather_merged.csv")
    print(df.head())
    print(df.isna().sum())
