import numpy as np
import pandas as pd

DATA = "data"
FEATURES = ["pickup", "delivery", "lane", "equipment", "distance", "log_distance",
            "weight", "weight_missing", "pickup_lat", "pickup_lon",
            "delivery_lat", "delivery_lon", "market_index", "dow","days"]
CAT_FEATURES = ["pickup", "delivery", "lane", "equipment"]
# Note: quote_signal is deliberately NOT in FEATURES


def load():
    train = pd.read_csv(f"{DATA}/train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(f"{DATA}/validation.csv", parse_dates=["date"])
    return train, valid


def haversine(lat1, lon1, lat2, lon2):
    """Straight-line distance in miles between two map points."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def clean(df, daily_mi, weight_median):
    df = df.copy()

    # Weight: negative -> positive, missing -> typical value (+ a flag)
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce").abs()
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].fillna(weight_median)

    # Market index: missing -> that day's average
    df["market_index"] = df["market_index"].fillna(df["date"].map(daily_mi))

    # Extra features
    df["log_distance"] = np.log(df["distance"])
    df["dow"] = df["date"].dt.dayofweek
    df["lane"] = df["pickup"] + " -> " + df["delivery"]
    df["days"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days
    return df


def drop_bad_labels(train):
    """Remove training rows whose price is wildly off from the same lane's usual price."""
    rpm = train["posted_rate"] / train["distance"]
    keys = [train["pickup"], train["delivery"]]
    lane_median = rpm.groupby(keys).transform("median")
    lane_count = rpm.groupby(keys).transform("size")
    ratio = rpm / lane_median
    bad = (lane_count >= 5) & ((ratio < 0.55) | (ratio > 1.8))
    print(f"Dropping {bad.sum()} rows with suspicious prices")
    return train[~bad]


def make_model():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=1500, learning_rate=0.05, depth=6,
                             loss_function="RMSE", random_seed=42,
                             verbose=0, allow_writing_files=False)

def to_lgb(X, ref=None):
    """LightGBM needs text columns as 'category' type, with the same categories as training."""
    X = X.copy()
    for c in CAT_FEATURES:
        cats = ref[c].cat.categories if ref is not None else None
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


def make_lgbm():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=63,
                             objective="huber", alpha=0.1, random_state=42, verbose=-1)