import numpy as np
import pandas as pd
from pipeline import load, clean, drop_bad_labels, to_lgb, make_lgbm, FEATURES

train_raw, valid_raw = load()
daily_mi = pd.concat([train_raw, valid_raw]).groupby("date")["market_index"].mean()
weight_median = train_raw["weight"].abs().median()

train = drop_bad_labels(clean(train_raw, daily_mi, weight_median))
valid = clean(valid_raw, daily_mi, weight_median)

# Final model: LightGBM trained on ALL of Jan-Oct
X_train = to_lgb(train[FEATURES])
model = make_lgbm()
model.fit(X_train, np.log(train["posted_rate"]))

# ---- 1. Validation predictions ----
X_valid = to_lgb(valid[FEATURES], ref=X_train)
valid["predicted_rate"] = np.exp(model.predict(X_valid)).round(2)

template = pd.read_csv("data/validation_predictions_template.csv")
template["predicted_rate"] = template["load_id"].map(valid.set_index("load_id")["predicted_rate"])
assert template["predicted_rate"].notna().all(), "some load_ids have no prediction"
template.to_csv("validation_predictions.csv", index=False)
print("Saved validation_predictions.csv")
print(template["predicted_rate"].describe().round(2))

# ---- 2. December chart inputs ----
dec = pd.read_csv("data/december_chart_inputs.csv", parse_dates=["date"])
coords = pd.concat([
    train_raw[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    train_raw[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
]).drop_duplicates("city").set_index("city")

X = dec.copy()
X["pickup_lat"] = X["pickup"].map(coords["lat"])
X["pickup_lon"] = X["pickup"].map(coords["lon"])
X["delivery_lat"] = X["delivery"].map(coords["lat"])
X["delivery_lon"] = X["delivery"].map(coords["lon"])
X["market_index"] = np.nan                    # clean() fills it from daily averages
X = clean(X, daily_mi, weight_median)

dec["predicted_rate"] = np.exp(model.predict(to_lgb(X[FEATURES], ref=X_train))).round(2)
dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
dec.to_csv("data/december_chart_inputs.csv", index=False)   # keeps the original 7 columns
print(dec[["date", "predicted_rate"]].to_string(index=False))