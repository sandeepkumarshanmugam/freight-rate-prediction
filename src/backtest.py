import numpy as np
import pandas as pd
import lightgbm as lgb
from pipeline import load, clean, drop_bad_labels, make_model, FEATURES, CAT_FEATURES


def score(name, month, pred, actual):
    """How wrong were the predictions?"""
    err = (pred - actual).abs()
    return {"model": name,
            "test_month": month,
            "MAE_$": err.mean(),
            "median_error_$": err.median(),
            "median_error_%": (err / actual).median() * 100}


def baseline_predict(fit_df, test_df):
    """No ML: lane's median rate-per-mile x distance (fallback: equipment median)."""
    rpm = fit_df["posted_rate"] / fit_df["distance"]
    lane_rpm = rpm.groupby([fit_df["lane"], fit_df["equipment"]]).median()
    equip_rpm = rpm.groupby(fit_df["equipment"]).median()
    keys = pd.MultiIndex.from_frame(test_df[["lane", "equipment"]])
    rate_per_mile = pd.Series(lane_rpm.reindex(keys).values, index=test_df.index)
    rate_per_mile = rate_per_mile.fillna(test_df["equipment"].map(equip_rpm))
    return rate_per_mile * test_df["distance"]


def to_lgb(X, ref=None):
    """LightGBM needs text columns converted to 'category' type."""
    X = X.copy()
    for c in CAT_FEATURES:
        cats = ref[c].cat.categories if ref is not None else None
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


train, valid = load()
daily_mi = pd.concat([train, valid]).groupby("date")["market_index"].mean()
weight_median = train["weight"].abs().median()
train = clean(train, daily_mi, weight_median)

results = []
for month in [6, 7, 8, 9, 10]:
    print(f"--- Testing on month {month} ---")
    start = pd.Timestamp(2025, month, 1)
    end = start + pd.offsets.MonthBegin(1)
    fit_df = drop_bad_labels(train[train["date"] < start])                  # only the PAST
    test_df = train[(train["date"] >= start) & (train["date"] < end)]       # the "future" month
    actual = test_df["posted_rate"]
    y_fit = np.log(fit_df["posted_rate"])

    # 1) Baseline (no ML)
    results.append(score("Baseline", month, baseline_predict(fit_df, test_df), actual))

    # 2) CatBoost
    cb = make_model()
    cb.fit(fit_df[FEATURES], y_fit, cat_features=CAT_FEATURES)
    results.append(score("CatBoost", month, np.exp(cb.predict(test_df[FEATURES])), actual))

    # 3) LightGBM
    X_fit = to_lgb(fit_df[FEATURES])
    X_test = to_lgb(test_df[FEATURES], ref=X_fit)
    lgbm = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=63,
                             objective="huber", alpha=0.1, random_state=42, verbose=-1)
    lgbm.fit(X_fit, y_fit)
    results.append(score("LightGBM", month, np.exp(lgbm.predict(X_test)), actual))

res = pd.DataFrame(results)
pd.set_option("display.width", 200)

print("\n=== All results ===")
print(res.round(2).to_string(index=False))

print("\n=== Median error % (rows = model, columns = test month) ===")
print(res.pivot(index="model", columns="test_month", values="median_error_%").round(2))

print("\n=== Average over all months ===")
print(res.groupby("model")[["MAE_$", "median_error_$", "median_error_%"]].mean().round(2))

res.to_csv("report/backtest_results.csv", index=False)
print("\nSaved report/backtest_results.csv")