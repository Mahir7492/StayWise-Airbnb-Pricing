"""Deterministic cleaning and train-fitted preprocessing."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_FEATURES = [
    "neighbourhood_group", "neighbourhood", "room_type", "latitude",
    "longitude", "minimum_nights", "number_of_reviews", "last_review",
    "reviews_per_month", "calculated_host_listings_count", "availability_365",
]
CATEGORICAL = RAW_FEATURES[:3]
NUMERIC = [
    "latitude", "longitude", "minimum_nights_log", "review_count_log",
    "reviews_per_month", "host_listing_count_log", "availability_ratio",
    "has_reviews", "days_since_review", "distance_to_times_square_km",
]
REFERENCE_DATE = pd.Timestamp("2019-07-08")


def clean_rows(df):
    """Remove invalid target rows and duplicate listing IDs, not tail prices."""
    required = set(RAW_FEATURES + ["id", "price"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    initial = len(df)
    duplicates = int(df.duplicated("id").sum())
    df = df.drop_duplicates("id").copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    invalid = int((~np.isfinite(df["price"]) | (df["price"] <= 0)).sum())
    df = df.loc[np.isfinite(df["price"]) & (df["price"] > 0)].reset_index(drop=True)
    audit = {"raw_rows": initial, "duplicate_ids_removed": duplicates,
             "nonpositive_or_invalid_prices_removed": invalid, "clean_rows": len(df)}
    return df, audit


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Converts raw inputs into validated numeric and categorical features."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        out = pd.DataFrame(index=X.index)
        for col in CATEGORICAL:
            out[col] = X[col].astype("object").where(X[col].notna(), np.nan)
        def num(col, low=None, high=None):
            n = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if low is not None:
                n = n.where(n >= low)
            if high is not None:
                n = n.where(n <= high)
            return n
        out["latitude"] = num("latitude", -90, 90)
        out["longitude"] = num("longitude", -180, 180)
        # log1p compresses heavy-tailed counts without discarding rows.
        out["minimum_nights_log"] = np.log1p(num("minimum_nights", 1))
        count = num("number_of_reviews", 0)
        out["review_count_log"] = np.log1p(count)
        out["has_reviews"] = (count > 0).astype(float)
        rpm = num("reviews_per_month", 0)
        out["reviews_per_month"] = rpm.mask(rpm.isna() & (count == 0), 0)
        out["host_listing_count_log"] = np.log1p(num("calculated_host_listings_count", 1))
        out["availability_ratio"] = num("availability_365", 0, 365) / 365
        last = pd.to_datetime(X["last_review"], errors="coerce")
        days = (REFERENCE_DATE - last).dt.days
        out["days_since_review"] = days.where(days >= 0)
        # Great-circle distance to Times Square (fixed reference, no target information).
        lat, lon = np.radians(out["latitude"]), np.radians(out["longitude"])
        lat0, lon0 = np.radians([40.7580, -73.9855])
        a = np.sin((lat - lat0) / 2)**2 + np.cos(lat)*np.cos(lat0)*np.sin((lon-lon0)/2)**2
        out["distance_to_times_square_km"] = 6371 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))
        return out


def make_pipeline(model, dense=False):
    columns = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("category", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense,
                                     min_frequency=5)),
        ]), CATEGORICAL),
    ], sparse_threshold=0 if dense else 1.0)
    return Pipeline([("features", FeatureBuilder()), ("preprocess", columns),
                     ("model", model)])
