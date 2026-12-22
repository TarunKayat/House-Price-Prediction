"""Data cleaning, training and prediction for the Bengaluru house price model.

Run `python model.py` to train the model and print its test-set metrics.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

DATA_PATH = Path(__file__).resolve().parent / "Bengaluru_House_Data.csv"

OTHER = "other"
FEATURES = ["location", "total_sqft", "bath", "bhk"]
REQUIRED_COLUMNS = {"location", "size", "total_sqft", "bath", "price"}

MIN_LISTINGS_PER_LOCATION = 10  # rarer locations are grouped into "other"
MIN_SQFT_PER_BHK = 300  # smaller than this per bedroom is not a realistic home
MAX_EXTRA_BATHROOMS = 2  # more than BHK + 2 bathrooms is treated as a data error
MAX_LOCATIONS = 250  # the tree model supports at most 255 categories

# Square feet in one unit of the area units found in the dataset.
UNIT_TO_SQFT = {
    "sq. meter": 10.7639,
    "sq. yards": 9.0,
    "acres": 43560.0,
    "cents": 435.6,
    "guntha": 1089.0,
    "perch": 272.25,
    "grounds": 2400.0,
}


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def parse_sqft(value) -> float | None:
    """Convert an area value to square feet.

    Handles plain numbers ("1200"), ranges ("1133 - 1384" -> average) and the
    other units in the dataset ("34.46Sq. Meter"). Returns None if the value
    cannot be understood or is not positive.
    """
    if _is_missing(value):
        return None
    text = str(value).strip().lower()
    if not text:
        return None

    if "-" in text:
        parts = text.split("-")
        if len(parts) != 2:
            return None
        low, high = parse_sqft(parts[0]), parse_sqft(parts[1])
        return (low + high) / 2 if low is not None and high is not None else None

    try:
        number = float(text)
        return number if number > 0 and math.isfinite(number) else None
    except ValueError:
        pass

    for unit, factor in UNIT_TO_SQFT.items():
        if text.endswith(unit):
            try:
                number = float(text[: -len(unit)])
            except ValueError:
                return None
            return number * factor if number > 0 and math.isfinite(number) else None
    return None


def parse_bhk(value) -> int | None:
    """Read the number of bedrooms from values like "2 BHK", "4 Bedroom" or "1 RK"."""
    if _is_missing(value):
        return None
    match = re.match(r"\s*(\d+)", str(value))
    return int(match.group(1)) if match else None


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def clean_data(raw: pd.DataFrame, min_listings: int = MIN_LISTINGS_PER_LOCATION) -> pd.DataFrame:
    """Return a clean frame with the columns location, total_sqft, bath, bhk and price.

    Only the columns the model uses are checked for missing values, so rows
    with an empty "society" or "balcony" are kept.
    """
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")

    location = raw["location"].astype("object").where(raw["location"].notna(), None)
    df = pd.DataFrame(
        {
            "location": location.map(lambda v: str(v).strip() if v is not None else None),
            "total_sqft": raw["total_sqft"].map(parse_sqft),
            "bath": pd.to_numeric(raw["bath"], errors="coerce"),
            "bhk": raw["size"].map(parse_bhk),
            "price": pd.to_numeric(raw["price"], errors="coerce"),
        }
    )
    df["location"] = df["location"].replace("", None)
    df = df.dropna()
    df = df[(df["bhk"] > 0) & (df["bath"] > 0) & (df["price"] > 0)]

    # Remove listings that cannot be real homes.
    df = df[df["total_sqft"] / df["bhk"] >= MIN_SQFT_PER_BHK]
    df = df[df["bath"] <= df["bhk"] + MAX_EXTRA_BATHROOMS]

    # Group locations with few listings, so the model does not learn from 1-2 rows.
    counts = df["location"].value_counts()
    rare = counts[counts <= min_listings].index
    df.loc[df["location"].isin(rare), "location"] = OTHER

    # Remove price-per-sqft outliers within each location (Tukey's 1.5 x IQR rule).
    price_per_sqft = df["price"] * 100_000 / df["total_sqft"]
    grouped = price_per_sqft.groupby(df["location"])
    q1 = df["location"].map(grouped.quantile(0.25))
    q3 = df["location"].map(grouped.quantile(0.75))
    iqr = q3 - q1
    df = df[(price_per_sqft >= q1 - 1.5 * iqr) & (price_per_sqft <= q3 + 1.5 * iqr)]

    df = df.astype({"bhk": int, "bath": int, "total_sqft": float, "price": float})
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@dataclass
class TrainedModel:
    pipeline: Pipeline
    locations: list[str]
    metrics: dict[str, float] = field(default_factory=dict)


def build_pipeline() -> TransformedTargetRegressor:
    """Gradient-boosted trees on log(price), with location as a category.

    Trees cannot extrapolate to absurd values, and working in log space keeps
    every prediction positive.
    """
    features = ColumnTransformer(
        [
            (
                "location",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
                ),
                ["location"],
            ),
            ("numbers", "passthrough", ["total_sqft", "bath", "bhk"]),
        ]
    )
    regressor = HistGradientBoostingRegressor(
        categorical_features=[0],  # location is the first column after `features`
        learning_rate=0.05,
        max_iter=500,
        early_stopping=False,
        random_state=0,
    )
    return TransformedTargetRegressor(
        regressor=Pipeline([("features", features), ("regression", regressor)]),
        func=np.log,
        inverse_func=np.exp,
    )


def limit_locations(df: pd.DataFrame, max_locations: int = MAX_LOCATIONS) -> pd.DataFrame:
    """Keep the most common locations and group the rest into "other".

    The model supports a limited number of categories, so this keeps training
    working if the dataset grows.
    """
    named = df.loc[df["location"] != OTHER, "location"].value_counts()
    if len(named) <= max_locations:
        return df
    keep = set(named.index[:max_locations])
    df = df.copy()
    df.loc[~df["location"].isin(keep), "location"] = OTHER
    return df


def train(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 10) -> TrainedModel:
    """Evaluate on a held-out test set, then refit on all rows for predictions."""
    if len(df) < 50:
        raise ValueError(f"Not enough clean rows to train a model ({len(df)}).")

    df = limit_locations(df)
    X, y = df[FEATURES], df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    evaluation = build_pipeline().fit(X_train, y_train)
    predicted = evaluation.predict(X_test)
    metrics = {
        "r2": float(r2_score(y_test, predicted)),
        "mae_lakhs": float(mean_absolute_error(y_test, predicted)),
        "mape": float(np.mean(np.abs(predicted - y_test) / y_test)),
        "rows": int(len(df)),
        "test_rows": int(len(X_test)),
    }

    final = build_pipeline().fit(X, y)
    named = sorted(loc for loc in df["location"].unique() if loc != OTHER)
    return TrainedModel(pipeline=final, locations=named + [OTHER], metrics=metrics)


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def validate_inputs(sqft: float, bath: int, bhk: int) -> None:
    if not (isinstance(sqft, (int, float)) and math.isfinite(sqft) and sqft > 0):
        raise ValueError("Area must be a positive number of square feet.")
    if int(bhk) < 1:
        raise ValueError("BHK must be at least 1.")
    if int(bath) < 1:
        raise ValueError("There must be at least 1 bathroom.")


def input_warnings(sqft: float, bath: int, bhk: int) -> list[str]:
    """Inputs that are allowed but unusual, so the estimate is less reliable."""
    warnings = []
    if sqft / bhk < MIN_SQFT_PER_BHK:
        warnings.append(
            f"{sqft:,.0f} sq ft is small for {bhk} BHK (under {MIN_SQFT_PER_BHK} sq ft per bedroom)."
        )
    if bath > bhk + MAX_EXTRA_BATHROOMS:
        warnings.append(f"{bath} bathrooms is unusual for {bhk} BHK.")
    return warnings


def predict_price(model: TrainedModel, location: str, sqft: float, bath: int, bhk: int) -> float:
    """Predicted price in Lakhs. Unknown locations are priced as "other"."""
    validate_inputs(sqft, bath, bhk)
    if location not in model.locations:
        location = OTHER
    row = pd.DataFrame(
        [{"location": location, "total_sqft": float(sqft), "bath": int(bath), "bhk": int(bhk)}]
    )
    return float(model.pipeline.predict(row)[0])


def format_price(lakhs: float) -> str:
    """Format a price in Lakhs as Indian currency, switching to Crore above 100 Lakhs."""
    if lakhs >= 100:
        return f"₹ {lakhs / 100:,.2f} Crore"
    return f"₹ {lakhs:,.2f} Lakh"


if __name__ == "__main__":
    data = clean_data(load_data())
    trained = train(data)
    m = trained.metrics
    print(f"Clean rows:  {m['rows']:,} (test set: {m['test_rows']:,})")
    print(f"Locations:   {len(trained.locations) - 1} named + other")
    print(f"R² score:    {m['r2']:.3f}")
    print(f"Mean error:  {format_price(m['mae_lakhs'])} ({m['mape']:.0%} of the price on average)")
