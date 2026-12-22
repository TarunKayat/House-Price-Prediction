import math

import pandas as pd
import pytest

from model import (
    OTHER,
    clean_data,
    format_price,
    input_warnings,
    load_data,
    parse_bhk,
    parse_sqft,
    predict_price,
    train,
)


# ---------------------------------------------------------------- parsing --
@pytest.mark.parametrize(
    "value, expected",
    [
        ("1200", 1200.0),
        (1200, 1200.0),
        ("1133 - 1384", 1258.5),
        ("34.46Sq. Meter", 34.46 * 10.7639),
        ("100Sq. Yards", 900.0),
        ("1Acres", 43560.0),
        ("0", None),
        ("-5", None),
        ("abc", None),
        ("", None),
        (None, None),
        (float("nan"), None),
        ("1-2-3", None),
    ],
)
def test_parse_sqft(value, expected):
    result = parse_sqft(value)
    if expected is None:
        assert result is None
    else:
        assert math.isclose(result, expected, rel_tol=1e-6)


@pytest.mark.parametrize(
    "value, expected",
    [("2 BHK", 2), ("4 Bedroom", 4), ("1 RK", 1), ("", None), (None, None), (float("nan"), None)],
)
def test_parse_bhk(value, expected):
    assert parse_bhk(value) == expected


# --------------------------------------------------------------- cleaning --
def make_raw(rows):
    return pd.DataFrame(rows, columns=["location", "size", "total_sqft", "bath", "price", "society"])


def test_clean_keeps_rows_with_unused_missing_columns():
    rows = [["Whitefield", "2 BHK", "1200", 2, 60, None] for _ in range(20)]
    cleaned = clean_data(make_raw(rows))
    assert len(cleaned) == 20


def test_clean_removes_unrealistic_and_incomplete_rows():
    good = [["Whitefield", "2 BHK", "1200", 2, 60, "x"] for _ in range(20)]
    bad = [
        ["Whitefield", "3 BHK", "600", 2, 60, "x"],  # 200 sq ft per bedroom
        ["Whitefield", "2 BHK", "1200", 6, 60, "x"],  # too many bathrooms
        ["Whitefield", "2 BHK", "abc", 2, 60, "x"],  # unreadable area
        ["Whitefield", None, "1200", 2, 60, "x"],  # no size
        [None, "2 BHK", "1200", 2, 60, "x"],  # no location
    ]
    cleaned = clean_data(make_raw(good + bad))
    assert len(cleaned) == 20


def test_clean_groups_rare_locations():
    rows = [["Whitefield", "2 BHK", "1200", 2, 60, "x"] for _ in range(20)]
    rows += [["Tiny Village", "2 BHK", "1200", 2, 60, "x"] for _ in range(3)]
    cleaned = clean_data(make_raw(rows))
    assert set(cleaned["location"]) == {"Whitefield", OTHER}


def test_clean_removes_price_outliers():
    rows = [["Whitefield", "2 BHK", "1200", 2, 60 + i % 5, "x"] for i in range(30)]
    rows.append(["Whitefield", "2 BHK", "1200", 2, 6000, "x"])
    cleaned = clean_data(make_raw(rows))
    assert cleaned["price"].max() < 100


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        clean_data(pd.DataFrame({"location": ["a"]}))


# ------------------------------------------------------ model on real data --
@pytest.fixture(scope="module")
def trained():
    return train(clean_data(load_data()))


def test_model_quality(trained):
    assert trained.metrics["r2"] > 0.6
    assert trained.metrics["mape"] < 0.3


def test_predictions_are_positive_and_sensible(trained):
    small = predict_price(trained, "Whitefield", 600, 1, 1)
    large = predict_price(trained, "Whitefield", 3000, 4, 4)
    assert 0 < small < large


def test_location_matters(trained):
    cheap = predict_price(trained, "Electronic City Phase II", 1200, 2, 2)
    expensive = predict_price(trained, "Indira Nagar", 1200, 2, 2)
    assert expensive > cheap


def test_unknown_location_falls_back_to_other(trained):
    assert predict_price(trained, "Nowhere", 1200, 2, 2) == predict_price(trained, OTHER, 1200, 2, 2)


@pytest.mark.parametrize("sqft, bath, bhk", [(0, 2, 2), (-100, 2, 2), (float("nan"), 2, 2), (1200, 0, 2), (1200, 2, 0)])
def test_invalid_inputs_raise(trained, sqft, bath, bhk):
    with pytest.raises(ValueError):
        predict_price(trained, "Whitefield", sqft, bath, bhk)


# ------------------------------------------------------------------ misc --
def test_input_warnings():
    assert input_warnings(1200, 2, 2) == []
    assert len(input_warnings(500, 2, 3)) == 1
    assert len(input_warnings(3000, 8, 3)) == 1


def test_format_price():
    assert format_price(45.5) == "₹ 45.50 Lakh"
    assert format_price(250) == "₹ 2.50 Crore"
