"""Streamlit web app for the Bengaluru house price model.

Run with: streamlit run app.py
"""
import streamlit as st

from model import (
    DATA_PATH,
    OTHER,
    clean_data,
    format_price,
    input_warnings,
    load_data,
    predict_price,
    train,
)

st.set_page_config(page_title="Bengaluru House Price Predictor", layout="centered")


@st.cache_resource(show_spinner="Training the model (first run only)...")
def get_model():
    return train(clean_data(load_data(DATA_PATH)))


st.title("Bengaluru House Price Predictor")
st.caption("Estimate a home's price from its location, area, bathrooms and BHK.")

try:
    model = get_model()
except FileNotFoundError:
    st.error(f"The dataset `{DATA_PATH.name}` was not found next to app.py.")
    st.stop()
except Exception as error:  # keep the app up and show what went wrong
    st.error(f"Could not train the model: {error}")
    st.stop()

with st.form("house"):
    location = st.selectbox(
        "Location",
        options=model.locations,
        format_func=lambda loc: "Other / not listed" if loc == OTHER else loc,
        help="Locations with 10 or fewer listings are grouped as 'Other'.",
    )
    area_col, bhk_col, bath_col = st.columns(3)
    sqft = area_col.number_input(
        "Area (sq ft)", min_value=300.0, max_value=50_000.0, value=1200.0, step=50.0
    )
    bhk = bhk_col.number_input("BHK", min_value=1, max_value=20, value=2, step=1)
    bath = bath_col.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1)
    submitted = st.form_submit_button("Predict price", type="primary", width="stretch")

if submitted:
    for warning in input_warnings(sqft, bath, bhk):
        st.warning(f"{warning} The estimate may be less accurate.")
    try:
        price = predict_price(model, location, sqft, bath, bhk)
    except ValueError as error:
        st.error(str(error))
    else:
        typical_error = model.metrics["mape"]
        low, high = price * (1 - typical_error), price * (1 + typical_error)
        st.metric("Estimated price", format_price(price))
        st.caption(
            f"Likely range: {format_price(low)} to {format_price(high)} "
            f"(the model is off by about {typical_error:.0%} on average)."
        )

with st.expander("About the model"):
    m = model.metrics
    st.markdown(
        f"""
- **Model:** gradient-boosted trees on log(price), with location as a category
- **Data:** {m['rows']:,} cleaned listings from the Bengaluru house prices dataset
- **Test set:** R² {m['r2']:.2f}, average error {format_price(m['mae_lakhs'])} ({m['mape']:.0%})
- Prices are in Lakhs (1 Lakh = ₹100,000; 1 Crore = 100 Lakh).
"""
    )
