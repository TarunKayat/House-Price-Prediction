<div align="center">

# Bengaluru House Price Predictor

Estimate the price of a house in Bengaluru from its **location, area, bathrooms and BHK**.
Gradient-boosted trees trained on 11,600+ cleaned real listings, served as a Streamlit web app.

<img src="https://github.com/TarunKayat/House-Price-Prediction/actions/workflows/tests.yml/badge.svg" />
<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />

</div>

---

## How it works

```mermaid
flowchart LR
    A[Bengaluru_House_Data.csv<br/>13,320 listings] --> B[Clean and filter]
    B --> C[Features: location, sqft, bath, BHK]
    C --> D[Gradient boosting on log price]
    D --> E[Streamlit app]
    E --> F[Price in Lakh / Crore<br/>with a likely range]
```

1. **Clean:** read BHK from text like `2 BHK` or `4 Bedroom`; turn area ranges (`1133 - 1384`) into their average; convert other units (square metres, yards, acres, cents and so on) to square feet; drop listings that cannot be real homes (under 300 sq ft per bedroom, far more bathrooms than bedrooms) and price-per-sqft outliers within each location. Rows with an empty "society" or "balcony" are kept, because the model does not use those columns.
2. **Group** locations with 10 or fewer listings as "Other", so the model never learns from one or two rows.
3. **Train** gradient-boosted trees on the log of the price, which keeps every prediction positive.
4. **Predict** in the web app. Unusual inputs (such as 400 sq ft for 4 BHK) show a warning, and every estimate comes with a likely range.

## Results

Measured on a held-out 20% test set (2,321 listings):

| Metric | Value |
|---|---|
| R² | **0.73** |
| Average error | **₹19.4 Lakh** (about 20% of the price) |

A 5-fold cross-validation on the same data gives R² 0.69, so expect roughly 0.7. The first version of this project used only area, bathrooms and BHK with linear regression and scored R² 0.42 on its own test split. Adding location, cleaning the data and switching to trees account for the improvement.

Prices in this dataset are asking prices and the data is not recent, so treat estimates as a guide, not a valuation.

## Features

| | |
|---|---|
| **Web app** | Pick a location, enter area, BHK and bathrooms, and get a price with a likely range |
| **224 locations** | Location is a feature, not just area and rooms |
| **Input checks** | Invalid values are rejected with a message; unusual ones show a warning |
| **Robust cleaning** | Handles ranges, other area units, missing values and outliers |
| **Tested** | 35 automated tests for parsing, cleaning and prediction, run on every push |

## Quick start

```bash
git clone https://github.com/TarunKayat/House-Price-Prediction.git
cd House-Price-Prediction
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 in your browser. The model trains in about 4 seconds the first time and is cached after that.

Other commands:

```bash
python model.py                                # train and print test metrics
pip install -r requirements-dev.txt && pytest  # run the tests
```

## Project structure

```
House-Price-Prediction/
├── model.py                  # Cleaning, training and prediction (no web code)
├── app.py                    # Streamlit app
├── tests/test_model.py       # Automated tests
├── house.ipynb               # Original exploration notebook (simple linear regression baseline)
├── Bengaluru_House_Data.csv  # Dataset (13,320 listings)
└── requirements.txt
```

## Next steps

- Add more features from the dataset, such as `area_type` and `balcony`
- Tune the model with a hyper-parameter search
- Show which inputs pushed the estimate up or down
- Deploy on Streamlit Community Cloud

---

<div align="center">

Built by **[Tarun Kayat](https://github.com/TarunKayat)**, AI Engineer · [tarunkayat100@gmail.com](mailto:tarunkayat100@gmail.com)

</div>
