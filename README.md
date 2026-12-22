<div align="center">

# Bengaluru House Price Predictor

Predict the price of a house in Bengaluru from its area, bathrooms and BHK.
A linear regression model trained on 13,000+ real listings, served as a Streamlit web app.

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />

</div>

---

## How it works

```mermaid
flowchart LR
    A[Bengaluru_House_Data.csv] --> B[Clean data]
    B --> C[Features: sqft, bath, BHK]
    C --> D[Train Linear Regression]
    D --> E[Streamlit app]
    E --> F[Predicted price in Lakhs]
```

1. **Load** the Bengaluru house dataset (13,320 listings).
2. **Clean** it: drop missing rows, read BHK from text like `2 BHK` or `4 Bedroom`, and turn area ranges like `1133 - 1384` into their average.
3. **Train** a Linear Regression model on `total_sqft`, `bath` and `bhk`, with an 80/20 train/test split.
4. **Predict** in the web app: enter the details and get an estimated price in Lakhs (₹).

## Features

| | |
|---|---|
| **Web app** | Enter square feet, bathrooms and BHK, then click **Predict Price** |
| **Data cleaning** | Handles missing values, text sizes and area ranges |
| **Notebook** | Step-by-step training, R² score and MSE, actual vs predicted comparison, scatter plot |
| **Real data** | Bengaluru house prices dataset (Kaggle) |

## Quick start

```bash
git clone https://github.com/TarunKayat/House-Price-Prediction.git
cd House-Price-Prediction
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 in your browser.

To see the training and evaluation, open `house.ipynb` in Jupyter or VS Code.

## Project structure

```
House-Price-Prediction/
├── app.py                    # Streamlit app: cleans data, trains model, predicts
├── house.ipynb               # Notebook: training, evaluation and plots
├── Bengaluru_House_Data.csv  # Dataset (13,320 listings)
└── requirements.txt
```

## Next steps

- Add **location** as a feature, since it is in the dataset but not yet used by the model
- Try Decision Tree, Random Forest and XGBoost and compare them with Linear Regression
- Remove price-per-sqft outliers to improve accuracy
- Deploy on Streamlit Community Cloud

---

<div align="center">

Built by **[Tarun Kayat](https://github.com/TarunKayat)**, AI Engineer · [tarunkayat100@gmail.com](mailto:tarunkayat100@gmail.com)

</div>
