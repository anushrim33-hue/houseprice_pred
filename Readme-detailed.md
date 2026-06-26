# PriceWise: Explainable House Price Prediction System

This project extends two standard ML-lab exercises:
- **Ex.1**: Computing regression metrics (MAE, MSE, RMSE, R²)
- **Ex.2A**: Simple linear regression for house price prediction

...into one industry-style mini product, instead of two disconnected scripts.

## What's different from the original lab exercises

| Lab Exercise | PriceWise Upgrade |
|---|---|
| Single feature regression | Multi-feature regression (sqft, bedrooms, location) |
| Clean given dataset | Data-quality flagging: detects and excludes suspicious price-per-sqft outliers before training |
| One model | 3 models trained and compared: Linear Regression, Decision Tree, Random Forest |
| Metrics printed once | Metrics used to automatically pick the best model (lowest RMSE) |
| Point prediction only | Confidence-aware prediction: price ± RMSE range, like real valuation tools (Zillow's Zestimate, etc.) |
| Script only | Optional Streamlit web app for interactive use |

## Folder structure

```
PriceWise/
├── data/
│   └── house_prices.csv        # synthetic dataset (or replace with real data)
├── src/
│   ├── generate_data.py        # creates the synthetic dataset
│   ├── pricewise.py            # core: data cleaning, training, comparison, prediction
│   └── app.py                  # Streamlit UI
└── outputs/
    └── model_comparison.png    # bar chart comparing MAE/MSE/RMSE/R2 across models
```

## How to run

```bash
cd src
python generate_data.py     # creates data/house_prices.csv
python pricewise.py         # trains models, prints metrics, saves chart, runs demo prediction

# optional interactive app
pip install streamlit
streamlit run app.py
```

## Key talking points for your report / viva

1. **Why flag outliers before training?** Real housing datasets have data-entry errors
   (e.g., a price typo). Training on them silently inflates error metrics and biases the model.
2. **Why compare 3 models with the Ex.1 metrics?** In industry, you never pick a model
   blindly — you justify the choice with MAE/RMSE/R² on a held-out test set.
3. **Why show a confidence range, not just a number?** A single predicted price implies
   false precision. Showing "$439,616 ± $16,845" is more honest and is how production
   valuation tools actually communicate uncertainty to users.
4. **Why a Streamlit app?** Demonstrates the model as a usable tool, not just a script —
   relevant for portfolio/demo purposes.

## Extending further (optional next steps)
- Swap the synthetic dataset for a real one (Kaggle "House Prices" dataset).
- Add SHAP values to explain *why* the model predicted a given price (true "explainability").
- Add a confusion-matrix-based classification task (e.g., predict "overpriced" vs "fairly priced")
  to also exercise Ex.1's confusion matrix / log loss / Jaccard index parts.
