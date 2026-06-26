"""
PriceWise — single-file Flask web app
End-to-end: generates data -> cleans it -> trains & compares models -> serves
a minimal web UI to view metrics and get confidence-aware price predictions.

Run:
    pip install flask scikit-learn pandas numpy matplotlib --break-system-packages
    python app.py
Then open http://127.0.0.1:5000
"""

import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

# ---------------------------------------------------------------------------
# STEP 1: Generate a synthetic house-price dataset (replace with real CSV
# by pointing load_and_clean() at your own file with the same columns).
# ---------------------------------------------------------------------------
def generate_dataset(n=500, seed=42):
    rng = np.random.default_rng(seed)
    locations = ["Downtown", "Suburb", "Rural", "Uptown"]
    factor = {"Downtown": 1.6, "Uptown": 1.4, "Suburb": 1.0, "Rural": 0.7}

    sqft = rng.normal(1800, 600, n).clip(400, 6000)
    bedrooms = rng.integers(1, 6, n)
    location = rng.choice(locations, n)
    noise = rng.normal(0, 15000, n)

    price = (
        sqft * 120 * np.array([factor[l] for l in location])
        + bedrooms * 8000
        + noise
    )

    df = pd.DataFrame({
        "square_footage": sqft.round(0),
        "bedrooms": bedrooms,
        "location": location,
        "price": price.round(0),
    })

    # inject a few dirty/outlier rows to simulate real-world data issues
    idx = rng.choice(df.index, 8, replace=False)
    df.loc[idx[:4], "price"] *= 0.1
    df.loc[idx[4:], "price"] *= 5
    return df


# ---------------------------------------------------------------------------
# STEP 2: Data-quality flagging (industry step: drop rows with implausible
# price-per-sqft BEFORE training, instead of blindly trusting raw data).
# ---------------------------------------------------------------------------
def clean_data(df):
    df = df.copy()
    df["price_per_sqft"] = df["price"] / df["square_footage"]
    low, high = df["price_per_sqft"].quantile([0.02, 0.98])
    flagged = (df["price_per_sqft"] < low) | (df["price_per_sqft"] > high)
    n_flagged = int(flagged.sum())
    clean = df[~flagged].drop(columns=["price_per_sqft"])
    return clean, n_flagged


def build_pipeline(model):
    preprocess = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["location"])],
        remainder="passthrough",
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


# ---------------------------------------------------------------------------
# STEP 3: Train + compare 3 models once at startup, keep best one in memory.
# ---------------------------------------------------------------------------
def train_all():
    raw_df = generate_dataset()
    df, n_flagged = clean_data(raw_df)

    X = df[["square_footage", "bedrooms", "location"]]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    pipelines = {}
    for name, model in candidates.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results[name] = evaluate(y_test, preds)
        pipelines[name] = pipe

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_pipe = pipelines[best_name]
    best_rmse = results[best_name]["RMSE"]

    chart_b64 = make_chart(results)

    return {
        "df": df,
        "n_flagged": n_flagged,
        "results": results,
        "best_name": best_name,
        "best_pipe": best_pipe,
        "best_rmse": best_rmse,
        "chart_b64": chart_b64,
        "locations": sorted(df["location"].unique().tolist()),
    }


def make_chart(results):
    metrics = ["MAE", "MSE", "RMSE", "R2"]
    models = list(results.keys())
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for ax, m in zip(axes, metrics):
        ax.bar(models, [results[mod][m] for mod in models], color=colors)
        ax.set_title(m, fontsize=10)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# Train once when the app starts
STATE = train_all()


# ---------------------------------------------------------------------------
# STEP 4: Routes — minimal web UI
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        sqft = float(request.form["sqft"])
        bedrooms = int(request.form["bedrooms"])
        location = request.form["location"]

        sample = pd.DataFrame([{
            "square_footage": sqft,
            "bedrooms": bedrooms,
            "location": location,
        }])
        pred = float(STATE["best_pipe"].predict(sample)[0])
        rmse = STATE["best_rmse"]
        prediction = {
            "price": pred,
            "low": pred - rmse,
            "high": pred + rmse,
            "sqft": sqft,
            "bedrooms": bedrooms,
            "location": location,
        }

    return render_template(
        "index.html",
        results=STATE["results"],
        best_name=STATE["best_name"],
        n_flagged=STATE["n_flagged"],
        chart_b64=STATE["chart_b64"],
        locations=STATE["locations"],
        prediction=prediction,
    )


if __name__ == "__main__":
    app.run(debug=True)
