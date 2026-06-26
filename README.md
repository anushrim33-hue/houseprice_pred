# PriceWise — House Price Estimator (Flask Web App)

A single Flask app that does everything end-to-end:

1. Generates a synthetic house-price dataset (sqft, bedrooms, location, price)
2. Flags and removes data-quality outliers (suspicious price-per-sqft rows)
3. Trains 3 models — Linear Regression, Decision Tree, Random Forest
4. Evaluates each with MAE, MSE, RMSE, R²
5. Auto-selects the best model (lowest RMSE)
6. Serves a web page where you can:
   - See the model comparison table + chart
   - Enter house details and get a **confidence-aware** price prediction
     (predicted price ± RMSE, not a fake-precise single number)

---

## ▶️ How to run in VS Code

1. **Open the folder** in VS Code: `File → Open Folder...` → select `PriceWise_Complete`
2. **Create a virtual environment** (first time only) — open the integrated terminal
   (`` Ctrl+` ``) and run:
   ```bash
   python -m venv .venv
   ```
3. **Activate it**:
   - Windows: `.venv\Scripts\activate`
   - macOS/Linux: `source .venv/bin/activate`
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the app** — either:
   - Press **F5** (uses the included `.vscode/launch.json` config), or
   - In the terminal: `python app.py`
6. Open your browser at **http://127.0.0.1:5000**

> If VS Code asks you to select a Python interpreter, pick the one inside `.venv`.

---

## 🐳 How to run with Docker (no Python setup needed)

```bash
docker build -t pricewise .
docker run -p 5000:5000 pricewise
```
Then open **http://127.0.0.1:5000**.

This uses gunicorn instead of Flask's dev server, so it's deploy-ready for
Render, Railway, Fly.io, or any Docker host as-is.

---

## 📁 Folder structure

```
PriceWise_Complete/
├── .vscode/
│   ├── launch.json         # F5 to run the app directly in VS Code
│   └── settings.json       # points VS Code at the .venv interpreter
├── templates/
│   └── index.html          # single-page UI
├── app.py                  # everything: data gen, cleaning, training, Flask routes
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 💡 Using your own real dataset

In `app.py`, inside `train_all()`, replace:
```python
raw_df = generate_dataset()
```
with:
```python
raw_df = pd.read_csv("your_file.csv")  # columns: square_footage, bedrooms, location, price
```

---

## 🧠 Key design choices (good for your report/viva)

- **Data quality flagging** — rows with implausible price-per-sqft are dropped
  before training, instead of blindly trusting raw data.
- **Model comparison, not a single model** — Linear Regression, Decision Tree,
  and Random Forest are all trained and compared using MAE/MSE/RMSE/R², and the
  best one (lowest RMSE) is automatically selected.
- **Confidence-aware prediction** — the app shows a price range (±1 RMSE)
  instead of one fake-precise number, similar to real valuation tools like
  Zillow's Zestimate.
- **Model trains once at startup**, not per request, so predictions are instant.
