# Predictive Maintenance Demo

Predicts machine failure from sensor readings and compares three classical ML models.
Built with Python, Scikit-learn, Pandas and Streamlit.

> Data is **simulated** (5 sensor features, ~11% failure rate). To use real data, replace `make_data()` in `train.py` with a CSV of your own (for example NASA C-MAPSS or the AI4I 2020 dataset).

## Run
```
pip install -r requirements.txt
python train.py          # trains Logistic Regression, Random Forest, Gradient Boosting
streamlit run app.py     # interactive dashboard
```

## What it does
- Compares models on accuracy, precision, recall, F1 and ROC-AUC (recall matters most: a missed failure is costly).
- Dashboard: move the sensor sliders to see failure probability and a Low / Medium / High risk alert.
- Shows which sensors drive failures (Random Forest feature importance).

## Next steps
Real plant data, time-series features, threshold tuning for recall, deployment on Docker.
