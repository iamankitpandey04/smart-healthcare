# Smart Healthcare: Multi-Disease Risk Prediction

A Streamlit app that estimates the risk of **diabetes, heart disease and stroke** from basic health
parameters, explains each prediction with SHAP, and exports a PDF report.
B.Tech final-year project, built by a team of two.

> **Medical disclaimer:** this is a student project for learning. It is not a medical device, it has
> not been clinically validated, and it must not be used to make any health decision.

## Results (held-out 20% test split)

| Disease | Model | ROC-AUC | CV ROC-AUC (5-fold) | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Diabetes | Soft-voting ensemble (RF + XGBoost + GB) | 0.83 | 0.82 | 0.81 | 0.72 | 77.9% |
| Heart disease | Random Forest | 0.85 | 0.90 | 0.91 | 0.82 | 78.7% |
| Stroke | Random Forest | 0.78 | 0.79 | 0.60 | 0.22 | 79.7% |

- SMOTE is applied to training data only, and inside each fold during cross-validation.
- Decision thresholds are 0.38 (diabetes, heart) and 0.30 (stroke), favouring recall.
- Risk bands: Low below the threshold, Medium up to 65%, High from 65%.
- The app then applies hand-written rules for abnormal or borderline readings ([risk.py](risk.py)). They can
  raise the probability and turn a negative model result positive (for diabetes, BMI 25–30 alone does this).
  The table above scores the models alone, without those rules.

## Run it

Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python download_data.py         # fetches the datasets; prints what to download by hand
python model_trainer.py         # trains and saves the models (about 2 minutes)
streamlit run streamlit_app.py
```

Tests: `pytest`

## Data

| Dataset | Source |
|---|---|
| Pima Indians Diabetes | [uciml/pima-indians-diabetes-database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) |
| Heart Disease (1,025 rows, 302 after removing duplicates) | [johnsmith88/heart-disease-dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) |
| Stroke Prediction | [fedesoriano/stroke-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) |

The datasets are not included in this repository; check each page for its terms. Kaggle currently asks for a
sign-in for the diabetes file, so download that one from its page and save it as `diabetes.csv`.

## Limitations

- **The stroke dataset's origin is unverified.** Journals have retracted papers that relied on it
  because its provenance and validity could not be confirmed
  ([Retraction Watch, July 2026](https://retractionwatch.com/2026/07/29/kaggle-removes-problematic-stroke-dataset-for-copyright-infringement/)).
  Treat the stroke model as a demonstration of handling a rare class, not as evidence about stroke.
- All three datasets are small, and the heart test split has only about 60 patients.
- Thresholds were set by hand, without a separate validation split.
- Missing values are filled with the median of the full dataset, before the train/test split.
