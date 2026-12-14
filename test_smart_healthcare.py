import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import shap
from streamlit.testing.v1 import AppTest

from risk import override_d, override_h, override_s, positive_class, risk_level, shap_base

ROOT = Path(__file__).parent
DATA = ("diabetes.csv", "heart__1_.csv", "healthcare-dataset-stroke-data.csv")


@pytest.fixture(scope="session", autouse=True)
def trained():
    """Models are not committed, so train once if they are missing."""
    if not (ROOT / "stroke_comparison.pkl").exists():
        if not all((ROOT / f).exists() for f in DATA):
            pytest.skip("datasets missing: run python download_data.py")
        subprocess.run([sys.executable, "model_trainer.py"], cwd=ROOT, check=True)


@pytest.mark.parametrize("model,features", [
    ("diabetes_model_v2", "diabetes_features"),
    ("heart_model_v2", "heart_features"),
    ("stroke_model_v2", "stroke_features"),
])
def test_probabilities_in_range(model, features):
    clf = joblib.load(ROOT / f"{model}.pkl")
    n = len(joblib.load(ROOT / f"{features}.pkl"))
    proba = clf.predict_proba([[-3.0] * n, [0.0] * n, [3.0] * n])
    assert ((proba >= 0) & (proba <= 1)).all()


def test_clinical_high_risk_is_reported_positive():
    for pred, prob in (override_d(200, 35, 50, 0.3, 0.1),
                       override_h(170, 320, 3, 1, 0.1),
                       override_s(75, 200, 1, 1, 0.1)):
        assert pred == 1
        assert risk_level(prob, 0.38) == 2


def test_risk_bands():
    assert [risk_level(p, 0.30) for p in (0.29, 0.30, 0.64, 0.65)] == [0, 1, 1, 2]


@pytest.mark.parametrize("page,key", [
    ("Diabetes", "d_pred"), ("Heart", "h_pred"), ("Stroke", "s_pred"),
])
def test_app_predicts(page, key, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=300).run()
    nav = at.sidebar.selectbox[0]
    nav.set_value(next(o for o in nav.options if page in o)).run()
    at.button(key=key).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Detected" in m.value or "Stroke Risk" in m.value for m in [*at.error, *at.success])


@pytest.mark.parametrize("name", ["diabetes", "heart", "stroke"])
def test_shap_gives_one_value_per_feature(name):
    model = joblib.load(ROOT / f"{name}_model_v2.pkl")
    features = joblib.load(ROOT / f"{name}_features.pkl")
    base = shap_base(model)
    values = positive_class(shap.TreeExplainer(base).shap_values(np.zeros((1, len(features)))))
    assert values.shape == (1, len(features))
    assert set(joblib.load(ROOT / f"{name}_metrics.pkl")["shap_importance"]) == set(features)
