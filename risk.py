"""Clinical override rules and Low/Medium/High risk bands.

Each override takes the model probability p and returns (prediction 0/1, probability).
"""

from sklearn.ensemble import VotingClassifier

HIGH_RISK = 0.65


def override_d(glucose, bmi, age, dpf, p):
    if glucose >= 180 or (glucose >= 126 and bmi >= 30):
        return 1, max(p, .85)
    if glucose >= 126 or (bmi >= 30 and age >= 45) or dpf >= 0.8:
        return 1, max(p, .70)
    if 100 <= glucose < 126 or 25 <= bmi < 30:
        return 1, max(p, .40)
    return int(p >= .38), p


def override_h(bp, chol, ca, exang, p):
    if bp >= 160 or chol >= 300 or ca >= 2:
        return 1, max(p, .82)
    if bp >= 140 or chol >= 240 or exang == 1 or ca >= 1:
        return 1, max(p, .65)
    return int(p >= .38), p


def override_s(age, gluc, hyp, hd, p):
    if (age >= 70 and hyp == 1) or (hd == 1 and age >= 65):
        return 1, max(p, .78)
    if gluc >= 180 or (age >= 60 and hyp == 1):
        return 1, max(p, .65)
    return int(p >= .30), p


def risk_level(prob, threshold):
    """0 = Low (below the model's decision threshold), 1 = Medium, 2 = High."""
    if prob >= HIGH_RISK:
        return 2
    return 1 if prob >= threshold else 0


def positive_class(shap_values):
    """SHAP values of the positive class as (rows, features), for any shap version."""
    if isinstance(shap_values, list):
        return shap_values[1]
    return shap_values[..., 1] if shap_values.ndim == 3 else shap_values


def shap_base(model):
    """The tree model SHAP explains: a voting ensemble's RF member, otherwise the model itself."""
    return model.estimators_[0] if isinstance(model, VotingClassifier) else model
