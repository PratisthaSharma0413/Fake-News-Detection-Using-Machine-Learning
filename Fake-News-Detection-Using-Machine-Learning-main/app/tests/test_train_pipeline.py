from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def get_model(model_name="lr"):
    """Return a model based on the given name."""
    models = {
        "lr": LogisticRegression(max_iter=1000, random_state=42),
        "lsvc": LinearSVC(max_iter=1000, random_state=42),
        "svm": None,  # SVM with rbf kernel
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "xgb": XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    }
    return models.get(model_name, models["lr"])