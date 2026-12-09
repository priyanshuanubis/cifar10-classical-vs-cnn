"""Traditional ML models (Logistic Regression, LightGBM, RBF SVM) and timing helpers."""

import time
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.config import SEED


def build_traditional_models():
    """Return 3 traditional ML models spanning low, medium/high, and kernel complexity."""
    return {
        "LogisticRegression": LogisticRegression(
            C=0.1,
            max_iter=500,
            solver="lbfgs",
            n_jobs=-1,
            random_state=SEED,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.08,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        ),
        "SVM_RBF": SVC(
            C=5.0,
            kernel="rbf",
            gamma="scale",
            cache_size=1000,
            random_state=SEED,
        ),
    }


def train_and_time_sklearn(model, X_train, y_train, X_test):
    """Fit a scikit-learn/LightGBM model and measure train and inference latency."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    infer_time = time.perf_counter() - t1

    return y_pred, train_time, infer_time
