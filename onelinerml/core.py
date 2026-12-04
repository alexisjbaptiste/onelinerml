"""OneLinerML: train and serve a scikit-learn model in one line."""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone, is_regressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def is_regression(y):
    """True for a numeric target with many values, False for labels/classes."""
    arr = np.asarray(y)
    if not np.issubdtype(arr.dtype, np.number):
        return False
    return np.issubdtype(arr.dtype, np.floating) or len(np.unique(arr)) > 10


def as_text(X):
    """Non-numeric columns as text, with any kind of missing value (None, NaN) as NaN."""
    X = pd.DataFrame(X)
    return X.astype(str).where(X.notna(), np.nan)


def build_preprocessor(X):
    """Impute + scale numeric columns, impute + one-hot encode everything else."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    other = [c for c in X.columns if c not in numeric]
    steps = []
    if numeric:
        steps.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler()),
        ]), numeric))
    if other:
        steps.append(("cat", Pipeline([
            ("text", FunctionTransformer(as_text)),
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), other))
    return ColumnTransformer(steps)


def pick_model(model, y, random_state=None):
    """'auto' → gradient boosting (regressor or classifier); else any sklearn estimator."""
    if isinstance(model, str):
        if model != "auto":
            raise ValueError(
                f"model must be 'auto' or a scikit-learn estimator, e.g. "
                f"model=RandomForestRegressor(), got '{model}'")
        auto = GradientBoostingRegressor if is_regression(y) else GradientBoostingClassifier
        return auto(random_state=random_state)
    if not hasattr(model, "fit"):
        raise ValueError("model must be 'auto' or a scikit-learn estimator")
    return clone(model)


def evaluate(estimator, X_test, y_test):
    pred = estimator.predict(X_test)
    if is_regressor(estimator):
        return {"mse": round(float(mean_squared_error(y_test, pred)), 4),
                "r2": round(float(r2_score(y_test, pred)), 4)}
    return {"accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4)}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Model:
    """A trained model (preprocessing included), ready to predict, save or serve."""

    def __init__(self, estimator, preprocessor, metrics=None, target_column=None,
                 feature_columns=None):
        self.estimator = estimator
        self.preprocessor = preprocessor
        self.metrics = metrics or {}
        self.target_column = target_column
        self.feature_columns = feature_columns

    def predict(self, data=None, **features):
        """Predict.

        model.predict(bedrooms=3, sqft=1500)      -> one value
        model.predict({"bedrooms": 3, ...})       -> one value
        model.predict([{...}, {...}]) / DataFrame -> array of values
        """
        if features:
            if data is not None:
                raise ValueError("pass either a dict/list/DataFrame or keyword features, not both")
            data = features
        single = isinstance(data, dict)
        if single:
            data = pd.DataFrame([data])
        elif isinstance(data, list):
            data = pd.DataFrame(data)
        elif not isinstance(data, pd.DataFrame):
            raise ValueError("data must be a dict, list of dicts, or DataFrame")

        if self.feature_columns is not None:
            missing = [c for c in self.feature_columns if c not in data.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")

        pred = self.estimator.predict(self.preprocessor.transform(data))
        return np.asarray(pred).tolist()[0] if single else pred

    def save(self, path="model.joblib"):
        """Save everything (model + preprocessing + metadata) to one file."""
        joblib.dump(vars(self), path)
        return self

    @classmethod
    def load(cls, path="model.joblib"):
        return cls(**joblib.load(path))

    def serve(self, host="0.0.0.0", port=8000):
        """Start the prediction API (needs: pip install onelinerml[serve])."""
        try:
            import uvicorn
            from onelinerml.api import create_app
        except ImportError:
            raise ImportError("Serving needs extra packages: pip install \"onelinerml[serve]\"") from None
        uvicorn.run(create_app(self), host=host, port=port)

    def __repr__(self):
        return f"Model({type(self.estimator).__name__}, metrics={self.metrics})"


load = Model.load


# ---------------------------------------------------------------------------
# One-liners
# ---------------------------------------------------------------------------

def train(data, target=None, model="auto", test_size=0.2, random_state=42, save_to=None):
    """Train a model in one call and return it.

    data:   CSV path/URL or pandas DataFrame.
    target: column to predict. Default: the last column.
    model:  "auto" (default) or any scikit-learn estimator, e.g. RandomForestRegressor(n_estimators=200).
    """
    if isinstance(data, (str, os.PathLike)):
        data = pd.read_csv(data)
    elif not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a file path or pandas DataFrame")

    if target is None:
        target = data.columns[-1]
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' not found. Available: {list(data.columns)}")

    y = data[target]
    X = data.drop(columns=[target])

    # Split before preprocessing so test rows never leak into training
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state)
    preprocessor = build_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)

    estimator = pick_model(model, y, random_state)  # decide 'auto' from the full target
    estimator.fit(X_train_t, y_train)
    metrics = evaluate(estimator, preprocessor.transform(X_test), y_test)
    print(f"Trained {type(estimator).__name__} on '{target}' | {metrics}")

    result = Model(estimator, preprocessor, metrics, target, X.columns.tolist())
    if save_to:
        result.save(save_to)
    return result


def serve(source, target=None, host="0.0.0.0", port=8000, **train_args):
    """Serve predictions from a CSV/DataFrame (trains first), a saved .joblib file, or a Model."""
    if isinstance(source, Model):
        model = source
    elif isinstance(source, (str, os.PathLike)) and str(source).endswith(".joblib"):
        model = load(source)
    else:
        model = train(source, target=target, **train_args)
    model.serve(host=host, port=port)


def main(argv=None):
    """CLI: onelinerml data.csv  |  onelinerml model.joblib"""
    p = argparse.ArgumentParser(
        prog="onelinerml",
        description="Train a model on a CSV and serve it as an API — or serve a saved .joblib model.")
    p.add_argument("source", help="CSV file to train on, or a saved .joblib model to serve")
    p.add_argument("--target", help="column to predict (default: last column)")
    p.add_argument("--save", metavar="PATH", help="also save the trained model to PATH")
    p.add_argument("--no-serve", action="store_true", help="train only, don't start the API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    if not a.no_serve:
        try:
            import fastapi, uvicorn  # noqa: F401
        except ImportError:
            p.error('serving needs: pip install "onelinerml[serve]" (or use --no-serve)')

    if a.source.endswith(".joblib"):
        model = load(a.source)
    else:
        model = train(a.source, target=a.target, save_to=a.save)
        if a.save:
            print(f"Saved to {a.save}")
    if not a.no_serve:
        model.serve(host=a.host, port=a.port)
