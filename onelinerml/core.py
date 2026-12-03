"""OneLinerML: a CSV in, a prediction API out.

    onelinerml houses.csv            # local API at http://localhost:8000/predict
    onelinerml houses.csv --deploy   # public API on Google Cloud Run
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone, is_regressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def is_regression(y):
    """True for a numeric target with many values, False for labels/classes."""
    arr = np.asarray(y)
    if not np.issubdtype(arr.dtype, np.number):
        return False
    n_values = len(np.unique(arr))
    whole = np.all(arr == np.round(arr))  # 0/1 labels read as 0.0/1.0 still count as classes
    few = n_values <= 10 and n_values < len(arr) / 2
    return not (whole and few)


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
        steps.append(("num", make_pipeline(SimpleImputer(strategy="mean"), StandardScaler()), numeric))
    if other:
        steps.append(("cat", make_pipeline(
            FunctionTransformer(as_text),
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), other))
    return ColumnTransformer(steps)


class Model:
    """A trained model: preprocessing + estimator, the target name and a held-out score."""

    def __init__(self, pipeline, target, columns, score, rows):
        self.pipeline = pipeline
        self.target = target
        self.columns = columns
        self.score = score
        self.rows = rows

    @property
    def score_text(self):
        if is_regressor(self.pipeline[-1]):
            return f"R² {self.score:.2f}"
        return f"accuracy {self.score:.0%}"

    def predict(self, data=None, **features):
        """model.predict(bedrooms=3, sqft=1500) or a dict -> one value; a list of dicts -> a list."""
        if features:
            if data is not None:
                raise ValueError("pass either a dict/list or keyword features, not both")
            data = features
        single = isinstance(data, dict)
        rows = [data] if single else data
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            raise ValueError("send one row as a JSON object, or a list of objects")
        missing = [c for c in self.columns if not all(c in r for r in rows)]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        preds = np.asarray(self.pipeline.predict(pd.DataFrame(rows)[self.columns])).tolist()
        return preds[0] if single else preds

    def __repr__(self):
        return f"Model(predicting '{self.target}', {self.score_text}, {self.rows} rows)"


def train(data, target=None, model="auto", random_state=42):
    """Train on a CSV path/URL or DataFrame. target defaults to the last column.

    model: "auto" (gradient boosting) or any scikit-learn estimator.
    The score is measured on 20% held-out rows; the returned model is then refit on all rows.
    """
    df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)
    target = df.columns[-1] if target is None else target
    if target not in df.columns:
        raise ValueError(f"Column '{target}' not found. Columns: {list(df.columns)}")
    df = df.dropna(subset=[target])
    if len(df) < 5:
        raise ValueError(f"Need at least 5 rows with a value in '{target}' (found {len(df)}).")
    X, y = df.drop(columns=[target]), df[target]

    if isinstance(model, str):
        if model != "auto":
            raise ValueError("model must be 'auto' or a scikit-learn estimator")
        auto = GradientBoostingRegressor if is_regression(y) else GradientBoostingClassifier
        model = auto(random_state=random_state)
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", clone(model))])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=random_state)
    score = float(clone(pipe).fit(X_tr, y_tr).score(X_te, y_te))  # R² or accuracy
    pipe.fit(X, y)  # serve the model trained on every row
    return Model(pipe, target, X.columns.tolist(), score, len(df))


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------

def create_app(model):
    """FastAPI app: POST /predict (one row -> prediction, list -> predictions), GET /health."""
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI(title=f"OneLinerML: predict {model.target}")

    @app.post("/predict")
    async def predict(request: Request):
        try:
            data = json.loads(await request.body())  # any Content-Type, so plain `curl -d` works
        except ValueError:
            raise HTTPException(422, 'Body must be JSON, e.g. {"bedrooms": 3}')
        try:
            pred = model.predict(data)
        except (ValueError, TypeError) as e:
            raise HTTPException(422, str(e))
        return {"predictions": pred} if isinstance(data, list) else {"prediction": pred}

    @app.get("/health")
    async def health():
        return {"status": "ok", "predicts": model.target, "columns": model.columns}

    return app


def _run(model, port, announce=True):
    import uvicorn

    if announce:
        print(f"API ready: http://localhost:{port}/predict", flush=True)
    uvicorn.run(create_app(model), host="0.0.0.0", port=port, log_level="warning")


def _announce(model):
    print(f"Trained on {model.rows} rows → predicting \"{model.target}\" ({model.score_text})",
          flush=True)


def serve(source, target=None, port=8000):
    """Train on a CSV/DataFrame (or use a Model) and serve it at http://localhost:port/predict."""
    if isinstance(source, Model):
        model = source
    else:
        model = train(source, target)
        _announce(model)
    _run(model, port)


# ---------------------------------------------------------------------------
# Deploy to Google Cloud Run
# ---------------------------------------------------------------------------

DOCKERFILE = """FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas numpy scikit-learn joblib fastapi uvicorn
COPY onelinerml /app/onelinerml
COPY data.csv /app/data.csv
ENV PYTHONPATH=/app
RUN python -m onelinerml data.csv --target {target} --save model.joblib --no-serve
CMD exec python -m onelinerml model.joblib --port $PORT --quiet
"""


def _gcloud(*args):
    return subprocess.run(["gcloud", *args], capture_output=True, text=True)


def deploy(csv, target=None, region="europe-west1", project=None, service=None):
    """Deploy a public prediction API for a CSV to Google Cloud Run. Returns the /predict URL."""
    if not shutil.which("gcloud"):
        sys.exit("--deploy needs the Google Cloud CLI:\n"
                 "  1. install it: https://cloud.google.com/sdk/docs/install\n"
                 "  2. gcloud auth login\n"
                 "  3. gcloud config set project YOUR_PROJECT_ID")
    project = project or _gcloud("config", "get-value", "project").stdout.strip()
    if not project or project == "(unset)":
        sys.exit("No Google Cloud project set. Run: gcloud config set project YOUR_PROJECT_ID "
                 "(or pass --project)")
    if not _gcloud("auth", "print-access-token").stdout.strip():
        sys.exit("Not logged in to Google Cloud. Run: gcloud auth login")

    df = pd.read_csv(csv)
    model = train(df, target)  # fail fast here, not after a 3-minute cloud build
    _announce(model)

    name = service or "onelinerml-" + Path(str(csv)).stem
    name = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not name[:1].isalpha():
        name = "onelinerml-" + name
    name = name[:49].rstrip("-")
    with tempfile.TemporaryDirectory() as build:
        shutil.copytree(Path(__file__).parent, Path(build) / "onelinerml",
                        ignore=shutil.ignore_patterns("__pycache__"))
        df.to_csv(Path(build) / "data.csv", index=False)
        (Path(build) / "Dockerfile").write_text(DOCKERFILE.format(target=shlex.quote(model.target)))
        enabled = _gcloud("services", "enable", "run.googleapis.com", "cloudbuild.googleapis.com",
                          "artifactregistry.googleapis.com", "--project", project)
        if enabled.returncode != 0:
            sys.exit(f"Could not turn on Cloud Run on project '{project}'. Check that billing is "
                     f"enabled for it.\n{enabled.stderr.strip()}")
        print(f"Deploying '{name}' to Cloud Run ({project}, {region}), 2–4 minutes…", flush=True)
        result = subprocess.run([
            "gcloud", "run", "deploy", name, "--source", build, "--project", project,
            "--region", region, "--allow-unauthenticated", "--min-instances", "0",
            "--memory", "1Gi", "--quiet",
        ])
    if result.returncode != 0:
        sys.exit("Deploy failed (see the gcloud output above).")
    url = _gcloud("run", "services", "describe", name, "--project", project, "--region", region,
                  "--format", "value(status.url)").stdout.strip()
    print(f"Deployed: {url}/predict")
    return f"{url}/predict"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    try:
        _main(argv)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"Error: {e}")


def _main(argv=None):
    p = argparse.ArgumentParser(
        prog="onelinerml",
        description="A CSV in, a prediction API out. The last column is what gets predicted.")
    p.add_argument("csv", help="CSV file (or URL) to train on")
    p.add_argument("--target", help="column to predict (default: the last column)")
    p.add_argument("--deploy", action="store_true", help="deploy a public API to Google Cloud Run")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--region", default="europe-west1", help="Cloud Run region (with --deploy)")
    p.add_argument("--project", help="Google Cloud project (with --deploy; default: gcloud's)")
    # internal: used inside the deployed container
    p.add_argument("--save", help=argparse.SUPPRESS)
    p.add_argument("--no-serve", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)

    if a.deploy:
        deploy(a.csv, a.target, region=a.region, project=a.project)
        return
    if a.csv.endswith(".joblib"):
        model = joblib.load(a.csv)
    else:
        model = train(a.csv, a.target)
        _announce(model)
    if a.save:
        joblib.dump(model, a.save)
    if not a.no_serve:
        _run(model, a.port, announce=not a.quiet)
