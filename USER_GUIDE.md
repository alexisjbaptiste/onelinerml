# OneLinerML User Guide

OneLinerML trains a scikit-learn model on a CSV or DataFrame, with preprocessing included, and serves it as a prediction API.

```python
import onelinerml as ml

ml.train("data.csv").serve()
```

## Installation

```bash
pip install onelinerml             # train, predict, save, load
pip install "onelinerml[serve]"    # adds FastAPI + uvicorn for the API server
```

Requires Python 3.8+. Dependencies: pandas, numpy, scikit-learn, joblib.

## 1. Train

```python
model = ml.train("data.csv")
# Trained GradientBoostingRegressor on 'price' | {'mse': 3711004.5241, 'r2': 0.9994}
```

`ml.train(data, target=None, model="auto", test_size=0.2, random_state=42, save_to=None)`

| Argument | Meaning |
|---|---|
| `data` | CSV path or URL (read with `pandas.read_csv`), or a pandas DataFrame |
| `target` | Column to predict. Default: the last column |
| `model` | `"auto"` or any scikit-learn estimator instance |
| `test_size` | Share of rows held out to compute metrics (default 0.2) |
| `random_state` | Seed for the train/test split (default 42) |
| `save_to` | If set, also save the trained model to this path |

### Choose the target

```python
model = ml.train("data.csv", target="price")
```

An unknown column raises `ValueError` listing the available columns.

### Use a DataFrame

```python
import pandas as pd

df = pd.read_csv("data.csv")
model = ml.train(df, target="price", test_size=0.3, random_state=1)
```

### Choose a model

With `model="auto"` (the default), OneLinerML decides between regression and classification from the target:

- Regression (`GradientBoostingRegressor`): a numeric target that is float, or integer with more than 10 distinct values.
- Classification (`GradientBoostingClassifier`): anything else (text labels, integers with 10 or fewer distinct values).

To use another algorithm, pass any scikit-learn estimator instance, with its parameters:

```python
from sklearn.ensemble import RandomForestRegressor

model = ml.train("data.csv", target="price",
                 model=RandomForestRegressor(n_estimators=200))
```

The estimator is cloned before fitting, so the object you pass is left untouched. Any other string than `"auto"` raises `ValueError`.

### Preprocessing

Built automatically from the training columns:

- Numeric columns: missing values filled with the mean, then standardised (`StandardScaler`).
- All other columns: missing values filled with the most frequent value, then one-hot encoded. Categories not seen in training are ignored at prediction time.

The data is split into train and test sets before preprocessing is fitted, so test rows never leak into training.

### Metrics

Computed on the held-out test set and stored in `model.metrics`, rounded to 4 decimals:

- Regression: `{"mse": ..., "r2": ...}`
- Classification: `{"accuracy": ..., "f1": ...}` (weighted F1)

```python
print(model.metrics)
```

## 2. Predict

Pass the feature columns (every column except the target):

```python
model.predict(bedrooms=3, sqft=1500)              # one value
model.predict({"bedrooms": 3, "sqft": 1500})      # one value

model.predict([                                   # numpy array
    {"bedrooms": 3, "sqft": 1500},
    {"bedrooms": 2, "sqft": 900},
])
model.predict(df.drop(columns="price"))           # numpy array
```

A single row (keyword arguments or a dict) returns a plain Python value. A list of dicts or a DataFrame returns an array. Missing feature columns raise `ValueError("Missing columns: [...]")`. Passing both a dict/list/DataFrame and keyword arguments raises `ValueError`.

## 3. Save and load

The estimator, preprocessing, metrics, target and feature columns are saved in one joblib file:

```python
model.save("model.joblib")
model = ml.load("model.joblib")

# or save while training
model = ml.train("data.csv", save_to="model.joblib")
```

`model.save()` and `ml.load()` default to `model.joblib`.

## 4. Serve an API

Serving needs `pip install "onelinerml[serve]"`; without it, `serve()` raises an `ImportError` saying so.

### From Python

```python
model.serve(port=8000)                   # host defaults to 0.0.0.0

ml.serve("data.csv", target="price")     # train, then serve
ml.serve("model.joblib")                 # serve a saved model
ml.serve(model)                          # serve a Model object
```

`ml.serve()` accepts `host`, `port`, and when it trains, the same arguments as `ml.train()` (`target`, `model`, `test_size`, ...). A source ending in `.joblib` is loaded; anything else is trained on.

### From the command line

```bash
onelinerml data.csv                                    # train on the last column, then serve
onelinerml data.csv --target price --port 9000
onelinerml data.csv --target price --save model.joblib --no-serve   # train and save only
onelinerml model.joblib                                # serve a saved model
```

| Option | Meaning |
|---|---|
| `--target COLUMN` | Column to predict (default: last column) |
| `--save PATH` | Also save the trained model to PATH |
| `--no-serve` | Train only, don't start the API |
| `--host` | Default `0.0.0.0` |
| `--port` | Default `8000` |

### With uvicorn

The module `onelinerml.api` exposes an `app` that loads the model at startup from `ONELINERML_MODEL_PATH` (default `model.joblib`):

```bash
ONELINERML_MODEL_PATH=model.joblib uvicorn onelinerml.api:app --host 0.0.0.0 --port 8000
```

To embed the API in your own code, `onelinerml.api.create_app(model)` returns a FastAPI app for a given `Model`.

### Endpoints

`GET /health`

```json
{"status": "ok", "model": "GradientBoostingRegressor"}
```

`POST /predict` with one row:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"data": {"bedrooms": 3, "sqft": 1500}}'
# {"predictions": [152547.7]}
```

or several rows:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"data": [{"bedrooms": 3, "sqft": 1500}, {"bedrooms": 2, "sqft": 900}]}'
# {"predictions": [152547.7, 94612.3]}
```

`predictions` is always a list. A request with missing feature columns returns `422` with `{"detail": "Missing columns: [...]"}`.

## 5. Production tips

- Save the model with `--save` or `save_to`, then serve the `.joblib` file rather than retraining on every start.
- Run behind a process manager (Docker, systemd, Kubernetes) and a reverse proxy (NGINX, Caddy) for TLS.
- Keep model files on a persistent volume.

## Upgrading from 0.2

| 0.2 | 0.3 |
|---|---|
| `model="random_forest"` (named models) | `model=RandomForestRegressor()` (estimator objects) |
| `ml.train(..., n_estimators=200)` (`**model_params`) | `model=RandomForestRegressor(n_estimators=200)` |
| `onelinerml-train data.csv --save-to m.joblib` | `onelinerml data.csv --save m.joblib --no-serve` |
| `onelinerml-serve m.joblib` | `onelinerml m.joblib` |
| `GET /` | removed; use `GET /health` |
| FastAPI + uvicorn installed by default | `pip install "onelinerml[serve]"` |
| Single-row predict returns an array | returns a value |
| Target defaults to a column named `"target"` | defaults to the last column |

## License

MIT
