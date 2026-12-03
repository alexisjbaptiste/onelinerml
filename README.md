# OneLinerML

Train and serve a scikit-learn model in one line.

## Quickstart

1. Install:

```bash
pip install "onelinerml[serve]"
```

2. Train on a CSV and start the API (the last column is the target):

```python
import onelinerml as ml

ml.train("data.csv").serve()
```

3. Predict:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"data": {"bedrooms": 3, "sqft": 1500}}'
# {"predictions": [152547.7]}
```

`pip install onelinerml` alone is enough to train and predict in Python; the `[serve]` extra adds FastAPI and uvicorn for the API server.

## Python

```python
import onelinerml as ml
from sklearn.ensemble import RandomForestRegressor

model = ml.train("data.csv", target="price")          # CSV path/URL or DataFrame
model = ml.train("data.csv", model=RandomForestRegressor(n_estimators=200))

model.metrics                                         # {'mse': ..., 'r2': ...}
model.predict(bedrooms=3, sqft=1500)                  # one value
model.predict([{"bedrooms": 3, "sqft": 1500},
               {"bedrooms": 2, "sqft": 900}])         # array

model.save("model.joblib")
model = ml.load("model.joblib")
model.serve(port=8000)

ml.serve("data.csv")        # train, then serve
ml.serve("model.joblib")    # serve a saved model
```

`model="auto"` (default) picks a gradient boosting regressor or classifier from the target. Any scikit-learn estimator instance also works.

## CLI

```bash
onelinerml data.csv                                   # train on the last column, then serve
onelinerml data.csv --target price --save model.joblib --no-serve
onelinerml model.joblib --port 8000                   # serve a saved model
```

Options: `--target`, `--save PATH`, `--no-serve`, `--host` (default `0.0.0.0`), `--port` (default `8000`).

## API

- `GET /health` returns `{"status": "ok", "model": "GradientBoostingRegressor"}`.
- `POST /predict` takes `{"data": {...}}` (one row) or `{"data": [{...}, ...]}` (many rows) and returns `{"predictions": [...]}`. Missing feature columns return 422.

To run the API with uvicorn directly:

```bash
ONELINERML_MODEL_PATH=model.joblib uvicorn onelinerml.api:app --port 8000
```

See [USER_GUIDE.md](USER_GUIDE.md) for details.

## Upgrading from 0.2

- Model names (`"random_forest"`, `"logistic_regression"`, ...) are replaced by estimator objects: `model=RandomForestRegressor()`.
- `**model_params` is removed: pass parameters to the estimator, e.g. `RandomForestRegressor(n_estimators=200)`.
- `onelinerml-train` and `onelinerml-serve` are replaced by one command, `onelinerml`. `--save-to` is now `--save`.
- `GET /` is removed; use `GET /health`.
- FastAPI and uvicorn are now an extra: `pip install "onelinerml[serve]"`.
- Predicting a single row (dict or keyword arguments) returns a value, not an array.
- The target defaults to the last column instead of a column named `"target"`.

## License

MIT
