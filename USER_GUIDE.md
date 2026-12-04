# OneLinerML User Guide

OneLinerML turns a CSV into a prediction API: locally with one command, or on Google Cloud Run with one extra word.

```bash
onelinerml houses.csv            # http://localhost:8000/predict
onelinerml houses.csv --deploy   # public https://….run.app/predict
```

The examples below use [`examples/houses.csv`](examples/houses.csv) (in this repo), 200 rows and the columns `bedrooms`, `sqft`, `area` (text: `downtown`, `suburb`, `rural`) and `price`.

## Install

```bash
pip install onelinerml
```

Requires Python 3.8+. Installs pandas, numpy, scikit-learn, joblib, fastapi and uvicorn. `pip install "onelinerml[serve]"` still works (the extra is kept and empty).

## 1. Train and serve

```bash
onelinerml houses.csv
```

```python
import onelinerml as ml

ml.serve("houses.csv")             # or ml.serve(df) with a pandas DataFrame
ml.serve("houses.csv", target="price", port=9000)
```

Output:

```
Trained on 200 rows → predicting "price" (R² 0.99)
API ready: http://localhost:8000/predict
```

The server listens on `0.0.0.0` and runs until you stop it (Ctrl+C). `ml.serve` also accepts a trained `Model` (from `ml.train`), in which case it serves it without retraining.

### What gets predicted

The target is the last column of the CSV, unless you pass `--target` / `target=`. Rows with an empty target are dropped. An unknown column name stops with an error listing the available columns.

### Which model

By default (`model="auto"`) OneLinerML picks from the target:

- **Regression** (`GradientBoostingRegressor`): a numeric target that is a float, or an integer with more than 10 distinct values. Scored with R².
- **Classification** (`GradientBoostingClassifier`): anything else (text labels, integers with 10 or fewer distinct values). Scored with accuracy.

For example, predicting `area` from the same file is a classification:

```python
ml.train("houses.csv", target="area")
# Model(predicting 'area', accuracy 62%, 200 rows)
```

In Python you can pass any scikit-learn estimator instead:

```python
from sklearn.ensemble import RandomForestRegressor

ml.train("houses.csv", model=RandomForestRegressor(random_state=0))
# Model(predicting 'price', R² 0.97, 200 rows)
```

The estimator is cloned, so the object you pass is not modified. The command line always uses `auto`.

### Preprocessing

Built in, applied the same way at training and prediction time:

- **Numeric columns**: missing values filled with the column mean, then standardised.
- **All other columns**: treated as text, missing values filled with the most frequent value, then one-hot encoded. A category never seen in training is ignored (all zeros) rather than raising an error.

### Score, then refit

The score is measured on 20% of the rows held out (fixed seed, `random_state=42`) using a copy of the pipeline trained on the other 80%. The model you then use or serve is refit on **all** rows. The printed `R² 0.99` (or `accuracy 62%`) is that held-out score.

## 2. Use the API

### POST /predict

The body is the row itself, as JSON. No `Content-Type` header is needed, so plain `curl -d` works.

One row:

```bash
curl -X POST localhost:8000/predict -d '{"bedrooms": 3, "sqft": 1500, "area": "downtown"}'
# {"prediction":408009.43217648537}
```

Several rows (a JSON list):

```bash
curl -X POST localhost:8000/predict \
  -d '[{"bedrooms": 3, "sqft": 1500, "area": "downtown"}, {"bedrooms": 2, "sqft": 900, "area": "rural"}]'
# {"predictions":[408009.43217648537,238827.03673605926]}
```

Every training column (except the target) must be present in every row. Extra keys are ignored.

### Errors (HTTP 422)

| Request | Response |
|---|---|
| A column is missing: `{"bedrooms": 3}` | `{"detail":"Missing columns: ['sqft', 'area']"}` |
| Body is not JSON: `hello` | `{"detail":"Body must be JSON, e.g. {\"bedrooms\": 3}"}` |
| Not an object or a non-empty list of objects: `[]` | `{"detail":"send one row as a JSON object, or a list of objects"}` |

### GET /health

```bash
curl localhost:8000/health
# {"status":"ok","predicts":"price","columns":["bedrooms","sqft","area"]}
```

FastAPI's interactive docs are also available at `/docs`.

## 3. Use the model in Python

```python
import onelinerml as ml

model = ml.train("houses.csv")      # CSV path/URL or DataFrame; target=None, model="auto", random_state=42
model                               # Model(predicting 'price', R² 0.99, 200 rows)
model.score                         # 0.9894860446335854
model.target                        # 'price'
model.columns                       # ['bedrooms', 'sqft', 'area']
model.rows                          # 200

model.predict(bedrooms=3, sqft=1500, area="downtown")     # 408009.43217648537
model.predict({"bedrooms": 3, "sqft": 1500, "area": "downtown"})   # same, from a dict
model.predict([{"bedrooms": 3, "sqft": 1500, "area": "downtown"},
               {"bedrooms": 2, "sqft": 900, "area": "rural"}])
# [408009.43217648537, 238827.03673605926]
```

A dict or keyword arguments return one value; a list of dicts returns a list. A missing column raises `ValueError: Missing columns: [...]`. The underlying scikit-learn pipeline is `model.pipeline`.

## 4. Deploy to Google Cloud Run

```bash
onelinerml houses.csv --deploy
```

```python
url = ml.deploy("houses.csv")       # target=None, region="europe-west1", project=None, service=None
```

Output ends with:

```
Deployed: https://….run.app/predict
```

Then call it exactly like the local API:

```bash
curl -X POST https://….run.app/predict -d '{"bedrooms": 3, "sqft": 1500, "area": "downtown"}'
```

### Before the first deploy

1. Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install
2. `gcloud auth login`
3. `gcloud config set project YOUR_PROJECT_ID` (or pass `--project`)

If `gcloud` is missing, you are not logged in, or no project is set, the command stops and prints which of these to run.

### What it does

1. Trains the model locally first and prints the score, so a bad CSV or target fails in seconds, not after a cloud build.
2. Builds a container from the OneLinerML package source plus your CSV (`python:3.11-slim`, pandas, numpy, scikit-learn, joblib, fastapi, uvicorn). The model is trained inside the container at build time, so it starts serving without retraining.
3. Deploys it with `gcloud run deploy --source` as a Cloud Run service named `onelinerml-<csv name>` (for `houses.csv`: `onelinerml-houses`), with public access (`--allow-unauthenticated`), minimum instances 0 and 1 GiB of memory. This takes 2 to 4 minutes.
4. Prints the service URL with `/predict` (`ml.deploy` also returns it).

Options: `--region` (default `europe-west1`), `--project` (default: gcloud's current project). In Python, `service=` sets a different service name. Deploying the same CSV again updates the same service.

### Cost

With minimum instances at 0, the service scales to zero when nobody calls it, so an idle API costs essentially nothing; you pay Cloud Run's per-request compute while it serves, plus the container image stored in your project. The first request after an idle period is slower (cold start).

### The URL is public

Anyone with the URL can call `/predict`. Do not deploy data you would not want exposed through predictions.

### Delete a deployed service

```bash
gcloud run services delete onelinerml-houses --region europe-west1
```

Use the service name printed during the deploy, and the region you deployed to.

## Command reference

```
onelinerml CSV [--target COLUMN] [--port PORT] [--deploy] [--region REGION] [--project PROJECT]
```

| Option | Default | Meaning |
|---|---|---|
| `CSV` | | CSV file or URL to train on |
| `--target` | last column | Column to predict |
| `--port` | `8000` | Local port |
| `--deploy` | off | Deploy a public API to Cloud Run instead of serving locally |
| `--region` | `europe-west1` | Cloud Run region (with `--deploy`) |
| `--project` | gcloud's | Google Cloud project (with `--deploy`) |

`python -m onelinerml` works the same as `onelinerml`.

## Upgrading from 0.3

- The `/predict` body is the row itself: `{"bedrooms": 3, ...}` instead of `{"data": {...}}`.
- One row returns `{"prediction": x}`; a list of rows returns `{"predictions": [...]}`.
- `GET /health` returns `{"status": "ok", "predicts": ..., "columns": [...]}`.
- FastAPI and uvicorn are default dependencies; the `[serve]` extra is kept, empty.
- Removed: `ml.load`, `Model.save`, `Model.serve`, `save_to`, `test_size`, `--save` / `--no-serve` as user options. `onelinerml model.joblib` is no longer documented.
- `model.metrics` is replaced by `model.score` (R² or accuracy on 20% held-out rows); the served model is then refit on all rows.

## License

MIT
