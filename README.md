# OneLinerML

A CSV in, a prediction API out.

## 1. Install (once)

```bash
pip install onelinerml
```

## 2. Train and serve, one line

In a terminal:

```bash
onelinerml houses.csv
```

(Try it with the sample [`examples/houses.csv`](examples/houses.csv); the outputs below come from that file.)

Or in Python:

```python
import onelinerml as ml; ml.serve("houses.csv")
```

Either way it prints:

```
Trained on 200 rows → predicting "price" (R² 0.99)
API ready: http://localhost:8000/predict
```

The last column of the CSV (here `price`) is what gets predicted.

## 3. Use it

```bash
curl -X POST localhost:8000/predict -d '{"bedrooms": 3, "sqft": 1500, "area": "downtown"}'
# {"prediction":408009.43217648537}
```

Send a list of rows and you get `{"predictions": [...]}` back.

## 4. Put it on the internet, one extra word

```bash
onelinerml houses.csv --deploy
# Deployed: https://….run.app/predict
```

```bash
curl -X POST https://….run.app/predict -d '{"bedrooms": 3, "sqft": 1500, "area": "downtown"}'
```

Needs the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) installed, `gcloud auth login`, and a project set (`gcloud config set project YOUR_PROJECT_ID`). If anything is missing, the tool tells you what to type. The URL is public and the service scales to zero when unused.

## Only if you need it

```bash
onelinerml houses.csv --target price      # column to predict (default: the last column)
onelinerml houses.csv --port 9000         # local port (default: 8000)
onelinerml houses.csv --deploy --region us-central1   # default: europe-west1
onelinerml houses.csv --deploy --project my-project   # default: gcloud's current project
```

```python
import onelinerml as ml
from sklearn.ensemble import RandomForestRegressor

model = ml.train("houses.csv")
model.predict(bedrooms=3, sqft=1500, area="downtown")   # 408009.43...
model.score                                             # 0.989...

ml.deploy("houses.csv")                                 # returns the public /predict URL
ml.train(df, model=RandomForestRegressor())             # any scikit-learn estimator; df or a CSV path
```

More detail: [USER_GUIDE.md](USER_GUIDE.md).

## Upgrading from 0.3

- The `/predict` body is the row itself: send `{"bedrooms": 3, ...}`, not `{"data": {...}}`.
- A single row returns `{"prediction": x}`; a list of rows returns `{"predictions": [...]}`.
- `GET /health` returns `{"status": "ok", "predicts": "price", "columns": [...]}`.
- FastAPI and uvicorn are now default dependencies. The `[serve]` extra is kept but empty.
- Removed: `ml.load`, `Model.save`, `Model.serve`, `save_to`, `test_size`, and `--save` / `--no-serve` as user options. `onelinerml model.joblib` is no longer documented.
- `model.metrics` is replaced by `model.score`: R² (regression) or accuracy (classification), measured on 20% held-out rows. The served model is then refit on all rows.

## License

MIT
