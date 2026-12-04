import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

import onelinerml as ml
from onelinerml import core
from onelinerml.core import build_preprocessor, create_app, is_regression, main


@pytest.fixture
def houses():
    r = np.random.RandomState(0)
    n = 200
    beds, sqft = r.randint(1, 6, n), r.randint(400, 3000, n)
    area = r.choice(["marina", "jvc", "downtown"], n)
    price = sqft * 1000 + beds * 50000 + (area == "downtown") * 400000 + r.randn(n) * 20000
    return pd.DataFrame({"bedrooms": beds, "sqft": sqft, "area": area, "price": price})


@pytest.fixture
def houses_csv(houses, tmp_path):
    path = tmp_path / "houses.csv"
    houses.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def pets():
    r = np.random.RandomState(1)
    w = r.rand(120) * 40
    return pd.DataFrame({"weight": w, "pet": np.where(w > 15, "dog", "cat")})


ROW = {"bedrooms": 3, "sqft": 1500, "area": "downtown"}


# --- training ---------------------------------------------------------------

def test_is_regression():
    assert is_regression(np.arange(100, dtype=float))
    assert is_regression(np.arange(100))
    assert not is_regression(np.array([0, 1] * 50))
    assert not is_regression(np.array(["a", "b"] * 5))


def test_preprocessor_handles_none_and_mixed_text():
    df = pd.DataFrame({"a": [1, 2, np.nan], "b": ["x", None, 3]})
    out = build_preprocessor(df).fit_transform(df)
    out = out.toarray() if hasattr(out, "toarray") else out
    assert not np.isnan(out).any()


def test_train_defaults_to_last_column(houses_csv):
    m = ml.train(houses_csv)
    assert m.target == "price" and m.rows == 200 and m.score > 0.9
    assert m.columns == ["bedrooms", "sqft", "area"]
    assert m.score_text.startswith("R² ")


def test_train_classifier(pets):
    m = ml.train(pets)
    assert m.score_text.startswith("accuracy ")
    assert m.predict(weight=30) == "dog"


def test_train_custom_estimator_and_target(houses):
    m = ml.train(houses, target="sqft", model=LinearRegression())
    assert isinstance(m.pipeline[-1], LinearRegression) and m.target == "sqft"


def test_train_errors(houses):
    with pytest.raises(ValueError, match="not found"):
        ml.train(houses, target="nope")
    with pytest.raises(ValueError, match="scikit-learn estimator"):
        ml.train(houses, model="random_forest")


def test_small_integer_target_no_crash():
    df = pd.DataFrame({"x": range(40), "y": [i % 20 for i in range(40)]})
    assert ml.train(df).score_text.startswith("R² ")


def test_rows_with_missing_target_are_dropped(houses):
    houses.loc[:9, "price"] = np.nan
    assert ml.train(houses).rows == 190


def test_served_model_is_refit_on_all_rows(houses):
    m = ml.train(houses)
    assert m.pipeline[-1].n_features_in_ > 0
    assert len(m.pipeline.predict(houses.drop(columns="price"))) == 200
    # the full-data fit predicts the training rows better than the held-out score implies
    assert m.pipeline.score(houses.drop(columns="price"), houses["price"]) >= m.score


def test_predict_forms(houses):
    m = ml.train(houses)
    one = m.predict(**ROW)
    assert isinstance(one, float) and one == m.predict(ROW)
    assert m.predict([ROW, ROW]) == [one, one]
    assert m.predict({**ROW, "extra": 1}) == one  # extra keys ignored
    with pytest.raises(ValueError, match="Missing columns"):
        m.predict(sqft=1)
    with pytest.raises(ValueError, match="not both"):
        m.predict(ROW, sqft=1)
    for bad in ("x", [], [1, 2], None):
        with pytest.raises(ValueError):
            m.predict(bad)


def test_model_pickles(houses, tmp_path):
    m = ml.train(houses)
    joblib.dump(m, tmp_path / "m.joblib")
    assert joblib.load(tmp_path / "m.joblib").predict(ROW) == m.predict(ROW)


# --- API --------------------------------------------------------------------

@pytest.fixture
def client(houses):
    return TestClient(create_app(ml.train(houses)))


def test_predict_raw_row(client):
    r = client.post("/predict", json=ROW)
    assert r.status_code == 200 and set(r.json()) == {"prediction"}


def test_predict_without_content_type(client):
    # what `curl -d '{...}'` sends: application/x-www-form-urlencoded
    r = client.post("/predict", content='{"bedrooms": 3, "sqft": 1500, "area": "downtown"}',
                    headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 200 and "prediction" in r.json()


def test_predict_list(client):
    r = client.post("/predict", json=[ROW, ROW])
    assert len(r.json()["predictions"]) == 2


def test_predict_errors(client):
    assert client.post("/predict", json={"sqft": 1}).status_code == 422
    assert client.post("/predict", content="not json").status_code == 422
    assert client.post("/predict", json=[]).status_code == 422
    assert client.post("/predict", json={**ROW, "sqft": "big"}).status_code in (422, 500)


def test_health(client):
    assert client.get("/health").json() == {
        "status": "ok", "predicts": "price", "columns": ["bedrooms", "sqft", "area"]}


# --- serve / CLI ------------------------------------------------------------

@pytest.fixture
def ran(monkeypatch):
    calls = {}
    monkeypatch.setattr(core, "_run", lambda model, port, announce=True: calls.update(
        model=model, port=port, announce=announce))
    return calls


def test_serve_python(houses_csv, ran, capsys):
    ml.serve(houses_csv, port=9001)
    assert ran["port"] == 9001 and ran["model"].target == "price"
    assert 'Trained on 200 rows → predicting "price" (R² ' in capsys.readouterr().out


def test_cli(houses_csv, ran):
    main([houses_csv, "--target", "sqft", "--port", "9002"])
    assert ran["port"] == 9002 and ran["model"].target == "sqft"


def test_cli_container_path(houses_csv, tmp_path, ran):
    """What the Dockerfile runs: train+save at build time, then serve the saved model."""
    saved = str(tmp_path / "model.joblib")
    main([houses_csv, "--save", saved, "--no-serve"])
    assert "model" not in ran
    main([saved, "--port", "8080", "--quiet"])
    assert ran["port"] == 8080 and ran["announce"] is False and ran["model"].target == "price"


def test_python_m_entrypoint(houses_csv, tmp_path):
    saved = tmp_path / "m.joblib"
    out = subprocess.run([sys.executable, "-m", "onelinerml", houses_csv, "--save", str(saved),
                          "--no-serve"], capture_output=True, text=True)
    assert out.returncode == 0 and saved.exists() and "Trained on 200 rows" in out.stdout


# --- deploy (no cloud calls) --------------------------------------------------

def test_deploy_without_gcloud(houses_csv, monkeypatch):
    monkeypatch.setattr(core.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit, match="gcloud auth login"):
        ml.deploy(houses_csv)


def test_deploy_builds_and_calls_gcloud(houses_csv, monkeypatch):
    monkeypatch.setattr(core.shutil, "which", lambda _: "/usr/bin/gcloud")
    seen = {}

    def fake_gcloud(*args):
        out = {"get-value": "my-proj", "print-access-token": "tok"}.get(args[1], "https://x.run.app")
        return subprocess.CompletedProcess(args, 0, stdout=out + "\n")

    def fake_run(cmd, **kw):
        build = cmd[cmd.index("--source") + 1]
        seen["cmd"] = cmd
        seen["files"] = sorted(p.name for p in core.Path(build).iterdir())
        seen["dockerfile"] = (core.Path(build) / "Dockerfile").read_text()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(core, "_gcloud", fake_gcloud)
    monkeypatch.setattr(core.subprocess, "run", fake_run)
    url = ml.deploy(houses_csv)
    assert url == "https://x.run.app/predict"
    cmd = seen["cmd"]
    assert cmd[3] == "onelinerml-houses"
    assert ["--project", "my-proj"] == cmd[cmd.index("--project"):cmd.index("--project") + 2]
    assert "europe-west1" in cmd and "--allow-unauthenticated" in cmd
    assert cmd[cmd.index("--min-instances") + 1] == "0"
    assert seen["files"] == ["Dockerfile", "data.csv", "onelinerml"]
    assert "--target price" in seen["dockerfile"]


# --- round-1 checker fixes ----------------------------------------------------

def test_float_01_labels_are_classes():
    r = np.random.RandomState(2)
    x = r.rand(100)
    y = (x > 0.5).astype(float)
    y[:5] = np.nan
    m = ml.train(pd.DataFrame({"x": x, "label": y}))
    assert m.score_text.startswith("accuracy ") and m.predict(x=0.9) in (0.0, 1.0)


def test_tiny_whole_number_prices_stay_regression():
    df = pd.DataFrame({"sqft": range(8), "price": [100, 200, 300, 400, 500, 600, 700, 800]})
    assert ml.train(df).score_text.startswith("R² ")


def test_too_few_rows():
    with pytest.raises(ValueError, match="at least 5 rows"):
        ml.train(pd.DataFrame({"x": [1, 2], "y": [1.0, np.nan]}))


def test_nested_value_is_422(client):
    assert client.post("/predict", json={**ROW, "bedrooms": {"a": 1}}).status_code == 422


def test_cli_user_errors_are_clean(houses_csv):
    with pytest.raises(SystemExit, match="Error: Column 'nope' not found"):
        main([houses_csv, "--target", "nope"])
    with pytest.raises(SystemExit, match="Error: "):
        main(["does-not-exist.csv"])


def test_service_name_is_cleaned(houses_csv, monkeypatch):
    monkeypatch.setattr(core.shutil, "which", lambda _: "/usr/bin/gcloud")
    seen = {}
    monkeypatch.setattr(core, "_gcloud", lambda *a: subprocess.CompletedProcess(
        a, 0, stdout={"get-value": "p", "print-access-token": "t"}.get(a[1], "https://x") + "\n"))
    monkeypatch.setattr(core.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd) or
                        subprocess.CompletedProcess(cmd, 0))
    ml.deploy(houses_csv, service="My Model_V2!")
    assert seen["cmd"][3] == "my-model-v2"
    ml.deploy(houses_csv, service="2024 prices")
    assert seen["cmd"][3] == "onelinerml-2024-prices"


def test_deploy_stops_if_apis_cannot_be_enabled(houses_csv, monkeypatch):
    monkeypatch.setattr(core.shutil, "which", lambda _: "/usr/bin/gcloud")

    def fake(*a):
        if a[0] == "services":
            return subprocess.CompletedProcess(a, 1, stdout="", stderr="billing disabled")
        return subprocess.CompletedProcess(a, 0, stdout={"get-value": "p"}.get(a[1], "t") + "\n")
    monkeypatch.setattr(core, "_gcloud", fake)
    with pytest.raises(SystemExit, match="billing"):
        ml.deploy(houses_csv)


def test_dockerfile_uses_exec():
    assert "CMD exec python -m onelinerml" in core.DOCKERFILE


def test_sample_csv_in_repo():
    m = ml.train("examples/houses.csv")
    assert m.rows == 200 and m.target == "price"
