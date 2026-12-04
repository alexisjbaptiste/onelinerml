import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import onelinerml as ml
from onelinerml.core import build_preprocessor, is_regression, main, pick_model


@pytest.fixture
def regression_df():
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "x1": rng.randn(100),
        "x2": rng.randn(100),
        "cat": rng.choice(["a", "b", "c"], 100),
        "price": rng.randn(100) * 100,
    })


@pytest.fixture
def classification_df():
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "x1": rng.randn(100),
        "x2": rng.randn(100),
        "label": rng.choice(["yes", "no"], 100),
    })


@pytest.fixture
def regression_csv(regression_df, tmp_path):
    path = tmp_path / "data.csv"
    regression_df.to_csv(path, index=False)
    return str(path)


ROW = {"x1": 0.5, "x2": -0.3, "cat": "a"}


# --- building blocks --------------------------------------------------------

class TestBlocks:
    def test_is_regression(self):
        assert is_regression(np.arange(100, dtype=float))
        assert is_regression(np.arange(100))
        assert not is_regression(np.array(["a", "b", "c"] * 10))
        assert not is_regression(np.array([0, 1] * 50))

    def test_pick_auto(self):
        assert "Regressor" in type(pick_model("auto", np.arange(100, dtype=float))).__name__
        assert "Classifier" in type(pick_model("auto", np.array(["a", "b"] * 50))).__name__

    def test_pick_estimator_is_cloned(self):
        rf = RandomForestRegressor(n_estimators=10)
        m = pick_model(rf, np.arange(10.0))
        assert m is not rf and m.n_estimators == 10

    def test_pick_rejects_names(self):
        with pytest.raises(ValueError, match="scikit-learn estimator"):
            pick_model("random_forest", np.arange(10.0))
        with pytest.raises(ValueError, match="scikit-learn estimator"):
            pick_model(42, np.arange(10.0))

    def test_preprocessor(self, regression_df):
        X = regression_df.drop(columns=["price"])
        assert build_preprocessor(X).fit_transform(X).shape == (100, 5)  # 2 numeric + 3 one-hot

    def test_missing_values(self):
        df = pd.DataFrame({"a": [1, 2, np.nan], "b": ["x", None, "y"]})
        out = build_preprocessor(df).fit_transform(df)
        out = out.toarray() if hasattr(out, "toarray") else out
        assert not np.isnan(out).any()


# --- train ------------------------------------------------------------------

class TestTrain:
    def test_target_defaults_to_last_column(self, regression_df):
        model = ml.train(regression_df)
        assert model.target_column == "price"
        assert set(model.metrics) == {"mse", "r2"}

    def test_classification(self, classification_df):
        model = ml.train(classification_df, target="label")
        assert set(model.metrics) == {"accuracy", "f1"}

    def test_from_csv(self, regression_csv):
        assert ml.train(regression_csv).metrics

    def test_custom_estimator(self, regression_df):
        model = ml.train(regression_df, model=LinearRegression())
        assert isinstance(model.estimator, LinearRegression)

    def test_invalid_target(self, regression_df):
        with pytest.raises(ValueError, match="not found"):
            ml.train(regression_df, target="nonexistent")

    def test_invalid_data(self):
        with pytest.raises(ValueError, match="file path or pandas"):
            ml.train(12345)

    def test_save_to(self, regression_df, tmp_path):
        path = tmp_path / "m.joblib"
        ml.train(regression_df, save_to=str(path))
        assert path.exists()


def test_small_integer_target_regression_no_crash():
    df = pd.DataFrame({"x": range(40), "y": [i % 20 for i in range(40)]})
    assert "r2" in ml.train(df).metrics


def test_regressor_on_low_cardinality_int_target():
    df = pd.DataFrame({"x": range(100), "y": [i % 5 for i in range(100)]})
    assert "r2" in ml.train(df, model=LinearRegression()).metrics


def test_path_object_and_reproducible(regression_csv):
    from pathlib import Path
    assert ml.train(Path(regression_csv)).metrics == ml.train(regression_csv).metrics


# --- Model ------------------------------------------------------------------

class TestModel:
    @pytest.fixture
    def model(self, regression_df):
        return ml.train(regression_df)

    def test_predict_keywords_returns_one_value(self, model):
        assert isinstance(model.predict(**ROW), float)

    def test_predict_dict_returns_one_value(self, model):
        assert model.predict(ROW) == model.predict(**ROW)

    def test_predict_classifier_one_value(self, classification_df):
        model = ml.train(classification_df)
        assert model.predict(x1=0.1, x2=0.2) in ("yes", "no")

    def test_predict_list_and_dataframe(self, model, regression_df):
        assert len(model.predict([ROW, {"x1": 1.0, "x2": 0.0, "cat": "b"}])) == 2
        assert len(model.predict(regression_df.drop(columns=["price"]).head(5))) == 5

    def test_predict_errors(self, model):
        with pytest.raises(ValueError, match="Missing columns"):
            model.predict(x1=0.5)
        with pytest.raises(ValueError, match="not both"):
            model.predict(ROW, x1=1.0)
        with pytest.raises(ValueError, match="dict, list"):
            model.predict("nope")

    def test_save_load(self, model, tmp_path, capsys):
        path = str(tmp_path / "model.joblib")
        assert model.save(path) is model
        assert capsys.readouterr().out == ""  # save is silent
        loaded = ml.load(path)
        assert loaded.metrics == model.metrics
        assert loaded.feature_columns == model.feature_columns
        assert loaded.predict(ROW) == model.predict(ROW)

    def test_repr(self, model):
        assert repr(model).startswith("Model(GradientBoostingRegressor, metrics=")


# --- serve + CLI ------------------------------------------------------------

class TestServeAndCLI:
    def test_serve_trains_from_data(self, regression_df, monkeypatch):
        served = {}
        monkeypatch.setattr(ml.Model, "serve", lambda self, host, port: served.update(m=self, port=port))
        ml.serve(regression_df, port=9001)
        assert served["port"] == 9001 and served["m"].target_column == "price"

    def test_serve_loads_joblib(self, regression_df, tmp_path, monkeypatch):
        path = str(tmp_path / "m.joblib")
        ml.train(regression_df, save_to=path)
        served = {}
        monkeypatch.setattr(ml.Model, "serve", lambda self, host, port: served.update(m=self))
        ml.serve(path)
        assert served["m"].target_column == "price"

    def test_cli_train_no_serve(self, regression_csv, tmp_path):
        path = tmp_path / "m.joblib"
        main([regression_csv, "--target", "price", "--save", str(path), "--no-serve"])
        assert ml.load(str(path)).target_column == "price"

    def test_cli_serves(self, regression_csv, monkeypatch):
        served = {}
        monkeypatch.setattr(ml.Model, "serve", lambda self, host, port: served.update(port=port))
        main([regression_csv, "--port", "9002"])
        assert served["port"] == 9002


# --- API --------------------------------------------------------------------

class TestAPI:
    @pytest.fixture
    def client(self, regression_df):
        from fastapi.testclient import TestClient
        from onelinerml.api import create_app
        return TestClient(create_app(ml.train(regression_df)))

    def test_health(self, client):
        assert client.get("/health").json() == {"status": "ok", "model": "GradientBoostingRegressor"}

    def test_root_removed(self, client):
        assert client.get("/").status_code == 404

    def test_predict_one_row_and_list(self, client):
        one = client.post("/predict", json={"data": ROW}).json()["predictions"]
        many = client.post("/predict", json={"data": [ROW, ROW]}).json()["predictions"]
        assert len(one) == 1 and len(many) == 2 and many[0] == one[0]

    def test_predict_missing_column_is_422(self, client):
        assert client.post("/predict", json={"data": {"x1": 1}}).status_code == 422

    def test_no_model(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient
        from onelinerml.api import create_app
        monkeypatch.setenv("ONELINERML_MODEL_PATH", str(tmp_path / "missing.joblib"))
        with pytest.raises(FileNotFoundError):
            with TestClient(create_app(None)):
                pass
