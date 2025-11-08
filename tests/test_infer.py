import os
import joblib

def test_model_file_exists():
    assert os.path.exists("models/model_v0.pkl") or os.path.exists("models/model.pkl")

def test_joblib_loadable_when_exists():
    path = "models/model_v0.pkl" if os.path.exists("models/model_v0.pkl") else None
    if path:
        m = joblib.load(path)
        assert hasattr(m, "predict")
