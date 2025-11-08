import argparse
import sys
from pathlib import Path
import yaml
import joblib
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# allow "python src/train.py" to import sibling module
sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import load_and_basic_clean, train_test

def load_params(params_path: str = "params.yaml"):
    with open(params_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    print("Loaded params.yaml ->", cfg)
    train = cfg.get("train")
    if not isinstance(train, dict):
        # safe defaults so script still runs
        print("WARN: 'train' section missing; using defaults")
        train = {"test_size": 0.2, "random_state": 42, "model_type": "logistic_regression", "max_iter": 200}
    return train

def main(data_path: str, model_out: str, params_path: str = "params.yaml"):
    params = load_params(params_path)
    test_size    = float(params.get("test_size", 0.2))
    random_state = int(params.get("random_state", 42))
    model_type   = str(params.get("model_type", "logistic_regression"))
    max_iter     = int(params.get("max_iter", 200))

    df = load_and_basic_clean(data_path)
    X_train, X_test, y_train, y_test = train_test(df, test_size, random_state)

    if model_type == "logistic_regression":
        model = LogisticRegression(max_iter=max_iter)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    mlflow.set_experiment("Iris-Classification")
    with mlflow.start_run():
        mlflow.log_params({
            "test_size": test_size,
            "random_state": random_state,
            "model_type": model_type,
            "max_iter": max_iter
        })

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        mlflow.log_metric("accuracy", acc)

        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, digits=4))

        Path(model_out).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_out)
        mlflow.log_artifact(model_out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/iris_csv_v0.csv")
    p.add_argument("--out",  default="models/model_v0.pkl")
    args = p.parse_args()
    main(args.data, args.out)
