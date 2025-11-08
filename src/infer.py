import argparse
import joblib
import pandas as pd
from pathlib import Path

def infer(model_path: str, input_csv: str, out_csv: str):
    model = joblib.load(model_path)
    df = pd.read_csv(input_csv)

    feature_cols = [c for c in df.columns if c not in ["species", "label"]]
    X = df[feature_cols]
    preds = model.predict(X)
    df_out = df.copy()
    df_out["pred_label"] = preds
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved predictions -> {out_csv}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/model_v0.pkl")
    ap.add_argument("--input", required=True, help="CSV with same feature columns as training")
    ap.add_argument("--out", default="outputs/preds.csv")
    args = ap.parse_args()
    infer(args.model, args.input, args.out)
