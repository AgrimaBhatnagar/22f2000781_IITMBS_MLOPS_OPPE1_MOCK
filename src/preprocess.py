import pandas as pd
from sklearn.model_selection import train_test_split

SPECIES_MAP = {"setosa": 0, "versicolor": 1, "virginica": 2}

def load_and_basic_clean(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    # minimal cleanup; replace with your custom imputation later if needed
    if "species" in df.columns:
        df = df.dropna(subset=["species"])
    df = df.dropna()  # simple: drop NA rows
    if "species" in df.columns:
        df["label"] = df["species"].map(SPECIES_MAP)
    return df

def train_test(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    feature_cols = [c for c in df.columns if c not in ["species", "label"]]
    X = df[feature_cols]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test
