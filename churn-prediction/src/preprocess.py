import pandas as pd
import numpy as np
import yaml
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} records with {df.shape[1]} columns.")
    return df


def drop_unused_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    existing = [c for c in columns if c in df.columns]
    return df.drop(columns=existing)


def handle_missing_values(
    df: pd.DataFrame,
    numerical_cols: list,
    categorical_cols: list,
    strategy: dict,
) -> pd.DataFrame:
    df = df.copy()

    for col in numerical_cols:
        if col not in df.columns:
            continue
        if df[col].isnull().any():
            # coerce any non-numeric strings (e.g. blank spaces in total_charges)
            df[col] = pd.to_numeric(df[col], errors="coerce")
            fill_val = df[col].median() if strategy["numerical"] == "median" else df[col].mean()
            df[col] = df[col].fillna(fill_val)

    for col in categorical_cols:
        if col not in df.columns:
            continue
        if df[col].isnull().any():
            fill_val = df[col].mode()[0]
            df[col] = df[col].fillna(fill_val)

    return df


def engineer_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    pre = cfg["preprocessing"]

    # tenure buckets
    if "tenure" in df.columns:
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=pre["tenure_bins"],
            labels=pre["tenure_labels"],
            right=True,
        )

    # usage ratio: average monthly spend relative to tenure
    if {"monthly_charges", "tenure"}.issubset(df.columns):
        df["avg_monthly_spend"] = df["monthly_charges"] / (df["tenure"].replace(0, 1))

    # support call rate per month
    if {"num_support_calls", "tenure"}.issubset(df.columns):
        df["support_call_rate"] = df["num_support_calls"] / (df["tenure"].replace(0, 1))

    return df


def encode_categoricals(df: pd.DataFrame, categorical_cols: list) -> pd.DataFrame:
    df = df.copy()
    le = LabelEncoder()
    for col in categorical_cols:
        if col not in df.columns:
            continue
        df[col] = le.fit_transform(df[col].astype(str))

    # encode any extra categorical columns added during feature engineering
    extra_cats = ["tenure_group"]
    for col in extra_cats:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    return df


def scale_numericals(
    df: pd.DataFrame, numerical_cols: list, extra_cols: list = None
) -> tuple[pd.DataFrame, StandardScaler]:
    df = df.copy()
    cols_to_scale = [c for c in numerical_cols if c in df.columns]
    if extra_cols:
        cols_to_scale += [c for c in extra_cols if c in df.columns]

    scaler = StandardScaler()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    return df, scaler


def split_data(
    df: pd.DataFrame,
    target: str,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple:
    X = df.drop(columns=[target])
    y = df[target]

    # first split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # split remainder into train / val
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val, random_state=random_state, stratify=y_temp
    )

    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_processed(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved processed data to {path}")


def run(config_path: str = "config.yaml") -> tuple:
    cfg = load_config(config_path)
    pre = cfg["preprocessing"]
    data_cfg = cfg["data"]

    df = load_data(data_cfg["raw_path"])
    df = drop_unused_columns(df, pre["drop_columns"])
    df = handle_missing_values(
        df,
        pre["numerical_columns"],
        pre["categorical_columns"],
        pre["missing_strategy"],
    )
    df = engineer_features(df, cfg)
    df = encode_categoricals(df, pre["categorical_columns"])

    engineered_num_cols = ["avg_monthly_spend", "support_call_rate"]
    df, scaler = scale_numericals(df, pre["numerical_columns"], engineered_num_cols)

    save_processed(df, data_cfg["processed_path"])

    splits = split_data(
        df,
        target=pre["target_column"],
        test_size=data_cfg["test_size"],
        val_size=data_cfg["val_size"],
        random_state=data_cfg["random_state"],
    )
    return splits, scaler


if __name__ == "__main__":
    run()
