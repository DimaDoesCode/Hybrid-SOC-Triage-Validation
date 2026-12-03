import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split

# Fix the seed for full reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

for d in [RAW_DIR, PROCESSED_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_unsw_nb15() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads UNSW-NB15 from the local data/raw/ folder
    or downloads a mirror from Hugging Face, splitting it into train/test (70/30).
    """
    train_path = RAW_DIR / "UNSW_NB15_training-set.csv"
    test_path = RAW_DIR / "UNSW_NB15_testing-set.csv"

    if train_path.exists() and test_path.exists():
        print("Loading UNSW-NB15 from local CSV files...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    else:
        print("Downloading UNSW-NB15 via Hugging Face datasets...")
        from datasets import load_dataset
        ds = load_dataset("Mouwiya/UNSW-NB15")
        
        if "test" in ds:
            train_df = ds["train"].to_pandas()
            test_df = ds["test"].to_pandas()
        else:
            full_df = ds["train"].to_pandas()
            full_df.columns = [c.strip().lower() for c in full_df.columns]
            train_df, test_df = train_test_split(
                full_df,
                test_size=0.30,
                random_state=RANDOM_SEED,
                stratify=full_df["label"],
            )
            
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

    train_df.columns = [c.strip().lower() for c in train_df.columns]
    test_df.columns = [c.strip().lower() for c in test_df.columns]
    return train_df, test_df

def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """
    Separates features from the target and metadata.
    Drops 'id' (row-order leakage) and 'attack_cat' (target leakage).
    """
    drop_cols = [c for c in ["id", "label", "attack_cat", "srcip", "dstip", "stime", "ltime"] if c in df.columns]
    X = df.drop(columns=drop_cols).copy()
    y = df["label"].astype(int)
    attack_cat = df["attack_cat"].fillna("Normal").astype(str) if "attack_cat" in df.columns else pd.Series(["Unknown"] * len(df))

    cat_features = ["proto", "service", "state"]
    cat_features = [c for c in cat_features if c in X.columns]

    for col in cat_features:
        X[col] = X[col].fillna("unknown").astype(str)

    # Fill possible missing values in numeric columns
    num_cols = [c for c in X.columns if c not in cat_features]
    X[num_cols] = X[num_cols].fillna(0)

    return X, y, attack_cat, cat_features


def get_top_feature_drivers(model: CatBoostClassifier, pool: Pool, feature_names: list[str], top_k: int = 3) -> list[str]:
    """
    Returns the top-K features that pushed the prediction up or down the most (SHAP values).
    """
    shap_values = model.get_feature_importance(pool, type="ShapValues")
    # The last column in ShapValues is the base value (expected value); drop it
    shap_matrix = shap_values[:, :-1]
    
    drivers_list = []
    for row in shap_matrix:
        top_idx = np.argsort(np.abs(row))[::-1][:top_k]
        parts = []
        for idx in top_idx:
            direction = "+" if row[idx] > 0 else "-"
            parts.append(f"{feature_names[idx]}({direction}{abs(row[idx]):.2f})")
        drivers_list.append(", ".join(parts))
    return drivers_list


def sample_stratified_benchmark(
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    attack_cat_test: pd.Series,
    probs: np.ndarray,
    model: CatBoostClassifier,
    cat_features: list[str],
    n_per_bucket: int = 50,
    high_thresh: float = 0.80,
    low_thresh: float = 0.20,
) -> pd.DataFrame:
    """
    Builds a balanced benchmark from the 4 quadrants of ML errors/hits:
    TP, TN, FP, FN.
    """
    eval_df = X_test.copy()
    eval_df["y_true"] = y_test.values
    eval_df["attack_cat"] = attack_cat_test.values
    eval_df["p_ml"] = np.round(probs, 4)
    eval_df["ml_pred"] = (probs >= 0.5).astype(int)

    buckets = {
        "TP": eval_df[(eval_df["y_true"] == 1) & (eval_df["p_ml"] >= high_thresh)],
        "TN": eval_df[(eval_df["y_true"] == 0) & (eval_df["p_ml"] <= low_thresh)],
        "FP": eval_df[(eval_df["y_true"] == 0) & (eval_df["p_ml"] >= high_thresh)],
        "FN": eval_df[(eval_df["y_true"] == 1) & (eval_df["p_ml"] <= low_thresh)],
    }

    sampled_parts = []
    print("\n--- Cases available in the test set per quadrant ---")
    for name, subset in buckets.items():
        print(f"{name}: {len(subset)} cases")
        if len(subset) < n_per_bucket:
            raise ValueError(
                f"Only {len(subset)} cases found in quadrant {name} ({n_per_bucket} required). "
                f"Try relaxing the high_thresh/low_thresh thresholds."
            )
        sampled = subset.sample(n=n_per_bucket, random_state=RANDOM_SEED).copy()
        sampled["ml_bucket"] = name
        sampled_parts.append(sampled)

    benchmark_df = pd.concat(sampled_parts, axis=0).reset_index(drop=True)
    benchmark_df.insert(0, "case_id", [f"SOC_{i:04d}" for i in range(len(benchmark_df))])

    # Compute SHAP explanations only for the 200 selected cases (takes a fraction of a second)
    feat_cols = list(X_test.columns)
    bench_pool = Pool(benchmark_df[feat_cols], cat_features=cat_features)
    benchmark_df["ml_top_drivers"] = get_top_feature_drivers(model, bench_pool, feat_cols, top_k=3)

    return benchmark_df


def main():
    train_df, test_df = load_unsw_nb15()
    X_train, y_train, _, cat_features = prepare_features(train_df)
    X_test, y_test, attack_cat_test, _ = prepare_features(test_df)

    # Note: in UNSW-NB15 the official training-set (175k) and testing-set (82k) files
    # are named somewhat counterintuitively: 175k is usually used for training, 82k for testing.
    # If train_df is smaller than test_df, they could be swapped, but we keep the split as is.
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Categorical features: {cat_features}")

    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

    # Train a moderately regularized CatBoost to get realistic calibration
    model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=RANDOM_SEED,
        verbose=100,
    )
    model.fit(train_pool, eval_set=test_pool, use_best_model=True)

    # Stage 1 evaluation
    test_probs = model.predict_proba(test_pool)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, test_probs)), 4),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    print("\n--- Stage 1 CatBoost Baseline Metrics ---")
    print(json.dumps(metrics, indent=2))

    model.save_model(str(MODEL_DIR / "catboost_stage1.cbm"))
    with open(MODEL_DIR / "stage1_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Select 200 stratified cases
    benchmark_df = sample_stratified_benchmark(
        test_df=test_df,
        X_test=X_test,
        y_test=y_test,
        attack_cat_test=attack_cat_test,
        probs=test_probs,
        model=model,
        cat_features=cat_features,
        n_per_bucket=50,
        high_thresh=0.80,
        low_thresh=0.20,
    )

    out_csv = PROCESSED_DIR / "benchmark_200.csv"
    out_parquet = PROCESSED_DIR / "benchmark_200.parquet"
    benchmark_df.to_csv(out_csv, index=False)
    benchmark_df.to_parquet(out_parquet, index=False)
    print(f"\nDone! Stratified benchmark (200 cases) saved to:\n  {out_csv}")


if __name__ == "__main__":
    main()
