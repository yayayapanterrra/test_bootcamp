import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from evaluate import VALIDATION_DAY, ndcg_at_10


DATA_DIR = Path(__file__).resolve().parent
KEYS = ["search_id", "item_id"]
INPUT_COLUMNS = [*KEYS, "pctr", "price", "item_age_days", "category"]
INPUT_TYPES = {"search_id": "string", "item_id": "string"}


def make_features(candidates):
    groups = candidates["search_id"]
    pctr = candidates["pctr"]
    log_price = np.log1p(candidates["price"])
    pctr_by_search = pctr.groupby(groups, sort=False)

    return pd.DataFrame(
        {
            "pctr": pctr,
            "pctr_rank_fraction": pctr_by_search.rank(ascending=False, pct=True),
            "pctr_vs_search_mean": pctr - pctr_by_search.transform("mean"),
            "log_price": log_price,
            "log_price_vs_search_median": (
                log_price - log_price.groupby(groups, sort=False).transform("median")
            ),
            "item_age_days": candidates["item_age_days"],
            "category": candidates["category"].astype("category"),
        }
    )


def fit_model(features, target):
    model = HistGradientBoostingRegressor(
        learning_rate=0.1,
        max_iter=80,
        max_leaf_nodes=15,
        min_samples_leaf=150,
        categorical_features=["category"],
        early_stopping=False,
        random_state=42,
    )
    return model.fit(features, target)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the first ranking model.")
    parser.add_argument("--validate-only", action="store_true", help="Skip the final test forecast.")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "model-submission.csv")
    args = parser.parse_args()
    if not args.validate_only and args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output path.")

    print("Reading train.csv.gz and building features...", flush=True)
    train = pd.read_csv(
        DATA_DIR / "train.csv.gz", usecols=[*INPUT_COLUMNS, "day", "target"], dtype=INPUT_TYPES
    )
    train_features = make_features(train)
    before_validation = train["day"] < VALIDATION_DAY
    on_validation = train["day"] == VALIDATION_DAY

    print(f"Training on days before {VALIDATION_DAY}...", flush=True)
    model = fit_model(train_features.loc[before_validation], train.loc[before_validation, "target"])
    validation = train.loc[on_validation, [*KEYS, "target"]].copy()
    validation["score"] = train.loc[on_validation, "pctr"]
    print(f"Day {VALIDATION_DAY} | pctr  | NDCG@10 = {ndcg_at_10(validation):.6f}", flush=True)

    validation["score"] = model.predict(train_features.loc[on_validation])
    print(f"Day {VALIDATION_DAY} | model | NDCG@10 = {ndcg_at_10(validation):.6f}", flush=True)
    if args.validate_only:
        return

    print("Training on all train days...", flush=True)
    model = fit_model(train_features, train["target"])
    del train_features, train, validation

    print("Scoring test.csv.gz...", flush=True)
    test = pd.read_csv(DATA_DIR / "test.csv.gz", usecols=INPUT_COLUMNS, dtype=INPUT_TYPES)
    submission = test[KEYS].assign(score=model.predict(make_features(test)))
    submission.to_csv(args.output, index=False, mode="x")
    print(f"Wrote {len(submission):,} scores to {args.output}")


if __name__ == "__main__":
    main()
