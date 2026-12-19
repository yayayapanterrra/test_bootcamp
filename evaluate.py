from pathlib import Path

import numpy as np
import pandas as pd


VALIDATION_DAY = 4
TOP_K = 10
TRAIN_PATH = Path(__file__).with_name("train.csv.gz")


def dcg_at_10(ranked):
    position = ranked.groupby("search_id", sort=False).cumcount() + 1
    in_top = position <= TOP_K
    gains = ranked.loc[in_top, "target"] / np.log2(position[in_top] + 1)
    return gains.groupby(ranked.loc[in_top, "search_id"], sort=False).sum()


def ndcg_at_10(predictions):
    ranked = predictions.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    ideal = predictions.sort_values(["search_id", "target"], ascending=[True, False])
    ideal_dcg = dcg_at_10(ideal)
    eligible = ideal_dcg[ideal_dcg > 0]
    actual_dcg = dcg_at_10(ranked).reindex(eligible.index)
    return (actual_dcg / eligible).mean()


def main():
    chunks = pd.read_csv(
        TRAIN_PATH,
        usecols=["day", "search_id", "item_id", "pctr", "target"],
        dtype={"search_id": "string", "item_id": "string"},
        chunksize=250_000,
    )
    validation = pd.concat(
        [chunk.loc[chunk["day"] == VALIDATION_DAY] for chunk in chunks],
        ignore_index=True,
    ).rename(columns={"pctr": "score"})
    print(f"Day {VALIDATION_DAY} | score = pctr | NDCG@10 = {ndcg_at_10(validation):.6f}")


if __name__ == "__main__":
    main()
