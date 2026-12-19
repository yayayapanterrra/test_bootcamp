import pandas as pd

predictions = pd.read_csv(
    "test.csv.gz",
    usecols=["search_id", "item_id", "pctr"],
    dtype={"search_id": str, "item_id": str},
)
predictions = predictions.rename(columns={"pctr": "score"})
predictions[["search_id", "item_id", "score"]].to_csv(
    "submission.csv", index=False
)