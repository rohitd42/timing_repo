# prep_hh_parquet.py
import os
import pandas as pd
from datasets import load_dataset

LIMIT = os.environ.get("LIMIT_PAIRS")
LIMIT = int(LIMIT) if LIMIT is not None and LIMIT != "" else None

def row_map(ex):
    prompt_txt = ex.get("context") or ex.get("prompt") or ""
    return {
        "data_source": "Anthropic/hh-rlhf",
        "prompt_text": prompt_txt,   # flat string for speed
        "chosen": ex["chosen"],
        "rejected": ex["rejected"],
        "ability": "alignment",
    }

if __name__ == "__main__":
    out_dir = os.environ.get("OUT_DIR", "./hh_parquet")
    os.makedirs(out_dir, exist_ok=True)

    ds = load_dataset("Anthropic/hh-rlhf")
    train = ds["train"].map(row_map, remove_columns=ds["train"].column_names)

    # Optional: shrink the dataset for much faster epochs
    if LIMIT:
        train = train.shuffle(seed=0).select(range(LIMIT))

    pd.DataFrame(train).to_parquet(os.path.join(out_dir, "train.parquet"))
    print(f"Wrote {out_dir}  rows={len(train)}  limit={LIMIT}")

