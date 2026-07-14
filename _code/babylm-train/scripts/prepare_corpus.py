from typing import Dict, List

import pandas as pd
import numpy as np

from .llama_moe_config import LlamaMoEConfig
from datasets import Dataset, DatasetDict
from pandas import DataFrame
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "raw_data"
RAW_DATA_BASICS_DATASET = RAW_DATA_DIR / "basic_ds.jsonl"
RAW_DATA_BASICS_FILL_DATASET = RAW_DATA_DIR / "basic_fill_ds.jsonl"
RAW_DATA_EXPERTS_DATASET = RAW_DATA_DIR / "experts_processed_ds.jsonl"

OUT_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "processed"

VALIDATION_SIZE = 0.05

def load_jsonl(path: Path) -> DataFrame:
    return pd.read_json(path, lines=True)

def text_dataset_from_pandas(df: DataFrame) -> Dataset:
    return Dataset.from_pandas(df[["text"]], preserve_index=False)

def load_basic_ds() -> DatasetDict:
    basics_ds = load_jsonl(RAW_DATA_BASICS_DATASET)
    train_docs, val_docs = train_test_split(basics_ds, test_size=VALIDATION_SIZE, random_state=42)
    return DatasetDict({
        "train": text_dataset_from_pandas(train_docs),
        "validation": text_dataset_from_pandas(val_docs),
    })

def load_basic_fill_ds() -> DatasetDict:
    basics_fill_ds = load_jsonl(RAW_DATA_BASICS_FILL_DATASET)
    train_docs, val_docs = train_test_split(basics_fill_ds, test_size=VALIDATION_SIZE, random_state=42)
    return DatasetDict({
        "train": text_dataset_from_pandas(train_docs),
        "validation": text_dataset_from_pandas(val_docs),
    })

def load_experts_ds() -> DatasetDict:
    expert_ds = load_jsonl(RAW_DATA_EXPERTS_DATASET)
    docs = []
    for doc_id, g in expert_ds.groupby("doc_id", sort=False):
        sents = g["sentence"].tolist()
        probs = g["probs"].tolist()
        docs.append({
            "doc_id": doc_id,
            "text": " ".join(sents),
            "sentences": sents,
            "sentence_probs": probs,
        })
    df = pd.DataFrame(docs)
    unique_docs = df["doc_id"].unique()
    train_docs, val_docs = train_test_split(unique_docs, test_size=VALIDATION_SIZE, random_state=42)
    train_df = df[df["doc_id"].isin(set(train_docs))]
    val_df = df[df["doc_id"].isin(set(val_docs))]
    return DatasetDict({
        "train": Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(val_df, preserve_index=False),
    })

def sample_expert_ds_subsets_by_top_expert(ds: Dataset, cfg: LlamaMoEConfig) -> List[Dataset]:
    n = cfg.expert_assignment_samples_per_expert
    min_prob = cfg.expert_assignment_sample_min_probability_threshold
    num_experts = cfg.num_experts

    df = ds.to_pandas()
    df["probs"] = df["sentence_probs"].apply(
        lambda p: np.stack([np.asarray(x, dtype=np.float64) for x in p]).mean(axis=0).tolist()
    ) # Average sentence probs in the doc
    df = df[df["probs"].apply(sum) > 0.05].copy() # Remove probs that sum to <= 0.05 -> Noise
    df["probs"] = df["probs"].apply(lambda p: (np.array(p) / np.sum(p)).tolist()) # Normalize probs
    df["top_expert"] = df["probs"].apply(lambda p: int(np.argmax(p))) # Calculate the topic with the highest probability

    print(f"Constructing expert mapping with {num_experts} experts")

    # Filter that the max prob is at least as big as min_prob
    df = df[df.apply(lambda row: row["probs"][row["top_expert"]] >= min_prob, axis=1)]

    # Construct the dataset by sampling from expert subsets
    result = []
    for expert_idx in range(num_experts):
        expert_subset = df[df["top_expert"] == expert_idx]
        if len(expert_subset) < n:
            raise ValueError(
                f"Not enough samples for expert {expert_idx} with min_prob {min_prob}. "
                f"Found {len(expert_subset)} samples, but need at least {n}."
            )
        expert_subset.reset_index(drop=True, inplace=True)
        result.append(
            Dataset.from_pandas(
                expert_subset.sample(n=n, random_state=cfg.seed),
                preserve_index=False
            )
        )
    return result
