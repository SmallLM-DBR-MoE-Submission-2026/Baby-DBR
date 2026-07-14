import csv
from typing import List, Tuple
import pandas as pd
from pandas import DataFrame

from .dataset_base import DatasetBase

class DSFacebookEmpatheticDialogues(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        data["prompt"] = data["prompt"].str.replace("_comma_", ",")
        data["utterance"] = data["utterance"].str.replace("_comma_", ",")
        docs = []
        for _, g in data.sort_values("utterance_idx").groupby("conv_id"):
            ordered_utterances = zip(g["utterance_idx"], g["utterance"])
            docs.append(
                " ".join(
                    [f"{u}" if u_id % 2 != 0 else f"{u}" for u_id, u in ordered_utterances]
                )
            )
        return [], self.default_clean_and_remove_empty(docs)

    def name(self) -> str:
        return "facebook_empathetic_dialogues"

    def file_type(self) -> str:
        return "parquet"

    def fetch_and_store(self):
        # Fetch + Store
        if not self.exists():
            dataset_path = self.fetch_and_unpack_tar_gz("https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz")
            dataset_splits_path = dataset_path / "empatheticdialogues"
            dfs = []
            for split in ["train"]:
                df = pd.read_csv(dataset_splits_path / f"{split}.csv", engine="python", on_bad_lines="warn", delimiter=",", quoting=csv.QUOTE_NONE)
                df["split"] = split
                dfs.append(df)
            pd.concat(dfs, ignore_index=True).to_parquet(self.ds_path())
        # Check
        if len(self.load_dataset()) <= 0:
            raise ValueError(f"Dataset {self.name()} is empty after fetching and storing.")

