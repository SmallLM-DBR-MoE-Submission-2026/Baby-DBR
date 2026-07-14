from typing import List, Tuple
from pandas import DataFrame
from .dataset_base import DatasetBase

import re

class DSFinWebEdu(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        data["text"] = data["text"].astype(str)
        data = data[data["text"].str.strip() != ""]
        data = data.reset_index(drop=True)
        alnum_counts = data["text"].apply(lambda x: sum(c.isalnum() or c.isspace() or c in ".!?'\"," for c in x))
        total_counts = data["text"].apply(lambda x: len(x))
        alnum_percentage = alnum_counts / total_counts
        data = data[alnum_percentage >= 0.995]
        return [], self.default_clean_and_remove_empty(data["text"].tolist())

    def name(self) -> str:
        return "finweb_edu_100M"

    def file_type(self) -> str:
        return "parquet"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("codelion/fineweb-edu-100M", "train")

