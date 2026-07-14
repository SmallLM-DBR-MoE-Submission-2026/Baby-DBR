from typing import List, Tuple

from pandas import DataFrame

from .dataset_base import DatasetBase
import re

class DSOpenAIGSM8K(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        data["full_text"] = data["question"] + " " + data["answer"]
        result = data["full_text"].tolist()
        result = self.default_clean_and_remove_empty(result)
        result = [re.sub(r'\n####.*$', "", x) for x in result]
        result = [re.sub(r'([a-zA-Z])\.(?=[A-Z])', r'\1. ', x) for x in result]
        result = [re.sub(r'\.\n', ". ", x) for x in result]
        result = [re.sub(r'\n', ". ", x) for x in result]
        result = [re.sub(r'\s+', " ", x) for x in result]
        result = [re.sub(r'(?<!\d)\.(\d+)(?!\s+[A-Z])', r'0.\1', x) for x in result]
        result = [re.sub(r'<<([^>]+)>>', '', x) for x in result]
        return [], self.default_clean_and_remove_empty(result)

    def name(self) -> str:
        return "openai_gsm8k"

    def file_type(self) -> str:
        return "parquet"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("openai/gsm8k", "train", "main")

