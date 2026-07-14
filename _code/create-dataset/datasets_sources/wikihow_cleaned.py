from typing import List, Tuple

from pandas import DataFrame

from .dataset_base import DatasetBase
import re

class DSWikiHowCleaned(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        summaries = data["summary"].tolist()
        titles = data["title"].tolist()
        titles = [re.sub(r'\d*\s*$', '', x) for x in titles]
        result = [t + " " + s for t, s in zip(titles, summaries)]
        result = self.default_clean_and_remove_empty(result)
        result = [re.sub(r'\s+', " ", x) for x in result]
        result = [re.sub(r'\s+([.,;:?!])', r"\1", x) for x in result]
        result = [re.sub(r'(^|[.!?]\s+)([a-z])',lambda m: m.group(1) + m.group(2).upper(), x) for x in result]
        result = [re.sub(r'([a-z0-9])\s*-\s*([a-z0-9])', r"\1-\2", x) for x in result]
        return [], self.default_clean_and_remove_empty(result)

    def name(self) -> str:
        return "gursi26_wikihow_cleaned"

    def file_type(self) -> str:
        return "parquet"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("gursi26/wikihow-cleaned", "train")

