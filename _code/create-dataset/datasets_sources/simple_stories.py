from typing import List, Tuple

from pandas import DataFrame

from .dataset_base import DatasetBase

class DSSimpleStories(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        stories = data["story"].tolist()
        stories = [x.replace(" \n\n", " ").replace("\n\n", " ") for x in stories]
        stories = self.default_clean_and_remove_empty(stories)
        return [], stories

    def name(self) -> str:
        return "simple_stories"

    def file_type(self) -> str:
        return "parquet"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("SimpleStories/SimpleStories", "train")

