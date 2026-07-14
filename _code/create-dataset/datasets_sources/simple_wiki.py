import json
from typing import List, Tuple
from pandas import DataFrame
from unidecode import unidecode
from .dataset_base import DatasetBase

import re

class DSSimpleWiki(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        text = "\n".join(data[0].astype(str).tolist())
        text = re.split(r'= = =.*= = =', text)
        text = [x.replace(" \n\n", " ").replace("\n\n", " ") for x in text]
        text = self.default_clean_and_remove_empty(text)
        return [], text

    def name(self) -> str:
        return "babylm_simple_wiki"

    def file_type(self) -> str:
        return "txt"

    def fetch_and_store(self):
        # Fetch + Store
        if not self.exists():
            dataset_content = self.fetch_url("https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/raw/main/simple_wiki.train.txt")
            if not dataset_content:
                raise FileNotFoundError()
            with open(self.ds_path(), "w+", encoding="utf-8") as f:
                f.write(dataset_content.decode("utf-8"))
        # Check
        with open(self.ds_path(), "r", encoding="utf-8") as f:
            dataset = f.read()
        if not dataset:
            raise FileNotFoundError(f"Dataset {self.name()} not found")

