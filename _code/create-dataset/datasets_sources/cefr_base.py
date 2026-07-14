from typing import List
from .dataset_base import DatasetBase
from pandas import DataFrame

class CefrBaseDataset(DatasetBase):
    
    def _process(self, data: DataFrame) -> List[str]:
        docs = data["text"].tolist()
        levels = data["cefr_level"].tolist()

        base_train = []
        post_train = []

        for doc, level in zip(docs, levels):
            if level.startswith("A") or level.startswith("B1"):
                base_train.append(doc)
            else:
                post_train.append(doc)

        base_train = self.default_clean_and_remove_empty(base_train)
        base_train = [self.clean_cefr_doc(doc) for doc in base_train]

        post_train = self.default_clean_and_remove_empty(post_train)
        post_train = [self.clean_cefr_doc(doc) for doc in post_train]

        print(f"Total docs: {len(docs)}")
        print(f"unique levels: {set(levels)}")
        print(f"Base train (A1, A2, B1) docs: {len(base_train)}")
        print(f"Post train docs: {len(post_train)}")

        return base_train, post_train

    def clean_cefr_doc(self, doc: str) -> str:
        return doc

    def file_type(self) -> str:
        return "parquet"