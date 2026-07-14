from typing import List, Tuple
from pandas import DataFrame
from .dataset_base import DatasetBase

import re

class DSDailyDialog(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        dialogs = data["dialog"].tolist()
        joined_dialogs = ["".join(d) for d in dialogs]

        mapping = {
            ord('“'): '"', ord('”'): '"',
            ord('‘'): "'", ord('’'): "'",
            ord('—'): '-', ord('–'): '-',
            ord('£'): 'GBP', ord('¥'): 'JPY',
            ord('°'): 'deg', ord('′'): "'",
            ord('。'): '.', ord('、'): ','
        }
        cleaned_data = [dialog.translate(mapping) for dialog in joined_dialogs]

        # remove whitespace in front of symbols
        cleaned_data = [re.sub(r"\s+([,.?!;:])", r"\1", dialog) for dialog in cleaned_data]

        # remove whitespace before and after apostrophes
        cleaned_data = [re.sub(r"\s+'\s+", r"'", dialog) for dialog in cleaned_data]

        # replace multiple whitespaces with one
        cleaned_data = [re.sub(r"\s+", " ", dialog) for dialog in cleaned_data]

        cleaned_data = self.default_clean_and_remove_empty(cleaned_data)

        cleaned_data = [dialog.strip() for dialog in cleaned_data if len(dialog.strip()) > 0]

        return list(set(cleaned_data)), []

    def name(self) -> str:
        return "openrl_daily_dialog"

    def file_type(self) -> str:
        return "parquet"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("OpenRL/daily_dialog", "train")

