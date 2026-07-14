from typing import List, Tuple

from pandas import DataFrame

from .dataset_base import DatasetBase

def _clean_sent(sent: str) -> str:
    sent = sent.replace("[S]", "")
    sent = sent.replace("[E]", "")
    return sent

class DSEverydayLanguageCorpus(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        sents = data["text"]
        cleaned_sents = self.default_clean_and_remove_empty(sents)
        cleaned_sents = [_clean_sent(sent) for sent in cleaned_sents]
        cleaned_sents = [sent.strip() for sent in cleaned_sents if len(sent.strip()) > 0]
        return cleaned_sents, []

    def name(self) -> str:
        return "everyday_language_corpus_deduped"

    def file_type(self) -> str:
        return "parquet"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("MultivexAI/Everyday-Language-Corpus-deduped", "train")

