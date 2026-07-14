from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Any, Union, Optional, Type, Tuple, Literal

from unidecode import unidecode

from config import Config
from pathvalidate import sanitize_filename
from datasets import load_dataset
from pandas import DataFrame

import requests
import pandas as pd
import random
import statistics
import tarfile
import urllib.request
import re

class DatasetBase(ABC):

    def __init__(self, pre_sample_size: Optional[int] = None, post_sample_size: Optional[int] = None):
        self._config = Config()
        if not self.name() or not self.file_type():
            raise ValueError("Dataset name and file type must be provided.")
        self._ds_filename = sanitize_filename(f"{self.name()}.{self.file_type()}")
        self._ds_path = self._config.DATASET_FOLDER / self._ds_filename
        self._pre_sample_size = pre_sample_size
        self._post_sample_size = post_sample_size

        # Pre-filter parameters (Applied before processing, cleaning, and sampling the entries)
        self.pre_filter_min_char_length: Optional[int] = None
        self.pre_filter_max_char_length: Optional[int] = None

    def pre_filter(self, pre_filter_min_char_length: Optional[int] = None, pre_filter_max_char_length: Optional[int] = None) -> "DatasetBase":
        self.pre_filter_min_char_length = pre_filter_min_char_length
        self.pre_filter_max_char_length = pre_filter_max_char_length
        return self

    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def file_type(self) -> str:
        pass

    def is_pre_sample(self) -> bool:
        return self._pre_sample_size is not None

    def is_post_sample(self) -> bool:
        return self._post_sample_size is not None

    def process_single(self, data: List[str], stage: Literal["PreTraining", "PostTraining"], sample: Optional[int]) -> List[str]:
        print(f"----------- {stage} Processing {self.ds_path().name}")
        # Clean empty entries
        data = self.default_clean_and_remove_empty(data)
        # Pre Filter (Applied before processing, cleaning, or sampling the dataset)
        original_length = len(data)
        print(f"Original dataset ({self.ds_path().name}) size before pre-filtering: {original_length} docs")
        if self.pre_filter_min_char_length is not None:
            previous_length = len(data)
            data = [text for text in data if len(text) >= self.pre_filter_min_char_length]
            print(f"Applied pre-filtering based on min character length -> Removed {previous_length - len(data)} docs")
        if self.pre_filter_max_char_length is not None:
            previous_length = len(data)
            data = [text for text in data if len(text) <= self.pre_filter_max_char_length]
            print(f"Applied pre-filtering based on max character length -> Removed {previous_length - len(data)} docs")
        # Sample
        if sample is not None:
            random.seed(Config.SEED)
            data = random.sample(data, k=sample)
        doc_lens = [len(x.split()) for x in data]
        print(f"Final dataset ({self.ds_path().name}) size after pre-filtering {'and sampling' if self.is_post_sample() else ''}: {len(data)} docs | {sum(len(x) for x in data)} chars | {sum(doc_lens)} words (approximate split by ' ')")
        if doc_lens:
            q25, q50, q75 = statistics.quantiles(doc_lens, n=4)
            print(f"Approximate Token Dist (split by ' '): | 25%: {q25} | Median: {q50} | 75%: {q75} | Min: {min(doc_lens)} | Max: {max(doc_lens)}")
            print(f"Summary: {len(data)} Docs / {sum(len(x) for x in data)} Chars / {sum(doc_lens)} Words / {round(q50)} WITH middle 50% [{round(q25)}-{round(q75)}] Sentence Word Length")
        return data

    def process(self) -> Tuple[List[str], List[str]]:
        print(f"\n----------------- Dataset Processing {self.ds_path().name}")
        # Load Dataset
        pre_training, post_training = self._process(self.load_dataset())
        pre_training = self.process_single(pre_training, "PreTraining", self._pre_sample_size)
        post_training = self.process_single(post_training, "PostTraining", self._post_sample_size)
        print(f"----------------- Finished Dataset Processing {self.ds_path().name}\n")
        return pre_training, post_training

    @abstractmethod
    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        pass

    @abstractmethod
    def fetch_and_store(self) -> None:
        pass

    def exists(self) -> bool:
        return self._ds_path.exists()

    def ds_path(self) -> Path:
        return self._ds_path

    def load_dataset(self) -> DataFrame:
        if self.file_type() == "parquet":
            return pd.read_parquet(self.ds_path())
        elif self.file_type() == "csv":
            return pd.read_csv(self.ds_path())
        elif self.file_type() == "json":
            return pd.read_json(self.ds_path())
        elif self.file_type() == "txt":
            with open(self.ds_path(), "r", encoding="utf-8") as f:
                return DataFrame(f.readlines())
        else:
            raise ValueError(f"Unsupported file type: {self.file_type()} -> Extend to resolve this error.")

    def default_clean_and_remove_empty(self, sent: List[str]) -> List[str]:
        new_sent = []
        for text in sent:
            # Remove leading whitespace
            new_text = re.sub(r'^\s+', '', text).strip()
            # Remove trailing whitespace
            new_text = re.sub(r'\s+$', '', new_text).strip()
            # Remove single dot sentences
            new_text = re.sub(r'^\.$', '', new_text).strip()
            new_text = unidecode(new_text).encode("ascii", "ignore").decode("ascii", "ignore")
            if len(new_text.strip()) <= 0:
                continue
            new_sent.append(new_text)
        return new_sent

    # Dataset provider specific
    def fetch_and_store_hf_dataset(self, name: str, split_name: str, config_name: Optional[str] = None, trust_remote_code: bool=False) -> DataFrame:
        # Fetch + Store
        if not self.exists():
            load_dataset(name, config_name, split=split_name, trust_remote_code=trust_remote_code).to_parquet(self.ds_path())
        # Check
        dataset = pd.read_parquet(self.ds_path())
        return dataset

    def fetch_and_unpack_tar_gz(self, link: str):
        pack_destination_path = self._config.TMP_DATASET_FOLDER_PATH / f"{self.name()}.tar.gz"
        unpack_destination_path = self._config.TMP_DATASET_FOLDER_PATH / f"{self.name()}"
        urllib.request.urlretrieve(link, pack_destination_path)
        tarfile.open(pack_destination_path).extractall(unpack_destination_path)
        return unpack_destination_path

    def fetch_url(self, url: str):
        return requests.get(url).content