import json
from concurrent.futures.process import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple, Callable, Optional, List, Any

import numpy as np
import pysbd
import random

from datasets import load_dataset
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from config import EmbeddingModelName
from config import Config
from device import get_device
from tqdm import tqdm


class EmbeddingModelConfig(BaseModel):
    name: EmbeddingModelName
    is_sample: bool
    seed: int
    sample_size: int
    break_documents_into_sequences: bool
    sequence_break_length: Optional[int]


def segment_text(text):
    return pysbd.Segmenter(language="en", clean=False).segment(text)

def process_document(args):
    i, doc, sequence_break_length = args
    result = []

    if sequence_break_length:
        tmp_acc_length = 0
        tmp_sequence = ""

        for sent in segment_text(doc):
            if not sent:
                continue

            tmp_sequence += sent
            tmp_acc_length += len(sent)

            if tmp_acc_length > sequence_break_length:
                result.append((tmp_sequence, i))
                tmp_acc_length = 0
                tmp_sequence = ""

        if len(tmp_sequence) > 0:
            result.append((tmp_sequence, i))

    else:
        for sent in segment_text(doc):
            result.append((sent, i))

    return result


class DatasetManager:

    def __init__(self):
        self.config = Config()
        self._cached_load: Any = None

    def _get_embedded_dataset_path(self, config: EmbeddingModelConfig) -> Path:
        name = config.name.name
        is_sample = "S" if config.is_sample else "N"
        sample_size = f"{config.sample_size}" if config.is_sample else ""
        document_sentence_segmentation = "DSS" if config.break_documents_into_sequences else "NDSS"
        return self.config.EMBEDDED_DATASET_PATH / f"{name}_{is_sample}_{config.seed}_{sample_size}_{document_sentence_segmentation}.npy"

    def _load_embedded_dataset(self, config: EmbeddingModelConfig) -> np.ndarray:
        if not self._exists_embedded_dataset(config):
            raise FileNotFoundError(f"Embedded dataset not found for config: {config}")
        path = self._get_embedded_dataset_path(config)
        return np.load(path)

    def _exists_embedded_dataset(self, config: EmbeddingModelConfig) -> bool:
        return self._get_embedded_dataset_path(config).exists()

    def _store_embedded_dataset(self, config: EmbeddingModelConfig, data: np.ndarray) -> Path:
        path = self._get_embedded_dataset_path(config)
        np.save(path, data)
        return path

    def load(self, transform_entry: Optional[Callable[[str], str]]) -> Tuple[List[str], np.ndarray, List[int]]:
        if not self._cached_load:
            # Creating config
            c = EmbeddingModelConfig(
                is_sample=self.config.SAMPLE,
                seed=self.config.SEED,
                sample_size=self.config.SAMPLE_SIZE,
                name=self.config.EMBEDDING_MODEL_NAME,
                break_documents_into_sequences=self.config.BREAK_DOCUMENTS_INTO_SEQUENCES,
                sequence_break_length=self.config.SEQUENCE_BREAK_LENGTH,
            )
            # Loading dataset
            ds_list = []
            with open(self.config.LOCAL_RAW_DATASET / self.config.DATASET_NAME, "r") as f:
                ds_list = json.loads(f.read())
            if not isinstance(ds_list, List) or len(ds_list) <= 0:
                raise RuntimeError(f"Dataset not found.")
            # Sample dataset
            if c.is_sample and c.seed:
                random.seed(c.seed)
                ds_list = random.sample(ds_list, k=c.sample_size)
            # Segment documents to sentences
            if c.break_documents_into_sequences:
                tmp_ds_list = []
                tasks = [(i, doc, c.sequence_break_length) for i, doc in enumerate(ds_list)]
                with ProcessPoolExecutor() as executor:
                    results = list(tqdm(executor.map(process_document, tasks), total=len(tasks)))
                for result in results:
                    tmp_ds_list.extend(result)

                ds_list = tmp_ds_list
            else:
                ds_list = [(sent, i) for i, sent in tqdm(enumerate(ds_list))]

            # Transform entries in arbitrary ways
            if transform_entry is not None:
                ds_list = [(transform_entry(sent), doc) for sent, doc in ds_list]

            # Filter dataset and remove empty entries
            ds_list = [(sent, doc) for sent, doc in ds_list if len(sent.strip()) > 0]

            # Create dataset embeddings if they do not exist yet
            if not self._exists_embedded_dataset(c):
                print(f"Creating embeddings with device {get_device()}...")
                e = SentenceTransformer(
                    self.config.EMBEDDING_MODEL_NAME.value,
                    device=get_device(),
                ).encode(
                    [sent for sent, _ in ds_list],
                    show_progress_bar=True,
                    convert_to_tensor=False,
                    batch_size=self.config.EMBEDDING_GENERATION_BATCH_SIZE
                )
                self._store_embedded_dataset(c, e)

            # Load dataset embeddings
            print("Loading embedded dataset...")
            self._cached_load = ([sent for sent, doc in ds_list], self._load_embedded_dataset(c), [doc for sent, doc in ds_list])
        return self._cached_load
