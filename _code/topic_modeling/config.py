from enum import Enum
from pathlib import Path
from typing import Optional


class EmbeddingModelName(Enum):
    OCTEN_0_8_B = "Octen/Octen-Embedding-0.6B"
    ALL_MINILM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"


class Config:
    BREAK_DOCUMENTS_INTO_SEQUENCES: bool = True
    SEQUENCE_BREAK_LENGTH: Optional[int] = 32 * 5     # If none breaks after every single sentence.
    DATASET_NAME: str = "result_list_PostTrain.json"
    LOCAL_RAW_DATASET: Path = Path(__file__).parent / "local_dataset"
    RUN_DATA_FOLDER_PATH: Path = Path(__file__).parent / "run_data"
    FIGURE_FOLDER_NAME: str = "charts"
    EMBEDDED_DATASET_PATH: Path = Path(__file__).parent / "embedded_dataset"
    RUN_DATA_FILE_NAME_JSONL: str = "data.jsonl"
    RUN_COMPLETE_DATA_FILE_FOLDER_NAME: Path = "complete_data"
    SEED: int = 4327856
    SAMPLE: bool = False
    SAMPLE_SIZE: int = 1_000_000
    EMBEDDING_MODEL_NAME: EmbeddingModelName = EmbeddingModelName.ALL_MINILM_L6_V2
    EMBEDDING_GENERATION_BATCH_SIZE: int = 32
