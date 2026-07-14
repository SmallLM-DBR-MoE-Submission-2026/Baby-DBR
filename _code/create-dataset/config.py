from pathlib import Path


class Config:
    DATASET_FOLDER: Path = Path(__file__).parent / "dataset"
    RUN_DATA_FOLDER_PATH: Path = Path(__file__).parent / "dataset_run"
    TMP_DATASET_FOLDER_PATH: Path = Path(__file__).parent / "tmp_dataset"
    FIGURE_FOLDER_NAME: str = "figures"
    RUN_COMPLETE_DATA_FILE_FOLDER_NAME: str = "complete_data_files"
    SEED: int = 4563
