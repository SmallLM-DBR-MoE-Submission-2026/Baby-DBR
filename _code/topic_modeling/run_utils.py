from pathlib import Path

from config import Config

config = Config()

def create_run_data_folder(total_run_id: str) -> Path:
    run_data_folder = config.RUN_DATA_FOLDER_PATH / total_run_id
    run_data_folder.mkdir(parents=True, exist_ok=True)
    return run_data_folder

def create_run_figure_folder(total_run_id: str) -> Path:
    run_figure_folder = config.RUN_DATA_FOLDER_PATH / total_run_id / config.FIGURE_FOLDER_NAME
    run_figure_folder.mkdir(parents=True, exist_ok=True)
    return run_figure_folder

def create_run_complete_data_folder(total_run_id: str) -> Path:
    run_complete_data_folder = config.RUN_DATA_FOLDER_PATH / total_run_id / config.RUN_COMPLETE_DATA_FILE_FOLDER_NAME
    run_complete_data_folder.mkdir(parents=True, exist_ok=True)
    return run_complete_data_folder