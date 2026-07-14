# BabyLM Strict-Small

**Licenses***
Dataset licenses are included in the `_datasets/dataset_licenses.pdf` file and further explained in `_datasets/README.md`.

**Prepare Dataset**
1. Download the latest datasets from the repository in _datasets using git lfs.
2. Unzip the main dataset (e.g., 22_05_2026.zip)
3. [Option 1]. Copy `20260521-185306/dataset_archive/result_dict_PreTrain.json` from the unpacked zip into `_code/babylm-train/raw_data/` and rename it to `basic_ds.jsonl`.
3. [Option 2]. Copy the dataset for phase one, where creation is described in [Create Dataset README](../create-dataset/README.md) and rename it to `basic_ds.jsonl`.
4. [Option 1] Copy `20260521-185306/complete_data/1779389835_PROCESSED_dataset.jsonl` from the unpacked zip into `_code/babylm-train/raw_data/` and rename it to `experts_processed_ds.jsonl`.
4. [Option 2] Copy the dataset for phase two, where creation is described in [Topic Modeling README](../topic_modeling/README.md) and rename it to `experts_processed_ds.jsonl`.
5. [Option 1] Unzip the synthetic dataset (e.g., `generated_ds_deepseek_deepseek-v4-flash_20260614_194823.zip`). Copy `generated_ds_deepseek_deepseek-v4-flash_20260614_194823.jsonl` from the unpacked zip into `_code/babylm-train/raw_data/` and rename it to `basic_fill_ds.jsonl`.
5. [Option 2] Generate your own fill dataset described in [Generate Synthetic Dataset README](../synthetic-dataset/README.md). Copy the dataset into `_code/babylm-train/raw_data/` and rename it to `basic_fill_ds.jsonl`.

**Training**

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Run `python -m scripts.train --config scripts/llama_moe_config.json`.
4. Run `python -m scripts.train --zip_sweep_config <<zip_sweep_config_file>>` for the zipped MoE ablation sweep.

**Evaluation (fast subset)**

1. Clone the official evaluation repo next to this repo.
2. Change into `babylm-eval/strict`.
3. Use the same virtual environment used for training and install missing eval dependencies with `python -m pip install statsmodels==0.14.4 patsy==1.0.1`.
4. Download eval data with `python -m scripts.download_evals`.
5. Unzip EWoK fast with `unzip -P BabyLM2025 evaluation_data/fast_eval/ewok_fast.zip`.
6. Run:
```
bash scripts/eval_zero_shot_fast.sh "../../babylm-challenge/_code/babylm-train/outputs/RUN_ID/llama_moe-expert-{run_id}" main causal
```
7. Print results with `python scripts/print_results_table.py`.

