# Create Dataset
1. Create a virtual environment and activate it.
2. Install dependencies with `pip install -r requirements.txt`.
3. Run `python create_dataset.py` to create the dataset.
4. The dataset will be saved in the `dataset_run` directory. (Executing will always create a new folder in `dataset_run` with a new `run_id`)
**Under `run_id/complete_dataset_files` the script produces two json files. `result_dict_PreTrain.json` and `result_list_PostTrain.json`**
==`result_dict_PreTrain.json` is the final dataset for phase one training of our BabyLM==
==`result_list_PostTrain.json` will be further used during topic modeling==
Please note, even with careful implementation, this script is not 100% deterministic, due to parallelization. This will lead to problems if topics deviate to much.