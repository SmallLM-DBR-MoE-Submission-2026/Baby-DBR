# Topic Modeling
1. Create a virtual environment and activate it.
2. Install dependencies with `pip install -r requirements.txt`.
3. Move the `result_list_PostTrain.json` file from the dataset creation step into the `topic_modeling/local_dataset` directory.
4. Run the topic modeling script with `python extract_topics.py`
5. The script will generate a `run_data/{run_id}` folder
6. Run the analysis/topic grouping script `python run_complete_dataset_analytics.py` which will prompt for selection of the correct input dataset and generate the `{run_id}_PROCESSED_dataset.jsonl` file.
==`{run_id}_PROCESSED_dataset.jsonl` is the final dataset used for phase two training of our BabyLM==