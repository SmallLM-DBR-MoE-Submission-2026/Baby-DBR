# Generate the synthetic dataset
1. To generate the synthetic dataset, you need to set the environment variable `OPENROUTER_API_KEY`
2. Run `python create-data.py` and the script will start generating the synthetic dataset using the API key provided.
3. The results are generated at `results/generated_ds_{model_name}_{timestamp}.jsonl`
==`results/generated_ds_{model_name}_{timestamp}.jsonl` is the final dataset for phase one extension used during training of our BabyLM==
