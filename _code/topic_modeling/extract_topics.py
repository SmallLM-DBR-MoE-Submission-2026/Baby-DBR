import time
import itertools
import re
import json
import numpy as np
import gc

from typing import Tuple, List
from bertopic.vectorizers import ClassTfidfTransformer
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers.sentence_transformer.modules.tokenizer import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from umap import UMAP
from dataclasses import dataclass
from embedd_dataset import DatasetManager
from config import Config
from run_utils import create_run_data_folder, create_run_figure_folder, create_run_complete_data_folder

SAMPLE_SIZE = 300_000
PREDICTION_BATCH_SIZE = 100_000

CUSTOM_STOPWORDS = (
    list(ENGLISH_STOP_WORDS) + [
    'er', 'mm', 'hm', 'huh', 'ah', 'mhm', 'uhhuh', 'erm', 'um', 'oh', 'ah', 'well', 'ooh',
    'yea', 'yeah', 'alright', 'yup', 'don', 'didn', 'doesn', 'isn', 'wasn', 'aren', 'haven',
    'hasn', 'wouldn', 'couldn', 'shouldn', 'll', 've', 're', 't', 'just', 'like', 'right',
    'okay', 'well', 'now', 'see', 'look', 'looks', 'got', 'get', 'getting', 'did', 'does',
    'done', 'let', 'lets', 'come', 'came', 'went', 'going', 'gonna', 'boy', 'girl',
    'say', 'said', 'tell', 'told', 'thing', 'little', 'hafta', 'gonna', 'wanna', 'kinda',
    'sorta', 'gotta', 'lemme', 'gimme', 'ain', 'needn', 'big', 'dat', 'dis', 'won', 'really',
    'make', 'way', 'guys', 'uh', 'hey', 'cause', 'cuz', 'cos', 'thought', 'wanted', 'lot',
    'pretty', 'god', 'super', 'maybe', 'em', 'hi', 'yes', 'oh', 'yeah', 'okay', 'mean', 'want',
    'think', 'good', 'need', 'oh', 'doing', 'things', 'happened', 'better', 'sure', 'means', 'let',
    'know', 'long', 'sorry', 'has', 'been', 'it', 'ohh', 'hmhm', 'mm', 'ya', 'yuck', 'whoa', 'ye',
    # Remove mum, dad, person related words to put less focus on them since they are so frequent
    'mommy', 'daddy', 'mom', 'dad', 'mother', 'father', 'brother', 'sister', 'sis', 'bro', 'adam',
    'ross', 'caterpillar', 'sarah', 'ross', 'mark', 'mr', 'mrs', 'sir', 'people', 'man', 'guy', 'baby',
    'user', 'assistant'
    ]
)

@dataclass
class RunConfig:
    umap_n_neighbors: int
    hdbscan_min_cluster_size: int
    vectorizer_ngram_range: Tuple[int, int]
    tfidf_bm25_weighting: bool
    reduce_outliers: bool
    clustering: str
    kmeans_k: int

    def __str__(self):
        return (
            f"UMAP-{self.umap_n_neighbors}"
            f"HDBSCAN-{self.hdbscan_min_cluster_size}-"
            f"VECTORIZER-{self.vectorizer_ngram_range}-"
            f"TFIDF{self.tfidf_bm25_weighting}-"
            f"REDUCE_OUTLIERS-{self.reduce_outliers}-"
            f"CLUSTERING-{self.clustering}-"
            f"KMEANS_K-{self.kmeans_k}"
        )

runtime_test_configs = {
    "umap_n_neighbors": [15],
    "hdbscan_min_cluster_size": [100],
    "vectorizer_ngram_range": [(1, 1)],
    "tfidf_bm25_weighting": [True],
    "reduce_outliers": [True],
    "clustering": ["hdbscan"],
    "kmeans_k": [1],
}
runtime_test_configs_keys = runtime_test_configs.keys()
runtime_test_configs_values = runtime_test_configs.values()
runtime_configurations_tuple = list(itertools.product(*runtime_test_configs_values))
runtime_configurations: List[RunConfig] = []
for c_tuple in runtime_configurations_tuple:
    config_args = dict(zip(runtime_test_configs_keys, c_tuple))

    if config_args["clustering"] == "kmeans":
        if config_args["hdbscan_min_cluster_size"] != runtime_test_configs["hdbscan_min_cluster_size"][0]:
            continue
        if config_args["reduce_outliers"] != runtime_test_configs["reduce_outliers"][0]:
            continue
            
    elif config_args["clustering"] == "hdbscan":
        if config_args["kmeans_k"] != runtime_test_configs["kmeans_k"][0]:
            continue

    runtime_configurations.append(RunConfig(**config_args))

print(f"Configurations to run: {len(runtime_configurations)}")
for i, config in enumerate(runtime_configurations):
    print(f"  {i+1}. {config}")

def _run_config(c: RunConfig):

    # Run topic modeling
    run_id = str(int(time.time()))

    try:
        def clean_transcript(text) -> str:
            # Remove leading whitespace
            text = re.sub(r'^\s+', '', text).strip()
            # Remove trailing whitespace
            text = re.sub(r'\s+$', '', text).strip()
            # Remove single dot sentences
            text = re.sub(r'^\.$', '', text).strip()
            return text

        ds_full, embeddings_full, ds_to_doc_full = ds_manager.load(clean_transcript)
        ds_full_len = len(ds_full)
        sample_size = min(SAMPLE_SIZE, ds_full_len)

        print(f"NaNs in full embeddings: {np.isnan(embeddings_full).any()}")

        indices = np.random.RandomState(config.SEED).choice(ds_full_len, size=sample_size, replace=False)
        ds_train = [ds_full[i] for i in indices]
        embeddings_train = embeddings_full[indices]

        print(f"Training embeddings shape: {embeddings_train.shape}")
        print(f"NaNs in training embeddings: {np.isnan(embeddings_train).any()}")
        print(f"Infs in training embeddings: {np.isinf(embeddings_train).any()}")
        if np.isnan(embeddings_train).any():
            print("NaNs found! Indices:")
            print(np.argwhere(np.isnan(embeddings_train)))

        if c.clustering == "kmeans":
            cluster_model = KMeans(n_clusters=c.kmeans_k)
        else:
            cluster_model = HDBSCAN(
                min_cluster_size=c.hdbscan_min_cluster_size,
                metric='euclidean',
                min_samples=30,
                cluster_selection_method='leaf',
                prediction_data=True,
            )

        topic_model = BERTopic(
            calculate_probabilities=True if c.clustering == "hdbscan" else False,
            umap_model=UMAP(
                n_neighbors=c.umap_n_neighbors,
                n_components=5,
                min_dist=0.0,
                metric='cosine',
                random_state=config.SEED,
                verbose=True,
                n_jobs=6,
            ),
            hdbscan_model=cluster_model,
            vectorizer_model=CountVectorizer(
                ngram_range=c.vectorizer_ngram_range,
                stop_words=CUSTOM_STOPWORDS,
            ),
            ctfidf_model=ClassTfidfTransformer(
                bm25_weighting=c.tfidf_bm25_weighting
            ),
            verbose=True,
        )

        all_topics, _ = topic_model.fit_transform(ds_train, embeddings_train)

        del ds_train, embeddings_train
        gc.collect()

        all_topics = []
        all_probs = []
        for i in range(0, ds_full_len, PREDICTION_BATCH_SIZE):
            b_ds = ds_full[i:i + PREDICTION_BATCH_SIZE]
            b_embeddings = embeddings_full[i:i + PREDICTION_BATCH_SIZE]

            b_topics, b_probs = topic_model.transform(b_ds, b_embeddings)
            all_topics.extend(b_topics)

            if b_probs is not None:
                all_probs.extend(b_probs)
            else:
                all_probs.extend([[]] * len(b_topics))

        gc.collect()

        if c.reduce_outliers and c.clustering == "hdbscan":
            all_topics = topic_model.reduce_outliers(
                ds_full,
                all_topics,
                strategy="embeddings",
                embeddings=embeddings_full
            )
            topic_model.update_topics(ds_full, topics=all_topics)

        output_file = run_complete_data_folder_path / f"{run_id}_dataset.jsonl"
        print(f"Storing full dataset topic predictions for run {run_id} to {output_file}")

        with open(output_file, "w+", encoding="utf-8") as f:
            for sent, topic, topic_probs, doc_mapping in zip(ds_full, all_topics, all_probs, ds_to_doc_full):
                record = {
                    "doc_id": int(doc_mapping),
                    "sentence": sent,
                    "topic": int(topic),
                    "probs": topic_probs.tolist() if topic_probs is not None else []
                }
                f.write(json.dumps(record) + "\n")


        topic_info = topic_model.get_topic_info()

        ## Topic Counts
        unique_topics, topic_counts = np.unique(all_topics, return_counts=True)
        topic_counts_map = dict(zip(unique_topics, topic_counts))
        num_topics = len([t for t in unique_topics if t != -1])

        ## Calculate Noise
        noise_count = int(topic_counts_map.get(-1, 0))
        noise_ratio = 0.0 if ds_full_len <= 0 else noise_count / ds_full_len

        ## Topic Data
        topics_data = []
        non_noise_count = 0
        for index, row in topic_info.iterrows():
            topic_id = int(row['Topic'])
            actual_count = int(topic_counts_map.get(topic_id, 0))
            words = [word for word, prob in topic_model.get_topic(topic_id)]
            topics_data.append({
                "topic_id": topic_id,
                "count": actual_count,
                "keywords": words[:15]
            })
            if topic_id != -1:
                non_noise_count += actual_count

        ## Construct and store
        run_record = {
            "total_run_id": TOTAL_RUN_ID,
            "run_id": run_id,
            "data_folder": run_data_folder_path.name,
            "config_str": str(c),
            "config": {
                "umap_n_neighbors": c.umap_n_neighbors,
                "hdbscan_min_cluster_size": c.hdbscan_min_cluster_size,
                "vectorizer_ngram_range": c.vectorizer_ngram_range,
                "tfidf_bm25_weighting": c.tfidf_bm25_weighting,
                "reduce_outliers": c.reduce_outliers,
                "clustering": c.clustering,
                "kmeans_k": c.kmeans_k
            },
            "metrics": {
                "total_topics": num_topics,
                "noise_count": noise_count,
                "noise_ratio": round(noise_ratio, 4),
                "non_noise_count": non_noise_count,
                "non_noise_ratio": 0.0 if (non_noise_count + noise_count) <= 0 else round(non_noise_count / (non_noise_count + noise_count), 4),
            },
            "topics": topics_data
        }
        with open(run_data_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(run_record) + "\n")

        ## Save cluster visualizations
        cluster_fig_filename = f"{run_id}_clusters.html"
        cluster_fig = topic_model.visualize_topics()
        cluster_fig.write_html(run_figure_folder_path / cluster_fig_filename)

        hierarchy_fig_filename = f"{run_id}_hierarchy.html"
        hierarchy_fig = topic_model.visualize_hierarchy()
        hierarchy_fig.write_html(run_figure_folder_path / hierarchy_fig_filename)

        heatmap_fig_filename = f"{run_id}_heatmap.html"
        heatmap_fig = topic_model.visualize_heatmap()
        heatmap_fig.write_html(run_figure_folder_path / heatmap_fig_filename)

    except Exception as e:
        print(f"Exception in run {run_id} with config {c}: {e}")

        error_record = {
            "total_run_id": TOTAL_RUN_ID,
            "global_config": config.__dict__,
            "run_id": run_id,
            "data_folder": run_data_folder_path.name,
            "config_str": str(c),
            "config": {
                "umap_n_neighbors": c.umap_n_neighbors,
                "hdbscan_min_cluster_size": c.hdbscan_min_cluster_size,
                "vectorizer_ngram_range": c.vectorizer_ngram_range,
                "tfidf_bm25_weighting": c.tfidf_bm25_weighting,
                "reduce_outliers": c.reduce_outliers,
                "clustering": c.clustering,
                "kmeans_k": c.kmeans_k
            },
            "error": str(e)
        }
        with open(run_data_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(error_record) + "\n")
        print(f"Error in run {run_id} with config {c}: {e}")

if __name__ == "__main__":
    config = Config()

    TOTAL_RUN_ID = time.strftime("%Y%m%d-%H%M%S")

    print(f"Starting topic modeling runs with total run id {TOTAL_RUN_ID} and dataset name: {config.DATASET_NAME}")

    run_data_folder_path = create_run_data_folder(TOTAL_RUN_ID)
    run_figure_folder_path = create_run_figure_folder(TOTAL_RUN_ID)
    run_data_file_path = run_data_folder_path / config.RUN_DATA_FILE_NAME_JSONL
    run_complete_data_folder_path = create_run_complete_data_folder(TOTAL_RUN_ID)

    ds_manager = DatasetManager()
    for tmp_run_config in runtime_configurations:
        _run_config(tmp_run_config)