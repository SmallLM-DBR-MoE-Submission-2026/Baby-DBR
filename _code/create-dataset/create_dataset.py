import json
from typing import Optional

import textdescriptives as td
import pandas as pd

from pandas import DataFrame

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

import spacy
nlp = spacy.load("en_core_web_sm")
nlp.add_pipe("textdescriptives/descriptive_stats")
nlp.add_pipe("textdescriptives/readability")
nlp.add_pipe("textdescriptives/information_theory")

from uuid import uuid4
from tqdm import tqdm
from datetime import datetime
import data_profiling

from run_utils import create_run_data_folder, create_run_complete_data_folder
from datasets_sources.facebook_empathetic_dialogues import DSFacebookEmpatheticDialogues
from datasets_sources.openai_gsm8k import DSOpenAIGSM8K
from datasets_sources.everyday_language_corpus import DSEverydayLanguageCorpus
from datasets_sources.gutenberg import DSGutenberg
from datasets_sources.simple_wiki import DSSimpleWiki
from datasets_sources.daily_dialog import DSDailyDialog
from datasets_sources.finweb_edu import DSFinWebEdu
from datasets_sources.simple_stories import DSSimpleStories
from datasets_sources.wikihow_cleaned import DSWikiHowCleaned
from datasets_sources.cefr_all import DSCefrSPDataset, DSCefrReadmeDataset, DSCefrAsagDataset, DSCefrIcle500Dataset, DSCefrElgDataset, DSCefrCambridgeExamsDataset

RUN_ID = str(int(datetime.now().timestamp())) + "-" + str(uuid4())
run_data_folder_path = create_run_data_folder(RUN_ID)
run_complete_data_folder_path = create_run_complete_data_folder(RUN_ID)

ENGLISH_AVG_WORD_CHAR_LENGTH = 5

sources = [
    DSFinWebEdu(post_sample_size=12000).pre_filter(pre_filter_min_char_length=30*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSEverydayLanguageCorpus().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSDailyDialog().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSWikiHowCleaned(post_sample_size=6000).pre_filter(pre_filter_min_char_length=50 * ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512 * ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSOpenAIGSM8K(post_sample_size=5000).pre_filter(pre_filter_min_char_length=10 * ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512 * ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSSimpleStories(post_sample_size=5000).pre_filter(pre_filter_min_char_length=30 * ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512 * ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSSimpleWiki().pre_filter(pre_filter_min_char_length=30*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSGutenberg(post_sample_size=21000).pre_filter(pre_filter_min_char_length=30 * ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512 * ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSFacebookEmpatheticDialogues(post_sample_size=10000).pre_filter(pre_filter_min_char_length=10 * ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512 * ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSCefrSPDataset().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSCefrReadmeDataset().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSCefrAsagDataset().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSCefrIcle500Dataset().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSCefrElgDataset().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
    DSCefrCambridgeExamsDataset().pre_filter(pre_filter_min_char_length=0*ENGLISH_AVG_WORD_CHAR_LENGTH, pre_filter_max_char_length=512*ENGLISH_AVG_WORD_CHAR_LENGTH),
]

def analyze_dataset(df: DataFrame, ds_name: str) -> Optional[DataFrame]:
    if df.empty:
        return None
    text = df["text"].tolist()
    source_labels = df["source"].tolist()
    # Enrich docs and add source label
    metrics = [
        "text",
        "n_tokens",
        "proportion_unique_tokens",
        "lix",
        "per_word_perplexity"
    ]
    enriched_docs = td.extract_df(tqdm(nlp.pipe(text), total=len(text), desc=f"Enriching dataset analytics {ds_name}"),include_text=True)
    final_enriched_docs = enriched_docs[metrics].copy()
    per_word_complexity_upper_limit = final_enriched_docs["per_word_perplexity"].quantile(0.75)
    final_enriched_docs["per_word_perplexity"] = final_enriched_docs["per_word_perplexity"].clip(upper=per_word_complexity_upper_limit)
    final_enriched_docs["source"] = source_labels
    final_enriched_docs["difficulty_score"] = (
        (final_enriched_docs["lix"] - final_enriched_docs["lix"].min()) / (final_enriched_docs["lix"].max() - final_enriched_docs["lix"].min()) +
        (final_enriched_docs["per_word_perplexity"] - final_enriched_docs["per_word_perplexity"].min()) / (final_enriched_docs["per_word_perplexity"].max() - final_enriched_docs["per_word_perplexity"].min())
    )
    # Create ds .html analytics
    profile = data_profiling.ProfileReport(final_enriched_docs, title="DS Report")
    profile.to_file(run_data_folder_path / f"dataset_report_{ds_name}.html")
    return final_enriched_docs

def write_dataset(ds: DataFrame, ds_name: str):
    # Store the dataset to disk in list and json format
    with open(run_complete_data_folder_path / f"result_dict_{ds_name}.json", "w") as f:
        f.write(ds.to_json(orient="records", lines=True))
    with open(run_complete_data_folder_path / f"result_list_{ds_name}.json", "w") as f:
        f.write(json.dumps(ds["text"].to_list(), indent=4))

pre_train_ds = DataFrame()
post_train_ds = DataFrame()
for source in sources:
    source.fetch_and_store()
    pre_train_ds_tmp, post_train_ds_tmp = source.process()
    if pre_train_ds_tmp:
        pre_train_ds = pd.concat([pre_train_ds, DataFrame({"text": pre_train_ds_tmp, "source": ([source.name()]*len(pre_train_ds_tmp))})], ignore_index=True)
    if post_train_ds_tmp:
        post_train_ds = pd.concat([post_train_ds, DataFrame({"text": post_train_ds_tmp, "source": ([source.name()]*len(post_train_ds_tmp))})], ignore_index=True)

final_pre_train = analyze_dataset(pre_train_ds, "PreTrain")
if final_pre_train is not None:
    write_dataset(final_pre_train, "PreTrain")

final_post_train = analyze_dataset(post_train_ds, "PostTrain")
if final_post_train is not None:
    write_dataset(final_post_train, "PostTrain")
