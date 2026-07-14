import json
import sys
import numpy as np
import re
import pandas as pd
from config import Config
from collections import Counter, defaultdict

pd.set_option('display.max_columns', None)

config = Config()

# 1. Select RUN_ID
if not config.RUN_DATA_FOLDER_PATH.exists():
    sys.exit(f"Error: {config.RUN_DATA_FOLDER_PATH} does not exist.")

run_folders = [f for f in config.RUN_DATA_FOLDER_PATH.iterdir() if f.is_dir()]
if not run_folders:
    sys.exit("No run folders found.")

print("Available Runs:")
for i, folder in enumerate(run_folders):
    print(f"[{i}] {folder.name}")

try:
    run_idx = int(input("Select a run number: "))
    RUN_ID = run_folders[run_idx].name
except (ValueError, IndexError):
    sys.exit("Invalid selection. Exiting.")

# 2. Select Dataset (INSTANCE_RUN_ID)
complete_data_folder = config.RUN_DATA_FOLDER_PATH / RUN_ID / config.RUN_COMPLETE_DATA_FILE_FOLDER_NAME
if not complete_data_folder.exists():
    sys.exit(f"Error: {complete_data_folder} does not exist.")

dataset_files = [
    f for f in complete_data_folder.iterdir()
    if f.is_file() and re.match(r"^\d+_dataset\.jsonl$", f.name)
]

if not dataset_files:
    sys.exit("No matching dataset files found.")

print(f"\nAvailable Datasets in {RUN_ID}:")
for i, f in enumerate(dataset_files):
    print(f"[{i}] {f.name}")

try:
    ds_idx = int(input("Select a dataset number: "))
    COMPLETE_DATASET_NAME = dataset_files[ds_idx].name
    INSTANCE_RUN_ID = COMPLETE_DATASET_NAME.split('_')[0]
except (ValueError, IndexError):
    sys.exit("Invalid selection. Exiting.")

run_data_folder = config.RUN_DATA_FOLDER_PATH / RUN_ID
run_data_jsonl = run_data_folder / "data.jsonl"
selected_dataset_path = run_data_folder / config.RUN_COMPLETE_DATA_FILE_FOLDER_NAME / COMPLETE_DATASET_NAME
P_THRESHOLD = 0.7

WRITE_DATASET = True
WRITE_DATASET_PATH = run_data_folder / config.RUN_COMPLETE_DATA_FILE_FOLDER_NAME / f"{INSTANCE_RUN_ID}_PROCESSED_dataset.jsonl"

df = pd.read_json(f"{selected_dataset_path}", lines=True)
total_unique_topics = df[df["topic"] != -1]["topic"].nunique()

topic_grouping_list = [
    [
        # 1. Math, Physics, Earth Science, Chemistry, Space
        # Specializes in: Hard sciences, equations, chemical compounds, climate change, geology, and astronomy.
        [1, 9, 33, 44, 56, 65, 67, 76, 80, 98, 99, 100, 104, 112, 118, 129, 150, 160, 178, 179, 181, 185, 188] + [88],

        # 2. Technology, Business, and Economy
        # Specializes in: Software, web security, computing, career advice, personal finance, and market economics.
        [10, 15, 19, 41, 49, 60, 94, 134, 137, 158, 159, 172, 177, 182] + [],

        # 3. Health, Medicine, and Anatomy
        # Specializes in: Physical biology, diseases, mental health, psychology, diet, and sleep hygiene.
        [11, 30, 37, 47, 51, 53, 63, 71, 74, 79, 81, 85, 121, 127, 135, 154, 161, 180, 197] + [14],

        # 4. Nature, Zoology, and Botany
        # Specializes in: Wild animals, household pets, marine biology, insects, and ecological conservation.
        [3, 24, 26, 28, 38, 73, 82, 89, 93, 97, 101, 110, 115, 124, 126, 131, 140, 149, 152, 164, 166, 187, 190] + [170, 176],

        # 5. History, Geography, and Law
        # Specializes in: Government functions, legal rights, historical wars, cities, and demographics.
        [2, 21, 29, 52, 64, 69, 72, 78, 107, 122, 125, 146, 151, 165, 183, 191, 192, 130] + [108],

        # 6. Education, Language, and Arts
        # Specializes in: Schooling, university studies, reading comprehension, linguistics, painting, and music theory.
        [20, 32, 40, 43, 84, 90, 95, 106, 123, 136, 173, 174, 175, 186, 194, 195, 196] + [],

        # 7. Entertainment, Sports, and Gaming
        # Specializes in: Movies, pop culture, competitive athletics, video games, and recreational activities.
        [25, 31, 42, 46, 54, 86, 91, 92, 105, 113, 114, 117, 142, 156, 169, 171] + [6],

        # 8. Everyday Life, Home, and Transport
        # Specializes in: Cooking recipes, fashion, family events, DIY crafts, aviation, and driving.
        [0, 7, 50, 61, 75, 77, 87, 109, 116, 120, 128, 138, 139, 143, 148, 155, 157, 162, 167] + [144],

        # 9. Interpersonal Communication & Society
        # Specializes in: Empathy, social advice, emotional dialogue, relationship building, and societal issues.
        [13, 27, 35, 39, 66, 83, 96, 102, 133, 163, 168, 184, 189] + [55],

        # 10. Fantasy, Adventure, & Historical Fiction
        # Specializes in: World-building, magic, knights, early settlers, maritime adventures, and historical storytelling.
        [8, 17, 22, 45, 48, 119, 132, 141, 193] + [],

        # 11. Contemporary Fiction & Character Dialogue
        # Specializes in: Modern storytelling, specific character interactions, named personas, and narrative pacing.
        [4, 5, 12, 16, 18, 23, 34, 36, 57, 58, 59, 62, 68, 70, 103, 111, 145, 147, 153] + []
    ]
]

merge_topic_list = topic_grouping_list[0]

print("===> Config")
print(json.dumps(topic_grouping_list))

topics = set()

if len(set(x for y in merge_topic_list for x in y)) != total_unique_topics:
    raise ValueError("Merge topic list does not cover all unique topics in the dataset")
merge_topic_map = {}
for i, topic_list in enumerate(merge_topic_list):
    merge_topic_map.update({k: i for k in topic_list})
    topics.add(i)

def merge_topic_probs(old_probs):
    probs = np.array(old_probs)
    new_probs = []
    for i, topic_list in enumerate(merge_topic_list):
        new_probs.append(probs[topic_list].sum())
    return np.array(new_probs)
def merge_topic_occurrence(old_topic_id):
    if old_topic_id == -1:
        return -1
    elif old_topic_id not in merge_topic_map:
        raise ValueError(f"Topic id {old_topic_id} not found in topic occurrence count map")
    else:
        return merge_topic_map[old_topic_id]
def top_p_selection(probs, probs_argsort):
    sorted_probs = probs[probs_argsort]
    cum_probs = np.cumsum(sorted_probs)
    ar = np.where(cum_probs >= P_THRESHOLD)
    if len(ar[0]) > 0:
        return ar[0][0] + 1
    else:
        return 1
df["probs"] = df["probs"].apply(merge_topic_probs)
df["topic"] = df["topic"].apply(merge_topic_occurrence)
df["topic_probs_argsort"] = df["probs"].apply(lambda x: np.argsort(x)[::-1])
df["top_p_count"] = df.apply(lambda row: top_p_selection(row["probs"], row["topic_probs_argsort"]), axis=1)

if WRITE_DATASET and WRITE_DATASET_PATH:
    df.to_json(WRITE_DATASET_PATH, orient="records", lines=True)

print("===> Expert choice rank count")
topic_count_map = defaultdict(Counter)
for i, row in df[df["topic"] != -1].iterrows():
    top_p_count = row["top_p_count"]
    selected_topic_ids = row["topic_probs_argsort"][:top_p_count]
    for i, topic_id in enumerate(selected_topic_ids):
        counter = topic_count_map[int(topic_id)]
        counter[int(i+1)] += 1
print("Topic count choice number map (What topic receives how many sentences as what choice number):")
for topic_id in sorted(topic_count_map.keys()):
    choices = [
        f"Choice #{choice_num}: {count} {'sentence' if count == 1 else 'sentences'}"
        for choice_num, count in sorted(topic_count_map[topic_id].items())
    ]
    print(f"Topic {topic_id}: {', '.join(choices)}")

expert_choice_counts = Counter()
for _, v in topic_count_map.items():
    for k, vv in v.items():
        expert_choice_counts[k] += vv
print("===> Expert choice count index (Excluding -1 topic)")
expert_choice_counts_base = expert_choice_counts[1] if 1 in expert_choice_counts else 1
for k, v in expert_choice_counts.items():
    print(f"- {k}'t Choice: {v} | {round(v / expert_choice_counts_base * 100, 2)}%")


df["first_choice_expert"] = df["topic_probs_argsort"].apply(lambda x: x[0])
first_choice_counts = df[df["topic"] != -1]["first_choice_expert"].value_counts().sort_index()
mean_docs = first_choice_counts.mean()
median_docs = first_choice_counts.median()
std_docs = first_choice_counts.std()
print(f"===> Primary Expert Distribution (1st Choice) | Mean: {mean_docs:.2f} | Median: {median_docs:.2f} | Std Dev: {std_docs:.2f}")
total_valid_sentences = first_choice_counts.sum()
print("Percentage of dataset assigned to each Expert as the #1 choice:")
for expert_id, count in first_choice_counts.items():
    percentage = (count / total_valid_sentences) * 100
    print(f"  - Expert {expert_id}: {count} docs ({percentage:.2f}%)")


print("===> Average Top-1 Probability per Expert")
df["first_choice_prob"] = df.apply(lambda row: row["probs"][row["first_choice_expert"]], axis=1)
confidence_stats = df[df["topic"] != -1].groupby("first_choice_expert")["first_choice_prob"].agg(['mean', 'median', 'std'])
print("How confident is the model when assigning a sentence to each Expert?")
for expert_id, row in confidence_stats.iterrows():
    print(f"- Expert {expert_id}: Mean Prob = {row['mean']:.4f} | Median Prob = {row['median']:.4f} | Std = {row['std']:.4f}")


print("===> Top-2 Expert Co-occurrence")
co_occurrence = defaultdict(int)
multi_choice_df = df[(df["topic"] != -1) & (df["top_p_count"] >= 2)]
for _, row in multi_choice_df.iterrows():
    top_2 = tuple(sorted(row["topic_probs_argsort"][:2]))
    co_occurrence[top_2] += 1
print("Most frequent pairs of Experts sharing routing duties (Top 2 choices):")
sorted_co_occurrence = sorted(co_occurrence.items(), key=lambda item: item[1], reverse=True)
for pair, count in sorted_co_occurrence:
    print(f"- Experts {pair[0]} & {pair[1]}: {count} times")


print("===> Sentence Length vs. Routing Difficulty ===")
df["word_count"] = df["sentence"].apply(lambda x: len(str(x).split()))
length_stats = df[df["topic"] != -1].groupby("top_p_count")["word_count"].agg(['mean', 'median', 'count'])
print("Does sentence length increase the number of routing choices needed?")
print("Choices Needed | Mean Word Count | Median Word Count | Total Sentences")
for choices, row in length_stats.iterrows():
    print(f"{choices:<14} | {row['mean']:<15.2f} | {row['median']:<17.1f} | {int(row['count'])}")

print("\n===> Random Samples per Aggregated Topic ===")
NUM_SAMPLES = 10
valid_topics_df = df[df["topic"] != -1]
aggregated_topics = sorted(valid_topics_df["topic"].unique())

for t_id in aggregated_topics:
    print(f"===> Aggregated Topic {t_id} Samples")
    topic_subset = valid_topics_df[valid_topics_df["topic"] == t_id]
    samples = topic_subset.sample(n=min(NUM_SAMPLES, len(topic_subset)), random_state=42)
    for idx, sentence in enumerate(samples["sentence"], start=1):
        clean_sentence = str(sentence).replace('\n', ' ').strip()
        print(f" {idx:2d}. {clean_sentence}")

print("===> Merged Topic Keywords")
topic_keywords_map = {}
with open(run_data_jsonl, 'r', encoding='utf-8') as f:
    for line in f:
        run_data = json.loads(line)
        if run_data.get("run_id") == INSTANCE_RUN_ID:
            for t in run_data.get("topics", []):
                topic_keywords_map[t["topic_id"]] = t["keywords"]
            break
for group_idx, sub_topics in enumerate(merge_topic_list):
    merged_keywords = set()
    for t_id in sub_topics:
        if t_id in topic_keywords_map:
            merged_keywords.update(topic_keywords_map[t_id])
    merged_keywords = {k for k in merged_keywords if k.strip()}
    print(f"Group {group_idx} (Original Topics: {sub_topics}):")
    print(f"Keywords: {', '.join(sorted(merged_keywords))}")
