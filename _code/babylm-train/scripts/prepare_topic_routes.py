#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

TOPIC_GROUPS = [
    [1, 9, 33, 44, 56, 65, 67, 76, 80, 98, 99, 100, 104, 112, 118, 129, 150, 160, 178, 179, 181, 185, 188, 88],
    [10, 15, 19, 41, 49, 60, 94, 134, 137, 158, 159, 172, 177, 182],
    [11, 30, 37, 47, 51, 53, 63, 71, 74, 79, 81, 85, 121, 127, 135, 154, 161, 180, 197, 14],
    [3, 24, 26, 28, 38, 73, 82, 89, 93, 97, 101, 110, 115, 124, 126, 131, 140, 149, 152, 164, 166, 187, 190, 170, 176],
    [2, 21, 29, 52, 64, 69, 72, 78, 107, 122, 125, 146, 151, 165, 183, 191, 192, 130, 108],
    [20, 32, 40, 43, 84, 90, 95, 106, 123, 136, 173, 174, 175, 186, 194, 195, 196],
    [25, 31, 42, 46, 54, 86, 91, 92, 105, 113, 114, 117, 142, 156, 169, 171, 6],
    [0, 7, 50, 61, 75, 77, 87, 109, 116, 120, 128, 138, 139, 143, 148, 155, 157, 162, 167, 144],
    [13, 27, 35, 39, 66, 83, 96, 102, 133, 163, 168, 184, 189, 55],
    [8, 17, 22, 45, 48, 119, 132, 141, 193],
    [4, 5, 12, 16, 18, 23, 34, 36, 57, 58, 59, 62, 68, 70, 103, 111, 145, 147, 153],
]

DEFAULT_INPUT = Path(
    "../../_datasets/22_05_2026/20260521-185306/complete_data/1779389835_dataset.jsonl"
)
DEFAULT_OUTPUT = Path("data/processed/posttrain_topic_routed.jsonl")


def build_topic_to_expert():
    topic_to_expert = {}
    for expert_id, topic_ids in enumerate(TOPIC_GROUPS):
        for topic_id in topic_ids:
            topic_to_expert[topic_id] = expert_id
    return topic_to_expert


def merge_probs(probs):
    return [
        sum(probs[topic_id] for topic_id in topic_ids if topic_id < len(probs))
        for topic_ids in TOPIC_GROUPS
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    topic_to_expert = build_topic_to_expert()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with args.input.open(encoding="utf-8") as source, args.output.open(
        "w",
        encoding="utf-8",
    ) as target:
        for line in source:
            record = json.loads(line)
            topic_id = int(record["topic"])
            if topic_id == -1:
                continue
            if topic_id not in topic_to_expert:
                raise ValueError(f"Topic {topic_id} is not mapped to an expert")

            out_record = {
                "text": record["sentence"],
                "expert_id": topic_to_expert[topic_id],
                "topic_id": topic_id,
                "doc_id": int(record["doc_id"]),
                "expert_probs": merge_probs(record.get("probs", [])),
            }
            target.write(json.dumps(out_record) + "\n")
            count += 1

    print(f"Wrote {count} routed examples to {args.output}")


if __name__ == "__main__":
    main()
