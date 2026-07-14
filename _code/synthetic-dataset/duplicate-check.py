import json
from pathlib import Path
from collections import Counter

def main():
    path = Path("results/generated_ds_deepseek_deepseek-v4-flash_20260614_194823.jsonl")
    with open(path, "r") as f:
        lines = f.readlines()

    objs = [json.loads(line) for line in lines if line.strip()]
    texts = [obj.get("text", "") for obj in objs]
    
    counts = Counter(texts)
    unique_texts = set(texts)

    print(f"Total lines: {len(lines)}")
    print(f"Unique lines: {len(unique_texts)}")

    duplicates = [text for text, count in counts.most_common() if count > 1]
    with open("duplicates.txt", "w") as f:
        for dup in duplicates:
            f.write(f"{counts[dup]}: {dup}\n")

if __name__ == "__main__":
    main()