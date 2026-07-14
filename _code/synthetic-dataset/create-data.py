import argparse
import hashlib
import os
import json
import asyncio
import datetime
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from openrouter_client import OpenRouterClient
from openrouter_client import MODEL_NAME
from topic_generator import load_topic_list

SEED = 42

TOPIC_INSTRUCTION_STATIC = """
Change the topic, entities, and subject matter to create a distinct example.
Entities in the new example can also remain the same as in the input if they are common and generic words a 5-year-old would know (e.g., "dog", "cat", "car"), but try to use different ones when possible.
"""

TOPIC_INSTRUCTION_DYNAMIC = """
Change the topic, entities, and subject matter to create a distinct example.
If possible, make the new example involve the word "{topic_word}" to encourage topic diversity.
However, if "{topic_word}" does not fit naturally, you can use it as a general theme, or choose a different common word that a 5-year-old would know.
"""

MAX_WORDS_PER_EXAMPLE = 100
def get_system_prompt(topic_instruction: str) -> str:
    return f"""
Your task is to help expand a dataset for language model training by generating synthetic variations of input texts.
Given an English input example, generate a completely new example in English that mimics the structural complexity, length, and format (e.g., sentence, paragraph, or dialogue) of the input.
{topic_instruction}
Focus on creating a meaningful variation. Avoid simply rephrasing the input.
The language level and vocabulary MUST be at most CEFR A2. Use natural, simple, everyday language suitable for a 5-year-old child.
The new example should have at least 4 words and at most {MAX_WORDS_PER_EXAMPLE} words.
Avoid referring to colors.
DO NOT use titles and keep the text free of any markdown or similar formatting.
Output ONLY the new example text, without any additional introductory or concluding remarks, commentary or explanations.
"""
USER_PROMPT_TEMPLATE = "Generate a new example based on this example:\n\n{text}"
MAX_WORD_COUNT_SAFETY_THRESHOLD = 2_100_000
CONCURRENCY_LIMIT = 200

GENERATIONS_PER_SOURCE = {
    "roskoN_daily_dialog": 1.5,
    "everyday_language_corpus_deduped": 8.0,
    "cefr_sp_en": 3.5,
    "cefr_readme_en": 3.5,
    "cefr_elg_en": 0,
    "cefr_asag_en": 0,
    "cefr_cambridge_exams_en": 0,
    "cefr_icle500_en": 0,
}

TOPIC_WORD_USAGE_RATIO = 0.7

INPUT_FILE = "basic_ds.jsonl"
RESULTS_DIR = Path("results")

def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    if not file_path.exists():
        return []
    
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return data

def save_jsonl(file_path: Path, data: List[Dict[str, Any]]):
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

def append_jsonl(file_path: Path, item: Dict[str, Any]):
    """Appends a single item immediately to the JSONL file."""
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item) + "\n")

async def process_example(
    client: OpenRouterClient,
    input_item: Dict[str, Any],
    semaphore: asyncio.Semaphore,
    progress: Dict[str, int],
    seed: int,
    topic_list: List[str],
    stop_event: asyncio.Event
) -> Optional[Dict[str, Any]]:
    if stop_event.is_set():
        return None

    async with semaphore:
        if stop_event.is_set():
            return None

        text = input_item.get("text", "")
        if not text:
            return None

        try:
            topic_instruction = TOPIC_INSTRUCTION_STATIC

            random.seed(seed)
            should_use_dynamic_instruction = random.random() < TOPIC_WORD_USAGE_RATIO
            topic_word = None
            if should_use_dynamic_instruction:
                topic_word = random.choice(topic_list)
                topic_instruction = TOPIC_INSTRUCTION_DYNAMIC.format(topic_word=topic_word)
            
            content = await client.generate_response(get_system_prompt(topic_instruction), USER_PROMPT_TEMPLATE.format(text=text), seed=seed)
            
            word_count = len(content.split())
            progress["total_words"] += word_count
            
            if progress["total_words"] >= MAX_WORD_COUNT_SAFETY_THRESHOLD:
                stop_event.set()
                print(f"\n⚠️ Safety threshold reached: {progress['total_words']} words. Halting new requests.")
            
            if content.startswith("choices=["):
                return None

            return {
                "text": content,
                "topic_word": topic_word if should_use_dynamic_instruction else None,
                "original": text,
                "original_source": input_item.get("source")
            }
            
        except Exception as e:
            print(f"Error processing example: {e}")
            return None
        
async def test_mode(input_examples: List[Dict[str, Any]], topic_list: List[str], client: OpenRouterClient, output_path: Path):
    print("Running in TEST mode: 10 generations per non-zero source.")
    examples_by_source = {}
    for ex in input_examples:
        source = ex.get("source", "unknown")
        if GENERATIONS_PER_SOURCE.get(source, 0.0) > 0:
            if source not in examples_by_source:
                examples_by_source[source] = []
            examples_by_source[source].append(ex)
    
    tasks = []
    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    progress = {"total_words": 0}
    stop_event = asyncio.Event()
    
    for source, examples in examples_by_source.items():
        sample_size = min(10, len(examples))
        sampled_examples = random.sample(examples, sample_size)
        for i, ex in enumerate(sampled_examples):
            seed_str = f"{ex.get("text", "")}_{i}_{SEED}"
            seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % (2**32)
            tasks.append(process_example(client, ex, semaphore, progress, seed, topic_list, stop_event))
    
    count = 0
    start_time = datetime.datetime.now()
    for completed_task in asyncio.as_completed(tasks):
        res = await completed_task
        if res:
            append_jsonl(output_path, res)
            count += 1
            if count % 5 == 0:
                elapsed = datetime.timedelta(seconds=int((datetime.datetime.now() - start_time).total_seconds()))
                print(f"Progress: {count}/{len(tasks)} examples, {progress['total_words']} words. Elapsed: {elapsed}")
    if count > 0:
        print(f"\nDone! Generated {count} test examples.")
        print(f"Saved to: {output_path}")
    else:
        print("No examples were generated.")

def estimate_total_words(input_examples: List[Dict[str, Any]] = None):
    estimated_total_words = 0
    source_estimates = {}
    for ex in input_examples:
        source = ex.get("source", "unknown")
        multiplier = GENERATIONS_PER_SOURCE.get(source, 0.0)
        text_len = min(len(ex.get("text", "").split()), MAX_WORDS_PER_EXAMPLE)
        words = text_len * multiplier
        estimated_total_words += words
        source_estimates[source] = source_estimates.get(source, 0) + words
    
    print("Expected words per source:")
    for source, words in source_estimates.items():
        print(f"  {source}: {words:.0f}")
    
    print(f"Estimated total words to generate: {estimated_total_words:.0f}")

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run in test mode")
    parser.add_argument("--estimate", action="store_true", help="Estimate total words without generating")
    args = parser.parse_args()

    if args.test and args.estimate:
        print("Error: --test and --estimate cannot be used together.")
        return

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY environment variable not set.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    topic_list = load_topic_list()
        
    safe_model = MODEL_NAME.replace("/", "_")
    output_path = RESULTS_DIR / f"generated_ds_{safe_model}_{timestamp}.jsonl"

    input_examples = load_jsonl(Path(INPUT_FILE))
    if not input_examples:
        print(f"Error: No data found in {INPUT_FILE}")
        return

    print(f"Loaded {len(input_examples)} examples.")

    estimate_total_words(input_examples)

    if args.estimate:
        return
    
    client = OpenRouterClient(api_key=api_key)

    if args.test:
        await test_mode(input_examples, topic_list, client, output_path)
        return

    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    progress = {"total_words": 0}
    stop_event = asyncio.Event()
    
    tasks = []
    for ex in input_examples:
        source = ex.get("source", "unknown")
        multiplier = GENERATIONS_PER_SOURCE.get(source, 0.0)
        
        base_runs = int(multiplier)
        bonus_chance = multiplier - base_runs
        total_runs = base_runs + (1 if random.random() < bonus_chance else 0)
        
        for i in range(total_runs):
            seed_str = f"{ex.get("text", "")}_{i}_{SEED}"
            seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % (2**32)
            tasks.append(process_example(client, ex, semaphore, progress, seed, topic_list, stop_event))
    
    count = 0
    start_time = datetime.datetime.now()
    for completed_task in asyncio.as_completed(tasks):
        res = await completed_task
        if res:
            append_jsonl(output_path, res)
            count += 1
            if count % 500 == 0:
                elapsed = datetime.timedelta(seconds=int((datetime.datetime.now() - start_time).total_seconds()))
                print(f"Progress: {count}/{len(tasks)} examples, {progress['total_words']} words. Elapsed: {elapsed}")
    
    if count > 0:
        print(f"\nDone! Generated {count} examples.")
        print(f"Total words: {progress['total_words']}")
        print(f"Saved to: {output_path}")
    else:
        print("No examples were generated.")

if __name__ == "__main__":
    asyncio.run(main())
