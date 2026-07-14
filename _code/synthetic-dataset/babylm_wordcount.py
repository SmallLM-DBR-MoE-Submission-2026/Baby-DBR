from datasets import load_dataset

def count_words_in_dataset():
    dataset = load_dataset("BabyLM-community/BabyLM-2026-Strict-Small")
    
    total_words = 0
    
    for split in dataset.keys():
        for example in dataset[split]:
            text = example.get('text', '')
            if text:
                words = text.split()
                total_words += len(words)
                
    print(f"Total number of words: {total_words}")

if __name__ == "__main__":
    count_words_in_dataset()
