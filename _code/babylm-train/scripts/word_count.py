from datasets import Dataset

def count_words(text: str) -> int:
    return len(text.split())

def count_words_in_dataset(ds: Dataset) -> int:
    if "text" not in ds.column_names:
        raise ValueError("Dataset does not have 'text' column")
    return sum(len(t.split()) for t in ds["text"])