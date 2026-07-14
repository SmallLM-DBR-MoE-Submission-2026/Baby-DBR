from pathlib import Path
from typing import Iterable, Dict

from tokenizers import ByteLevelBPETokenizer
from transformers import GPT2TokenizerFast
from uuid import uuid4

RUN_ID = str(uuid4())
TOKENIZER_OUT_DIR: Path = Path(__file__).resolve().parent.parent / "tokenizers" / "bytelevel-bpe" / RUN_ID


def build_tokenizer(tokenizer_paths: Dict[str, Path]) -> GPT2TokenizerFast:
    return GPT2TokenizerFast(
        vocab=str(tokenizer_paths["vocab"]),
        merges=str(tokenizer_paths["merges"]),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        pad_token="<|pad|>",
    )


def train_byte_level_bpe_tokenizer(
        text_iterator: Iterable[str],
        vocab_size: int = 4000,
        min_frequency: int = 2,
) -> Dict[str, Path]:
    if not text_iterator:
        raise ValueError("text_iterator must be provided")
    if not vocab_size:
        raise ValueError("vocab_size must be provided")
    if not min_frequency:
        raise ValueError("min_frequency must be provided")
    if TOKENIZER_OUT_DIR.exists():
        print(f"Tokenizer already exists at {TOKENIZER_OUT_DIR}, skipping training")
        IS_NEW_TRAINED = False
    else:
        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train_from_iterator(
            iterator=text_iterator,
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[
                "<|endoftext|>",
                "<|pad|>",
            ],
        )

        TOKENIZER_OUT_DIR.mkdir(parents=True, exist_ok=True)
        tokenizer.save_model(str(TOKENIZER_OUT_DIR))

        print(f"Saved tokenizer to {TOKENIZER_OUT_DIR}")
        print("Vocab_size:", tokenizer.get_vocab_size())
        IS_NEW_TRAINED = True

    tokenizer_paths = {
        "base": TOKENIZER_OUT_DIR,
        "vocab": TOKENIZER_OUT_DIR / "vocab.json",
        "merges": TOKENIZER_OUT_DIR / "merges.txt",
    }

    built_tokenizer = build_tokenizer(tokenizer_paths)

    if IS_NEW_TRAINED:
        built_tokenizer.save_pretrained(str(TOKENIZER_OUT_DIR))

    return {
        "base": TOKENIZER_OUT_DIR,
        "vocab": TOKENIZER_OUT_DIR / "vocab.json",
        "merges": TOKENIZER_OUT_DIR / "merges.txt",
    }