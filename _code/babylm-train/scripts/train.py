import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, Any, List, Optional
import itertools

import numpy as np
import torch
import re
from datasets import concatenate_datasets, Dataset, DatasetDict
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
import os
from .prepare_corpus import load_basic_ds, load_experts_ds, sample_expert_ds_subsets_by_top_expert, load_basic_fill_ds
from .train_tokenizer import train_byte_level_bpe_tokenizer, build_tokenizer
from uuid import uuid4
from .word_count import count_words, count_words_in_dataset
from .llama_moe_config import LlamaMoEConfig
from .processor import CustomProcessor

from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed,
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
)
from torch.utils.data import SequentialSampler

class CurriculumTrainer(Trainer):
    def _get_train_sampler(self, dataset):
        return SequentialSampler(dataset)

class BabyLMMilestoneCallback(TrainerCallback):
    def __init__(self, model, tokenizer, output_folder: Path, words_per_step, starting_words = 0,):
        self.output_folder = output_folder
        self.model = model
        self.tokenizer = tokenizer
        self.words_per_step = words_per_step
        self.starting_words = starting_words
        self.milestones = [i * 1_000_000 for i in range(1, 11)] + [i * 10_000_000 for i in range(2, 11)]
        self.milestones = [m for m in self.milestones if m > starting_words]

    def on_step_end(self, args, state, control, **kwargs):
        current_words = self.starting_words + (state.global_step * self.words_per_step)

        if self.milestones and current_words >= self.milestones[0]:
            target = self.milestones.pop(0)
            folder_name = f"chck_{int(target / 1_000_000)}M"
            final_path = self.output_folder / folder_name
            print(f"Reached Milestone: {target}. Saving model to {final_path}")
            self.model.save_pretrained(final_path)
            self.tokenizer.save_pretrained(final_path)

        if state.global_step >= state.max_steps:
            folder_name = f"chck_100M"
            final_path = self.output_folder / folder_name
            print(f"Reached Final Step. Saving model to {final_path}")
            self.model.save_pretrained(final_path)
            self.tokenizer.save_pretrained(final_path)

        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(round(state.epoch))
        folder_name = f"epoch_{epoch}"
        final_path = self.output_folder / folder_name
        print(f"Epoch {epoch} ended. Saving model to {final_path}")
        self.model.save_pretrained(final_path)
        self.tokenizer.save_pretrained(final_path)
        return control


from .llama_moe import LlamaMoEForCausalLM, get_moe_layer_indices, copy_mlp, SparseLlamaMoE

def plot_lix_distribution(dataset_dict: DatasetDict, name: str):
    import matplotlib.pyplot as plt
    ds = dataset_dict["train"].map(calculate_text_complexity)
    scores = ds["complexity"]
    
    plt.figure(figsize=(10, 6))
    plt.hist(scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title(f'LIX Score Distribution: {name}')
    plt.xlabel('LIX Score')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'lix_distribution_{name}.png')
    print(f"Saved plot to lix_distribution_{name}.png")

def calculate_text_complexity(example):
    text = example["text"]

    words = re.findall(r'\w+', text)
    sentences = re.split(r'[.!?]+', text)
    
    num_words = len(words)
    num_sentences = len([s for s in sentences if len(s.strip()) > 0])
    num_long_words = len([w for w in words if len(w) > 6])
    
    if num_words == 0 or num_sentences == 0:
        return {"complexity": 0.0}
        
    lix = (num_words / num_sentences) + ((num_long_words * 100) / num_words)
    return {"complexity": lix}

def apply_lix_cutoff(dataset_dict: DatasetDict, retention_ratio: float, dataset_name: str):
    split = "train"
    if split in dataset_dict:
        original_size = len(dataset_dict[split])
        dataset_dict[split] = dataset_dict[split].map(calculate_text_complexity)
        
        complexities = dataset_dict[split]["complexity"]
        threshold = np.quantile(complexities, retention_ratio)
        
        dataset_dict[split] = dataset_dict[split].filter(lambda x: x["complexity"] <= threshold)
        
        new_size = len(dataset_dict[split])
        cutoff_count = original_size - new_size
        
        print(f"[{dataset_name} - {split}] LIX Filtering Summary:")
        print(f"  - Original size: {original_size} rows")
        print(f"  - Cutoff threshold (LIX score): {threshold:.2f} (retention ratio: {retention_ratio})")
        print(f"  - Rows removed: {cutoff_count}")
        print(f"  - New size: {new_size} rows")
        
        dataset_dict[split] = dataset_dict[split].remove_columns("complexity")

def text_dataset_like(reference: Dataset, texts: List[str]) -> Dataset:
    return Dataset.from_dict({"text": texts}).cast(reference.features)

def shift_expert_to_basic(
        basic_ds: DatasetDict,
        expert_ds: DatasetDict,
        cfg: LlamaMoEConfig,
        shift_percentage: Optional[float] = None,
):
    '''
    Shift a percentage of documents from the expert dataset to the basic dataset.
    '''

    if shift_percentage is not None:
        for split in ["train", "validation"]:
            target_words_to_move = int(count_words_in_dataset(expert_ds[split]) * shift_percentage)
            if target_words_to_move <= 0:
                continue

            indices = list(range(len(expert_ds[split])))
            random.seed(cfg.seed)
            random.shuffle(indices)

            moved_indices, kept_indices = [], []
            moved_words = 0

            for i in indices:
                if moved_words < target_words_to_move:
                    moved_indices.append(i)
                    moved_words += count_words(expert_ds[split][i]["text"])
                else:
                    kept_indices.append(i)

            moved_texts = expert_ds[split].select(moved_indices)["text"]
            moved_rows = text_dataset_like(basic_ds[split], moved_texts)
            expert_ds[split] = expert_ds[split].select(kept_indices)
            basic_ds[split] = concatenate_datasets([basic_ds[split], moved_rows])
            print(
                f"Moved {moved_words} words from expert {split} to basic {split} to shift {shift_percentage*100:.1f}% of expert words. "
                f"Total words now: Basic={count_words_in_dataset(basic_ds[split])}, Expert={count_words_in_dataset(expert_ds[split])}"
            )

def fill_word_budget_with_expert(
        basic_ds: DatasetDict,
        expert_ds: DatasetDict,
        cfg: LlamaMoEConfig,
        max_words: int = 10_000_000,
):
    '''
    Fills the basic dataset with random documents from the expert dataset until the max_words budget is reached.
    '''

    total_words_basic = count_words_in_dataset(basic_ds["train"]) + count_words_in_dataset(basic_ds["validation"])
    total_words_expert = count_words_in_dataset(expert_ds["train"]) + count_words_in_dataset(expert_ds["validation"])
    total_words = total_words_basic + total_words_expert
    words_needed = max_words - total_words
    if words_needed <= 0:
        raise ValueError(f"Already at or above the max word budget of {max_words}. Total words: {total_words}")
    sample = []
    added = 0
    for row in itertools.cycle(expert_ds["train"].shuffle(seed=cfg.seed)):
        row_words = count_words(row["text"])
        if added + row_words >= words_needed:
            break
        sample.append(row["text"])
        added += row_words
    basic_ds["train"] = concatenate_datasets([
        basic_ds["train"],
        text_dataset_like(basic_ds["train"], sample),
    ])
    print(
        f"Added {added} words from expert dataset to basic dataset. "
        f"Total words: {total_words + added}. "
        f"Sample of added texts: {sample[:3]}"
    )

def fill_word_budget_with_basic_fill(
        basic_ds: DatasetDict,
        expert_ds: DatasetDict,
        basic_fill_ds: DatasetDict,
        cfg: LlamaMoEConfig,
        max_words: int = 10_000_000,
):
    '''
    Fills the basic dataset with random documents from the basic fill dataset until the max_words budget is reached.
    '''

    total_words_basic = count_words_in_dataset(basic_ds["train"]) + count_words_in_dataset(basic_ds["validation"])
    total_words_expert = count_words_in_dataset(expert_ds["train"]) + count_words_in_dataset(expert_ds["validation"])
    total_words = total_words_basic + total_words_expert

    total_words_basic_fill_train = count_words_in_dataset(basic_fill_ds["train"])
    total_words_basic_fill_validation = count_words_in_dataset(basic_fill_ds["validation"])
    total_words_basic_fill = total_words_basic_fill_train + total_words_basic_fill_validation
    basic_fill_train_ratio = total_words_basic_fill_train / (total_words_basic_fill if total_words_basic_fill > 0 else 1)
    basic_fill_validation_ratio = 1 - basic_fill_train_ratio

    words_needed = max_words - total_words
    if words_needed <= 0:
        raise ValueError(f"Already at or above the max word budget of {max_words}. Total words: {total_words}")

    words_needed_basic_fill_train = basic_fill_train_ratio * words_needed
    words_needed_basic_fill_validation = basic_fill_validation_ratio * words_needed

    # Sample into train
    sample = []
    added_train = 0
    for row in itertools.cycle(basic_fill_ds["train"].shuffle(seed=cfg.seed)):
        row_words = count_words(row["text"])
        if added_train + row_words >= words_needed_basic_fill_train:
            break
        sample.append(row["text"])
        added_train += row_words
    basic_ds["train"] = concatenate_datasets([
        basic_ds["train"],
        text_dataset_like(basic_ds["train"], sample),
    ])

    print(
        f"Added {added_train} words from basic fill train dataset to basic train dataset. "
        f"Sample of added texts: {sample[:3]}"
    )

    # Sample into validate
    sample = []
    added_validation = 0
    for row in itertools.cycle(basic_fill_ds["validation"].shuffle(seed=cfg.seed)):
        row_words = count_words(row["text"])
        if added_validation + row_words >= words_needed_basic_fill_validation:
            break
        sample.append(row["text"])
        added_validation += row_words
    basic_ds["validation"] = concatenate_datasets([
        basic_ds["validation"],
        text_dataset_like(basic_ds["validation"], sample),
    ])

    print(
        f"Added {added_validation} words from basic fill validation dataset to basic validation dataset. "
        f"Sample of added texts: {sample[:3]}"
    )

    print(f"Total dataset length, {total_words + added_train + added_validation}")

def load_config(path: Path) -> Dict[str, Any]:
    with path.open() as f:
        return json.load(f)

def validate_tokenized_chunks(
        batch_input_ids: List[List[int]],
        batch_attention_mask: List[List[int]],
        cfg: LlamaMoEConfig,
        batch_router_probs: Optional[List[List[List[float]]]] = None,
) -> None:
    if (batch_router_probs and (len(batch_input_ids) != len(batch_router_probs))) or len(batch_input_ids) != len(batch_attention_mask):
        raise ValueError("Inconsistent batch sizes: input_ids, attention_mask, and router_probs must have the same number of chunks.")
    for i, (b_input_ids, b_attention_mask) in enumerate(zip(batch_input_ids, batch_attention_mask)):
        if len(b_input_ids) != cfg.block_size:
            raise ValueError("Incorrect input ids size: all must have length equal to block_size")
        if not all(isinstance(x, int) for x in b_input_ids):
            raise ValueError("input_ids must be integers")
        if len(b_attention_mask) != cfg.block_size:
            raise ValueError("Incorrect attention_mask size: all must have length equal to block_size")
        if not all(isinstance(x, int) and (x == 0 or x == 1) for x in b_attention_mask):
            raise ValueError("attention_masks must be integers (0,1)")
        if batch_router_probs is not None:
            b_router_probs = batch_router_probs[i]
            if len(b_router_probs) != cfg.block_size:
                raise ValueError("Incorrect router_probs size: all must have length equal to block_size")
            for single_b_router_prob in b_router_probs:
                if len(single_b_router_prob) != cfg.num_experts:
                    raise ValueError("Incorrect router_probs size: all must have length equal to num_experts")
                if not all(isinstance(x, float) for x in single_b_router_prob):
                    raise ValueError("router_probs must be floats")

def chunk_document(
        block_size: int,
        eos_token_id: int,
        pad_token_id: int,
        num_experts: int,
        doc_token_ids: List[int],
        doc_probs: Optional[List[List[float]]] = None,
):
    if doc_probs is not None and (len(doc_token_ids) != len(doc_probs)):
        raise ValueError("Document input ids and probs must have the same length")

    total = len(doc_token_ids) + 1  # One more for EOS
    num_chunks = math.ceil(total / block_size)
    pad_len = (num_chunks * block_size) - total

    doc_ids = doc_token_ids + [eos_token_id] + ([pad_token_id] * pad_len)
    attention_mask = [1] * total + [0] * pad_len

    if doc_probs is None:
      probs = None
    else:
      eos_probs = doc_probs[-1] if doc_probs else [0.0] * num_experts
      pad_probs = [0.0] * num_experts
      probs = doc_probs + [eos_probs] + [pad_probs] * pad_len

    chunks = []
    for i in range(0, len(doc_ids), block_size):
      chunk_ids = doc_ids[i:i + block_size]
      if len(chunk_ids) <= 0:
          continue
      chunk_probs = probs[i:i + block_size] if probs is not None else None
      chunk_attention_mask = attention_mask[i:i + block_size]
      chunks.append((chunk_ids, chunk_attention_mask, chunk_probs))
    return chunks


def tokenize_expert_data(
        examples,
        tokenizer,
        cfg: LlamaMoEConfig,
):
    batch_input_ids = []
    batch_attention_mask = []
    batch_router_probs = []

    # Dense baseline (num_experts == 1) routes through "all_experts", which never reads the gold
    # routing probs. Skip generating them so a single-expert model is not forced to match the
    # 11-dim topic probabilities shipped with the experts dataset.
    needs_expert_probs = cfg.num_experts > 1

    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    if eos_token_id is None or pad_token_id is None:
        raise ValueError("Tokenizer must have both eos_token_id and pad_token_id defined")

    for doc_idx in range(len(examples["text"])):
        sentences = examples["sentences"][doc_idx]
        sentence_probs = examples["sentence_probs"][doc_idx]

        doc_input_ids = []
        doc_probs = []
        for i, (sent, sent_probs) in enumerate(zip(sentences, sentence_probs)):
            space_appended_text = (" " + sent) if i > 0 else sent
            sent_input_ids = tokenizer(space_appended_text, padding=False, add_special_tokens=False)["input_ids"]
            doc_input_ids.extend(sent_input_ids)
            if needs_expert_probs:
                doc_probs.extend([sent_probs] * len(sent_input_ids))

        for chunk_ids, chunk_attention_mask, chunk_probs in chunk_document(
            block_size=cfg.block_size,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            num_experts=cfg.num_experts,
            doc_token_ids=doc_input_ids,
            doc_probs=doc_probs if needs_expert_probs else None,
        ):
            batch_input_ids.append(chunk_ids)
            batch_attention_mask.append(chunk_attention_mask)
            batch_router_probs.append(chunk_probs)

    validate_tokenized_chunks(
        batch_input_ids, batch_attention_mask, cfg,
        batch_router_probs if needs_expert_probs else None,
    )
    result = {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
    }
    if needs_expert_probs:
        result["expert_routing_probabilities"] = batch_router_probs
    return result

def tokenize_basic_data(
        examples,
        tokenizer,
        cfg: LlamaMoEConfig,
):
    batch_input_ids = []
    batch_attention_mask = []

    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    if eos_token_id is None or pad_token_id is None:
        raise ValueError("Tokenizer must have both eos_token_id and pad_token_id defined")

    for doc_idx in range(len(examples["text"])):
        text = examples["text"][doc_idx]
        text_input_ids = tokenizer(text, padding=False, add_special_tokens=False)["input_ids"]

        for chunk_ids, chunk_attention_mask, _ in chunk_document(
            block_size=cfg.block_size,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            num_experts=cfg.num_experts,
            doc_token_ids=text_input_ids,
            doc_probs=None,
        ):
            batch_input_ids.append(chunk_ids)
            batch_attention_mask.append(chunk_attention_mask)

    validate_tokenized_chunks(batch_input_ids, batch_attention_mask, cfg, None)
    return {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
    }

def fill_expert_assignment_loss_matrix(
        value_matrix,
        tokenized_expert_dataloader: List[Any],
        model,
        cfg: LlamaMoEConfig,
):
    original_routing_mode = model.config.routing_mode
    try:
        if cfg.expert_assignment == "loss_based":
            '''
            Here we loop over all tokenized expert dataset samples. Then we run all the batches of this gold label expert
            though the model in a forward pass. During this run only one of the experts is activated by the router with 100%.
            We sum all the losses for each batch together and then divide it though the number of batches.  This way we 
            have for every expert dataset sample the loss when it was run with only one specific expert. We return
            row: expert dataset ID (gold label)
            column: 100% activated expert ID (model)
            value: the average loss over all batches in this expert dataset sample
            -> We assume that when an expert knows a topic better, then the average loss over all batches is minimal 
            when we activate this specific expert 100%.
            '''
            model.config.routing_mode = "single_expert"
            model.eval()
            with torch.no_grad():
                # Loop over all tokenized expert dataloader
                for gold_topic_idx, dataloader in enumerate(tokenized_expert_dataloader):
                    # Loop over all experts to decide which one activate with 100% weight
                    for expert_idx in range(cfg.num_experts):
                        # Summ the loss over all batches and the total batch count
                        total_loss = 0.0
                        batches = 0
                        for batch in dataloader:
                            batch = {k: v.to(model.device) for k, v in batch.items()}
                            outputs = model(**batch, single_expert_target_idx=expert_idx)
                            total_loss += outputs.loss.item()
                            batches += 1
                        value_matrix[gold_topic_idx, expert_idx] = total_loss / max(batches, 1)
            return
        if cfg.expert_assignment == "grad_based":
            '''
            Here we loop over the entire model, then we run with all experts active with the same probability a forward
            and backwards path with the expert dataset sample. After we chack the gradients of each expert. Within an
            expert we use L2 normalization to add the gradients from different linear layers. We run several batches
            and take the average of the gradients of the L2 normalized gradient over all those batches. Finally we do 
            this for all expert datasets. The result is the value matrix filled with 
            row: expert dataset ID (gold label)
            column: expert ID (model)
            value: the average gradient
            -> Here we assume that when a expert already learned a topic ina  good way then the gradient will be lower
            then for all other since it does not need to adjust so much.
            '''

            model.config.routing_mode = "all_experts"
            model.train()
            matched_params = set()
            # Loop over all tokenized expert dataloader
            for gold_topic_idx, dataloader in enumerate(tokenized_expert_dataloader):
                # Initialize empty tensor to store the gradient norm of each model expert to this topic ds
                total_grad_norms = np.zeros(cfg.num_experts)
                # Count the number of batches this ran though
                batch_count = 0
                for batch in dataloader:
                    # Reset teh gradient so that we have no old ones
                    model.zero_grad()
                    batch = {k: v.to(model.device) for k, v in batch.items()}
                    # Run forward and backward pass with this batch
                    outputs = model(**batch)
                    outputs.loss.backward()
                    # Get the graadient norms for this batch by looping though all the model params and regex matching
                    grad_norms = np.zeros(cfg.num_experts)
                    moe_layer_indices = get_moe_layer_indices(cfg)
                    for param_name, model_param in model.named_parameters():
                        for l_num in moe_layer_indices:
                            for e_num in range(cfg.num_experts):
                                if re.search(rf"layers\.{l_num}\..*experts\.{e_num}\.", param_name):
                                    # Summ up gradient norms and square the so we can later add them all up
                                    grad_norms[e_num] += model_param.grad.norm(2).item() ** 2
                                    # Add param name to list to check for correctness
                                    matched_params.add(param_name)
                    # Take the square to get the actual norm
                    batch_grad_norms = grad_norms ** 0.5
                    # Add the batch grad
                    total_grad_norms += batch_grad_norms
                    batch_count += 1
                # Fill the expert matrix
                value_matrix[gold_topic_idx, :] = total_grad_norms / max(batch_count, 1)
            print(f"Matched params for gradient based expert <-> topic assignment ({len(matched_params)}): {matched_params}")
            return
        raise ValueError(f"Unsupported method: {cfg.expert_assignment}")
    finally:
        model.config.routing_mode = original_routing_mode

def save_training_history(output_dir, log_history):
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "trainer_log_history.json"
    with json_path.open("w") as f:
        json.dump(log_history, f, indent=2)

    metric_keys = ["loss", "eval_loss", "learning_rate"]
    rows = [
        {
            "step": entry.get("step"),
            "epoch": entry.get("epoch"),
            **{key: entry.get(key) for key in metric_keys},
        }
        for entry in log_history
        if any(key in entry for key in metric_keys)
    ]

    csv_path = output_dir / "loss_history.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "epoch", *metric_keys])
        writer.writeheader()
        writer.writerows(rows)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped loss_curve.png")
        print(f"Saved log history to {json_path} and {csv_path}")
        return

    train_points = [
        (entry["step"], entry["loss"]) for entry in log_history if "loss" in entry
    ]
    eval_points = [
        (entry["step"], entry["eval_loss"])
        for entry in log_history
        if "eval_loss" in entry
    ]

    if not train_points and not eval_points:
        print(f"Saved log history to {json_path} and {csv_path}")
        return

    plt.figure(figsize=(8, 5))
    if train_points:
        steps, losses = zip(*train_points)
        plt.plot(steps, losses, label="train loss")
    if eval_points:
        steps, losses = zip(*eval_points)
        plt.plot(steps, losses, label="eval loss")
    plt.yscale("log")
    plt.xlabel("optimizer step")
    plt.ylabel("cross-entropy loss")
    plt.title("Training loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plot_path = output_dir / "loss_curve.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved log history to {json_path}, {csv_path}, and {plot_path}")

# Helper methods for upcycling of the shared expert into the normal experts

def freeze_shared_expert(model: LlamaMoEForCausalLM, cfg: LlamaMoEConfig):
    if not cfg.freeze_shared_expert_phase_2:
        raise ValueError("freeze_shared_expert called however freeze_shared_expert_phase_2 is False")
    if not cfg.use_shared_expert:
        raise ValueError("freeze_shared_expert cannot be called when 'use_shared_expert' is False")
    moe_layer_indices = get_moe_layer_indices(cfg)
    for i, moe_layer in enumerate(model.model.layers):
        if i not in moe_layer_indices:
            print(f"Not freezing shared expert from layer {i}")
        else:
            froze_mlp_param_count = 0
            if cfg.use_shared_expert and hasattr(moe_layer.mlp, "shared_expert") and moe_layer.mlp.shared_expert is not None:
                for param in moe_layer.mlp.shared_expert.parameters():
                    param.requires_grad = False
                    froze_mlp_param_count += 1
            print(f"Freezing shared expert from layer {i} / Froze Params: {froze_mlp_param_count}")

def upcycle_shared_expert(model: LlamaMoEForCausalLM, cfg: LlamaMoEConfig):
    if not cfg.replace_experts_with_shared_expert_phase_2:
        raise ValueError("upcycle_shared_expert called however replace_experts_with_shared_expert_phase_2 is False")
    if not cfg.use_shared_expert:
        raise ValueError("upcycle_shared_expert cannot be called when 'use_shared_expert' is False")
    if cfg.shared_expert_intermediate_size != cfg.intermediate_size or cfg.shared_expert_intermediate_size != cfg.expert_intermediate_size:
        raise ValueError(
            "replace_experts_with_shared_expert_phase_2 requires that for shared expert upcycling, "
            "shared expert intermediate size must be equal to expert intermediate size."
        )
    moe_layer_indices = get_moe_layer_indices(cfg)
    for i, moe_layer in enumerate(model.model.layers):
        if i not in moe_layer_indices:
            print(f"Not upcycling shared expert to layer {i}")
        else:
            print(f"Upcycling shared expert to layer {i}")
            if hasattr(moe_layer, "mlp") and isinstance(moe_layer.mlp, SparseLlamaMoE):
                if moe_layer.mlp.shared_expert is None:
                    raise ValueError(f"Shared expert is not initialized in layer {i}")
                else:
                    upcycled_expert_count = 0
                    for expert in moe_layer.mlp.experts:
                        copy_mlp(moe_layer.mlp.shared_expert, expert)
                        upcycled_expert_count += 1
                    print(f"Upcycled shared expert to {upcycled_expert_count} experts in layer {i}")

# Helper method to freeze the entire LM except for the LM head and all MoE layers

def freeze_non_moe_layers(model: LlamaMoEForCausalLM, cfg: LlamaMoEConfig):
    moe_layer_indices = get_moe_layer_indices(cfg)
    # 1. Freeze the entire LM
    for param in model.parameters():
        param.requires_grad = False
    # 2. Unfreeze MoE layers
    for i, layer in enumerate(model.model.layers):
        if i in moe_layer_indices and isinstance(layer.mlp, SparseLlamaMoE):
            for param in layer.mlp.parameters():
                param.requires_grad = True
    # 3. Unfreeze LM head
    for param in model.lm_head.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Froze non-MoE layers. Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


# Run a single model training run
def _run_single_model(path):
    # Parse config file
    cfg = LlamaMoEConfig(**load_config(path))

    # Register model
    AutoModelForCausalLM.register(LlamaMoEConfig, LlamaMoEForCausalLM)
    AutoConfig.register("llama_moe", LlamaMoEConfig)
    AutoProcessor.register(LlamaMoEConfig, CustomProcessor)
    LlamaMoEConfig.register_for_auto_class()
    LlamaMoEForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    CustomProcessor.register_for_auto_class("AutoProcessor")

    # Load datasets
    basic_ds_splits = load_basic_ds()
    basic_fill_ds_splits = load_basic_fill_ds()
    experts_ds_splits = load_experts_ds()

    if cfg.lix_retention_ratio is not None:
        #plot_lix_distribution(basic_ds_splits, "basic")
        #plot_lix_distribution(experts_ds_splits, "experts")
        apply_lix_cutoff(basic_ds_splits, cfg.lix_retention_ratio, "basic")
        apply_lix_cutoff(experts_ds_splits, cfg.lix_retention_ratio, "experts")
        #plot_lix_distribution(basic_ds_splits, "basic_after_cutoff")
        #plot_lix_distribution(experts_ds_splits, "experts_after_cutoff")

    # Shift a percentage of the expert ds to basic ds
    shift_expert_to_basic(
        basic_ds_splits,
        experts_ds_splits,
        cfg,
        cfg.expert_to_basic_shift_percentage,
    )

    # Fill up the word budget in basic ds with expert ds samples
    # fill_word_budget_with_expert(basic_ds_splits, experts_ds_splits, cfg, 10_000_000)

    # Fill up the word budget in basic ds with basic_fill ds samples
    fill_word_budget_with_basic_fill(basic_ds_splits, experts_ds_splits, basic_fill_ds_splits, cfg, 10_000_000)

    # Merge basic and expert train ds to train the tokenizer
    merged_train = concatenate_datasets([basic_ds_splits["train"], experts_ds_splits["train"]])

    # Set transformers seed
    set_seed(cfg.seed)

    # Train or get trained tokenizer
    tokenizer_paths = train_byte_level_bpe_tokenizer(
        merged_train["text"],
        cfg.vocab_size,
        cfg.tokenizer_min_frequency,
    )

    # Build tokenizer
    tokenizer = build_tokenizer(tokenizer_paths)

    # Update token ids in config
    cfg.bos_token_id = tokenizer.bos_token_id
    cfg.eos_token_id = tokenizer.eos_token_id
    cfg.pad_token_id = tokenizer.pad_token_id

    # Instantiate processor
    processor = CustomProcessor(tokenizer=tokenizer)

    if cfg.curriculum_learning:
        print("Curriculum learning enabled: Sorting raw training data by complexity.")
        print("First five before: ", basic_ds_splits["train"][:5])
        basic_ds_splits["train"] = basic_ds_splits["train"].map(calculate_text_complexity)
        basic_ds_splits["train"] = basic_ds_splits["train"].sort("complexity")
        basic_ds_splits["train"] = basic_ds_splits["train"].remove_columns("complexity")
        print("First five after: ", basic_ds_splits["train"][:5])
        
        print("First five expert samples before: ", experts_ds_splits["train"][:5])
        experts_ds_splits["train"] = experts_ds_splits["train"].map(calculate_text_complexity)
        experts_ds_splits["train"] = experts_ds_splits["train"].sort("complexity")
        experts_ds_splits["train"] = experts_ds_splits["train"].remove_columns("complexity")
        print("First five expert samples after: ", experts_ds_splits["train"][:5])

    # Tokenize the datasets
    tokenized_base = basic_ds_splits.map(
        lambda examples: tokenize_basic_data(examples, tokenizer, cfg),
        batched=True,
        batch_size=None,
        remove_columns=basic_ds_splits["train"].column_names,
        desc="Tokenizing",
    )
    tokenized_expert = experts_ds_splits.map(
        lambda examples: tokenize_expert_data(examples, tokenizer, cfg),
        batched=True,
        batch_size=None,
        remove_columns=experts_ds_splits["train"].column_names,
        desc="Tokenizing",
    )

    # Administrative folder management for the run
    all_runs_output_folder: Path = Path(__file__).parent.parent / "outputs"
    all_runs_output_folder.mkdir(parents=True, exist_ok=True)

    run_id = str(uuid4())[:10]
    current_run_output_folder: Path = all_runs_output_folder / run_id

    current_run_output_folder_base: Path = current_run_output_folder / f"{cfg.name}-base-{run_id}"
    current_run_tb_logs_folder_base: Path = current_run_output_folder_base / "tb-logs"

    current_run_output_folder_expert: Path = current_run_output_folder / f"{cfg.name}-expert-{run_id}"
    current_run_tb_logs_folder_expert: Path = current_run_output_folder_expert / "tb-logs"

    base_has_validation = "validation" in basic_ds_splits
    expert_has_validation = "validation" in experts_ds_splits

    # Create the model and replace llama mlp with moe
    model = LlamaMoEForCausalLM(cfg)
    print(model)
    print(f"Model parameters: {model.num_parameters():,}")
    print(f"Model name parameters: {', '.join(set(name for name, param in model.named_parameters()))}")

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    total_words_phase_1 = count_words_in_dataset(basic_ds_splits["train"])
    total_samples_phase_1 = len(tokenized_base["train"])
    words_per_sample_phase_1 = total_words_phase_1 / total_samples_phase_1 if total_samples_phase_1 > 0 else 0
    global_batch_size_phase_1 = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    words_per_step_phase_1 = words_per_sample_phase_1 * global_batch_size_phase_1
    save_cb_phase_1 = BabyLMMilestoneCallback(
        model=model,
        tokenizer=tokenizer,
        output_folder=current_run_output_folder_base,
        words_per_step=words_per_step_phase_1,
        starting_words=0
    )

    # Training Phase 1
    base_training_args = TrainingArguments(
        output_dir=str(current_run_output_folder_base),
        do_train=True,
        do_eval=base_has_validation,
        eval_strategy="steps" if base_has_validation else "no",
        save_strategy="no",
        logging_dir=str(current_run_tb_logs_folder_base),
        remove_unused_columns=False,
        eval_steps=cfg.eval_steps,
        logging_steps=cfg.logging_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_grad_norm=cfg.max_grad_norm,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type=cfg.lr_scheduler_type,
        bf16=cfg.bf16,
        fp16=cfg.fp16,
        report_to=cfg.report_to,
        dataloader_num_workers=cfg.dataloader_num_workers,
    )

    TrainerClass = CurriculumTrainer if cfg.curriculum_learning else Trainer

    base_trainer = TrainerClass(
        model=model,
        args=base_training_args,
        train_dataset=tokenized_base["train"],
        eval_dataset=tokenized_base["validation"] if base_has_validation else None,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[save_cb_phase_1],
    )
    model.config.routing_mode = cfg.routing_mode_phase_1
    print("===> **Phase 1** (current) -> Expert Assignment -> Phase 2")
    base_trainer.train()
    save_training_history(current_run_output_folder_base, base_trainer.state.log_history)
    base_trainer.save_model()
    tokenizer.save_pretrained(base_training_args.output_dir)
    processor.save_pretrained(base_training_args.output_dir)

    # Expert assignment phase
    print("===> Phase 1 -> **Expert Assignment** (current) -> Phase 2")
    if cfg.use_fixed_expert_mapping:
        expert_mapping = None
        print("Skipped")
    else:
        ## Create the datasets and tokenize them
        expert_assignment_ds = sample_expert_ds_subsets_by_top_expert(
            experts_ds_splits["train"],
            cfg,
        )
        tokenized_topic_samples_dataloader = []
        for gold_label_expert_idx, expert_ds_sample in enumerate(expert_assignment_ds):
            tokenized_ds = expert_ds_sample.map(
                lambda examples: tokenize_expert_data(examples, tokenizer, cfg),
                batched=True,
                batch_size=None,
                remove_columns=expert_ds_sample.column_names,
                desc=f"Tokenizing sample for Gold Topic: {gold_label_expert_idx}",
            )
            ds = DataLoader(
                tokenized_ds,
                batch_size=cfg.per_device_eval_batch_size,
                collate_fn=data_collator,
            )
            tokenized_topic_samples_dataloader.append(ds)
        ## Calculate loss matrix and optimize topic expert mapping
        value_matrix = np.zeros((cfg.num_experts, cfg.num_experts))
        fill_expert_assignment_loss_matrix(value_matrix, tokenized_topic_samples_dataloader, model, cfg)
        row_ind, col_ind = linear_sum_assignment(value_matrix)
        expert_mapping = {
            int(topic): int(expert) for topic, expert in zip(row_ind, col_ind)
        }
        total_optimal_loss = 0.0
        for topic, expert in expert_mapping.items():
            assigned_loss = value_matrix[topic, expert]
            total_optimal_loss += assigned_loss
            best_possible_loss = np.min(value_matrix[topic, :])
            worst_possible_loss = np.max(value_matrix[topic, :])
            print(f"Gold Topic {topic:2d} -> Internal Expert {expert:2d}")
            print(f"-> Assigned Loss: {assigned_loss:.4f} (Best: {best_possible_loss:.4f}, Worst: {worst_possible_loss:.4f})")

    # Freeze the entire model except for MoE layers and LM head
    if cfg.freeze_non_moe_phase_2:
        freeze_non_moe_layers(model, cfg)

    # Upcycle/Freeze the shared expert if configured
    if cfg.use_shared_expert:
        if cfg.replace_experts_with_shared_expert_phase_2:
            upcycle_shared_expert(model, cfg)
        else:
            print("Not upcycling shared expert to normal experts in phase 2")
        if cfg.freeze_shared_expert_phase_2:
            freeze_shared_expert(model, cfg)
        else:
            print("Not freezing shared expert in phase 2")
    else:
        print("Neither freezing shared expert nor upcycling shared expert to normal experts in phase 2")

    # Training Phase 2
    total_words_phase_2 = count_words_in_dataset(experts_ds_splits["train"])
    total_samples_phase_2 = len(tokenized_expert["train"])
    words_per_sample_phase_2 = total_words_phase_2 / total_samples_phase_2 if total_samples_phase_2 > 0 else 0
    global_batch_size_phase_2 = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    words_per_step_phase_2 = words_per_sample_phase_2 * global_batch_size_phase_2
    total_words_seen_phase_1 = total_words_phase_1 * cfg.num_train_epochs
    save_cb_phase_2 = BabyLMMilestoneCallback(
        model=model,
        tokenizer=tokenizer,
        output_folder=current_run_output_folder_expert,
        words_per_step=words_per_step_phase_2,
        starting_words=total_words_seen_phase_1
    )

    model.train()
    expert_training_args = TrainingArguments(
        output_dir=str(current_run_output_folder_expert),
        do_train=True,
        do_eval=expert_has_validation,
        eval_strategy="steps" if expert_has_validation else "no",
        remove_unused_columns=False,
        save_strategy="no",
        logging_dir=str(current_run_tb_logs_folder_expert),
        eval_steps=cfg.eval_steps,
        logging_steps=cfg.logging_steps,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_grad_norm=cfg.max_grad_norm,
        learning_rate=cfg.learning_rate_phase_2,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps_phase_2,
        lr_scheduler_type=cfg.lr_scheduler_type_phase_2,
        bf16=cfg.bf16,
        fp16=cfg.fp16,
        report_to=cfg.report_to,
        dataloader_num_workers=cfg.dataloader_num_workers,
    )
    expert_trainer = TrainerClass(
        model=model,
        args=expert_training_args,
        train_dataset=tokenized_expert["train"],
        eval_dataset=tokenized_expert["validation"] if expert_has_validation else None,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[save_cb_phase_2],
    )
    model.config.routing_mode = cfg.routing_mode_phase_2
    print("===> Phase 1 -> Expert Assignment -> Phase 2 (current)")
    model.config.expert_gold_to_internal_mapping = expert_mapping
    expert_trainer.train()
    save_training_history(current_run_output_folder_expert, expert_trainer.state.log_history)
    expert_trainer.save_model()
    tokenizer.save_pretrained(expert_training_args.output_dir)
    processor.save_pretrained(expert_training_args.output_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--sweep_config", type=Path, default=None)
    parser.add_argument("--zip_sweep_config", type=Path, default=None)
    args = parser.parse_args()
    num_config_options = sum([args.config is not None, args.sweep_config is not None, args.zip_sweep_config is not None])
    if num_config_options != 1:
        raise Exception("Exactly one of --config, --sweep_config, or --zip_sweep_config must be provided")
    if args.config:
        _run_single_model(args.config)
    if args.sweep_config:
        sc = load_config(args.sweep_config)
        static_params = {k: v for k, v in sc.items() if not isinstance(v, list)}
        sweep_params = {k: v for k, v in sc.items() if isinstance(v, list)}
        keys, values = zip(*sweep_params.items())
        combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
        sweep_config_output_dir = Path(__file__).parent / "sweep_configs" / str(uuid4())
        sweep_config_output_dir.mkdir(parents=True, exist_ok=True)
        all_configs = []
        for i, sweep_parameters in enumerate(combinations):
            final_config = static_params.copy()
            final_config.update(sweep_parameters)
            filename = Path(os.path.join(sweep_config_output_dir / f"sweep_config_{i}.json"))
            with open(filename, "w") as f:
                json.dump(final_config, f, indent=4)
            all_configs.append(filename)
        for path in all_configs:
            _run_single_model(path)
    if args.zip_sweep_config:
        sc = load_config(args.zip_sweep_config)
        static_params = {k: v for k, v in sc.items() if not isinstance(v, list)}
        sweep_params = {k: v for k, v in sc.items() if isinstance(v, list)}

        lengths = [len(v) for v in sweep_params.values()]
        if len(set(lengths)) > 1:
            raise ValueError(f"All sweep parameters must have the same length. Found lengths: {dict(zip(sweep_params.keys(), lengths))}")

        keys = list(sweep_params.keys())
        zipped_values = zip(*sweep_params.values())

        sweep_config_output_dir = Path(__file__).parent / "zip_sweep_configs" / str(uuid4())
        sweep_config_output_dir.mkdir(parents=True, exist_ok=True)
        all_configs = []
        for i, value_tuple in enumerate(zipped_values):
            final_config = static_params.copy()
            final_config.update(dict(zip(keys, value_tuple)))
            filename = sweep_config_output_dir / f"zip_sweep_config_{i}.json"
            with open(filename, "w") as f:
                json.dump(final_config, f, indent=4)
            all_configs.append(filename)

        # Get num of models to train in parallel
        while True:
            try:
                num_parallel = int(input("Enter number of parallel experiments to run: "))
                break
            except Exception as e:
                print("Please enter a valid number!")

        # Spawn subprocesses
        import torch.multiprocessing as mp
        mp.set_start_method('spawn', force=True)
        for batch_start in range(0, len(all_configs), num_parallel):
            batch = all_configs[batch_start:batch_start + num_parallel]
            procs = [mp.Process(target=_run_single_model, args=(path,)) for path in batch]
            for p in procs: p.start()
            for p in procs: p.join()


if __name__ == "__main__":
    main()
