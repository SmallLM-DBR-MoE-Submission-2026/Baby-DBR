# Structured Mixture-of-Experts Learning for Domain-Based Routing in BabyLMs

![Overview](image.png)

Jeremias Bohn, Sebastian Feiertag, Nicolas Raube, Emil Schwenger, Georg Groh —
Technical University of Munich

**Research question:** Does explicit, human-interpretable topic routing improve
data efficiency in low-resource language modeling (BabyLM Strict-Small, 10M words)?

🤗 [Model on Hugging Face](https://huggingface.co/elschr/BabyLM2026-DBR) ·
🏆 [BabyLM 2026 Leaderboard](https://huggingface.co/spaces/BabyLM-community/BabyLM-Leaderboard-2026)

## Method

- **Custom 10M-word corpus** from 10 existing datasets + 1 synthetic dataset.
- **BERTopic clustering** → 198 topics grouped into **11 domains** (Health, STEM, Fiction, …).
- **Architecture:** LLaMA backbone with FFN replaced by **11 experts**; linear
  router with top-*p* dispatch (*p* = 0.7); 2 of 4 layers as alternating MoE.
- **Phase 1 (base):** all experts active, dense training on simple data.
- **Phase 2 (specialization):** sparse activation on complex data, router
  supervised by topic gold labels.

## Results

| Name                | BLiMP     | Suppl.   | Entity Tr. | EWoK      | Avg.      |
|---------------------|-----------|----------|------------|-----------|-----------|
| GPT-2 (reported)    | 65.23     | 57.25    | **21.07**  | **50.63** | **48.55** |
| LLaMA baseline      | **66.81** | 56.00    | 14.01      | 50.27     | 46.77     |
| Ours (base phase)   | 57.68     | **59.6** | 19.0       | 49.27     | 46.39     |
| Ours (expert phase) | 63.23     | 51.6     | 16.95      | 49.64     | 45.36     |

Explicit topic supervision provides no useful inductive bias at this data scale:
the more the model deviates from strict domain-based routing, the better it performs.

## Repository

- [`_code/babylm-train/`](_code/babylm-train/) — training pipeline (LLaMA-MoE, corpus prep, topic routing).
- [`_code/create-dataset/`](_code/create-dataset/) — custom 10M-word corpus construction.
