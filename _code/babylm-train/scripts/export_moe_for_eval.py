#!/usr/bin/env python3

import argparse
import json
import shutil
from pathlib import Path

#script to copy llama_moe.py to the output folder (renamed to modeling_llama_moe.py), add auto_map to the output config, set eval_routing to enable benchmarking
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir
    config_path = checkpoint_dir / "config.json"
    source_modeling_path = Path(__file__).with_name("llama_moe.py")
    target_modeling_path = checkpoint_dir / "modeling_llama_moe.py"

    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")

    shutil.copyfile(source_modeling_path, target_modeling_path)

    with config_path.open(encoding="utf-8") as f:
        config = json.load(f)

    config["auto_map"] = {
        "AutoModelForCausalLM": "modeling_llama_moe.LlamaMoEForCausalLM"
    }
    config["architectures"] = ["LlamaMoEForCausalLM"]
    config["routing_mode"] = "learned_router"

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    print(f"Copied {source_modeling_path} to {target_modeling_path}")
    print(f"Patched {config_path}")


if __name__ == "__main__":
    main()
