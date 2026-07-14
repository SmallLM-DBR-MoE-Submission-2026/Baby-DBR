import json
from collections import defaultdict
from pathlib import Path


def analyze(path):
	counts = defaultdict(int)
	sum_tokens = defaultdict(float)

	with open(path, "r", encoding="utf-8") as f:
		for i, line in enumerate(f):
			line = line.strip()
			if not line:
				continue
			try:
				obj = json.loads(line)
			except json.JSONDecodeError:
				continue

			source = obj.get("source", "<unknown>")
			n_tokens = obj.get("n_tokens")
			if n_tokens is None:
				continue

			try:
				n = float(n_tokens)
			except Exception:
				continue

			counts[source] += 1
			sum_tokens[source] += n

	print(f"Analyzed: {path}")
	print(f"{'source':40s} {'count':>10} {'avg_n_tokens':>15} {'total_n_tokens':>15}")
	for source in sorted(counts, key=lambda s: counts[s], reverse=True):
		count = counts[source]
		total = sum_tokens[source]
		avg = total / count if count else 0.0
		print(f"{source:40.40s} {count:10d} {avg:15.3f} {total:15.3f}")


def main():
	path = Path("basic_ds.jsonl")
	if not path.exists():
		raise SystemExit(f"File not found: {path}")
	analyze(path)


if __name__ == "__main__":
	main()
