"""Run every test prompt through the single-process reference model and save the token IDs.

data/reference_outputs.json is the ground truth (Test 1) that every pipeline run is compared against.

Run from the project root:
    .venv/bin/python scripts/make_reference.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import GPT2TokenizerFast

from src import config
from src.model_core import ReferenceModel


def main() -> None:
    tokenizer = GPT2TokenizerFast.from_pretrained(config.MODEL_DIR, local_files_only=True)
    model = ReferenceModel()
    prompts = json.loads(config.PROMPTS_FILE.read_text())

    records = []
    start = time.perf_counter()
    for i, prompt in enumerate(prompts):
        prompt_ids = tokenizer(prompt)["input_ids"]
        output_ids = model.generate(prompt_ids, config.MAX_NEW_TOKENS)
        records.append({
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "output_ids": output_ids,
            "output_text": tokenizer.decode(output_ids),
        })
        print(f"[{i + 1:2}/{len(prompts)}] {prompt[:40]!r} -> {tokenizer.decode(output_ids)[:50]!r}")

    config.REFERENCE_FILE.write_text(json.dumps(records, indent=1) + "\n")
    print(f"Saved {len(records)} references to {config.REFERENCE_FILE} in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
