"""Download GPT-2 small once and save it to models/gpt2 so every process loads it from disk.

Run from the project root:
    .venv/bin/python scripts/download_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from src.config import MODEL_DIR


def main() -> None:
    if (MODEL_DIR / "config.json").exists():
        print(f"Model already present at {MODEL_DIR}")
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading GPT-2 small (about 500 MB)...")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Saved to {MODEL_DIR} ({n_params / 1e6:.1f}M parameters)")


if __name__ == "__main__":
    main()
