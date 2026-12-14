"""Verify the light serving tokenizer against Hugging Face Transformers on the included examples."""

import json
from transformers import PreTrainedTokenizerFast
from .encode import Encoders, ROOT, CACHE


def main():
    cases = json.loads((ROOT / "artifacts/demo.json").read_text())["cases"]
    for name, t in Encoders().tokens.items():
        reference = PreTrainedTokenizerFast(
            tokenizer_file=str(CACHE / "weights" / (name + ".json"))
        )
        for item in cases:
            raw = item["caption"]
            if reference.encode(raw) != t.encode(raw).ids:
                raise ValueError(f"Token mismatch for {name}")
        print(name, len(cases), "token sequences verified")


if __name__ == "__main__":
    main()
