"""Score a local JSON Lines manifest. Images must be inside the manifest directory."""

import json, argparse
from pathlib import Path
from .encode import decode
from .service import Analyzer


def score_rows(src, dst):
    a = Analyzer()
    root = src.resolve().parent
    with src.open(encoding="utf-8-sig") as inp, dst.open("x", encoding="utf-8") as out:
        for n, line in enumerate(inp, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(
                    row.get("caption", ""), str
                ):
                    raise ValueError("Invalid row")
                img = None
                if row.get("image"):
                    path = (root / row["image"]).resolve()
                    if (
                        not path.is_relative_to(root)
                        or path.stat().st_size > 6 * 1024 * 1024
                    ):
                        raise ValueError("Check the relative path and file size.")
                    img = decode(path.read_bytes())
                prediction = a.analyze(row.get("caption", ""), img)
                result = dict(
                    row=n,
                    label=prediction["label"],
                    scores=prediction["scores"],
                    sarcasm=prediction["sarcasm"],
                    conflict=prediction["conflict"],
                )
            except (ValueError, OSError, TypeError) as exc:
                result = dict(row=n, error=type(exc).__name__)
            out.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score_rows(args.input, args.output)
